//! Snapshot metadata validation, partition visit accounting, and synopsis pruning.
//!
//! Root transitions are applied before empty-body or Synopsis pruning so every
//! committed topology remains searchable, even when the source body is skipped.
//! Search is strictly read-only and never collects or enqueues maintenance work.

use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::cache::CachedSynopsisInstall;
use crate::search::predicate::{CompiledPredicate, SynopsisClassification};
use crate::storage::backend::ReadOps;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    DrainHeader, IndexManifest, PartitionHeader, PartitionState, PartitionSynopsis,
    PartitionTransition, PersistentValue,
};
use crate::storage::{PartitionMetaKey, PartitionMetaKind, ReadLogicalTxn};

use super::VisitContext;
use super::frontier::{Frontier, FrontierEntry};

/// Snapshot-consistent synopsis material prefetched for one leaf visit.
pub(super) enum PrefetchedSynopsis {
    /// Epoch-matched persisted `PartitionSynopsis` served from `PartitionCache`.
    Cached(Arc<PartitionSynopsis>),
    /// Raw persisted `PartitionSynopsis` bytes fetched from the search snapshot.
    Raw(Bytes),
}

/// Snapshot-consistent metadata prefetched in a batch for one funded visit.
pub(super) struct PrefetchedMetadata {
    pub(super) header: PartitionHeader,
    pub(super) synopsis: Option<PrefetchedSynopsis>,
    pub(super) drain: Option<(DrainHeader, Option<Bytes>)>,
}

/// A funded, metadata-validated visit whose body survived Synopsis pruning.
pub(super) struct PreparedVisit<'a> {
    pub(super) entry: FrontierEntry,
    pub(super) header: PartitionHeader,
    pub(super) predicate: Option<&'a CompiledPredicate>,
}

/// Resolved leaf synopsis ready for classification (and optional cache install).
enum ResolvedSynopsis {
    Cached(Arc<PartitionSynopsis>),
    Decoded(PartitionSynopsis),
    Raw(Bytes),
}

/// Owns the effects of admitted metadata reads, including visits pruned without a body.
#[derive(Default)]
pub(super) struct PartitionReader {
    visited_partitions: u32,
}

impl PartitionReader {
    pub(super) fn visited_partitions(&self) -> u32 {
        self.visited_partitions
    }

    /// Charges a visit, validates metadata, applies root transitions, and
    /// evaluates conservative `PartitionSynopsis` pruning before any body load.
    pub(super) async fn prepare<'a, T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'a>,
        frontier: &mut Frontier,
        entry: FrontierEntry,
        prefetched_metadata: Option<PrefetchedMetadata>,
        synopses_to_install: &mut Vec<CachedSynopsisInstall>,
    ) -> Result<Option<PreparedVisit<'a>>> {
        self.visited_partitions = self
            .visited_partitions
            .checked_add(1)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let index = context.manifest.logical_index_id();
        let tree_key = &context.request.trees[entry.tree as usize];
        let predicate = context.predicate_for_tree(entry.tree);
        let need_synopsis = context.manifest.has_synopsis() && predicate.is_some();

        // Single-partition visits also pair the Synopsis with its Header when
        // the referencing edge proves a leaf and the request needs a predicate
        // (unless the synopsis is already warm in PartitionCache).
        let (header, synopsis, prefetched_drain) = if let Some(metadata) = prefetched_metadata {
            (metadata.header, metadata.synopsis, metadata.drain)
        } else if need_synopsis && entry.is_leaf() {
            let likely_warm = context
                .cache
                .has_synopsis_batch(index, &[(tree_key, entry.partition)])[0];
            if likely_warm {
                let header_bytes = txn
                    .get_raw(PartitionMetaKey {
                        tree_key,
                        partition: entry.partition,
                        kind: PartitionMetaKind::Header,
                    })
                    .await?
                    .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                let header = PartitionHeader::decode_raw(header_bytes)?;
                if !header.has_drain_sidecar()
                    && let Some(cached) = context
                        .cache
                        .peek_synopsis_batch(
                            index,
                            &[(tree_key, entry.partition, header.cache_epoch())],
                        )
                        .pop()
                        .flatten()
                {
                    (header, Some(PrefetchedSynopsis::Cached(cached)), None)
                } else {
                    let synopsis_bytes = txn
                        .get_raw(PartitionMetaKey {
                            tree_key,
                            partition: entry.partition,
                            kind: PartitionMetaKind::Synopsis,
                        })
                        .await?
                        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    (header, Some(PrefetchedSynopsis::Raw(synopsis_bytes)), None)
                }
            } else {
                let mut values = txn
                    .batch_get_raw(&[
                        PartitionMetaKey {
                            tree_key,
                            partition: entry.partition,
                            kind: PartitionMetaKind::Header,
                        },
                        PartitionMetaKey {
                            tree_key,
                            partition: entry.partition,
                            kind: PartitionMetaKind::Synopsis,
                        },
                    ])
                    .await?;
                let synopsis_bytes = values
                    .pop()
                    .flatten()
                    .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                let header_bytes = values
                    .pop()
                    .flatten()
                    .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                let header = PartitionHeader::decode_raw(header_bytes)?;
                (header, Some(PrefetchedSynopsis::Raw(synopsis_bytes)), None)
            }
        } else {
            let header_bytes = txn
                .get_raw(PartitionMetaKey {
                    tree_key,
                    partition: entry.partition,
                    kind: PartitionMetaKind::Header,
                })
                .await?
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            let header = PartitionHeader::decode_raw(header_bytes)?;
            (header, None, None)
        };

        // Every Child Entry descends exactly one level, so a referenced
        // partition's Header must agree with the level its edge established;
        // the same check rejects cycles before they can repeat a partition.
        if let Some(expected) = entry.expected_level
            && header.level() != expected.get()
        {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let level = header.level();

        if entry.is_root() {
            Self::apply_root_state(txn, frontier, index, tree_key, entry, &header).await?;
        }

        // Root split targets have already been injected above. The exact count
        // authoritatively proves an empty internal body has no Child Entries.
        if level > 1 && header.entry_count() == 0 {
            return Ok(None);
        }

        let (header, effective_predicate) = if level > 1 {
            (header, None)
        } else {
            frontier.record_leaf_visit(entry.tree);
            let (header, resolved_synopsis) = if header.has_drain_sidecar() {
                if let Some((drain_header, drain_synopsis)) = prefetched_drain {
                    Self::merge_prefetched_drain(
                        context.manifest,
                        header,
                        synopsis,
                        drain_header,
                        drain_synopsis,
                        need_synopsis,
                    )?
                } else {
                    Self::apply_drain_sidecar(
                        txn,
                        context.manifest,
                        tree_key,
                        entry.partition,
                        header,
                        synopsis,
                        need_synopsis,
                    )
                    .await?
                }
            } else {
                let resolved = synopsis.map(|syn| match syn {
                    PrefetchedSynopsis::Cached(arc) => ResolvedSynopsis::Cached(arc),
                    PrefetchedSynopsis::Raw(raw) => ResolvedSynopsis::Raw(raw),
                });
                (header, resolved)
            };

            let effective_predicate = match predicate {
                Some(predicate) if context.manifest.has_synopsis() => {
                    let resolved = match resolved_synopsis {
                        Some(resolved) => resolved,
                        None => {
                            // Only reachable for a level-1 root whose Synopsis was not prefetched.
                            if let Some(cached) = context
                                .cache
                                .peek_synopsis_batch(
                                    index,
                                    &[(tree_key, entry.partition, header.cache_epoch())],
                                )
                                .pop()
                                .flatten()
                            {
                                ResolvedSynopsis::Cached(cached)
                            } else {
                                let raw = txn
                                    .get_raw(PartitionMetaKey {
                                        tree_key,
                                        partition: entry.partition,
                                        kind: PartitionMetaKind::Synopsis,
                                    })
                                    .await?
                                    .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                                ResolvedSynopsis::Raw(raw)
                            }
                        }
                    };
                    let classification = Self::classify_and_cache_synopsis(
                        context,
                        tree_key,
                        entry.partition,
                        header,
                        predicate,
                        resolved,
                        synopses_to_install,
                    )?;
                    match classification {
                        // The synopsis proves no entry can satisfy the
                        // predicate: prune the leaf without charging entries.
                        SynopsisClassification::NoMatch => return Ok(None),
                        // Every entry provably matches: skip per-entry
                        // evaluation but still charge every entry read.
                        SynopsisClassification::AllMatch => None,
                        SynopsisClassification::MayMatch => Some(predicate),
                    }
                }
                Some(predicate) => Some(predicate),
                None => None,
            };
            // The exact Header count (plus DrainHeader on ReceivingSplit)
            // authoritatively proves emptiness.
            if header.entry_count() == 0 {
                return Ok(None);
            }
            (header, effective_predicate)
        };
        Ok(Some(PreparedVisit {
            entry,
            header,
            predicate: effective_predicate,
        }))
    }

    /// Classifies `resolved` against `predicate`, using zero-allocation
    /// [`PartitionSynopsis::classify_raw`] when `PartitionCache` is disabled
    /// and otherwise decoding once and queueing a validated cache install.
    fn classify_and_cache_synopsis(
        context: &VisitContext<'_>,
        tree_key: &TreeKey,
        partition: PartitionKey,
        header: PartitionHeader,
        predicate: &CompiledPredicate,
        resolved: ResolvedSynopsis,
        synopses_to_install: &mut Vec<CachedSynopsisInstall>,
    ) -> Result<SynopsisClassification> {
        let index = context.manifest.logical_index_id();
        let entry_count = header.entry_count();
        match resolved {
            ResolvedSynopsis::Cached(arc) => predicate.classify(&arc, entry_count),
            ResolvedSynopsis::Decoded(synopsis) => {
                let classification = predicate.classify(&synopsis, entry_count)?;
                if context.cache.capacity_bytes() > 0 {
                    synopses_to_install.push(CachedSynopsisInstall {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                        epoch: header.cache_epoch(),
                        synopsis: Arc::new(synopsis),
                    });
                }
                Ok(classification)
            }
            ResolvedSynopsis::Raw(raw) => {
                if context.cache.capacity_bytes() == 0 {
                    PartitionSynopsis::classify_raw(&raw, context.manifest, predicate, entry_count)
                } else {
                    let synopsis = PartitionSynopsis::decode_raw(raw, context.manifest)?;
                    let classification = predicate.classify(&synopsis, entry_count)?;
                    synopses_to_install.push(CachedSynopsisInstall {
                        index,
                        tree_key: tree_key.clone(),
                        partition,
                        epoch: header.cache_epoch(),
                        synopsis: Arc::new(synopsis),
                    });
                    Ok(classification)
                }
            }
        }
    }

    /// Combines a prefetched `DrainHeader` (and `DrainSynopsis` when filtering)
    /// with a `ReceivingSplit` leaf's primary metadata without extra KV reads.
    fn merge_prefetched_drain(
        manifest: &IndexManifest,
        header: PartitionHeader,
        synopsis: Option<PrefetchedSynopsis>,
        drain_header: DrainHeader,
        drain_synopsis_raw: Option<Bytes>,
        need_synopsis: bool,
    ) -> Result<(PartitionHeader, Option<ResolvedSynopsis>)> {
        let combined = header.with_drain(drain_header)?;
        if !need_synopsis {
            return Ok((combined, None));
        }
        let mut base = match synopsis.ok_or_else(|| Error::new(ErrorKind::Corruption))? {
            PrefetchedSynopsis::Cached(arc) => (*arc).clone(),
            PrefetchedSynopsis::Raw(raw) => PartitionSynopsis::decode_raw(raw, manifest)?,
        };
        let drain_raw = drain_synopsis_raw.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let drain = PartitionSynopsis::decode_raw(drain_raw, manifest)?;
        base.merge(manifest, &drain)
            .map_err(|_| Error::new(ErrorKind::Corruption))?;
        Ok((combined, Some(ResolvedSynopsis::Decoded(base))))
    }

    /// Fetches a level-1 `ReceivingSplit` leaf's `DrainHeader` (and
    /// `DrainSynopsis` when filtering) in one read and delegates to
    /// [`Self::merge_prefetched_drain`].
    ///
    /// A root can never be `ReceivingSplit` (rejected above), so whenever
    /// `need_synopsis` is true the primary `Synopsis` was already fetched.
    async fn apply_drain_sidecar<T: ReadOps>(
        txn: &mut ReadLogicalTxn<'_, T>,
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        partition: PartitionKey,
        header: PartitionHeader,
        synopsis: Option<PrefetchedSynopsis>,
        need_synopsis: bool,
    ) -> Result<(PartitionHeader, Option<ResolvedSynopsis>)> {
        let (drain_header, drain_synopsis_raw) = if !need_synopsis {
            let raw = txn
                .get_raw(PartitionMetaKey {
                    tree_key,
                    partition,
                    kind: PartitionMetaKind::DrainHeader,
                })
                .await?
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            (DrainHeader::decode_raw(raw)?, None)
        } else {
            let mut values = txn
                .batch_get_raw(&[
                    PartitionMetaKey {
                        tree_key,
                        partition,
                        kind: PartitionMetaKind::DrainHeader,
                    },
                    PartitionMetaKey {
                        tree_key,
                        partition,
                        kind: PartitionMetaKind::DrainSynopsis,
                    },
                ])
                .await?;
            let drain_synopsis_raw = values
                .pop()
                .flatten()
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            let drain_header_raw = values
                .pop()
                .flatten()
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            (
                DrainHeader::decode_raw(drain_header_raw)?,
                Some(drain_synopsis_raw),
            )
        };
        Self::merge_prefetched_drain(
            manifest,
            header,
            synopsis,
            drain_header,
            drain_synopsis_raw,
            need_synopsis,
        )
    }

    /// Applies the root-only intermediate topology rules.
    ///
    /// A Splitting root's targets are unexposed, so only the root body is
    /// searched. A DrainingSplit root's targets have no incoming Child Entry
    /// yet, so both persisted targets join the root's own level's frontier
    /// explicitly. A root can never be a split target or merge source.
    async fn apply_root_state<T: ReadOps>(
        txn: &mut ReadLogicalTxn<'_, T>,
        frontier: &mut Frontier,
        index: crate::api::LogicalIndexId,
        tree_key: &TreeKey,
        entry: FrontierEntry,
        header: &PartitionHeader,
    ) -> Result<()> {
        match header.state() {
            PartitionState::Ready | PartitionState::Splitting => Ok(()),
            PartitionState::DrainingSplit => {
                let transition = txn
                    .get(LogicalKey::State {
                        index,
                        tree_key: tree_key.clone(),
                        partition: entry.partition,
                    })
                    .await?;
                let (left, right) =
                    match transition {
                        Some(PersistentValue::PartitionState(
                            PartitionTransition::DrainingSplit { left, right, .. },
                        )) => (left, right),
                        _ => return Err(Error::new(ErrorKind::Corruption)),
                    };
                frontier.inject(entry.tree, left, header.level())?;
                frontier.inject(entry.tree, right, header.level())?;
                Ok(())
            }
            PartitionState::ReceivingSplit | PartitionState::Merging => {
                Err(Error::new(ErrorKind::Corruption))
            }
        }
    }
}
