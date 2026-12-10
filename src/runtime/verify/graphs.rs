//! Graph-body integrity and conservation joins over the audit's ordered snapshot stream.
//!
//! Only one partition's graph payload is resident at a time: `GraphChunk`s stream
//! directly into [`ChunkAssembler`] during scan, `GraphDescriptor.binding` is
//! verified offline from embedded `base_keys`, and when `ChildDelta`s cover
//! `(graph_epoch + 1)..=cache_epoch`, exact conservation
//! `base_keys + Σ added - Σ removed == live_keys` is proven.

use std::collections::BTreeSet;

use super::Context;
use crate::api::{Error, ErrorKind, PartitionKey, Result, VerifyIssueKind};
use crate::runtime::{OperationContext, check_control, compute::controlled_compute};
use crate::search::cache::ChildDeltaFold;
use crate::search::local_hnsw::persistence::{
    ChunkAssembler, GraphSource, validate_descriptor_envelope, validate_encoded_payload,
};
use crate::search::numeric::MetricKernel;
use crate::storage::backend::Backend;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    CHILD_DELTA_WINDOW, ChildDelta, PartitionHeader, PersistentValue, StoredHeader,
};

#[derive(Default)]
struct Body {
    /// The internal partition's Header; leaves carry no graph metadata.
    header: Option<PartitionHeader>,
    /// Whether the partition's Header is a leaf's.
    leaf: bool,
    keys: Vec<PartitionKey>,
    invalid_children: bool,
    saw_descriptor: bool,
    assembler: Option<ChunkAssembler>,
    saw_chunks: bool,
    graph_corrupt: bool,
    deltas: Vec<(u64, ChildDelta)>,
    charged: u64,
    payload_charged: usize,
}

/// Streaming audit state, never backed by the runtime cache.
#[derive(Default)]
pub(super) struct GraphLedger {
    tree: Option<TreeKey>,
    partition: Option<PartitionKey>,
    body: Body,
    tree_bytes: u64,
}

impl GraphLedger {
    pub(super) async fn observe<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        key: &LogicalKey,
        value: &PersistentValue,
        context: &OperationContext<B>,
    ) -> Result<()> {
        // MaintenanceHint keys sort under KIND_MAINTENANCE_HINT (0x07) after
        // all partition bodies; skip them so streaming per-tree graph checks
        // never reopen a closed tree.
        if matches!(key, LogicalKey::MaintenanceHint { .. }) {
            return Ok(());
        }
        let (Some(tree), Some(partition)) = (key.tree_key(), super::partition_key(key)) else {
            return Ok(());
        };
        if cx.manifest.config().local_graph().is_none() {
            match value {
                PersistentValue::GraphDescriptor(_) | PersistentValue::GraphChunk(_) => {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree),
                        Some(partition),
                        None,
                    );
                }
                PersistentValue::PartitionHeader(StoredHeader::Internal(header))
                    if header.graph_epoch() != 0 || header.graph_edits() != 0 =>
                {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree),
                        Some(partition),
                        None,
                    );
                }
                _ => {}
            }
            return Ok(());
        }
        if self.tree.as_ref() != Some(tree) || self.partition != Some(partition) {
            self.close_body(cx, context).await?;
            if self.tree.as_ref() != Some(tree) {
                self.close_tree(cx);
                cx.charge_memory(tree.as_bytes().len() as u64);
                if cx.truncated() {
                    return Ok(());
                }
                self.tree_bytes = tree.as_bytes().len() as u64;
                self.tree = Some(tree.clone());
            }
            self.partition = Some(partition);
        }
        if cx.truncated() {
            return Ok(());
        }
        match value {
            // Only internal partitions carry graph metadata.
            PersistentValue::PartitionHeader(StoredHeader::Internal(header)) => {
                self.body.header = Some(*header);
            }
            PersistentValue::PartitionHeader(StoredHeader::Leaf(_)) => {
                self.body.leaf = true;
            }
            PersistentValue::ChildEntry(entry) => {
                let LogicalKey::ChildEntry { child, .. } = key else {
                    return Err(Error::new(ErrorKind::Corruption));
                };
                let dim = cx.manifest.config().dimension();
                if entry.model().dimension() != dim
                    || self.body.keys.last().is_some_and(|&prev| prev >= *child)
                {
                    self.body.invalid_children = true;
                } else if reserve_entry(cx, &mut self.body.keys, &mut self.body.charged, 0) {
                    self.body.keys.push(*child);
                }
            }
            PersistentValue::GraphDescriptor(descriptor) => {
                self.body.saw_descriptor = true;
                if let Some(header) = self.body.header
                    && header.level() > 1
                    && header.graph_epoch() > 0
                {
                    let Some(local_graph) = cx.manifest.config().local_graph() else {
                        return Err(Error::new(ErrorKind::Corruption));
                    };
                    let source = GraphSource {
                        index: cx.index(),
                        tree,
                        parent: partition,
                        header,
                        parameters: local_graph.parameters(),
                    };
                    match validate_descriptor_envelope(source, descriptor.clone()) {
                        Ok(envelope) => {
                            let length = envelope.encoded_len();
                            let charge = length as u64;
                            cx.charge_memory(charge);
                            if !cx.truncated() {
                                self.body.charged = self.body.charged.saturating_add(charge);
                                self.body.payload_charged = length;
                                match ChunkAssembler::new(envelope) {
                                    Ok(assembler) => self.body.assembler = Some(assembler),
                                    Err(err) if err.kind() == ErrorKind::LimitExceeded => {
                                        cx.truncated = true;
                                    }
                                    Err(_) => self.body.graph_corrupt = true,
                                }
                            }
                        }
                        Err(_) => {
                            self.body.graph_corrupt = true;
                        }
                    }
                }
            }
            PersistentValue::GraphChunk(chunk) => {
                let LogicalKey::GraphChunk { chunk: ordinal, .. } = key else {
                    return Err(Error::new(ErrorKind::Corruption));
                };
                self.body.saw_chunks = true;
                if let Some(assembler) = self.body.assembler.as_mut() {
                    if assembler.push_bytes(*ordinal, chunk.bytes()).is_err() {
                        self.body.graph_corrupt = true;
                        self.body.assembler = None;
                    }
                } else {
                    self.body.graph_corrupt = true;
                }
            }
            PersistentValue::ChildDelta(delta) => {
                let LogicalKey::ChildDelta { epoch, .. } = key else {
                    return Err(Error::new(ErrorKind::Corruption));
                };
                if let Some(header) = self.body.header
                    && header.level() > 1
                    && header.graph_epoch() > 0
                    && header.graph_epoch() < header.cache_epoch()
                    && header.cache_epoch() - header.graph_epoch() <= CHILD_DELTA_WINDOW
                    && *epoch > header.graph_epoch()
                    && *epoch <= header.cache_epoch()
                {
                    let payload = delta
                        .added()
                        .len()
                        .saturating_add(delta.removed().len())
                        .saturating_mul(size_of::<PartitionKey>());
                    if reserve_entry(cx, &mut self.body.deltas, &mut self.body.charged, payload) {
                        self.body.deltas.push((*epoch, delta.clone()));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Validates the persisted graph stream without allocating a CSR graph
    /// instance, checking the offline binding (Header `graph_epoch` and `base_keys`),
    /// payload checksum, compact layout, adjacency, layer-0 reachability DFS,
    /// and exact `ChildDelta` conservation against live `ChildEntry` keys.
    async fn close_body<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        context: &OperationContext<B>,
    ) -> Result<()> {
        let body = std::mem::take(&mut self.body);
        let Some(partition) = self.partition.take() else {
            return Ok(());
        };
        if cx.truncated() {
            cx.release_memory(body.charged);
            return Ok(());
        }
        context.checkpoint()?;
        let Some(tree) = self.tree.as_ref() else {
            cx.release_memory(body.charged);
            return Err(Error::new(ErrorKind::Corruption));
        };
        match body.header {
            None if body.leaf => {
                if body.saw_descriptor || body.saw_chunks {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree),
                        Some(partition),
                        None,
                    );
                }
            }
            Some(header) if header.level() == 1 || header.graph_epoch() == 0 => {
                if header.graph_epoch() != 0
                    || header.graph_edits() != 0
                    || body.saw_descriptor
                    || body.saw_chunks
                    || (header.level() > 1
                        && (body.invalid_children
                            || body.keys.len() != header.entry_count() as usize))
                {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree),
                        Some(partition),
                        None,
                    );
                }
            }
            Some(header) => {
                // Internal partition with `header.graph_epoch() > 0`.
                if body.saw_descriptor {
                    if body.invalid_children || body.graph_corrupt {
                        cx.issue(
                            VerifyIssueKind::InvalidEncoding,
                            Some(tree),
                            Some(partition),
                            None,
                        );
                    } else if let Some(assembler) = body.assembler {
                        match assembler.finish() {
                            Err(_) => {
                                cx.issue(
                                    VerifyIssueKind::InvalidEncoding,
                                    Some(tree),
                                    Some(partition),
                                    None,
                                );
                            }
                            Ok(verified_payload) => {
                                let dimension = cx.manifest.config().dimension();
                                let tree_bytes = tree.as_bytes().len() as u64;
                                cx.charge_memory(tree_bytes);
                                if !cx.truncated() {
                                    let index = cx.index();
                                    let tree_owned = tree.clone();
                                    let metric = cx.manifest.config().metric();
                                    let Some(local_graph) = cx.manifest.config().local_graph()
                                    else {
                                        cx.release_memory(tree_bytes);
                                        cx.release_memory(body.charged);
                                        return Err(Error::new(ErrorKind::Corruption));
                                    };
                                    let parameters = local_graph.parameters();
                                    // `verified_payload` is already charged in `body.charged`;
                                    // add `payload_charged` back so `validate_only` does not
                                    // double-count the resident payload buffer.
                                    let working_bytes = (cx.limits.remaining_memory() as usize)
                                        .saturating_add(body.payload_charged);
                                    let result = controlled_compute(
                                        context.options.clone(),
                                        context.cpu_admission(),
                                        move |options| {
                                            let check = || check_control(options);
                                            let kernel = MetricKernel::new(dimension, metric)?;
                                            validate_encoded_payload(
                                                GraphSource {
                                                    index,
                                                    tree: &tree_owned,
                                                    parent: partition,
                                                    header,
                                                    parameters,
                                                },
                                                kernel,
                                                &verified_payload,
                                                working_bytes,
                                                &check,
                                            )
                                        },
                                    )
                                    .await;
                                    match result {
                                        Ok(base_keys) => {
                                            verify_base_key_conservation(
                                                cx,
                                                tree,
                                                partition,
                                                header,
                                                &base_keys,
                                                &body.keys,
                                                &body.deltas,
                                            );
                                        }
                                        Err(error) if error.kind() == ErrorKind::Corruption => {
                                            cx.issue(
                                                VerifyIssueKind::InvalidEncoding,
                                                Some(tree),
                                                Some(partition),
                                                None,
                                            );
                                        }
                                        Err(error) if error.kind() == ErrorKind::LimitExceeded => {
                                            cx.truncated = true;
                                        }
                                        Err(error) => {
                                            cx.release_memory(tree_bytes);
                                            cx.release_memory(body.charged);
                                            return Err(error);
                                        }
                                    }
                                    cx.release_memory(tree_bytes);
                                }
                            }
                        }
                    } else {
                        cx.issue(
                            VerifyIssueKind::InvalidEncoding,
                            Some(tree),
                            Some(partition),
                            None,
                        );
                    }
                } else {
                    cx.issue(
                        VerifyIssueKind::Reachability,
                        Some(tree),
                        Some(partition),
                        None,
                    );
                }
            }
            None if body.saw_descriptor || body.saw_chunks => {
                cx.issue(
                    VerifyIssueKind::Membership,
                    Some(tree),
                    Some(partition),
                    None,
                );
            }
            None => {}
        }
        cx.release_memory(body.charged);
        Ok(())
    }

    fn close_tree(&mut self, cx: &mut Context<'_>) {
        cx.release_memory(self.tree_bytes);
        self.tree_bytes = 0;
        self.tree = None;
    }

    pub(super) async fn finish<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        context: &OperationContext<B>,
    ) -> Result<()> {
        self.close_body(cx, context).await?;
        self.close_tree(cx);
        Ok(())
    }
}

/// Checks exact conservation between a persisted graph's `base_keys` and the
/// partition's current live `ChildEntry` keys whenever `graph_epoch == cache_epoch`
/// or the retained `ChildDelta` window covers `(graph_epoch + 1)..=cache_epoch`.
fn verify_base_key_conservation(
    cx: &mut Context<'_>,
    tree: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
    base_keys: &[PartitionKey],
    live_keys: &[PartitionKey],
    deltas: &[(u64, ChildDelta)],
) {
    let ge = header.graph_epoch();
    let ce = header.cache_epoch();
    // Early deltas beyond the rolling window were legitimately evicted.
    if ce > ge && ce - ge > CHILD_DELTA_WINDOW {
        return;
    }
    // Replaying a delta window materializes the base and folded key sets.
    let set_charge = if ge == ce {
        0
    } else {
        (base_keys
            .len()
            .saturating_add(live_keys.len())
            .saturating_mul(3 * size_of::<PartitionKey>())) as u64
    };
    cx.charge_memory(set_charge);
    if cx.truncated() {
        return;
    }
    let conserved = base_keys_conserved(ge, ce, base_keys, live_keys, deltas);
    cx.release_memory(set_charge);
    if !conserved {
        cx.issue(
            VerifyIssueKind::Membership,
            Some(tree),
            Some(partition),
            None,
        );
    }
}

/// Returns whether replaying `deltas` over `(graph_epoch + 1)..=cache_epoch`
/// with the shared [`ChildDeltaFold`] rules turns `base_keys` into exactly
/// `live_keys`: every net-removed key was a base key and no net-added key was.
fn base_keys_conserved(
    graph_epoch: u64,
    cache_epoch: u64,
    base_keys: &[PartitionKey],
    live_keys: &[PartitionKey],
    deltas: &[(u64, ChildDelta)],
) -> bool {
    if graph_epoch == cache_epoch {
        return base_keys == live_keys;
    }
    if graph_epoch > cache_epoch {
        return false;
    }
    let mut fold = ChildDeltaFold::new(graph_epoch + 1, cache_epoch);
    let Ok((added, removed)) = deltas
        .iter()
        .try_for_each(|(epoch, delta)| fold.push(*epoch, delta))
        .and_then(|()| fold.finish())
    else {
        return false;
    };
    let mut keys: BTreeSet<PartitionKey> = base_keys.iter().copied().collect();
    removed.iter().all(|key| keys.remove(key))
        && added.iter().all(|&key| keys.insert(key))
        && keys.iter().copied().eq(live_keys.iter().copied())
}

/// Admit geometric Vec growth before allocation, including transient relocation
/// and conversion to a boxed slice. Payloads are detached from scan pages.
fn reserve_entry<T>(
    cx: &mut Context<'_>,
    entries: &mut Vec<T>,
    charged: &mut u64,
    payload: usize,
) -> bool {
    let growth = if entries.len() == entries.capacity() {
        entries.capacity().max(4)
    } else {
        0
    };
    let Some(bytes) = growth
        .checked_mul(2)
        .and_then(|n| n.checked_mul(size_of::<T>()))
        .and_then(|vec_bytes| vec_bytes.checked_add(payload))
        .and_then(|total| u64::try_from(total).ok())
    else {
        cx.truncated = true;
        return false;
    };
    cx.charge_memory(bytes);
    if cx.truncated() {
        return false;
    }
    if growth != 0 && entries.try_reserve_exact(growth).is_err() {
        cx.truncated = true;
        return false;
    }
    *charged = charged.saturating_add(bytes);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pk(value: u64) -> PartitionKey {
        PartitionKey::new(value).unwrap()
    }

    fn delta(added: &[u64], removed: &[u64]) -> ChildDelta {
        ChildDelta::new(
            added.iter().copied().map(pk).collect::<Vec<_>>(),
            removed.iter().copied().map(pk).collect::<Vec<_>>(),
        )
        .unwrap()
    }

    #[test]
    fn conservation_rejects_histories_the_search_reader_rejects() {
        let base = [pk(1), pk(2), pk(3)];
        let valid = [(5, delta(&[4], &[2])), (6, delta(&[], &[4]))];
        assert!(base_keys_conserved(4, 6, &base, &[pk(1), pk(3)], &valid));
        // Partition Keys are never reused: removing a base key and re-adding it
        // later is corruption even though the final membership matches.
        let readded = [(5, delta(&[], &[2])), (6, delta(&[2], &[]))];
        assert!(!base_keys_conserved(4, 6, &base, &base, &readded));
        // Gapped epochs and a net-added key already in the base are rejected.
        let gapped = [(5, delta(&[4], &[])), (7, delta(&[5], &[]))];
        assert!(!base_keys_conserved(4, 7, &base, &base, &gapped));
        let duplicate = [(5, delta(&[3], &[]))];
        assert!(!base_keys_conserved(4, 5, &base, &base, &duplicate));
    }
}
