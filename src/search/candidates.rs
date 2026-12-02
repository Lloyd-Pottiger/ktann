//! Global rough-distance top-budget selection across every visited leaf.
//!
//! A bounded max heap retains only the `<= capacity` most competitive
//! candidates (Record ID, rough score, and conservative bounds), without
//! pinning source leaf arrays or tracking rejected/evicted Record IDs across
//! the scan (ADR 0019). Duplicate Record IDs naturally encountered among the
//! surviving candidates or colliding with the heap root fail closed with
//! `Corruption`; whole-index membership auditing belongs to `Index::verify`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, Result};
use crate::storage::keys::MAX_RECORD_ID_BYTES;

use super::CoopBudget;
use super::cache::CachedLeafEntry;
use super::numeric::compare_finite;
use super::rabitq::{
    ApproximateDistance, IntervalParams, RaBitQQuery, RoughScore, score_rough_batch4,
};

/// One globally retained candidate with its rough score and conservative bounds.
///
/// The worst candidate is greatest under [`Ord`] (largest rough distance, then
/// largest unsigned lexicographic Record ID) so `BinaryHeap<LeafCandidate>`
/// keeps the eviction cutoff at its root.
pub(crate) struct LeafCandidate {
    record_id: Bytes,
    rough: f64,
    lower: f64,
    upper: f64,
}

impl LeafCandidate {
    /// Returns the candidate's Record ID.
    pub(crate) fn record_id(&self) -> &Bytes {
        &self.record_id
    }

    /// Takes ownership of the candidate's Record ID without cloning.
    pub(crate) fn take_record_id(&mut self) -> Bytes {
        std::mem::take(&mut self.record_id)
    }

    /// Returns the rough ranking distance used for heap admission and final sort.
    #[cfg(test)]
    pub(crate) const fn rough(&self) -> f64 {
        self.rough
    }

    /// Constructs a standalone candidate for rerank and selection tests.
    #[cfg(test)]
    pub(crate) fn from_test(record_id: Bytes, distance: ApproximateDistance) -> Self {
        Self {
            record_id,
            rough: distance.rough(),
            lower: distance.lower(),
            upper: distance.upper(),
        }
    }
}

impl Ord for LeafCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        // Every admitted rough distance is validated finite, so IEEE
        // comparison with -0.0/+0.0 falling through to Record ID is total.
        compare_finite(self.rough, other.rough).then_with(|| self.record_id.cmp(&other.record_id))
    }
}

impl PartialOrd for LeafCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for LeafCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for LeafCandidate {}

impl fmt::Debug for LeafCandidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("LeafCandidate([REDACTED])")
    }
}

/// Retains only globally competitive candidates up to the exact-rerank budget.
pub(crate) struct GlobalCandidatePool {
    capacity: usize,
    candidates: BinaryHeap<LeafCandidate>,
    id_bytes: usize,
    truncated: bool,
}

impl GlobalCandidatePool {
    /// Owns the global retention limit for one search.
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            candidates: BinaryHeap::new(),
            id_bytes: 0,
            truncated: false,
        }
    }

    /// Exposes the bounded pool for diagnostics, without guaranteeing order.
    pub(crate) fn candidates(&self) -> &[LeafCandidate] {
        self.candidates.as_slice()
    }

    /// An upper cutoff for screening; a partially filled pool cannot reject.
    #[cfg(test)]
    fn rough_cutoff(&self) -> Option<f64> {
        if self.candidates.len() == self.capacity {
            self.candidates.peek().map(LeafCandidate::rough)
        } else {
            None
        }
    }

    /// Scores eligible ordinals in 4-way batches and admits only globally competitive entries.
    /// `None` means the whole leaf; predicate matches preserve original ordinals.
    pub(crate) async fn push_leaf(
        &mut self,
        entries: &[CachedLeafEntry],
        components: &[i8],
        query: &RaBitQQuery,
        eligible: Option<&[usize]>,
        coop: &mut CoopBudget,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        check()?;
        let params = query.interval_params();
        let len = eligible.map_or(entries.len(), <[usize]>::len);
        let entry_at = |i| eligible.map_or(i, |ordinals| ordinals[i]);
        let entry_work = 64 + query.dimension();
        let mut uncharged = 0_usize;
        let mut i = 0;
        while i < len {
            if uncharged >= 64 {
                coop.consume(uncharged * entry_work, check).await?;
                uncharged = 0;
            }
            if i + 4 <= len {
                let batch = [
                    entry_at(i),
                    entry_at(i + 1),
                    entry_at(i + 2),
                    entry_at(i + 3),
                ];
                let scores = score_rough_batch4(
                    [
                        entries[batch[0]].code(components),
                        entries[batch[1]].code(components),
                        entries[batch[2]].code(components),
                        entries[batch[3]].code(components),
                    ],
                    query,
                )
                .map_err(|_| Error::new(ErrorKind::Corruption))?;
                for lane in 0..4 {
                    self.admit_rough(&entries[batch[lane]], &params, scores[lane])?;
                }
                i += 4;
                uncharged += 4;
            } else {
                let entry = entry_at(i);
                let score = entries[entry]
                    .code(components)
                    .score_rough(query)
                    .map_err(|_| Error::new(ErrorKind::Corruption))?;
                self.admit_rough(&entries[entry], &params, score)?;
                i += 1;
                uncharged += 1;
            }
        }
        if uncharged > 0 {
            coop.consume(uncharged * entry_work, check).await?;
        }
        Ok(())
    }

    /// Admits one rough-scored leaf entry, building conservative bounds only
    /// when the entry enters the heap.
    fn admit_rough(
        &mut self,
        entry: &CachedLeafEntry,
        params: &IntervalParams,
        rough: RoughScore,
    ) -> Result<()> {
        self.admit_with_interval(entry.record_id(), rough.rough(), || {
            entry
                .finish_interval(params, rough)
                .map_err(|_| Error::new(ErrorKind::Corruption))
        })
    }

    /// Admits one candidate against the bounded max heap without pinning leaf
    /// storage. Rejects an immediate duplicate collision at the full heap root.
    fn admit_with_interval(
        &mut self,
        id: &Bytes,
        rough: f64,
        interval: impl FnOnce() -> Result<ApproximateDistance>,
    ) -> Result<()> {
        if self.capacity == 0 {
            self.truncated = true;
            return Ok(());
        }
        if self.candidates.len() == self.capacity {
            self.truncated = true;
            let Some(mut worst) = self.candidates.peek_mut() else {
                return Ok(());
            };
            match compare_finite(rough, worst.rough).then_with(|| id.cmp(&worst.record_id)) {
                Ordering::Greater => return Ok(()),
                Ordering::Equal => return Err(Error::new(ErrorKind::Corruption)),
                Ordering::Less => {
                    if worst.record_id == *id {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    let distance = interval()?;
                    let next_id_bytes = self
                        .id_bytes
                        .checked_sub(worst.record_id.len())
                        .and_then(|bytes| bytes.checked_add(id.len()))
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                    *worst = LeafCandidate {
                        record_id: id.clone(),
                        rough,
                        lower: distance.lower(),
                        upper: distance.upper(),
                    };
                    self.id_bytes = next_id_bytes;
                    return Ok(());
                }
            }
        }
        let distance = interval()?;
        let next_id_bytes = self
            .id_bytes
            .checked_add(id.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.candidates
            .try_reserve(1)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        self.candidates.push(LeafCandidate {
            record_id: id.clone(),
            rough,
            lower: distance.lower(),
            upper: distance.upper(),
        });
        self.id_bytes = next_id_bytes;
        Ok(())
    }

    /// Conservatively bounds [`Self::heap_bytes`] after admitting up to
    /// `additional_entries` from one leaf into this fixed-capacity pool.
    pub(crate) fn projected_heap_bytes(&self, additional_entries: usize) -> Result<usize> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let next_len = self
            .candidates
            .len()
            .saturating_add(additional_entries)
            .min(self.capacity);
        if next_len == 0 {
            return Ok(0);
        }
        let slots = next_len
            .max(4)
            .max(self.candidates.capacity())
            .checked_next_power_of_two()
            .ok_or_else(limit)?;
        let candidate_bytes = slots
            .checked_mul(size_of::<LeafCandidate>())
            .ok_or_else(limit)?;
        let id_bytes = next_len
            .checked_mul(MAX_RECORD_ID_BYTES)
            .ok_or_else(limit)?;
        let select_scratch = next_len
            .checked_mul(size_of::<&[u8]>() + size_of::<f64>())
            .ok_or_else(limit)?;
        candidate_bytes
            .checked_add(id_bytes)
            .and_then(|bytes| bytes.checked_add(select_scratch))
            .ok_or_else(limit)
    }

    /// Charges the bounded candidate heap, retained Record ID payloads, and
    /// transient selection scratch to routing working memory.
    pub(crate) fn heap_bytes(&self) -> Result<usize> {
        let select_scratch = self
            .candidates
            .len()
            .checked_mul(size_of::<&[u8]>() + size_of::<f64>())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.candidates
            .capacity()
            .checked_mul(size_of::<LeafCandidate>())
            .and_then(|bytes| bytes.checked_add(self.id_bytes))
            .and_then(|bytes| bytes.checked_add(select_scratch))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    /// Checks uniqueness over the `<= capacity` surviving candidates, excludes
    /// nonoverlapping candidates when at least `k` exist, then orders exact
    /// rerank work by rough distance and unsigned Record ID bytes.
    pub(crate) fn select(self, k: usize) -> Result<(Vec<LeafCandidate>, bool)> {
        if k == 0 {
            return Err(Error::invalid_argument());
        }
        let mut candidates = self.candidates.into_vec();
        if candidates.len() > 1 {
            let mut ids: Vec<&[u8]> = Vec::new();
            ids.try_reserve_exact(candidates.len())
                .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            ids.extend(
                candidates
                    .iter()
                    .map(|candidate| candidate.record_id.as_ref()),
            );
            ids.sort_unstable();
            if ids.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
        if candidates.len() >= k {
            let mut uppers = Vec::new();
            uppers
                .try_reserve_exact(candidates.len())
                .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            uppers.extend(candidates.iter().map(|candidate| candidate.upper));
            let (_, &mut upper_threshold, _) = uppers.select_nth_unstable_by(k - 1, f64::total_cmp);
            candidates.retain(|candidate| candidate.lower <= upper_threshold);
        }
        candidates.sort_unstable();
        Ok((candidates, self.truncated))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::rabitq::{RaBitQ7, test_approximate_distance};
    use super::*;
    use crate::api::{Metric, Value};
    use crate::storage::values::LeafEntry;

    fn leaf(n: u8) -> Arc<[CachedLeafEntry]> {
        let mut codes = Vec::new();
        (0..20)
            .map(|i| {
                CachedLeafEntry::from_leaf(
                    LeafEntry::new(
                        Bytes::copy_from_slice(&[n, i]),
                        vec![Value::String(format!("{n}-{i}"))],
                        RaBitQ7::quantize(&[f32::from(i); 4]).unwrap(),
                    ),
                    4,
                    &mut codes,
                )
            })
            .collect::<Vec<_>>()
            .into()
    }

    fn push_scored(
        pool: &mut GlobalCandidatePool,
        entries: &[CachedLeafEntry],
        scored: &[(usize, ApproximateDistance)],
    ) -> Result<()> {
        for &(entry, distance) in scored {
            pool.admit_with_interval(entries[entry].record_id(), distance.rough(), || {
                Ok(distance)
            })?;
        }
        Ok(())
    }

    #[test]
    fn bounded_heap_matches_global_sort_and_does_not_pin_leaves() {
        for budget in [0, 1, 7, 125, 180, 1000] {
            for reverse in [false, true] {
                let mut pool = GlobalCandidatePool::new(budget);
                let mut expected = Vec::new();
                for n in if reverse {
                    (0..30).rev().collect::<Vec<_>>()
                } else {
                    (0..30).collect()
                } {
                    let entries = leaf(n);
                    let weak = Arc::downgrade(&entries);
                    let scored = [1, 4, 7, 10, 13, 19].map(|i| {
                        let distance = test_approximate_distance(f64::from((n + i as u8) % 9));
                        expected.push((distance.rough(), entries[i].record_id().clone()));
                        (i, distance)
                    });
                    let projected = pool.projected_heap_bytes(scored.len()).unwrap();
                    push_scored(&mut pool, &entries, &scored).unwrap();
                    drop(entries);
                    // Candidates never pin the source leaf's entry array.
                    assert!(weak.upgrade().is_none());
                    assert!(pool.candidates.len() <= budget);
                    assert!(pool.heap_bytes().unwrap() <= projected);
                }
                expected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let truncated = expected.len() > budget;
                expected.truncate(budget);
                let (actual, was_truncated) = pool.select(1000).unwrap();
                assert_eq!(was_truncated, truncated);
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(actual.record_id(), &expected.1);
                }
            }
        }
    }

    #[test]
    fn signed_zero_distances_use_record_id_ties() {
        let mut pool = GlobalCandidatePool::new(1);
        let entries = leaf(0);
        let scored = [
            (0, test_approximate_distance(0.0)),
            (1, test_approximate_distance(-0.0)),
        ];
        push_scored(&mut pool, &entries, &scored).unwrap();
        let (selected, truncated) = pool.select(1).unwrap();
        assert!(truncated);
        assert_eq!(selected[0].record_id(), entries[0].record_id());
    }

    #[test]
    fn final_interval_filter_avoids_unnecessary_exact_reads() {
        let mut pool = GlobalCandidatePool::new(64);
        let entries = leaf(0);
        let scored: Vec<_> = (0..20)
            .map(|i| (i, test_approximate_distance(i as f64)))
            .collect();
        push_scored(&mut pool, &entries, &scored).unwrap();
        let (selected, truncated) = pool.select(3).unwrap();
        assert_eq!(selected.len(), 3);
        assert!(!truncated);
        assert_eq!(selected[2].rough(), 2.0);
    }

    /// Cancellation is checked during a leaf, including entries screened out
    /// by a full heap. No partial search result is returned to the caller.
    #[tokio::test]
    async fn scoring_checks_cancellation_before_finishing_a_leaf() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let query = RaBitQQuery::new(&[0.0; 4], Metric::L2).unwrap();
        let mut codes = Vec::new();
        let entries: Arc<[CachedLeafEntry]> = (0_u32..512)
            .map(|id| {
                CachedLeafEntry::from_leaf(
                    LeafEntry::new(
                        Bytes::copy_from_slice(&id.to_be_bytes()),
                        vec![],
                        RaBitQ7::quantize(&[id as f32; 4]).unwrap(),
                    ),
                    4,
                    &mut codes,
                )
            })
            .collect::<Vec<_>>()
            .into();
        let checks = AtomicUsize::new(0);
        let check = || {
            if checks.fetch_add(1, Ordering::Relaxed) >= 2 {
                Err(Error::new(ErrorKind::Cancelled))
            } else {
                Ok(())
            }
        };
        let mut pool = GlobalCandidatePool::new(1);
        let mut coop = CoopBudget::new();
        let error = pool
            .push_leaf(&entries, &codes, &query, None, &mut coop, &check)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert!(coop.work() > 0 && coop.work() < entries.len() * (64 + 4));
    }

    #[tokio::test]
    async fn screened_entries_do_not_grow_pool_memory() {
        let query = RaBitQQuery::new(&[0.0; 4], Metric::L2).unwrap();
        let mut components = Vec::new();
        let entries: Arc<[CachedLeafEntry]> = [0.0, 10.0, 10.0]
            .into_iter()
            .enumerate()
            .map(|(i, value)| {
                CachedLeafEntry::from_leaf(
                    LeafEntry::new(
                        Bytes::from(format!("r{i}")),
                        Vec::new(),
                        RaBitQ7::quantize(&[value; 4]).unwrap(),
                    ),
                    4,
                    &mut components,
                )
            })
            .collect::<Vec<_>>()
            .into();
        let mut pool = GlobalCandidatePool::new(1);
        let mut coop = CoopBudget::new();
        assert_eq!(pool.rough_cutoff(), None);
        pool.push_leaf(
            &entries,
            &components,
            &query,
            Some(&[0]),
            &mut coop,
            &|| Ok(()),
        )
        .await
        .unwrap();
        let cutoff = pool.rough_cutoff().unwrap();
        assert!(
            entries[1]
                .code(&components)
                .score(&query, Some(cutoff))
                .unwrap()
                .is_none()
        );
        let before = pool.heap_bytes().unwrap();
        pool.push_leaf(
            &entries,
            &components,
            &query,
            Some(&[1, 2]),
            &mut coop,
            &|| Ok(()),
        )
        .await
        .unwrap();
        assert!(pool.truncated);
        assert_eq!(pool.heap_bytes().unwrap(), before);
        let (selected, truncated) = pool.select(1).unwrap();
        assert!(truncated);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].record_id().as_ref(), b"r0");
    }

    #[test]
    fn duplicate_surviving_candidates_are_corruption() {
        // Binary ID boundaries, including duplicates that would otherwise be
        // pruned by interval selection, fail closed in `select()`.
        let ids = [
            vec![0],
            vec![0, 0],
            vec![0, 1],
            vec![255; 16],
            vec![255; 17],
            vec![255; 255],
            vec![255; 256],
        ];
        for duplicate in std::iter::once(None).chain((0..ids.len()).map(Some)) {
            let mut pool = GlobalCandidatePool::new(64);
            for (ordinal, id) in (0..ids.len()).chain(duplicate).enumerate() {
                let mut codes = Vec::new();
                let entries = [CachedLeafEntry::from_leaf(
                    LeafEntry::new(
                        Bytes::copy_from_slice(&ids[id]),
                        vec![],
                        RaBitQ7::quantize(&[0.0; 4]).unwrap(),
                    ),
                    4,
                    &mut codes,
                )];
                let distance = test_approximate_distance(ordinal as f64);
                push_scored(&mut pool, &entries, &[(0, distance)]).unwrap();
            }
            // k=1 would interval-prune the second copy if checked after pruning.
            let result = pool.select(1);
            if duplicate.is_some() {
                assert_eq!(result.err().unwrap().kind(), ErrorKind::Corruption);
            } else {
                assert_eq!(result.unwrap().0.len(), 1);
            }
        }
    }

    #[test]
    fn duplicate_at_full_heap_root_fails_closed() {
        let entries = leaf(0);

        // Identical rough score and Record ID colliding with the full root.
        let mut pool = GlobalCandidatePool::new(1);
        push_scored(&mut pool, &entries, &[(0, test_approximate_distance(5.0))]).unwrap();
        let error =
            push_scored(&mut pool, &entries, &[(0, test_approximate_distance(5.0))]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Corruption);

        // Better rough score for the same Record ID replacing the full root.
        let mut pool = GlobalCandidatePool::new(1);
        push_scored(&mut pool, &entries, &[(0, test_approximate_distance(5.0))]).unwrap();
        let error =
            push_scored(&mut pool, &entries, &[(0, test_approximate_distance(1.0))]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }

    #[tokio::test]
    async fn screened_leaf_scores_preserve_the_entire_global_pool() {
        for dimension in [1, 3, 7, 64, 768] {
            let query_components: Vec<f32> = (0..dimension)
                .map(|i| ((i * 31 % 97) as f32 - 48.0) / 48.0)
                .collect();
            let leaves: Vec<_> = (0..8_u32)
                .map(|leaf| {
                    let mut codes = Vec::new();
                    let entries: Arc<[CachedLeafEntry]> = (0..(9 + leaf * 11))
                        .map(|ordinal| {
                            let vector: Vec<f32> = (0..dimension)
                                .map(|i| {
                                    ((i * 47 + ordinal as usize * 19 + leaf as usize * 23) % 127)
                                        as f32
                                        / 63.0
                                        - 1.0
                                })
                                .collect();
                            CachedLeafEntry::from_leaf(
                                LeafEntry::new(
                                    Bytes::from(
                                        ((u64::from(leaf) << 32) | u64::from(ordinal))
                                            .to_be_bytes()
                                            .to_vec(),
                                    ),
                                    Vec::new(),
                                    RaBitQ7::quantize(&vector).unwrap(),
                                ),
                                dimension,
                                &mut codes,
                            )
                        })
                        .collect::<Vec<_>>()
                        .into();
                    (entries, codes)
                })
                .collect();
            for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
                let query = RaBitQQuery::new(&query_components, metric).unwrap();
                for budget in [0, 1, 7, 125] {
                    for filtered in [false, true] {
                        let mut reference = GlobalCandidatePool::new(budget);
                        let mut screened = GlobalCandidatePool::new(budget);
                        let mut coop = CoopBudget::new();
                        for (leaf, (entries, codes)) in leaves.iter().enumerate() {
                            let indices: Vec<_> = (0..entries.len())
                                .filter(|i| !filtered || i % 3 == 0)
                                .collect();
                            let scored: Vec<_> = indices
                                .iter()
                                .map(|&entry| {
                                    let code = entries[entry].code(codes);
                                    let distance = code.score(&query, None).unwrap().unwrap();
                                    (entry, distance)
                                })
                                .collect();
                            push_scored(&mut reference, entries, &scored).unwrap();
                            screened
                                .push_leaf(
                                    entries,
                                    codes,
                                    &query,
                                    if filtered { Some(&indices) } else { None },
                                    &mut coop,
                                    &|| Ok(()),
                                )
                                .await
                                .unwrap();
                            let ordered = |pool: &GlobalCandidatePool| {
                                let mut values: Vec<_> = pool
                                    .candidates()
                                    .iter()
                                    .map(|candidate| {
                                        (
                                            candidate.record_id().clone(),
                                            candidate.rough.to_bits(),
                                            candidate.lower.to_bits(),
                                            candidate.upper.to_bits(),
                                        )
                                    })
                                    .collect();
                                values.sort_unstable();
                                values
                            };
                            assert_eq!(
                                ordered(&reference),
                                ordered(&screened),
                                "dim={dimension}, metric={metric:?}, budget={budget}, filtered={filtered}, leaf={leaf}"
                            );
                            assert_eq!(reference.truncated, screened.truncated);
                        }
                        let k = budget.clamp(1, 5);
                        let (ref_selected, ref_trunc) = reference.select(k).unwrap();
                        let (scr_selected, scr_trunc) = screened.select(k).unwrap();
                        assert_eq!(ref_trunc, scr_trunc);
                        assert_eq!(
                            ref_selected
                                .iter()
                                .map(|c| (c.record_id().clone(), c.rough().to_bits()))
                                .collect::<Vec<_>>(),
                            scr_selected
                                .iter()
                                .map(|c| (c.record_id().clone(), c.rough().to_bits()))
                                .collect::<Vec<_>>(),
                            "select({k}) mismatch dim={dimension}, metric={metric:?}, budget={budget}, filtered={filtered}"
                        );
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn push_leaf_charges_exact_coop_work_on_chunk_multiples() {
        let dim = 8_usize;
        let entry_work = 64 + dim;
        let query = RaBitQQuery::new(&[1.0; 8], Metric::L2).unwrap();
        for len in [0_usize, 1, 63, 64, 65, 128, 129, 256] {
            let mut codes = Vec::new();
            let entries: Arc<[CachedLeafEntry]> = (0..len)
                .map(|i| {
                    CachedLeafEntry::from_leaf(
                        LeafEntry::new(
                            Bytes::copy_from_slice(&(i as u32).to_be_bytes()),
                            vec![],
                            RaBitQ7::quantize(&[i as f32 / 100.0; 8]).unwrap(),
                        ),
                        dim,
                        &mut codes,
                    )
                })
                .collect::<Vec<_>>()
                .into();
            let mut pool = GlobalCandidatePool::new(16);
            let mut coop = CoopBudget::new();
            pool.push_leaf(&entries, &codes, &query, None, &mut coop, &|| Ok(()))
                .await
                .unwrap();
            assert_eq!(
                coop.work(),
                len * entry_work,
                "push_leaf must charge exact work for len={len}"
            );
        }
    }
}
