//! Global rough-distance top-budget selection across every visited leaf.
//!
//! A max heap bounds projection ownership independently of leaf count. Record
//! identities move into a separate list to detect corrupt duplicate membership,
//! including duplicates of candidates already evicted from the heap.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::{Arc, Weak};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, Result, Value};
use crate::storage::values::RecordLocation;

use super::CoopBudget;
use super::cache::{CachedLeafEntry, leaf_entry_bytes};
use super::numeric::compare_finite;
use super::rabitq::{
    ApproximateDistance, IntervalParams, RaBitQQuery, RoughScore, score_rough_batch4,
};

/// One globally retained candidate with its original snapshot projection.
///
/// The pool retains only the lightweight rough score and scaled dot during
/// leaf scanning; conservative `[lower, upper]` bounds are deferred until
/// `GlobalCandidatePool::select` runs over the `<= capacity` survivors.
pub(crate) struct LeafCandidate {
    rough: RoughScore,
    #[cfg(test)]
    override_interval: Option<ApproximateDistance>,
    projection: LeafProjection,
}

/// Snapshot projections shared only by candidates still eligible for reranking.
struct CandidateLeaf {
    entries: Arc<[CachedLeafEntry]>,
    location: RecordLocation,
    bytes: usize,
}

/// A reference to a snapshot projection; fields are never copied during search.
enum LeafProjection {
    Shared {
        source: Arc<CandidateLeaf>,
        entry: usize,
    },
    #[cfg(test)]
    Owned {
        record_id: Bytes,
        fields: Box<[Value]>,
        location: RecordLocation,
    },
}

impl LeafCandidate {
    pub(crate) fn record_id(&self) -> &Bytes {
        match &self.projection {
            LeafProjection::Shared { source, entry } => source.entries[*entry].record_id(),
            #[cfg(test)]
            LeafProjection::Owned { record_id, .. } => record_id,
        }
    }

    /// Returns the rough ranking distance used for heap admission and final sort.
    pub(crate) const fn rough(&self) -> f64 {
        self.rough.rough()
    }

    /// Resolves conservative `[lower, upper]` interval bounds for selection.
    fn interval(&self, params: Option<&IntervalParams>) -> Result<ApproximateDistance> {
        #[cfg(test)]
        if let Some(distance) = self.override_interval {
            return Ok(distance);
        }
        match &self.projection {
            LeafProjection::Shared { source, entry } => {
                let params = params.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                source.entries[*entry]
                    .finish_interval(params, self.rough)
                    .map_err(|_| Error::new(ErrorKind::Corruption))
            }
            #[cfg(test)]
            LeafProjection::Owned { .. } => {
                unreachable!("owned test candidates always supply override_interval")
            }
        }
    }

    /// Constructs a standalone projection for rerank contract tests.
    #[cfg(test)]
    pub(crate) fn from_leaf(
        record_id: Bytes,
        fields: Box<[Value]>,
        distance: ApproximateDistance,
        location: RecordLocation,
    ) -> Self {
        Self {
            rough: RoughScore::from_test_rough(distance.rough()),
            override_interval: Some(distance),
            projection: LeafProjection::Owned {
                record_id,
                fields,
                location,
            },
        }
    }

    /// Returns the original exact typed projection without copying it.
    pub(crate) fn fields(&self) -> &[Value] {
        match &self.projection {
            LeafProjection::Shared { source, entry } => source.entries[*entry].fields(),
            #[cfg(test)]
            LeafProjection::Owned { fields, .. } => fields,
        }
    }

    /// Returns the source location checked against authoritative membership.
    pub(crate) fn location(&self) -> &RecordLocation {
        match &self.projection {
            LeafProjection::Shared { source, .. } => &source.location,
            #[cfg(test)]
            LeafProjection::Owned { location, .. } => location,
        }
    }
}

impl std::fmt::Debug for LeafCandidate {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("LeafCandidate([REDACTED])")
    }
}

/// Query-owned identity for exact duplicate detection across visited leaves.
/// Short IDs are copied inline to avoid updating shared cache reference counts;
/// long IDs retain their existing allocation instead of copying their payload.
enum ObservedId {
    Inline { bytes: [u8; 16], len: u8 },
    Shared(Bytes),
}

impl ObservedId {
    fn new(id: &Bytes) -> Self {
        if id.len() <= 16 {
            let mut bytes = [0; 16];
            bytes[..id.len()].copy_from_slice(id);
            // The inline bound proves this conversion fits.
            Self::Inline {
                bytes,
                len: id.len() as u8,
            }
        } else {
            Self::Shared(id.clone())
        }
    }

    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Inline { bytes, len } => &bytes[..usize::from(*len)],
            Self::Shared(id) => id,
        }
    }

    fn shared_bytes(&self) -> usize {
        match self {
            Self::Inline { .. } => 0,
            Self::Shared(id) => id.len(),
        }
    }
}

impl PartialEq for ObservedId {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for ObservedId {}

impl std::hash::Hash for ObservedId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(self.as_bytes(), state);
    }
}

/// Retains only globally competitive candidates and their snapshot projections.
pub(crate) struct GlobalCandidatePool {
    capacity: usize,
    account_memory: bool,
    interval_params: Option<IntervalParams>,
    candidates: Vec<LeafCandidate>,
    ids: Vec<ObservedId>,
    retained_bytes: usize,
    truncated: bool,
    id_bytes: usize,
}

/// The worst candidate is the heap root; ties follow unsigned Record ID order.
fn compare(a: &LeafCandidate, b: &LeafCandidate) -> Ordering {
    compare_finite(a.rough(), b.rough()).then_with(|| a.record_id().cmp(b.record_id()))
}

impl GlobalCandidatePool {
    /// Owns the global retention limit and projection accounting for one search.
    pub(crate) fn new(capacity: usize, account_memory: bool) -> Self {
        Self {
            capacity,
            account_memory,
            interval_params: None,
            candidates: Vec::new(),
            ids: Vec::new(),
            retained_bytes: 0,
            truncated: false,
            id_bytes: 0,
        }
    }

    /// Exposes the bounded pool for diagnostics, without guaranteeing order.
    pub(crate) fn candidates(&self) -> &[LeafCandidate] {
        &self.candidates
    }

    /// An upper cutoff for screening; a partially filled pool cannot reject.
    #[cfg(test)]
    fn rough_cutoff(&self) -> Option<f64> {
        if self.candidates.len() == self.capacity {
            self.candidates.first().map(LeafCandidate::rough)
        } else {
            None
        }
    }

    /// Scores eligible ordinals in 4-way batches and admits only globally competitive entries.
    /// None means the whole leaf; predicate matches preserve original ordinals.
    #[expect(
        clippy::too_many_arguments,
        reason = "leaf projections, query, optional predicate ordinals, and cooperative control"
    )]
    pub(crate) async fn push_leaf(
        &mut self,
        entries: &Arc<[CachedLeafEntry]>,
        components: &[i8],
        location: RecordLocation,
        query: &RaBitQQuery,
        eligible: Option<&[usize]>,
        coop: &mut CoopBudget,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        check()?;
        self.interval_params = Some(query.interval_params());
        let len = eligible.map_or(entries.len(), <[usize]>::len);
        let entry_at = |i| eligible.map_or(i, |ordinals| ordinals[i]);
        self.ids
            .try_reserve(len)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let entry_work = 64 + query.dimension();
        let mut source = Weak::new();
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
                    self.admit_rough(entries, &location, &mut source, batch[lane], scores[lane])?;
                }
                i += 4;
                uncharged += 4;
            } else {
                let entry = entry_at(i);
                let score = entries[entry]
                    .code(components)
                    .score_rough(query)
                    .map_err(|_| Error::new(ErrorKind::Corruption))?;
                self.admit_rough(entries, &location, &mut source, entry, score)?;
                i += 1;
                uncharged += 1;
            }
        }
        if uncharged > 0 {
            coop.consume(uncharged * entry_work, check).await?;
        }
        Ok(())
    }

    /// Every eligible identity is retained for corruption detection, including
    /// screened or evicted entries. Projection ownership belongs only to the heap.
    fn admit_rough(
        &mut self,
        entries: &Arc<[CachedLeafEntry]>,
        location: &RecordLocation,
        source: &mut Weak<CandidateLeaf>,
        entry: usize,
        rough: RoughScore,
    ) -> Result<()> {
        self.admit_candidate(
            entries,
            location,
            source,
            entry,
            rough,
            #[cfg(test)]
            None,
        )
    }

    fn admit_candidate(
        &mut self,
        entries: &Arc<[CachedLeafEntry]>,
        location: &RecordLocation,
        source: &mut Weak<CandidateLeaf>,
        entry: usize,
        rough: RoughScore,
        #[cfg(test)] override_interval: Option<ApproximateDistance>,
    ) -> Result<()> {
        let id = entries[entry].record_id();
        let observed = ObservedId::new(id);
        self.id_bytes = self
            .id_bytes
            .checked_add(observed.shared_bytes())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.ids.push(observed);
        if self.candidates.len() == self.capacity {
            self.truncated = true;
            if self.capacity == 0
                || compare_finite(rough.rough(), self.candidates[0].rough())
                    .then_with(|| id.cmp(self.candidates[0].record_id()))
                    != Ordering::Less
            {
                return Ok(());
            }
        }
        // Only an admitted candidate acquires a projection reference. Weak
        // ownership lets eviction release a leaf even during its own scan.
        let source = match source.upgrade() {
            Some(source) => source,
            None => {
                let bytes = if self.account_memory {
                    entries
                        .iter()
                        .try_fold(size_of::<CandidateLeaf>() + 32, |bytes, entry| {
                            usize::try_from(leaf_entry_bytes(entry))
                                .ok()
                                .and_then(|size| bytes.checked_add(size))
                        })
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?
                } else {
                    0
                };
                self.retained_bytes = self
                    .retained_bytes
                    .checked_add(bytes)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                let shared = Arc::new(CandidateLeaf {
                    entries: Arc::clone(entries),
                    location: location.clone(),
                    bytes,
                });
                *source = Arc::downgrade(&shared);
                shared
            }
        };
        let candidate = LeafCandidate {
            rough,
            #[cfg(test)]
            override_interval,
            projection: LeafProjection::Shared { source, entry },
        };
        if self.candidates.len() < self.capacity {
            self.candidates
                .try_reserve(1)
                .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            self.candidates.push(candidate);
            let mut child = self.candidates.len() - 1;
            while child > 0 {
                let parent = (child - 1) / 2;
                if compare(&self.candidates[child], &self.candidates[parent]) != Ordering::Greater {
                    break;
                }
                self.candidates.swap(child, parent);
                child = parent;
            }
        } else {
            let old = std::mem::replace(&mut self.candidates[0], candidate);
            match &old.projection {
                LeafProjection::Shared { source, .. } => {
                    if Arc::strong_count(source) == 1 {
                        self.retained_bytes -= source.bytes;
                    }
                }
                #[cfg(test)]
                LeafProjection::Owned { .. } => unreachable!("pool admits shared projections"),
            }
            drop(old);
            let mut parent = 0;
            loop {
                let mut child = parent * 2 + 1;
                if child >= self.candidates.len() {
                    break;
                }
                if child + 1 < self.candidates.len()
                    && compare(&self.candidates[child + 1], &self.candidates[child])
                        == Ordering::Greater
                {
                    child += 1;
                }
                if compare(&self.candidates[parent], &self.candidates[child]) != Ordering::Less {
                    break;
                }
                self.candidates.swap(parent, child);
                parent = child;
            }
        }
        Ok(())
    }

    /// Checks every visited eligible identity before exact reads, then releases
    /// the scratch storage. Borrowed keys require no additional ID references.
    pub(crate) async fn validate_membership(
        &mut self,
        coop: &mut CoopBudget,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        check()?;
        let mut seen = HashSet::new();
        seen.try_reserve(self.ids.len())
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let mut uncharged = 0_usize;
        for id in &self.ids {
            if uncharged >= 256 {
                coop.consume(uncharged * 64, check).await?;
                uncharged = 0;
            }
            if !seen.insert(id) {
                return Err(Error::new(ErrorKind::Corruption));
            }
            uncharged += 1;
        }
        if uncharged > 0 {
            coop.consume(uncharged * 64, check).await?;
        }
        drop(seen);
        self.ids = Vec::new();
        self.id_bytes = 0;
        Ok(())
    }

    /// Admits one additional leaf before growing identity arrays or retaining its
    /// projections. Full body bytes bound both ID payloads and shared leaf data;
    /// array slack includes growth buffers and the final duplicate-check table.
    pub(crate) fn leaf_growth_bytes(&self, count: usize, body_bytes: u64) -> Result<usize> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let slots = self
            .ids
            .len()
            .checked_add(count)
            .ok_or_else(limit)?
            .max(self.ids.capacity())
            .checked_next_power_of_two()
            .ok_or_else(limit)?;
        slots
            .checked_mul(4 * (size_of::<ObservedId>() + size_of::<&ObservedId>() + 8))
            .and_then(|bytes| bytes.checked_add(usize::try_from(body_bytes).ok()?.checked_mul(2)?))
            .and_then(|bytes| bytes.checked_add(128))
            .ok_or_else(limit)
    }

    /// Charges retained arrays, ID ownership, and the transient duplicate table.
    /// Two slots per ID, rounded up, conservatively cover table load-factor
    /// slack; the extra cache line covers control bytes for small tables.
    pub(crate) fn heap_bytes(&self) -> Result<usize> {
        let table_bytes = if self.ids.is_empty() {
            Some(0)
        } else {
            self.ids
                .len()
                .checked_mul(2)
                .and_then(usize::checked_next_power_of_two)
                .and_then(|slots| slots.checked_mul(size_of::<&ObservedId>() + 1))
                .and_then(|bytes| bytes.checked_add(64))
        };
        self.candidates
            .capacity()
            .checked_mul(size_of::<LeafCandidate>())
            .and_then(|bytes| bytes.checked_add(self.retained_bytes))
            .and_then(|bytes| {
                bytes.checked_add(self.ids.capacity().checked_mul(size_of::<ObservedId>())?)
            })
            .and_then(|bytes| bytes.checked_add(self.id_bytes))
            .and_then(|bytes| bytes.checked_add(table_bytes?))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    /// Computes conservative bounds for the `<= capacity` survivors, excludes
    /// nonoverlapping candidates when at least `k` exist, then orders exact rerank work.
    pub(crate) fn select(mut self, k: usize) -> Result<(Vec<LeafCandidate>, bool)> {
        if k == 0 {
            return Err(Error::invalid_argument());
        }
        if self.candidates.len() >= k {
            let mut lowers = Vec::new();
            let mut uppers = Vec::new();
            lowers
                .try_reserve_exact(self.candidates.len())
                .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            uppers
                .try_reserve_exact(self.candidates.len())
                .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            let params = self.interval_params.as_ref();
            for candidate in &self.candidates {
                let interval = candidate.interval(params)?;
                lowers.push(interval.lower());
                uppers.push(interval.upper());
            }
            let (_, &mut upper_threshold, _) = uppers.select_nth_unstable_by(k - 1, f64::total_cmp);
            let mut ordinal = 0;
            self.candidates.retain(|_| {
                let keep = lowers[ordinal] <= upper_threshold;
                ordinal += 1;
                keep
            });
        }
        self.candidates.sort_unstable_by(compare);
        Ok((self.candidates, self.truncated))
    }
}

#[cfg(test)]
mod tests {
    use super::super::rabitq::{RaBitQ7, test_approximate_distance};
    use super::*;
    use crate::api::{Metric, PartitionKey, Value};
    use crate::storage::keys::TreeKey;
    use crate::storage::values::LeafEntry;

    fn leaf(n: u8) -> (Arc<[CachedLeafEntry]>, RecordLocation) {
        let mut codes = Vec::new();
        let entries = (0..20)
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
            .into();
        (
            entries,
            RecordLocation::new(
                TreeKey::encode(&[], &[]).unwrap(),
                PartitionKey::new(u64::from(n) + 1).unwrap(),
            ),
        )
    }

    fn push_scored(
        pool: &mut GlobalCandidatePool,
        entries: &Arc<[CachedLeafEntry]>,
        location: &RecordLocation,
        scored: &[(usize, ApproximateDistance)],
    ) -> Result<()> {
        pool.ids
            .try_reserve(scored.len())
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let mut source = Weak::new();
        for &(entry, distance) in scored {
            pool.admit_candidate(
                entries,
                location,
                &mut source,
                entry,
                RoughScore::from_test_rough(distance.rough()),
                Some(distance),
            )?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn bounded_heap_matches_global_sort_and_shares_original_fields() {
        for budget in [0, 1, 7, 125, 180, 1000] {
            for reverse in [false, true] {
                let mut pool = GlobalCandidatePool::new(budget, true);
                let mut expected = Vec::new();
                let mut sources = Vec::new();
                for n in if reverse {
                    (0..30).rev().collect::<Vec<_>>()
                } else {
                    (0..30).collect()
                } {
                    let (entries, location) = leaf(n);
                    let scored = [1, 4, 7, 10, 13, 19].map(|i| {
                        let distance = test_approximate_distance(f64::from((n + i as u8) % 9));
                        expected.push((
                            distance.rough(),
                            entries[i].record_id().clone(),
                            entries[i].fields().as_ptr(),
                            location.clone(),
                        ));
                        (i, distance)
                    });
                    push_scored(&mut pool, &entries, &location, &scored).unwrap();
                    assert!(pool.candidates.len() <= budget);
                    assert!(pool.heap_bytes().is_ok());
                    sources.push(Arc::downgrade(&entries));
                }
                expected.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                let truncated = expected.len() > budget;
                expected.truncate(budget);
                pool.validate_membership(&mut CoopBudget::new(), &|| Ok(()))
                    .await
                    .unwrap();
                let (actual, was_truncated) = pool.select(1000).unwrap();
                assert_eq!(was_truncated, truncated);
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(actual.record_id(), &expected.1);
                    assert_eq!(
                        actual.fields().as_ptr(),
                        expected.2,
                        "projection is shared, not copied"
                    );
                    assert_eq!(actual.location(), &expected.3);
                }
                assert_eq!(actual.len(), expected.len());
                drop(actual);
                assert!(sources.iter().all(|source| source.upgrade().is_none()));
            }
        }
    }

    #[test]
    fn signed_zero_distances_use_record_id_ties() {
        let mut pool = GlobalCandidatePool::new(1, true);
        let (entries, location) = leaf(0);
        let scored = [
            (0, test_approximate_distance(0.0)),
            (1, test_approximate_distance(-0.0)),
        ];
        push_scored(&mut pool, &entries, &location, &scored).unwrap();
        let (selected, truncated) = pool.select(1).unwrap();
        assert!(truncated);
        assert_eq!(selected[0].record_id(), entries[0].record_id());
    }

    #[test]
    fn final_interval_filter_avoids_unnecessary_exact_reads() {
        let mut pool = GlobalCandidatePool::new(64, true);
        let (entries, location) = leaf(0);
        let scored: Vec<_> = (0..20)
            .map(|i| (i, test_approximate_distance(i as f64)))
            .collect();
        push_scored(&mut pool, &entries, &location, &scored).unwrap();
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
        let location = RecordLocation::new(
            TreeKey::encode(&[], &[]).unwrap(),
            PartitionKey::new(1).unwrap(),
        );
        let checks = AtomicUsize::new(0);
        let check = || {
            if checks.fetch_add(1, Ordering::Relaxed) >= 2 {
                Err(Error::new(ErrorKind::Cancelled))
            } else {
                Ok(())
            }
        };
        let mut pool = GlobalCandidatePool::new(1, false);
        let mut coop = CoopBudget::new();
        let error = pool
            .push_leaf(&entries, &codes, location, &query, None, &mut coop, &check)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert!(!pool.ids.is_empty() && pool.ids.len() < entries.len());
    }

    #[tokio::test]
    async fn screened_entries_remain_accounted_and_detect_duplicate_membership() {
        let query = RaBitQQuery::new(&[0.0; 4], Metric::L2).unwrap();
        let mut components = Vec::new();
        let entries: Arc<[CachedLeafEntry]> = [0.0, 10.0, 10.0]
            .into_iter()
            .enumerate()
            .map(|(i, value)| {
                CachedLeafEntry::from_leaf(
                    LeafEntry::new(
                        Bytes::from_static(if i == 0 { b"best" } else { b"duplicate" }),
                        Vec::new(),
                        RaBitQ7::quantize(&[value; 4]).unwrap(),
                    ),
                    4,
                    &mut components,
                )
            })
            .collect::<Vec<_>>()
            .into();
        let location = RecordLocation::new(
            TreeKey::encode(&[], &[]).unwrap(),
            PartitionKey::new(1).unwrap(),
        );
        let mut pool = GlobalCandidatePool::new(1, true);
        let mut coop = CoopBudget::new();
        assert_eq!(pool.rough_cutoff(), None);
        pool.push_leaf(
            &entries,
            &components,
            location.clone(),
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
            location,
            &query,
            Some(&[1, 2]),
            &mut coop,
            &|| Ok(()),
        )
        .await
        .unwrap();
        assert!(pool.truncated);
        assert_eq!(pool.ids.len(), 3);
        assert!(pool.heap_bytes().unwrap() > before);
        assert_eq!(
            pool.validate_membership(&mut coop, &|| Ok(()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[tokio::test]
    async fn eviction_releases_arrays_but_remembers_duplicate_ids() {
        let mut pool = GlobalCandidatePool::new(1, true);
        let (entries, location) = leaf(0);
        let weak = Arc::downgrade(&entries);
        push_scored(
            &mut pool,
            &entries,
            &location,
            &[(0, test_approximate_distance(9.0))],
        )
        .unwrap();
        drop(entries);
        let (better, better_location) = leaf(1);
        push_scored(
            &mut pool,
            &better,
            &better_location,
            &[(0, test_approximate_distance(1.0))],
        )
        .unwrap();
        assert!(weak.upgrade().is_none());
        let (duplicate, _) = leaf(0);
        push_scored(
            &mut pool,
            &duplicate,
            &location,
            &[(0, test_approximate_distance(10.0))],
        )
        .unwrap();
        let error = pool
            .validate_membership(&mut CoopBudget::new(), &|| Ok(()))
            .await
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }

    #[tokio::test]
    async fn duplicate_rejected_ids_are_checked_even_with_no_heap_capacity() {
        for budget in [0, 1, 8] {
            let (entries, location) = leaf(0);
            let mut pool = GlobalCandidatePool::new(budget, true);
            let scored = [0, 1, 0].map(|i| (i, test_approximate_distance(i as f64)));
            push_scored(&mut pool, &entries, &location, &scored).unwrap();
            assert_eq!(
                pool.validate_membership(&mut CoopBudget::new(), &|| Ok(()))
                    .await
                    .err()
                    .unwrap()
                    .kind(),
                ErrorKind::Corruption
            );
        }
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
                        let mut reference = GlobalCandidatePool::new(budget, true);
                        let mut screened = GlobalCandidatePool::new(budget, true);
                        let mut coop = CoopBudget::new();
                        for (leaf, (entries, codes)) in leaves.iter().enumerate() {
                            let indices: Vec<_> = (0..entries.len())
                                .filter(|i| !filtered || i % 3 == 0)
                                .collect();
                            let location = RecordLocation::new(
                                TreeKey::encode(&[], &[]).unwrap(),
                                PartitionKey::new(leaf as u64 + 1).unwrap(),
                            );
                            let scored: Vec<_> = indices
                                .iter()
                                .map(|&entry| {
                                    let code = entries[entry].code(codes);
                                    let distance = code.score(&query, None).unwrap().unwrap();
                                    (entry, distance)
                                })
                                .collect();
                            push_scored(&mut reference, entries, &location, &scored).unwrap();
                            screened
                                .push_leaf(
                                    entries,
                                    codes,
                                    location,
                                    &query,
                                    if filtered { Some(&indices) } else { None },
                                    &mut coop,
                                    &|| Ok(()),
                                )
                                .await
                                .unwrap();
                            let ordered = |pool: &GlobalCandidatePool| {
                                let params = pool.interval_params.as_ref();
                                let mut values: Vec<_> = pool
                                    .candidates()
                                    .iter()
                                    .map(|candidate| {
                                        let distance = candidate.interval(params).unwrap();
                                        (
                                            candidate.record_id().clone(),
                                            distance.rough().to_bits(),
                                            distance.lower().to_bits(),
                                            distance.upper().to_bits(),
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
                        reference
                            .validate_membership(&mut coop, &|| Ok(()))
                            .await
                            .unwrap();
                        screened
                            .validate_membership(&mut coop, &|| Ok(()))
                            .await
                            .unwrap();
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
    async fn membership_preserves_binary_id_boundaries_after_leaf_release() {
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
            // No candidates retain the leaf, but every identity must still be
            // compared in full, including screened/rejected variable-length IDs.
            let mut pool = GlobalCandidatePool::new(0, true);
            for (ordinal, id) in (0..ids.len()).chain(duplicate).enumerate() {
                let mut codes = Vec::new();
                let entries: Arc<[CachedLeafEntry]> = vec![CachedLeafEntry::from_leaf(
                    LeafEntry::new(
                        Bytes::copy_from_slice(&ids[id]),
                        vec![],
                        RaBitQ7::quantize(&[0.0; 4]).unwrap(),
                    ),
                    4,
                    &mut codes,
                )]
                .into();
                let released = Arc::downgrade(&entries);
                push_scored(
                    &mut pool,
                    &entries,
                    &RecordLocation::new(
                        TreeKey::encode(&[], &[]).unwrap(),
                        PartitionKey::new(ordinal as u64 + 1).unwrap(),
                    ),
                    &[(0, test_approximate_distance(1.0))],
                )
                .unwrap();
                drop(entries);
                assert!(released.upgrade().is_none());
            }
            let result = pool
                .validate_membership(&mut CoopBudget::new(), &|| Ok(()))
                .await;
            if duplicate.is_some() {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::Corruption);
            } else {
                result.unwrap();
            }
        }
    }

    /// Complements end-to-end search with short and maximum-length Record IDs.
    #[tokio::test]
    #[ignore = "optimized membership diagnostic; run on an otherwise idle host"]
    async fn candidate_membership_performance() {
        for id_len in [8, 256] {
            let leaves: Vec<Arc<[CachedLeafEntry]>> = (0..256_u64)
                .map(|leaf| {
                    let mut codes = Vec::new();
                    (0..128_u64)
                        .map(|entry| {
                            let mut id = vec![0xa5; id_len];
                            id[..8].copy_from_slice(&(leaf * 128 + entry).to_be_bytes());
                            CachedLeafEntry::from_leaf(
                                LeafEntry::new(
                                    Bytes::from(id),
                                    vec![],
                                    RaBitQ7::quantize(&[0.0; 4]).unwrap(),
                                ),
                                4,
                                &mut codes,
                            )
                        })
                        .collect::<Vec<_>>()
                        .into()
                })
                .collect();
            let location = RecordLocation::new(
                TreeKey::encode(&[], &[]).unwrap(),
                PartitionKey::new(1).unwrap(),
            );
            let scored: Vec<_> = (0..128)
                .map(|i| (i, test_approximate_distance(1.0)))
                .collect();
            let started = std::time::Instant::now();
            let mut peak_accounted = 0;
            for _ in 0..64 {
                let mut pool = GlobalCandidatePool::new(0, true);
                for entries in &leaves {
                    push_scored(&mut pool, entries, &location, &scored).unwrap();
                }
                peak_accounted = peak_accounted.max(pool.heap_bytes().unwrap());
                pool.validate_membership(&mut CoopBudget::new(), &|| Ok(()))
                    .await
                    .unwrap();
                assert!(pool.candidates.is_empty());
            }
            eprintln!(
                "membership ids=32768 id_len={id_len} us_per_scan={:.3} accounted_bytes={peak_accounted}",
                started.elapsed().as_secs_f64() * 1e6 / 64.0
            );
        }
    }

    #[tokio::test]
    async fn push_leaf_and_validate_charge_exact_coop_work_on_chunk_multiples() {
        let dim = 8_usize;
        let entry_work = 64 + dim;
        let query = RaBitQQuery::new(&[1.0; 8], Metric::L2).unwrap();
        let location = RecordLocation::new(
            TreeKey::encode(&[], &[]).unwrap(),
            PartitionKey::new(1).unwrap(),
        );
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
            let mut pool = GlobalCandidatePool::new(16, true);
            let mut coop = CoopBudget::new();
            pool.push_leaf(
                &entries,
                &codes,
                location.clone(),
                &query,
                None,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .unwrap();
            assert_eq!(
                coop.work(),
                len * entry_work,
                "push_leaf must charge exact work for len={len}"
            );

            let mut validate_coop = CoopBudget::new();
            pool.validate_membership(&mut validate_coop, &|| Ok(()))
                .await
                .unwrap();
            assert_eq!(
                validate_coop.work(),
                len * 64,
                "validate_membership must charge exact work for len={len}"
            );
        }
    }
}
