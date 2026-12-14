//! Process-local index-wide `TreeId` / `PartitionKey` reservation pool (ADR 0013).
//!
//! Each Runtime maintains one in-memory `LogicalIndexId -> [next, last]` cursor
//! (bounded to [`MAX_POOLED_INDEXES`] active indexes via LRU eviction) reserving
//! chunks of [`RESERVATION_CHUNK`] (`65,536`) index-local IDs in a short
//! manifest-validated write transaction via
//! [`crate::storage::tree_manifest::reserve_keys`]. Both split `PartitionKey`
//! allocations and multi-tree `TreeId` allocations draw from this same pool.
//! The local cursor is never persisted: process crash, eviction, or
//! cancellation safely loses any unused suffix (gaps are valid; IDs are never
//! reused).
//!
//! # Concurrency and unknown commit outcomes
//!
//! Fast-path pops hold a brief `std::sync::Mutex` with zero `.await` and zero
//! backend I/O. Exhausted refills (both split `PartitionKey` and foreground
//! `TreeId` refills) serialize through one per-index `tokio::sync::Mutex` so
//! concurrent callers share one 65,536-ID reservation instead of colliding on
//! `KeyAllocator`. If a reservation commit returns
//! [`ErrorKind::CommitOutcomeUnknown`], the candidate range is abandoned
//! without populating the pool; a later attempt reserves after the latest
//! persisted high-water mark.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::observe::labels::Operation;
use crate::storage::backend::Backend;
use crate::storage::keys;
use crate::storage::topology::ReservedSplitKeys;
use crate::storage::tree_manifest;
use crate::storage::values::IndexManifest;

use super::lifecycle::RetryPolicy;
use super::writes::{self, StepControl};

/// Index-local IDs reserved per `KeyAllocator` advance (ADR 0013).
pub(crate) const RESERVATION_CHUNK: u32 = 65_536;

/// Maximum number of per-index pool entries retained in memory at once.
const MAX_POOLED_INDEXES: usize = 1_024;

/// Non-empty inclusive range `[next, last]` of unissued local IDs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct KeyRange {
    next: u64,
    last: u64,
}

impl KeyRange {
    fn from_reservation(reservation: tree_manifest::KeyReservation) -> Self {
        let next = reservation.next_raw();
        let last = reservation.last_raw();
        debug_assert!(next >= 2 && next <= last);
        Self { next, last }
    }

    const fn len(self) -> u64 {
        self.last - self.next + 1
    }

    /// Pops `count` (`>= 1`) consecutive IDs when enough remain, returning the
    /// starting ID and any remaining suffix (`None` if exhausted).
    fn take(self, count: u32) -> Option<(u64, Option<Self>)> {
        let span = u64::from(count).checked_sub(1)?;
        let end = self.next.checked_add(span)?;
        if end > self.last {
            return None;
        }
        let remainder = end
            .checked_add(1)
            .filter(|&next| next <= self.last)
            .map(|next| Self {
                next,
                last: self.last,
            });
        Some((self.next, remainder))
    }
}

struct IndexKeyPool {
    range: Mutex<Option<KeyRange>>,
    refill: AsyncMutex<()>,
}

impl IndexKeyPool {
    fn new() -> Self {
        Self {
            range: Mutex::new(None),
            refill: AsyncMutex::new(()),
        }
    }

    /// Pops `count` consecutive IDs from the cached range when enough remain.
    /// Leaves shorter tails intact so smaller callers (e.g., 1-key `TreeId` or
    /// 2-key non-root splits near `u64::MAX`) can still consume them.
    fn try_pop(&self, count: u32) -> Option<u64> {
        let mut range = self.range.lock().unwrap_or_else(PoisonError::into_inner);
        let current = (*range)?;
        let (first, remainder) = current.take(count)?;
        *range = remainder;
        Some(first)
    }

    /// Drains up to `limit` IDs from the cached range into `out`.
    fn drain_tree_ids(&self, limit: usize, out: &mut Vec<TreeId>) -> Result<()> {
        let mut range = self.range.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(current) = *range else {
            return Ok(());
        };
        let take = u64::try_from(limit).unwrap_or(u64::MAX).min(current.len());
        let Some(take_u32) = u32::try_from(take).ok().filter(|&n| n > 0) else {
            return Ok(());
        };
        if let Some((first, remainder)) = current.take(take_u32) {
            *range = remainder;
            for offset in 0..u64::from(take_u32) {
                out.push(
                    TreeId::new(first + offset).map_err(|_| Error::new(ErrorKind::Corruption))?,
                );
            }
        }
        Ok(())
    }

    /// Installs `reservation`'s unused remainder (only when strictly larger than
    /// any currently cached tail) after popping `count` IDs for the caller.
    fn install_and_pop(
        &self,
        reservation: tree_manifest::KeyReservation,
        count: u32,
    ) -> Option<u64> {
        let range = KeyRange::from_reservation(reservation);
        let mut guard = self.range.lock().unwrap_or_else(PoisonError::into_inner);
        match range.take(count) {
            Some((first, remainder)) => {
                if let Some(rem) = remainder
                    && guard.is_none_or(|current| rem.len() > current.len())
                {
                    *guard = Some(rem);
                }
                Some(first)
            }
            None => {
                if guard.is_none_or(|current| range.len() > current.len()) {
                    *guard = Some(range);
                }
                None
            }
        }
    }
}

struct PoolEntry {
    pool: Arc<IndexKeyPool>,
    last_used: u64,
}

struct PoolTable {
    closed: bool,
    next_tick: u64,
    indexes: HashMap<LogicalIndexId, PoolEntry>,
    max_indexes: usize,
}

impl PoolTable {
    fn new(max_indexes: usize) -> Self {
        Self {
            closed: false,
            next_tick: 0,
            indexes: HashMap::new(),
            max_indexes: max_indexes.max(1),
        }
    }

    fn bump_tick(&mut self) -> u64 {
        self.next_tick = self.next_tick.wrapping_add(1);
        self.next_tick
    }

    fn get_existing(&mut self, index: LogicalIndexId) -> Option<Arc<IndexKeyPool>> {
        if self.closed {
            return None;
        }
        let tick = self.bump_tick();
        let entry = self.indexes.get_mut(&index)?;
        entry.last_used = tick;
        Some(Arc::clone(&entry.pool))
    }

    fn get_or_insert(&mut self, index: LogicalIndexId) -> (Arc<IndexKeyPool>, Option<PoolEntry>) {
        if self.closed {
            return (Arc::new(IndexKeyPool::new()), None);
        }
        let tick = self.bump_tick();
        if let Some(entry) = self.indexes.get_mut(&index) {
            entry.last_used = tick;
            return (Arc::clone(&entry.pool), None);
        }
        let evicted = if self.indexes.len() >= self.max_indexes {
            self.indexes
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&id, _)| id)
                .and_then(|victim| self.indexes.remove(&victim))
        } else {
            None
        };
        let pool = Arc::new(IndexKeyPool::new());
        self.indexes.insert(
            index,
            PoolEntry {
                pool: Arc::clone(&pool),
                last_used: tick,
            },
        );
        (pool, evicted)
    }
}

/// Process-local index-wide `TreeId` / `PartitionKey` pool owned by one
/// [`super::Runtime`].
pub(crate) struct KeyPool {
    table: Mutex<PoolTable>,
}

impl KeyPool {
    /// Creates an empty pool with the default index cap.
    pub(crate) fn new() -> Self {
        Self::with_max_indexes(MAX_POOLED_INDEXES)
    }

    fn with_max_indexes(max_indexes: usize) -> Self {
        Self {
            table: Mutex::new(PoolTable::new(max_indexes)),
        }
    }

    /// Pops one pre-reserved `TreeId` without I/O when the local cursor is
    /// non-empty, returning `None` on a cold or exhausted pool.
    pub(crate) fn try_pop_tree_id(&self, index: LogicalIndexId) -> Option<TreeId> {
        let pool = {
            let mut table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
            table.get_existing(index)?
        };
        let raw = pool.try_pop(1)?;
        TreeId::new(raw).ok()
    }

    /// Reserves `needed` distinct `TreeId`s for foreground lazy tree creation,
    /// serializing refills per index so concurrent callers share one
    /// [`RESERVATION_CHUNK`] advance on `KeyAllocator`.
    ///
    /// Runs refills under [`writes::WriteControl::Background`] so the caller's
    /// foreground commit boundary remains armed for the actual mutation commit.
    pub(crate) async fn reserve_tree_ids<B: Backend>(
        &self,
        backend: &B,
        manifest: &IndexManifest,
        needed: usize,
        retry: &RetryPolicy,
        operation: Operation,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<TreeId>> {
        if needed == 0 {
            return Ok(Vec::new());
        }
        let pool = self.index_pool(manifest.logical_index_id());
        let mut out = Vec::with_capacity(needed);
        pool.drain_tree_ids(needed, &mut out)?;
        if out.len() == needed {
            return Ok(out);
        }

        let _refill_guard = pool.refill.lock().await;
        pool.drain_tree_ids(needed - out.len(), &mut out)?;
        if out.len() == needed {
            return Ok(out);
        }

        let remaining = needed - out.len();
        let remaining_u32 =
            u32::try_from(remaining).map_err(|_| Error::new(ErrorKind::IdExhausted))?;
        let request = remaining_u32.max(RESERVATION_CHUNK);
        let reservation = reserve_chunk(
            backend,
            manifest,
            request,
            remaining_u32,
            retry,
            operation,
            cancel,
        )
        .await?;

        let first = pool
            .install_and_pop(reservation, remaining_u32)
            .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?;
        for offset in 0..u64::from(remaining_u32) {
            out.push(TreeId::new(first + offset).map_err(|_| Error::new(ErrorKind::Corruption))?);
        }
        Ok(out)
    }

    /// Issues `2` keys `(left, right)` for a non-root split or `3` keys
    /// `(new_root, left, right)` for a root split, refilling from
    /// `KeyAllocator` only when the local cursor has fewer than `needed` keys
    /// left.
    pub(crate) async fn reserve_split_keys<B: Backend>(
        &self,
        backend: &B,
        manifest: &IndexManifest,
        is_root: bool,
        retry: &RetryPolicy,
        cancel: Option<&CancellationToken>,
    ) -> Result<ReservedSplitKeys> {
        let needed = if is_root { 3 } else { 2 };
        let pool = self.index_pool(manifest.logical_index_id());
        if let Some(first) = pool.try_pop(needed) {
            return build_reserved(first, is_root);
        }

        let _refill_guard = pool.refill.lock().await;
        if let Some(first) = pool.try_pop(needed) {
            return build_reserved(first, is_root);
        }

        let reservation = reserve_chunk(
            backend,
            manifest,
            RESERVATION_CHUNK,
            needed,
            retry,
            Operation::SplitFixup,
            cancel,
        )
        .await?;

        let first = pool
            .install_and_pop(reservation, needed)
            .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?;
        build_reserved(first, is_root)
    }

    /// Drops the cached range for a dropped Logical Index (unused suffix is a valid gap).
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        let removed = {
            let mut table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
            table.indexes.remove(&index)
        };
        drop(removed);
    }

    /// Drops all cached ranges and closes the pool on Runtime shutdown so
    /// draining tasks cannot repopulate index entries after shutdown begins.
    pub(crate) fn clear(&self) {
        let drained = {
            let mut table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
            table.closed = true;
            std::mem::take(&mut table.indexes)
        };
        drop(drained);
    }

    fn index_pool(&self, index: LogicalIndexId) -> Arc<IndexKeyPool> {
        let (pool, evicted) = {
            let mut table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
            table.get_or_insert(index)
        };
        drop(evicted);
        pool
    }
}

/// Reserves at least `min_needed` (up to `request`) IDs in one short write
/// transaction, rolling back with [`ErrorKind::IdExhausted`] instead of
/// advancing `KeyAllocator` to `u64::MAX` when fewer than `min_needed` IDs
/// remain.
async fn reserve_chunk<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    request: u32,
    min_needed: u32,
    retry: &RetryPolicy,
    operation: Operation,
    cancel: Option<&CancellationToken>,
) -> Result<tree_manifest::KeyReservation> {
    let index = manifest.logical_index_id();
    writes::run_write_step_with_prefetch(
        backend,
        writes::WriteControl::Background(cancel),
        manifest,
        retry,
        operation,
        || Ok(vec![keys::key_allocator_key(index).into()]),
        |txn| {
            writes::boxed_step(async move {
                let reservation = tree_manifest::reserve_keys(txn, request).await?;
                if reservation.count() < u64::from(min_needed) {
                    return Err(Error::new(ErrorKind::IdExhausted));
                }
                Ok(StepControl::Commit(reservation))
            })
        },
    )
    .await
}

fn build_reserved(first: u64, is_root: bool) -> Result<ReservedSplitKeys> {
    let pk = |v: u64| PartitionKey::new(v).map_err(|_| Error::new(ErrorKind::Corruption));
    if is_root {
        Ok(ReservedSplitKeys::root(
            pk(first)?,
            pk(first + 1)?,
            pk(first + 2)?,
        ))
    } else {
        Ok(ReservedSplitKeys::non_root(pk(first)?, pk(first + 1)?))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    use crate::api::{ErrorKind, IndexConfig, LogicalIndexId, Metric, RuntimeConfig};
    use crate::observe::labels::Operation;
    use crate::runtime::Runtime;
    use crate::runtime::lifecycle::RetryPolicy;
    use crate::runtime::writes::test_backend::{Fault, MiniBackend};
    use crate::storage::WriteLogicalTxn;
    use crate::storage::backend::Backend;
    use crate::storage::keys::LogicalKey;
    use crate::storage::values::{
        IndexManifest, KeyAllocator, PersistentValue, expect_key_allocator,
    };

    use super::{KeyPool, RESERVATION_CHUNK};

    async fn setup_index() -> (MiniBackend, IndexManifest, Runtime<MiniBackend>) {
        let backend = MiniBackend::new();
        let runtime = Runtime::new(
            backend.clone(),
            RuntimeConfig::default()
                .with_maintenance(0, 0)
                .expect("zero maintenance"),
        )
        .expect("runtime");
        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let index = runtime
            .create_index("pool_idx", config)
            .await
            .expect("create");
        let manifest = index.manifest_arc().as_ref().clone();
        (backend, manifest, runtime)
    }

    async fn persisted_high_water(backend: &MiniBackend, manifest: &IndexManifest) -> u64 {
        let mut txn = crate::storage::ReadLogicalTxn::for_index(
            backend.begin_read().await.unwrap(),
            manifest,
        );
        expect_key_allocator(
            txn.get(LogicalKey::KeyAllocator(manifest.logical_index_id()))
                .await
                .unwrap(),
        )
        .unwrap()
        .expect("allocator")
        .high_water()
    }

    async fn set_high_water(backend: &MiniBackend, manifest: &IndexManifest, high_water: u64) {
        let mut txn = WriteLogicalTxn::for_index(
            backend.begin_write().await.unwrap(),
            manifest,
            backend.hard_limits(),
            backend.admission_budget(),
        );
        txn.put(
            LogicalKey::KeyAllocator(manifest.logical_index_id()),
            PersistentValue::KeyAllocator(KeyAllocator::new(high_water).unwrap()),
        )
        .await
        .unwrap();
        txn.commit().await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn fast_path_reuses_chunk_for_two_and_three_key_splits() {
        let (backend, manifest, runtime) = setup_index().await;
        let pool = KeyPool::new();
        let retry = RetryPolicy::for_fixup(runtime.config());

        let r1 = pool
            .reserve_split_keys(&backend, &manifest, true, &retry, None)
            .await
            .expect("root split keys");
        assert_eq!(r1.new_root.unwrap().get(), 2);
        assert_eq!(r1.left.get(), 3);
        assert_eq!(r1.right.get(), 4);

        let expected_hw = 1 + u64::from(RESERVATION_CHUNK);
        assert_eq!(persisted_high_water(&backend, &manifest).await, expected_hw);

        // Non-root split pops from the same cached range with zero allocator advance.
        let r2 = pool
            .reserve_split_keys(&backend, &manifest, false, &retry, None)
            .await
            .expect("non-root split keys");
        assert_eq!(r2.new_root, None);
        assert_eq!(r2.left.get(), 5);
        assert_eq!(r2.right.get(), 6);
        assert_eq!(persisted_high_water(&backend, &manifest).await, expected_hw);

        // TreeId pops draw from the same cached range with zero allocator advance.
        assert_eq!(
            pool.try_pop_tree_id(manifest.logical_index_id())
                .map(|id| id.get()),
            Some(7)
        );
        assert_eq!(persisted_high_water(&backend, &manifest).await, expected_hw);

        // Eviction drops the unused suffix and forces a fresh non-overlapping refill.
        pool.evict_index(manifest.logical_index_id());
        let r3 = pool
            .reserve_split_keys(&backend, &manifest, false, &retry, None)
            .await
            .expect("refill after eviction");
        assert_eq!(r3.left.get(), expected_hw + 1);
        assert_eq!(r3.right.get(), expected_hw + 2);

        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unknown_commit_abandons_candidate_range_without_reusing_keys() {
        let (backend, manifest, runtime) = setup_index().await;
        let pool = KeyPool::new();
        let retry = RetryPolicy::for_fixup(runtime.config());

        backend.push_commit_fault(Fault::UnknownApplied);
        let err = pool
            .reserve_split_keys(&backend, &manifest, false, &retry, None)
            .await
            .expect_err("unknown commit surfaces");
        assert_eq!(err.kind(), ErrorKind::CommitOutcomeUnknown);

        // Next attempt reserves strictly after the applied chunk.
        let after = pool
            .reserve_split_keys(&backend, &manifest, false, &retry, None)
            .await
            .expect("reserve after unknown");
        assert_eq!(after.left.get(), 1 + u64::from(RESERVATION_CHUNK) + 1);
        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_refills_share_one_reservation_with_disjoint_keys() {
        let (backend, manifest, runtime) = setup_index().await;
        let pool = Arc::new(KeyPool::new());
        let retry = RetryPolicy::for_fixup(runtime.config());

        let mut tasks = Vec::new();
        for i in 0..16 {
            let pool = Arc::clone(&pool);
            let backend = backend.clone();
            let manifest = manifest.clone();
            tasks.push(tokio::spawn(async move {
                pool.reserve_split_keys(&backend, &manifest, i % 3 == 0, &retry, None)
                    .await
                    .expect("concurrent reserve")
            }));
        }
        let mut seen = BTreeSet::new();
        for task in tasks {
            let res = task.await.expect("join");
            if let Some(root) = res.new_root {
                assert!(seen.insert(root));
            }
            assert!(seen.insert(res.left));
            assert!(seen.insert(res.right));
        }
        // Only a single chunk reservation was persisted.
        assert_eq!(
            persisted_high_water(&backend, &manifest).await,
            1 + u64::from(RESERVATION_CHUNK)
        );
        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_tree_id_refills_share_one_reservation_with_disjoint_ids() {
        let (backend, manifest, runtime) = setup_index().await;
        let pool = Arc::new(KeyPool::new());
        let retry = RetryPolicy::for_fixup(runtime.config());

        let mut tasks = Vec::new();
        for i in 0..16 {
            let pool = Arc::clone(&pool);
            let backend = backend.clone();
            let manifest = manifest.clone();
            tasks.push(tokio::spawn(async move {
                pool.reserve_tree_ids(
                    &backend,
                    &manifest,
                    (i % 3) + 1,
                    &retry,
                    Operation::Insert,
                    None,
                )
                .await
                .expect("concurrent tree id reserve")
            }));
        }
        let mut seen = BTreeSet::new();
        for task in tasks {
            for tree_id in task.await.expect("join") {
                assert!(seen.insert(tree_id));
            }
        }
        assert_eq!(
            persisted_high_water(&backend, &manifest).await,
            1 + u64::from(RESERVATION_CHUNK)
        );
        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn exhaustion_near_u64_max_preserves_usable_tail_and_rolls_back_short_refill() {
        let (backend, manifest, runtime) = setup_index().await;
        let pool = KeyPool::new();
        let retry = RetryPolicy::for_fixup(runtime.config());

        // Only 2 keys left: root split (3 keys) fails WITHOUT advancing KeyAllocator,
        // so a subsequent non-root split (2 keys) still succeeds.
        set_high_water(&backend, &manifest, u64::MAX - 2).await;
        let err = pool
            .reserve_split_keys(&backend, &manifest, true, &retry, None)
            .await
            .expect_err("not enough for root split");
        assert_eq!(err.kind(), ErrorKind::IdExhausted);
        assert_eq!(
            persisted_high_water(&backend, &manifest).await,
            u64::MAX - 2
        );

        let last = pool
            .reserve_split_keys(&backend, &manifest, false, &retry, None)
            .await
            .expect("final pair");
        assert_eq!(last.left.get(), u64::MAX - 1);
        assert_eq!(last.right.get(), u64::MAX);

        let err = pool
            .reserve_split_keys(&backend, &manifest, false, &retry, None)
            .await
            .expect_err("exhausted");
        assert_eq!(err.kind(), ErrorKind::IdExhausted);

        // Cached 2-key tail survives a failed 3-key try_pop and remains usable for 1-key/2-key callers.
        let pool2 = KeyPool::new();
        set_high_water(&backend, &manifest, u64::MAX - 3).await;
        let first = pool2
            .reserve_tree_ids(&backend, &manifest, 1, &retry, Operation::Insert, None)
            .await
            .expect("first of final three");
        assert_eq!(first[0].get(), u64::MAX - 2);
        // 2 keys remain cached (`u64::MAX - 1`, `u64::MAX`); a root split (3) fails
        // without discarding them, and a non-root split (2) still consumes them.
        let err = pool2
            .reserve_split_keys(&backend, &manifest, true, &retry, None)
            .await
            .expect_err("3 keys unavailable");
        assert_eq!(err.kind(), ErrorKind::IdExhausted);
        let pair = pool2
            .reserve_split_keys(&backend, &manifest, false, &retry, None)
            .await
            .expect("preserved 2-key tail");
        assert_eq!(pair.left.get(), u64::MAX - 1);
        assert_eq!(pair.right.get(), u64::MAX);

        runtime.shutdown().await.expect("shutdown");
    }

    #[test]
    fn pool_bounds_index_count_with_lru_and_closes_on_clear() {
        let pool = KeyPool::with_max_indexes(2);
        let id1 = LogicalIndexId::new(1).unwrap();
        let id2 = LogicalIndexId::new(2).unwrap();
        let id3 = LogicalIndexId::new(3).unwrap();

        let _ = pool.index_pool(id1);
        let _ = pool.index_pool(id2);
        // Touch id1 so id2 becomes LRU.
        let _ = pool.index_pool(id1);
        let _ = pool.index_pool(id3);

        let table = pool.table.lock().unwrap();
        assert_eq!(table.indexes.len(), 2);
        assert!(table.indexes.contains_key(&id1));
        assert!(table.indexes.contains_key(&id3));
        assert!(!table.indexes.contains_key(&id2));
        drop(table);

        pool.clear();
        let _ = pool.index_pool(id2);
        assert!(pool.table.lock().unwrap().indexes.is_empty());
    }
}
