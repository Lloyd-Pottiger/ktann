//! Process-local index-wide `TreeId` / `PartitionKey` reservation pool (ADR 0013).
//!
//! Each Runtime maintains one in-memory `LogicalIndexId -> [next, last]` cursor
//! reserving chunks of [`RESERVATION_CHUNK`] (`65,536`) index-local IDs in a
//! short manifest-validated write transaction via
//! [`crate::storage::tree_manifest::reserve_keys`]. Both split `PartitionKey`
//! allocations and multi-tree `TreeId` allocations draw from this same pool.
//! The local cursor is never persisted: process crash, eviction, or
//! cancellation safely loses any unused suffix (gaps are valid; IDs are never
//! reused).
//!
//! # Concurrency and unknown commit outcomes
//!
//! Fast-path pops hold a brief `std::sync::Mutex` with zero `.await` and zero
//! backend I/O. Exhausted split refills serialize through one per-index
//! `tokio::sync::Mutex` so concurrent workers share one 65,536-ID reservation
//! instead of colliding on `KeyAllocator`. Multi-tree foreground writes reserve
//! a chunk inline on cold-pool creation and publish the unused suffix via
//! [`KeyPool::install_range`] strictly post-commit. If a reservation commit
//! returns [`ErrorKind::CommitOutcomeUnknown`], the candidate range is
//! abandoned without populating the pool; a later attempt reserves after the
//! latest persisted high-water mark.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::observe::labels::Operation;
use crate::storage::backend::Backend;
use crate::storage::topology::ReservedSplitKeys;
use crate::storage::tree_manifest;
use crate::storage::values::IndexManifest;

use super::lifecycle::RetryPolicy;
use super::writes::{self, StepControl};

/// Index-local IDs reserved per `KeyAllocator` advance (ADR 0013).
pub(crate) const RESERVATION_CHUNK: u32 = 65_536;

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

    /// Pops `count` (`1`, `2`, or `3`) consecutive IDs when enough remain,
    /// returning the starting ID and any remaining suffix (`None` if exhausted).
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

    fn try_pop(&self, count: u32) -> Option<u64> {
        let mut range = self.range.lock().unwrap_or_else(PoisonError::into_inner);
        let current = (*range)?;
        match current.take(count) {
            Some((first, remainder)) => {
                *range = remainder;
                Some(first)
            }
            None => {
                *range = None;
                None
            }
        }
    }

    fn install_and_pop(
        &self,
        reservation: tree_manifest::KeyReservation,
        count: u32,
    ) -> Option<u64> {
        let range = KeyRange::from_reservation(reservation);
        let (first, remainder) = range.take(count)?;
        let mut guard = self.range.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = remainder;
        Some(first)
    }

    /// Installs a committed unused suffix `[next, last]` when it strictly
    /// enlarges the pool's remaining capacity (leaving any shorter tail as a
    /// valid gap).
    fn install_range(&self, next: u64, last: u64) {
        if next < 2 || next > last {
            return;
        }
        let candidate = KeyRange { next, last };
        let mut guard = self.range.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.is_none_or(|current| candidate.len() > current.len()) {
            *guard = Some(candidate);
        }
    }
}

/// Process-local index-wide `TreeId` / `PartitionKey` pool owned by one
/// [`super::Runtime`].
pub(crate) struct KeyPool {
    indexes: Mutex<HashMap<LogicalIndexId, Arc<IndexKeyPool>>>,
}

impl KeyPool {
    /// Creates an empty pool.
    pub(crate) fn new() -> Self {
        Self {
            indexes: Mutex::new(HashMap::new()),
        }
    }

    /// Whether the local cursor for `index` currently holds at least one
    /// pre-reserved ID (advisory hint used to decide whether cold tree
    /// creation should piggyback `KeyAllocator` into RTT 1).
    pub(crate) fn has_cached(&self, index: LogicalIndexId) -> bool {
        let pool = {
            let indexes = self.indexes.lock().unwrap_or_else(PoisonError::into_inner);
            indexes.get(&index).cloned()
        };
        pool.is_some_and(|pool| {
            pool.range
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_some()
        })
    }

    /// Pops one pre-reserved `TreeId` without I/O when the local cursor is
    /// non-empty, returning `None` on a cold or exhausted pool.
    pub(crate) fn try_pop_tree_id(&self, index: LogicalIndexId) -> Option<TreeId> {
        let pool = {
            let indexes = self.indexes.lock().unwrap_or_else(PoisonError::into_inner);
            indexes.get(&index).cloned()?
        };
        let raw = pool.try_pop(1)?;
        TreeId::new(raw).ok()
    }

    /// Installs a committed unused ID suffix `[next, last]` reserved during
    /// foreground lazy tree creation.
    pub(crate) fn install_range(&self, index: LogicalIndexId, next: u64, last: u64) {
        self.index_pool(index).install_range(next, last);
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

        let reservation = writes::run_write_step(
            backend,
            writes::WriteControl::Background(cancel),
            manifest,
            retry,
            Operation::SplitFixup,
            |txn| {
                writes::boxed_step(async move {
                    tree_manifest::reserve_keys(txn, RESERVATION_CHUNK)
                        .await
                        .map(StepControl::Commit)
                })
            },
        )
        .await?;

        let first = pool
            .install_and_pop(reservation, needed)
            .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?;
        build_reserved(first, is_root)
    }

    /// Drops the cached range for a dropped Logical Index (unused suffix is a valid gap).
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        self.indexes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&index);
    }

    /// Drops all cached ranges on Runtime shutdown.
    pub(crate) fn clear(&self) {
        self.indexes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }

    fn index_pool(&self, index: LogicalIndexId) -> Arc<IndexKeyPool> {
        let mut indexes = self.indexes.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(
            indexes
                .entry(index)
                .or_insert_with(|| Arc::new(IndexKeyPool::new())),
        )
    }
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

    use crate::api::{ErrorKind, IndexConfig, Metric, RuntimeConfig};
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
    async fn exhaustion_near_u64_max_returns_id_exhausted() {
        let (backend, manifest, runtime) = setup_index().await;
        let pool = KeyPool::new();
        let retry = RetryPolicy::for_fixup(runtime.config());

        // Only 2 keys left: non-root (2 keys) succeeds, then root (3) / non-root (2) fail.
        set_high_water(&backend, &manifest, u64::MAX - 2).await;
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

        // Only 2 keys left when a root split needs 3 keys -> IdExhausted.
        let pool2 = KeyPool::new();
        set_high_water(&backend, &manifest, u64::MAX - 2).await;
        let err = pool2
            .reserve_split_keys(&backend, &manifest, true, &retry, None)
            .await
            .expect_err("not enough for root split");
        assert_eq!(err.kind(), ErrorKind::IdExhausted);

        runtime.shutdown().await.expect("shutdown");
    }
}
