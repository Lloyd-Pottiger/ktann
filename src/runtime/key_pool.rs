//! Process-local bounded Partition Key reservation pool (ADR 0013).
//!
//! Each Runtime maintains an in-memory `(LogicalIndexId, TreeKey) -> [next, last]`
//! cursor reserving chunks of [`RESERVATION_CHUNK`] (`1,024`) Partition Keys in
//! a short manifest-validated write transaction via
//! [`crate::storage::tree_manifest::reserve_partition_keys`]. The local cursor
//! is never persisted: process crash, LRU eviction, or cancellation safely
//! loses any unused suffix (gaps are valid; IDs are never reused).
//!
//! # Concurrency and unknown commit outcomes
//!
//! Fast-path pops hold a brief `std::sync::Mutex` with zero `.await` and zero
//! backend I/O. Exhausted entries serialize refills per `(LogicalIndexId, TreeKey)`
//! through a weak-referenced async mutex so concurrent workers share one
//! 1,024-key reservation instead of colliding on `TreeManifest`. If a
//! reservation commit returns [`ErrorKind::CommitOutcomeUnknown`], the entire
//! candidate range is abandoned without populating the pool; a later attempt
//! reserves after the latest persisted high-water mark.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::observe::labels::Operation;
use crate::storage::backend::Backend;
use crate::storage::keys::TreeKey;
use crate::storage::tree_manifest;
use crate::storage::values::IndexManifest;

use super::lifecycle::RetryPolicy;
use super::writes::{self, StepControl};

/// Partition Keys reserved per `TreeManifest` high-water advance (ADR 0013).
pub(crate) const RESERVATION_CHUNK: u32 = 1_024;

/// Maximum distinct `(LogicalIndexId, TreeKey)` cursors retained in memory.
const MAX_POOLED_TREES: usize = 4_096;

/// Pool lookup key; `Debug` remains redacted through [`TreeKey`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct PoolKey {
    index: LogicalIndexId,
    tree_key: TreeKey,
}

/// Non-empty inclusive range `[next, last]` of unissued local Partition Keys.
///
/// Storing an inclusive upper bound avoids `u64::MAX + 1` overflow near key
/// exhaustion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct KeyRange {
    next: u64,
    last: u64,
}

impl KeyRange {
    fn from_reservation(reservation: tree_manifest::PartitionKeyReservation) -> Self {
        let next = reservation.next().get();
        let last = reservation.last().get();
        debug_assert!(next >= 1 && next <= last);
        Self { next, last }
    }

    /// Pops one key without overflowing at `u64::MAX`.
    fn take_one(self) -> Result<(PartitionKey, Option<Self>)> {
        let key = partition_key(self.next)?;
        let remainder = if self.next < self.last {
            Some(Self {
                next: self.next + 1,
                last: self.last,
            })
        } else {
            None
        };
        Ok((key, remainder))
    }

    /// Pops two consecutive keys when at least two remain, returning the
    /// remaining suffix (if any).
    fn take_pair(self) -> Result<Option<TakenPair>> {
        let Some(right) = self.next.checked_add(1) else {
            return Ok(None);
        };
        if right > self.last {
            return Ok(None);
        }
        let left_pk = partition_key(self.next)?;
        let right_pk = partition_key(right)?;
        let remainder = if right < self.last {
            Some(Self {
                next: right + 1,
                last: self.last,
            })
        } else {
            None
        };
        Ok(Some(TakenPair {
            pair: (left_pk, right_pk),
            remainder,
        }))
    }
}

struct TakenPair {
    pair: (PartitionKey, PartitionKey),
    remainder: Option<KeyRange>,
}

struct PoolEntry {
    range: KeyRange,
    last_used: u64,
}

struct PoolState {
    entries: HashMap<PoolKey, PoolEntry>,
    refill_locks: HashMap<PoolKey, Weak<AsyncMutex<()>>>,
    touch_seq: u64,
    max_entries: usize,
}

impl PoolState {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            refill_locks: HashMap::new(),
            touch_seq: 0,
            max_entries,
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.touch_seq = self.touch_seq.saturating_add(1);
        self.touch_seq
    }

    /// Attempts to pop a `(left, right)` pair from an existing entry.
    fn try_pop_pair(&mut self, key: &PoolKey) -> Result<Option<(PartitionKey, PartitionKey)>> {
        let Some(range) = self.entries.get(key).map(|entry| entry.range) else {
            return Ok(None);
        };
        let Some(TakenPair { pair, remainder }) = range.take_pair()? else {
            return Ok(None);
        };
        match remainder {
            Some(remaining) => {
                let seq = self.next_seq();
                if let Some(entry) = self.entries.get_mut(key) {
                    entry.range = remaining;
                    entry.last_used = seq;
                }
            }
            None => {
                self.entries.remove(key);
            }
        }
        Ok(Some(pair))
    }

    /// Pops a single leftover key (when an entry holds only 1 key) and removes
    /// the exhausted entry before refilling.
    fn take_leftover_one(&mut self, key: &PoolKey) -> Result<Option<PartitionKey>> {
        let Some(entry) = self.entries.remove(key) else {
            return Ok(None);
        };
        let (first, remainder) = entry.range.take_one()?;
        debug_assert!(
            remainder.is_none(),
            "caller only takes leftover single key after try_pop_pair returned None"
        );
        Ok(Some(first))
    }

    fn refill_lock(&mut self, key: &PoolKey) -> Arc<AsyncMutex<()>> {
        self.refill_locks.retain(|_, lock| lock.strong_count() > 0);
        if let Some(lock) = self.refill_locks.get(key).and_then(Weak::upgrade) {
            return lock;
        }
        let lock = Arc::new(AsyncMutex::new(()));
        self.refill_locks.insert(key.clone(), Arc::downgrade(&lock));
        lock
    }

    fn store_remainder(&mut self, key: PoolKey, range: KeyRange) {
        let seq = self.next_seq();
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.range = range;
            entry.last_used = seq;
            return;
        }
        if self.entries.len() >= self.max_entries
            && let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&victim);
        }
        if self.max_entries > 0 {
            self.entries.insert(
                key,
                PoolEntry {
                    range,
                    last_used: seq,
                },
            );
        }
    }
}

/// Bounded process-local pool of pre-reserved non-root Partition Keys.
pub(crate) struct PartitionKeyPool {
    state: Mutex<PoolState>,
}

impl PartitionKeyPool {
    /// Creates an empty pool with zero initial heap allocation.
    pub(crate) fn new() -> Self {
        Self::with_capacity(MAX_POOLED_TREES)
    }

    fn with_capacity(max_entries: usize) -> Self {
        Self {
            state: Mutex::new(PoolState::new(max_entries)),
        }
    }

    /// Reserves two distinct, never-reused Partition Keys `(left, right)` for
    /// one split of `(manifest, tree_key)`.
    ///
    /// Served directly from the local pool when at least two keys remain;
    /// otherwise reserves a fresh [`RESERVATION_CHUNK`] range via a short
    /// manifest-validated write transaction under per-tree refill locking.
    pub(crate) async fn reserve_pair<B: Backend>(
        &self,
        backend: &B,
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        retry: &RetryPolicy,
        cancel: Option<&CancellationToken>,
    ) -> Result<(PartitionKey, PartitionKey)> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(Error::new(ErrorKind::Cancelled));
        }

        let key = PoolKey {
            index: manifest.logical_index_id(),
            tree_key: tree_key.clone(),
        };

        // Fast path: pop directly from the local pool without any async wait.
        let refill_lock = {
            let mut state = self.lock_state();
            if let Some(pair) = state.try_pop_pair(&key)? {
                return Ok(pair);
            }
            state.refill_lock(&key)
        };

        // Serialize concurrent refills for the same `(index, tree_key)`.
        let _refill_guard = match cancel {
            Some(token) => tokio::select! {
                biased;
                () = token.cancelled() => return Err(Error::new(ErrorKind::Cancelled)),
                guard = refill_lock.lock() => guard,
            },
            None => refill_lock.lock().await,
        };

        // Re-check after acquiring the per-tree refill lock: an earlier holder
        // may have just populated 1,024 keys.
        let left_saved = {
            let mut state = self.lock_state();
            if let Some(pair) = state.try_pop_pair(&key)? {
                return Ok(pair);
            }
            state.take_leftover_one(&key)?
        };

        // Refill from storage in a short, manifest-validated write transaction.
        // Unknown commit outcomes propagate directly without populating the pool.
        let reservation = writes::run_write_step(
            backend,
            None,
            cancel,
            manifest,
            retry,
            Operation::SplitFixup,
            |txn| {
                let tk = key.tree_key.clone();
                writes::boxed_step(async move {
                    let res =
                        tree_manifest::reserve_partition_keys(txn, &tk, RESERVATION_CHUNK).await?;
                    Ok(StepControl::Commit(res))
                })
            },
        )
        .await?;

        let range = KeyRange::from_reservation(reservation);
        let (pair, remainder) = match left_saved {
            Some(left) => {
                let (right, remainder) = range.take_one()?;
                ((left, right), remainder)
            }
            None => match range.take_pair()? {
                Some(TakenPair { pair, remainder }) => (pair, remainder),
                // Fewer than two Partition Keys remain before `u64::MAX`.
                None => return Err(Error::new(ErrorKind::IdExhausted)),
            },
        };

        if let Some(remaining) = remainder
            && !cancel.is_some_and(CancellationToken::is_cancelled)
        {
            self.lock_state().store_remainder(key, remaining);
        }
        Ok(pair)
    }

    /// Evicts every pooled cursor owned by `index` (called on index drop).
    pub(crate) fn evict_index(&self, index: LogicalIndexId) {
        let mut state = self.lock_state();
        state.entries.retain(|key, _| key.index != index);
        state
            .refill_locks
            .retain(|key, lock| key.index != index && lock.strong_count() > 0);
    }

    /// Drops all cached cursors on Runtime shutdown; unused suffixes are valid gaps.
    pub(crate) fn clear(&self) {
        let mut state = self.lock_state();
        state.entries.clear();
        state.refill_locks.clear();
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn partition_key(value: u64) -> Result<PartitionKey> {
    PartitionKey::new(value).map_err(|_| Error::new(ErrorKind::Corruption))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::time::Duration;

    use super::super::writes::test_backend::{Fault, MiniBackend};
    use super::*;
    use crate::api::{DataType, FieldId, FieldSchema, IndexConfig, Metric, RuntimeConfig, Value};
    use crate::runtime::Runtime;
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::LogicalKey;
    use crate::storage::values::{PersistentValue, TreeManifest};

    fn tree_key(bucket: i64) -> TreeKey {
        TreeKey::encode(&[DataType::I64], &[Value::I64(bucket)]).expect("tree key")
    }

    fn retry(attempts: u32) -> RetryPolicy {
        RetryPolicy::for_fixup(
            &RuntimeConfig::default()
                .with_attempts(attempts, attempts)
                .and_then(|c| {
                    c.with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
                })
                .expect("retry config"),
        )
    }

    async fn setup_tree(
        buckets: &[i64],
    ) -> (MiniBackend, Runtime<MiniBackend>, Arc<IndexManifest>) {
        let backend = MiniBackend::new();
        let runtime = Runtime::new(backend.clone(), RuntimeConfig::read_only()).expect("runtime");
        let config = IndexConfig::new(2, Metric::L2)
            .expect("config")
            .with_fields(vec![FieldSchema::new("bucket", DataType::I64).expect("f")])
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("tk");
        let index = runtime
            .create_index("pool-test", config)
            .await
            .expect("create index");
        let manifest = index.manifest_arc();
        for &bucket in buckets {
            let mut txn = writes::open_validated_write(&backend, &manifest)
                .await
                .expect("open write");
            tree_manifest::create_tree(&mut txn, &tree_key(bucket), 1)
                .await
                .expect("create tree");
            txn.commit().await.expect("commit tree");
        }
        (backend, runtime, manifest)
    }

    async fn set_high_water(
        backend: &MiniBackend,
        manifest: &IndexManifest,
        bucket: i64,
        high_water: u64,
    ) {
        let mut txn = writes::open_validated_write(backend, manifest)
            .await
            .expect("open write");
        txn.put(
            LogicalKey::TreeManifest {
                index: manifest.logical_index_id(),
                tree_key: tree_key(bucket),
            },
            PersistentValue::TreeManifest(TreeManifest::new(
                PartitionKey::new(high_water).expect("nonzero"),
            )),
        )
        .await
        .expect("put manifest");
        txn.commit().await.expect("commit high water");
    }

    async fn read_high_water(backend: &MiniBackend, manifest: &IndexManifest, bucket: i64) -> u64 {
        let raw = backend.begin_read().await.expect("begin read");
        let mut txn = ReadLogicalTxn::for_index(raw, manifest);
        tree_manifest::read_tree_manifest(&mut txn, &tree_key(bucket))
            .await
            .expect("read")
            .expect("exists")
            .partition_key_high_water()
            .get()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reserves_1024_keys_once_and_serves_512_pairs_without_storage_writes() {
        let (backend, runtime, manifest) = setup_tree(&[1, 2]).await;
        let pool = PartitionKeyPool::new();
        let retry = retry(4);
        let tk1 = tree_key(1);
        let tk2 = tree_key(2);

        backend.reset_counts();
        let first = pool
            .reserve_pair(&backend, &manifest, &tk1, &retry, None)
            .await
            .expect("first pair");
        assert_eq!((first.0.get(), first.1.get()), (2, 3));
        assert_eq!(backend.begin_writes(), 1);
        assert_eq!(read_high_water(&backend, &manifest, 1).await, 1_025);

        // Next 511 pairs come strictly from memory (0 backend writes).
        let mut expected = 4_u64;
        for _ in 1..512 {
            let pair = pool
                .reserve_pair(&backend, &manifest, &tk1, &retry, None)
                .await
                .expect("cached pair");
            assert_eq!((pair.0.get(), pair.1.get()), (expected, expected + 1));
            expected += 2;
        }
        assert_eq!(expected, 1_026);
        assert_eq!(backend.begin_writes(), 1);

        // Pair 513 triggers the second 1,024-key reservation.
        let next_chunk = pool
            .reserve_pair(&backend, &manifest, &tk1, &retry, None)
            .await
            .expect("second chunk");
        assert_eq!((next_chunk.0.get(), next_chunk.1.get()), (1_026, 1_027));
        assert_eq!(backend.begin_writes(), 2);
        assert_eq!(read_high_water(&backend, &manifest, 1).await, 2_049);

        // Distinct tree key maintains an independent cursor.
        let other = pool
            .reserve_pair(&backend, &manifest, &tk2, &retry, None)
            .await
            .expect("other tree");
        assert_eq!((other.0.get(), other.1.get()), (2, 3));
        assert_eq!(read_high_water(&backend, &manifest, 2).await, 1_025);

        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unknown_commit_abandons_candidate_range_and_reserves_after_persisted_high_water() {
        for fault in [Fault::UnknownApplied, Fault::UnknownNotApplied] {
            let (backend, runtime, manifest) = setup_tree(&[1]).await;
            let pool = PartitionKeyPool::new();
            let retry = retry(4);
            let tk = tree_key(1);

            backend.push_commit_fault(fault);
            let err = pool
                .reserve_pair(&backend, &manifest, &tk, &retry, None)
                .await
                .expect_err("unknown commit surfaces");
            assert_eq!(err.kind(), ErrorKind::CommitOutcomeUnknown);
            // Pool must stay empty so the uncertain range is never issued.
            assert!(pool.lock_state().entries.is_empty());

            let pair = pool
                .reserve_pair(&backend, &manifest, &tk, &retry, None)
                .await
                .expect("later reservation succeeds");
            if fault == Fault::UnknownApplied {
                assert_eq!((pair.0.get(), pair.1.get()), (1_026, 1_027));
                assert_eq!(read_high_water(&backend, &manifest, 1).await, 2_049);
            } else {
                assert_eq!((pair.0.get(), pair.1.get()), (2, 3));
                assert_eq!(read_high_water(&backend, &manifest, 1).await, 1_025);
            }
            runtime.shutdown().await.expect("shutdown");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn near_u64_max_exhaustion_handles_exact_suffix_and_leftover_key_without_overflow() {
        let (backend, runtime, manifest) = setup_tree(&[1, 2, 3]).await;
        let pool = PartitionKeyPool::new();
        let retry = retry(4);

        // Tree 1: exactly 2 keys remain -> one final pair, then IdExhausted.
        set_high_water(&backend, &manifest, 1, u64::MAX - 2).await;
        let last_pair = pool
            .reserve_pair(&backend, &manifest, &tree_key(1), &retry, None)
            .await
            .expect("final 2-key suffix succeeds");
        assert_eq!(
            (last_pair.0.get(), last_pair.1.get()),
            (u64::MAX - 1, u64::MAX)
        );
        assert_eq!(
            pool.reserve_pair(&backend, &manifest, &tree_key(1), &retry, None)
                .await
                .expect_err("exhausted")
                .kind(),
            ErrorKind::IdExhausted
        );

        // Tree 2: only 1 key remains globally -> cannot form a split pair.
        set_high_water(&backend, &manifest, 2, u64::MAX - 1).await;
        assert_eq!(
            pool.reserve_pair(&backend, &manifest, &tree_key(2), &retry, None)
                .await
                .expect_err("single remaining key cannot split")
                .kind(),
            ErrorKind::IdExhausted
        );

        // Tree 3: 3 keys remain (odd boundary) -> first pair takes (MAX-2, MAX-1)
        // leaving 1 local key [MAX, MAX], next call finds storage at MAX -> IdExhausted.
        set_high_water(&backend, &manifest, 3, u64::MAX - 3).await;
        let odd_pair = pool
            .reserve_pair(&backend, &manifest, &tree_key(3), &retry, None)
            .await
            .expect("odd suffix pair");
        assert_eq!(
            (odd_pair.0.get(), odd_pair.1.get()),
            (u64::MAX - 2, u64::MAX - 1)
        );
        assert_eq!(
            pool.reserve_pair(&backend, &manifest, &tree_key(3), &retry, None)
                .await
                .expect_err("only 1 key left")
                .kind(),
            ErrorKind::IdExhausted
        );

        // Synthetic 1-key local leftover combines cleanly with 1-key storage suffix.
        set_high_water(&backend, &manifest, 2, u64::MAX - 1).await;
        pool.lock_state().store_remainder(
            PoolKey {
                index: manifest.logical_index_id(),
                tree_key: tree_key(2),
            },
            KeyRange {
                next: u64::MAX - 1,
                last: u64::MAX - 1,
            },
        );
        let combined = pool
            .reserve_pair(&backend, &manifest, &tree_key(2), &retry, None)
            .await
            .expect("leftover + final storage key");
        assert_eq!(
            (combined.0.get(), combined.1.get()),
            (u64::MAX - 1, u64::MAX)
        );

        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_callers_coalesce_single_refill_and_issue_disjoint_pairs() {
        let (backend, runtime, manifest) = setup_tree(&[1]).await;
        let pool = Arc::new(PartitionKeyPool::new());
        let retry = retry(8);
        let tk = tree_key(1);

        backend.reset_counts();
        let barrier = Arc::new(tokio::sync::Barrier::new(8));
        let mut tasks = Vec::new();
        for _ in 0..8 {
            let backend = backend.clone();
            let manifest = Arc::clone(&manifest);
            let pool = Arc::clone(&pool);
            let tk = tk.clone();
            let barrier = Arc::clone(&barrier);
            tasks.push(tokio::spawn(async move {
                barrier.wait().await;
                pool.reserve_pair(&backend, &manifest, &tk, &retry, None)
                    .await
                    .expect("concurrent reserve")
            }));
        }

        let mut seen = HashSet::new();
        for task in tasks {
            let (left, right) = task.await.expect("join");
            assert!(left < right);
            assert!(seen.insert(left.get()), "duplicate left key {left:?}");
            assert!(seen.insert(right.get()), "duplicate right key {right:?}");
        }
        assert_eq!(seen.len(), 16);
        assert_eq!(
            backend.begin_writes(),
            1,
            "per-tree refill lock coalesces all 8 callers into 1 reservation transaction"
        );

        runtime.shutdown().await.expect("shutdown");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn eviction_capacity_bound_retry_and_cancellation_work_cleanly() {
        let (backend, runtime, manifest) = setup_tree(&[1, 2, 3]).await;
        let pool = PartitionKeyPool::with_capacity(2);
        let retry = retry(3);

        // RetryableAbort retries cleanly under RetryPolicy.
        backend.push_get_for_update_fault(ErrorKind::RetryableAbort);
        let pair = pool
            .reserve_pair(&backend, &manifest, &tree_key(1), &retry, None)
            .await
            .expect("retried reserve");
        assert_eq!((pair.0.get(), pair.1.get()), (2, 3));

        // Capacity bound (2) evicts LRU entry (tree 1) when tree 2 and 3 populate.
        pool.reserve_pair(&backend, &manifest, &tree_key(2), &retry, None)
            .await
            .expect("tree 2");
        pool.reserve_pair(&backend, &manifest, &tree_key(3), &retry, None)
            .await
            .expect("tree 3");
        assert_eq!(pool.lock_state().entries.len(), 2);
        assert!(
            !pool.lock_state().entries.contains_key(&PoolKey {
                index: manifest.logical_index_id(),
                tree_key: tree_key(1),
            }),
            "LRU tree 1 was evicted"
        );

        // evict_index clears all entries for that index.
        pool.evict_index(manifest.logical_index_id());
        assert!(pool.lock_state().entries.is_empty());

        // Pre-cancelled token exits immediately without storage I/O.
        let cancel = CancellationToken::new();
        cancel.cancel();
        backend.reset_counts();
        let err = pool
            .reserve_pair(&backend, &manifest, &tree_key(1), &retry, Some(&cancel))
            .await
            .expect_err("cancelled");
        assert_eq!(err.kind(), ErrorKind::Cancelled);
        assert_eq!(backend.begin_writes(), 0);

        // RuntimeInner::reserve_split_keys integration + drop_index eviction + shutdown guard.
        let via_runtime = runtime
            .handle
            .inner
            .reserve_split_keys(&manifest, &tree_key(1))
            .await
            .expect("runtime reserve_split_keys");
        assert_eq!((via_runtime.0.get(), via_runtime.1.get()), (1_026, 1_027));
        runtime.drop_index("pool-test").await.expect("drop index");
        assert!(
            runtime
                .handle
                .inner
                .key_pool
                .lock_state()
                .entries
                .is_empty()
        );

        runtime.shutdown().await.expect("shutdown");
        let closed = runtime
            .handle
            .inner
            .reserve_split_keys(&manifest, &tree_key(1))
            .await
            .expect_err("closed runtime rejects split key reservation");
        assert_eq!(closed.kind(), ErrorKind::RuntimeClosed);
    }

    #[test]
    fn key_range_rejects_zero_and_handles_u64_max_edges() {
        let mut max_only = KeyRange {
            next: u64::MAX,
            last: u64::MAX,
        };
        assert!(max_only.take_pair().expect("checked").is_none());
        let (one, rem) = max_only.take_one().expect("one");
        assert_eq!(one.get(), u64::MAX);
        assert!(rem.is_none());
        max_only = KeyRange {
            next: u64::MAX - 1,
            last: u64::MAX,
        };
        let TakenPair {
            pair: (l, r),
            remainder: rem,
        } = max_only.take_pair().expect("pair").expect("some");
        assert_eq!((l.get(), r.get()), (u64::MAX - 1, u64::MAX));
        assert!(rem.is_none());
    }
}
