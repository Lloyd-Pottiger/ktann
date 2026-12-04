//! Direct partition-local HNSW graph construction from final in-memory Child Entries.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use bytes::Bytes;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::local_hnsw::{
    Centroids,
    codec::encoded_bound,
    graph::build_bound,
    persistence::{GraphSource, build_records},
};
use crate::search::numeric::VectorKernel;
use crate::storage::backend::HardLimits;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    ChildEntry, IndexManifest, PartitionHeader, PersistentValue, ValueCodec,
    requires_persisted_graph,
};

use super::sharded::encode_kv;

/// Worker-wide dynamic memory budget governing concurrent local HNSW builds.
///
/// Permits are granted in FIFO order so one large internal partition can claim up
/// to the full worker `graph_memory_bytes` ceiling without being starved by smaller
/// concurrent builds, while keeping total concurrent graph memory strictly bounded.
pub(crate) struct GraphMemoryBudget {
    capacity: usize,
    state: Mutex<BudgetState>,
    changed: Condvar,
}

struct BudgetState {
    in_use: usize,
    next_ticket: u64,
    waiters: VecDeque<u64>,
}

struct GraphMemoryPermit<'a> {
    budget: &'a GraphMemoryBudget,
    bytes: usize,
}

impl GraphMemoryBudget {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(BudgetState {
                in_use: 0,
                next_ticket: 0,
                waiters: VecDeque::new(),
            }),
            changed: Condvar::new(),
        }
    }

    pub(crate) const fn capacity(&self) -> usize {
        self.capacity
    }

    fn acquire(
        &self,
        bytes: usize,
        check: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<GraphMemoryPermit<'_>> {
        if bytes > self.capacity {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let ticket = guard.next_ticket;
        guard.next_ticket = guard.next_ticket.wrapping_add(1);
        guard.waiters.push_back(ticket);

        loop {
            let is_head = guard.waiters.front().copied() == Some(ticket);
            if is_head && self.capacity.saturating_sub(guard.in_use) >= bytes {
                guard.waiters.pop_front();
                guard.in_use = guard.in_use.saturating_add(bytes);
                self.changed.notify_all();
                return Ok(GraphMemoryPermit {
                    budget: self,
                    bytes,
                });
            }
            if let Err(err) = check() {
                if let Some(pos) = guard.waiters.iter().position(|&t| t == ticket) {
                    guard.waiters.remove(pos);
                }
                self.changed.notify_all();
                return Err(err);
            }
            let (next_guard, _) = self
                .changed
                .wait_timeout(guard, Duration::from_millis(10))
                .unwrap_or_else(PoisonError::into_inner);
            guard = next_guard;
        }
    }
}

impl Drop for GraphMemoryPermit<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .budget
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        guard.in_use = guard.in_use.saturating_sub(self.bytes);
        self.budget.changed.notify_all();
    }
}

/// Computes `(min_build_bytes, conservative_total_bytes)` for building and encoding
/// one internal partition's local HNSW graph with `child_count` children.
fn internal_graph_bounds(
    index: &IndexManifest,
    child_count: usize,
    m: usize,
) -> Result<(usize, usize)> {
    let limit = || Error::new(ErrorKind::LimitExceeded);
    let per_child = index
        .config()
        .dimension()
        .checked_mul(4)
        .and_then(|n| n.checked_add(std::mem::size_of::<ChildEntry>() + 64))
        .and_then(|n| {
            if index.config().metric() == crate::api::Metric::InnerProduct {
                n.checked_add(std::mem::size_of::<f64>())
            } else {
                Some(n)
            }
        })
        .ok_or_else(limit)?;
    let centroid_bytes = child_count.checked_mul(per_child).ok_or_else(limit)?;
    let build_bound = build_bound(child_count, m).map_err(|_| limit())?;
    let min_need = centroid_bytes.checked_add(build_bound).ok_or_else(limit)?;
    let encoded_bound = encoded_bound(child_count, m).map_err(|_| limit())?;
    let reserve_need = min_need
        .checked_add(encoded_bound)
        .and_then(|n| n.checked_add(1024))
        .unwrap_or(usize::MAX);
    Ok((min_need, reserve_need))
}

/// Builds and streams one internal partition's local HNSW graph directly into encoded
/// `(key, value)` KV bytes when configured and `entry_count >= GRAPH_MIN_NODES`.
///
/// Operates directly on the final sorted [`ChildEntry`] slice in memory without
/// serializing and re-decoding intermediate partition KV bytes or allocating an
/// intermediate `Vec<(LogicalKey, PersistentValue)>`, reserving working memory
/// dynamically from `budget` so total concurrent graph memory across worker
/// threads stays within `graph_memory_bytes`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal graph construction takes manifest, kernel, partition identity, children, shared budget, limits, cancellation check, and KV sink"
)]
pub(crate) fn build_internal_graph(
    index: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    partition: PartitionKey,
    header: PartitionHeader,
    children: &[ChildEntry],
    budget: &GraphMemoryBudget,
    hard_limits: HardLimits,
    check: &(dyn Fn() -> Result<()> + Sync),
    mut emit: impl FnMut((Bytes, Bytes)),
) -> Result<()> {
    let Some(local_graph) = index.config().local_graph() else {
        return Ok(());
    };
    if header.level() <= 1 {
        return Ok(());
    }
    if children.len() != header.entry_count() as usize {
        return Err(Error::new(ErrorKind::Corruption));
    }
    if !requires_persisted_graph(header.level(), header.entry_count()) {
        return Ok(());
    }
    let (min_need, reserve_need) =
        internal_graph_bounds(index, children.len(), local_graph.m() as usize)?;
    if min_need > budget.capacity() {
        return Err(Error::new(ErrorKind::LimitExceeded));
    }
    let permit = budget.acquire(reserve_need.min(budget.capacity()), check)?;
    let centroids = Centroids::new(
        kernel,
        children,
        index.config().max_internal_partition_entries() as usize,
        check,
    )?;
    let started = Instant::now();
    let records = build_records(
        centroids,
        GraphSource {
            index: index.logical_index_id(),
            tree: tree_key,
            parent: partition,
            header,
            parameters: local_graph.parameters(),
        },
        permit.bytes,
        check,
    )?
    .records;
    drop(permit);
    ::metrics::histogram!("ktann.routing.build_seconds").record(started.elapsed().as_secs_f64());
    ::metrics::counter!("ktann.routing.stored_graph_bytes").increment(records.descriptor.bytes);

    let index_id = index.logical_index_id();
    let codec = ValueCodec::for_index(index);
    emit(encode_kv(
        codec,
        hard_limits,
        LogicalKey::GraphDescriptor {
            index: index_id,
            tree_key: tree_key.clone(),
            partition,
        },
        PersistentValue::GraphDescriptor(records.descriptor.clone()),
    )?);
    for (chunk, value) in records.chunks() {
        check()?;
        emit(encode_kv(
            codec,
            hard_limits,
            LogicalKey::GraphChunk {
                index: index_id,
                tree_key: tree_key.clone(),
                partition,
                chunk,
            },
            PersistentValue::GraphChunk(value),
        )?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn graph_memory_budget_bounds_concurrency_and_grants_large_waiter_fifo() {
        let budget = Arc::new(GraphMemoryBudget::new(100));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let ok = || Ok(());

        // Hold 60 bytes; a 100-byte waiter must queue behind it and acquire once released.
        let initial = budget.acquire(60, &ok).unwrap();
        active.fetch_add(60, Ordering::SeqCst);
        peak.store(60, Ordering::SeqCst);

        let b1 = Arc::clone(&budget);
        let a1 = Arc::clone(&active);
        let p1 = Arc::clone(&peak);
        let large = std::thread::spawn(move || {
            let permit = b1.acquire(100, &|| Ok(())).unwrap();
            let now = a1.fetch_add(100, Ordering::SeqCst) + 100;
            p1.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(15));
            a1.fetch_sub(100, Ordering::SeqCst);
            drop(permit);
        });

        // Give the large waiter time to enqueue, then release the initial 60-byte permit.
        std::thread::sleep(Duration::from_millis(20));
        active.fetch_sub(60, Ordering::SeqCst);
        drop(initial);
        large.join().unwrap();

        assert_eq!(peak.load(Ordering::SeqCst), 100);
        assert_eq!(
            budget.acquire(101, &ok).err().unwrap().kind(),
            ErrorKind::LimitExceeded
        );
    }

    #[test]
    fn graph_memory_budget_wakes_and_clears_cancelled_waiter() {
        let budget = Arc::new(GraphMemoryBudget::new(100));
        let ok = || Ok(());
        let held = budget.acquire(80, &ok).unwrap();

        let cancelled = Arc::new(AtomicBool::new(false));
        let b1 = Arc::clone(&budget);
        let c1 = Arc::clone(&cancelled);
        let first = std::thread::spawn(move || {
            b1.acquire(80, &|| {
                if c1.load(Ordering::SeqCst) {
                    Err(Error::new(ErrorKind::Cancelled))
                } else {
                    Ok(())
                }
            })
            .err()
            .unwrap()
            .kind()
        });

        std::thread::sleep(Duration::from_millis(20));
        let b2 = Arc::clone(&budget);
        let second = std::thread::spawn(move || {
            let p = b2.acquire(20, &|| Ok(())).unwrap();
            p.bytes
        });

        std::thread::sleep(Duration::from_millis(20));
        cancelled.store(true, Ordering::SeqCst);
        assert_eq!(first.join().unwrap(), ErrorKind::Cancelled);
        // Once the cancelled head waiter is removed, the 20-byte waiter behind it proceeds
        // immediately while the 80-byte permit is still held.
        assert_eq!(second.join().unwrap(), 20);
        drop(held);
    }
}
