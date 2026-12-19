#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

#[cfg(test)]
mod tests;

#[cfg(feature = "test-support")]
pub mod test_support;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Included};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use bytes::Bytes;
use imbl::OrdMap;
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::TransactionSize;
use ktann::storage::backend::{
    AdmissionBudget, Backend, CommitStart, ConflictHistory, HardLimits, Mutation, NoBulkRun,
    ReadOps, ReadTxn, ScanLimits, ScanPage, ScanPageBuilder, WriteTxn, add_le, coalesce_range,
    fold_adds,
};
use ktann::storage::keys::KeyRange;

use hooks::{CommitDisposition, Diagnostics, Hooks, Lease, Outcome};

// Fixed adapter ceilings keep individual operations and transactions bounded.
const HARD_LIMITS: HardLimits = HardLimits {
    max_key_bytes: 10_000,
    max_value_bytes: 100_000,
};
const BUDGET: AdmissionBudget = AdmissionBudget {
    max_mutations: 10_000,
    max_mutation_bytes: 9_000_000,
    mutation_key_overhead_bytes: 0,
};

/// Single zero-cost seam isolating optional `test-support` instrumentation from
/// the core transaction engine.
mod hooks {
    use super::*;

    /// Outcome of consulting any pre-conflict commit fault plan.
    #[cfg_attr(
        not(feature = "test-support"),
        allow(
            dead_code,
            reason = "fault variants are constructed only under test-support"
        )
    )]
    pub(crate) enum CommitDisposition {
        Proceed,
        Abort,
        UnknownNotApplied,
        UnknownApplied,
    }

    /// Commit outcome category reported to test diagnostics.
    #[cfg_attr(
        not(feature = "test-support"),
        allow(
            dead_code,
            reason = "outcome variants are recorded only under test-support"
        )
    )]
    pub(crate) enum Outcome {
        Committed,
        Aborted,
        UnknownApplied,
        UnknownNotApplied,
    }

    #[cfg(not(feature = "test-support"))]
    mod inner {
        use super::*;

        #[derive(Clone, Default)]
        pub(crate) struct Hooks;

        pub(crate) struct Lease;

        #[derive(Default)]
        pub(crate) struct Diagnostics;

        impl Hooks {
            #[inline(always)]
            pub(crate) const fn hard_limits(&self) -> HardLimits {
                HARD_LIMITS
            }

            #[inline(always)]
            pub(crate) const fn admission_budget(&self) -> AdmissionBudget {
                BUDGET
            }

            #[inline(always)]
            pub(crate) fn admit(&self) -> Result<Lease> {
                Ok(Lease)
            }

            #[inline(always)]
            pub(crate) fn on_begin_write(&self, _: &MemoryBackend) -> Result<()> {
                Ok(())
            }

            #[inline(always)]
            pub(crate) fn on_protect(&self, _: &MemoryBackend) -> Result<()> {
                Ok(())
            }

            #[inline(always)]
            pub(crate) fn on_batch_mutate(&self, _: &MemoryBackend, _: usize) -> Result<()> {
                Ok(())
            }

            #[inline(always)]
            pub(crate) fn on_clear_range(&self) {}

            #[inline(always)]
            pub(crate) fn pop_commit_fault(_: &mut Diagnostics) -> CommitDisposition {
                CommitDisposition::Proceed
            }

            #[inline(always)]
            pub(crate) fn record(&self, _: &mut State, _: &MemoryWriteTxn<'_>, _: Outcome) {}
        }

        impl Lease {
            #[inline(always)]
            pub(crate) const fn hard_limits(&self) -> HardLimits {
                HARD_LIMITS
            }

            #[inline(always)]
            pub(crate) fn check_batch(&self, _: usize) -> Result<()> {
                Ok(())
            }

            #[inline(always)]
            pub(crate) const fn scan_limits(&self, limits: ScanLimits) -> ScanLimits {
                limits
            }

            #[inline(always)]
            pub(crate) fn on_get(&self, _: &Bytes) {}

            #[inline(always)]
            pub(crate) fn on_batch_get(&self, _: &[Bytes]) {}

            #[inline(always)]
            pub(crate) fn on_scan(&self) {}

            #[inline(always)]
            pub(crate) fn on_batch_scan(&self, _: usize) -> Result<()> {
                Ok(())
            }

            #[inline(always)]
            pub(crate) fn on_batch_get_and_scan(&self, _: &[Bytes], _: usize) -> Result<()> {
                Ok(())
            }
        }
    }

    #[cfg(feature = "test-support")]
    mod inner {
        use super::*;
        use crate::test_support::{
            CommitFault, CommitOutcome, Control, HistoryEntry, WriteFaultPoint,
        };

        pub(crate) use crate::test_support::Diagnostics;

        #[derive(Clone, Default)]
        pub(crate) struct Hooks(Arc<Control>);

        pub(crate) struct Lease(crate::test_support::Lease);

        impl Hooks {
            pub(crate) fn from_control(control: Arc<Control>) -> Self {
                Self(control)
            }

            pub(crate) fn control(&self) -> &Control {
                &self.0
            }

            pub(crate) fn hard_limits(&self) -> HardLimits {
                self.0.config.hard_limits
            }

            pub(crate) fn admission_budget(&self) -> AdmissionBudget {
                self.0.config.admission_budget
            }

            pub(crate) fn admit(&self) -> Result<Lease> {
                self.0.admit().map(Lease)
            }

            pub(crate) fn on_begin_write(&self, backend: &MemoryBackend) -> Result<()> {
                self.0.count(|c| c.begin_write += 1);
                backend.check_write_fault(WriteFaultPoint::BeginWrite)
            }

            pub(crate) fn on_protect(&self, backend: &MemoryBackend) -> Result<()> {
                self.0.count(|c| c.protect += 1);
                backend.check_write_fault(WriteFaultPoint::Protect)
            }

            pub(crate) fn on_batch_mutate(
                &self,
                backend: &MemoryBackend,
                len: usize,
            ) -> Result<()> {
                self.0.count(|c| c.batch_mutate += 1);
                backend.check_write_fault(WriteFaultPoint::BatchMutate)?;
                self.0.check_batch(len)
            }

            pub(crate) fn on_clear_range(&self) {
                self.0.count(|c| c.clear_range += 1);
            }

            pub(crate) fn pop_commit_fault(diag: &mut Diagnostics) -> CommitDisposition {
                match diag.faults.pop_front().unwrap_or(CommitFault::Normal) {
                    CommitFault::Normal => CommitDisposition::Proceed,
                    CommitFault::Abort => CommitDisposition::Abort,
                    CommitFault::UnknownNotApplied => CommitDisposition::UnknownNotApplied,
                    CommitFault::UnknownApplied => CommitDisposition::UnknownApplied,
                }
            }

            pub(crate) fn record(
                &self,
                state: &mut State,
                txn: &MemoryWriteTxn<'_>,
                outcome: Outcome,
            ) {
                let outcome = match outcome {
                    Outcome::Committed => CommitOutcome::Committed,
                    Outcome::Aborted => CommitOutcome::Aborted,
                    Outcome::UnknownApplied => CommitOutcome::UnknownApplied,
                    Outcome::UnknownNotApplied => CommitOutcome::UnknownNotApplied,
                };
                state.diagnostics.record(
                    HistoryEntry {
                        version: state.conflicts.revision(),
                        outcome,
                        mutations: txn.size.mutations(),
                        mutation_bytes: txn.size.bytes(),
                        distinct_keys: txn.writes.len() + txn.adds.len(),
                        fingerprint: crate::test_support::fingerprint(
                            &txn.clears,
                            &txn.writes,
                            &txn.adds,
                        ),
                    },
                    self.0.config.max_history_entries,
                );
            }
        }

        impl Lease {
            pub(crate) fn hard_limits(&self) -> HardLimits {
                self.0.0.config.hard_limits
            }

            pub(crate) fn check_batch(&self, len: usize) -> Result<()> {
                self.0.0.check_batch(len)
            }

            pub(crate) fn scan_limits(&self, limits: ScanLimits) -> ScanLimits {
                self.0.0.scan_limits(limits)
            }

            pub(crate) fn on_get(&self, key: &Bytes) {
                self.0.0.count(|c| c.get += 1);
                self.0.0.log_point_reads(std::slice::from_ref(key));
            }

            pub(crate) fn on_batch_get(&self, keys: &[Bytes]) {
                self.0.0.count(|c| c.batch_get += 1);
                self.0.0.log_point_reads(keys);
            }

            pub(crate) fn on_scan(&self) {
                self.0.0.count(|c| c.scan += 1);
            }

            pub(crate) fn on_batch_scan(&self, len: usize) -> Result<()> {
                self.0.0.count(|c| {
                    c.batch_scan += 1;
                    c.batch_scan_ranges += len;
                });
                self.0.0.check_batch(len)
            }

            pub(crate) fn on_batch_get_and_scan(
                &self,
                keys: &[Bytes],
                range_len: usize,
            ) -> Result<()> {
                self.0.0.count(|c| {
                    c.batch_get_and_scan += 1;
                    c.batch_scan_ranges += range_len;
                });
                self.0.0.log_point_reads(keys);
                self.0.0.check_batch(range_len)
            }
        }
    }

    pub(crate) use inner::{Diagnostics, Hooks, Lease};
}

/// An isolated, non-durable transactional keyspace.
///
/// Creation needs no files, namespace prefix, native libraries, or async setup.
/// Readers retain immutable snapshots without holding locks. Writers stage
/// changes privately and serialize only snapshot registration and commit.
/// Conflicting protected reads fail with [`ErrorKind::RetryableAbort`].
/// Cloning shares the keyspace; [`Self::new`] creates an independent keyspace.
#[derive(Clone, Default)]
pub struct MemoryBackend {
    state: Arc<RwLock<State>>,
    hooks: Hooks,
}

impl std::fmt::Debug for MemoryBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MemoryBackend([REDACTED])")
    }
}

/// Committed data and conflict evidence retained for live write snapshots.
#[derive(Default)]
struct State {
    data: OrdMap<Bytes, Bytes>,
    conflicts: ConflictHistory,
    diagnostics: Diagnostics,
}

impl MemoryBackend {
    /// Creates a new empty, isolated in-memory backend.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn read_state(&self) -> Result<RwLockReadGuard<'_, State>> {
        self.state
            .read()
            .map_err(|_| Error::new(ErrorKind::Backend))
    }

    fn lock(&self) -> Result<RwLockWriteGuard<'_, State>> {
        self.state
            .write()
            .map_err(|_| Error::new(ErrorKind::Backend))
    }
}

impl Backend for MemoryBackend {
    type ReadTxn<'a> = MemoryReadTxn;

    type WriteTxn<'a> = MemoryWriteTxn<'a>;

    type BulkRun = NoBulkRun;

    type BulkRunWriter<'a> = NoBulkRun;

    fn hard_limits(&self) -> HardLimits {
        self.hooks.hard_limits()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        self.hooks.admission_budget()
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        Ok(None)
    }

    async fn begin_read(&self) -> Result<MemoryReadTxn> {
        let lease = self.hooks.admit()?;
        Ok(MemoryReadTxn {
            data: self.read_state()?.data.clone(),
            lease,
        })
    }

    async fn begin_write(&self) -> Result<MemoryWriteTxn<'_>> {
        self.hooks.on_begin_write(self)?;
        let lease = self.hooks.admit()?;
        let mut state = self.lock()?;
        let revision = state.conflicts.register();
        Ok(MemoryWriteTxn {
            backend: self,
            revision,
            released: false,
            view: MemoryReadTxn {
                data: state.data.clone(),
                lease,
            },
            protected: BTreeSet::new(),
            protected_ranges: Vec::new(),
            writes: BTreeMap::new(),
            adds: BTreeMap::new(),
            size: TransactionSize::default(),
            clears: Vec::new(),
        })
    }
}

/// A consistent immutable read snapshot, released when dropped.
pub struct MemoryReadTxn {
    data: OrdMap<Bytes, Bytes>,
    lease: Lease,
}

impl std::fmt::Debug for MemoryReadTxn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MemoryReadTxn([REDACTED])")
    }
}

impl MemoryReadTxn {
    fn hard_limits(&self) -> HardLimits {
        self.lease.hard_limits()
    }

    fn validate_key(&self, key: &[u8]) -> Result<()> {
        if key.len() > self.hard_limits().max_key_bytes {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(())
    }

    fn lookup(&self, key: &Bytes) -> Result<Option<Bytes>> {
        self.validate_key(key)?;
        Ok(self.data.get(key).cloned())
    }

    fn lookup_batch(&self, keys: &[Bytes]) -> Result<Vec<Option<Bytes>>> {
        self.lease.check_batch(keys.len())?;
        keys.iter().map(|key| self.lookup(key)).collect()
    }

    fn scan_page(&self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        let limits = self.lease.scan_limits(limits);
        let mut page = ScanPageBuilder::new(limits)?;
        if range.is_empty() {
            return Ok(page.terminal());
        }
        self.validate_key(range.start())?;
        self.validate_key(range.end())?;
        for (key, value) in self
            .data
            .range::<_, [u8]>((Included(range.start()), Excluded(range.end())))
        {
            if !page.try_push(key.clone(), value.clone())? {
                return page.continued(self.hard_limits().max_key_bytes);
            }
        }
        Ok(page.terminal())
    }
}

impl ReadOps for MemoryReadTxn {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.lease.on_get(&key);
        self.lookup(&key)
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.lease.on_batch_get(&keys);
        self.lookup_batch(&keys)
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.lease.on_scan();
        self.scan_page(range, limits)
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.lease.on_batch_scan(ranges.len())?;
        limits.validate()?;
        ranges
            .iter()
            .map(|range| self.scan_page(range, limits))
            .collect()
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        self.lease.on_batch_get_and_scan(&keys, ranges.len())?;
        limits.validate()?;
        let values = self.lookup_batch(&keys)?;
        let pages = ranges
            .iter()
            .map(|range| self.scan_page(range, limits))
            .collect::<Result<Vec<_>>>()?;
        Ok((values, pages))
    }
}

impl ReadTxn for MemoryReadTxn {}

/// An optimistic write transaction with a private read-your-writes snapshot.
///
/// Unprotected reads and range scans do not establish conflicts. Dropping or
/// rolling back discards staged writes and releases retained conflict history.
pub struct MemoryWriteTxn<'a> {
    backend: &'a MemoryBackend,
    revision: u64,
    released: bool,
    view: MemoryReadTxn,
    protected: BTreeSet<Bytes>,
    protected_ranges: Vec<KeyRange>,
    /// Pending puts (`Some`) and deletes (`None`); an add to one of these keys
    /// folds into the pending put.
    writes: BTreeMap<Bytes, Option<Bytes>>,
    /// Pending adds to keys without a pending put or delete, applied in order
    /// to the latest committed value at commit so concurrent adds accumulate.
    adds: BTreeMap<Bytes, Vec<Bytes>>,
    size: TransactionSize,
    clears: Vec<KeyRange>,
}

impl std::fmt::Debug for MemoryWriteTxn<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("MemoryWriteTxn([REDACTED])")
    }
}

/// Removes all keys in the half-open `[start, end)` range from `map` in
/// `O(log N)` structural splits rather than per-key removal.
fn clear_range_from_map(map: &mut OrdMap<Bytes, Bytes>, range: &KeyRange) {
    if range.is_empty() || map.is_empty() {
        return;
    }
    let (left, ge_start) = map.split(range.start());
    let (_, at_end, mut right) = ge_start.split_lookup(range.end());
    if let Some(value) = at_end {
        right.insert(Bytes::copy_from_slice(range.end()), value);
    }
    *map = left.union(right);
}

impl MemoryWriteTxn<'_> {
    /// Checks one point mutation against hard limits and the cumulative write budget.
    fn admit_point(
        &self,
        size: TransactionSize,
        key: &[u8],
        value_bytes: usize,
    ) -> Result<TransactionSize> {
        self.view.validate_key(key)?;
        if value_bytes > self.backend.hard_limits().max_value_bytes {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let bytes = key
            .len()
            .checked_add(value_bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        size.with_charge(1, bytes, self.backend.admission_budget())
    }

    /// Keeps the private read view and final commit delta in step after admission.
    fn apply_point(&mut self, key: Bytes, value: Option<Bytes>) {
        if let Some(value) = &value {
            self.view.data.insert(key.clone(), value.clone());
        } else {
            self.view.data.remove(&key);
        }
        self.adds.remove(&key);
        self.writes.insert(key, value);
    }

    /// Applies one add to the private view and records it for commit: folded
    /// into a pending put or delete, otherwise queued against the latest
    /// committed value.
    fn apply_add(&mut self, key: Bytes, operand: Bytes) {
        let sum = add_le(self.view.data.get(&key).map(Bytes::as_ref), &operand);
        self.view.data.insert(key.clone(), sum.clone());
        if let Some(pending) = self.writes.get_mut(&key) {
            *pending = Some(sum);
        } else {
            self.adds.entry(key).or_default().push(operand);
        }
    }

    /// Releases this transaction's registered snapshot revision under the held
    /// write lock so `Drop` never re-acquires `RwLock::write()`.
    fn release_locked(&mut self, state: &mut State) {
        if !self.released {
            state.conflicts.release(self.revision);
            self.released = true;
        }
    }
}

impl ReadOps for MemoryWriteTxn<'_> {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.view.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.view.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.view.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.view.batch_scan(ranges, limits).await
    }

    async fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
        self.view.batch_get_and_scan(keys, ranges, limits).await
    }
}

impl WriteTxn for MemoryWriteTxn<'_> {
    type BulkRun = NoBulkRun;

    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        self.backend.hooks.on_protect(self.backend)?;
        for key in keys {
            self.view.validate_key(key)?;
        }
        self.protected.extend(keys.iter().cloned());
        Ok(())
    }

    fn protect_range(&mut self, range: &KeyRange) -> Result<()> {
        self.backend.hooks.on_protect(self.backend)?;
        if range.is_empty() {
            return Ok(());
        }
        self.view.validate_key(range.start())?;
        self.view.validate_key(range.end())?;
        self.protected_ranges = coalesce_range(&self.protected_ranges, range);
        Ok(())
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        self.backend
            .hooks
            .on_batch_mutate(self.backend, mutations.len())?;
        let budget = self.backend.admission_budget();
        let mut size = self.size;
        if mutations.len() > budget.max_mutations - self.size.mutations() {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        // Validate and count the entire batch before changing the private view.
        for mutation in &mutations {
            let (key, value_bytes) = match mutation {
                Mutation::Put { key, value } => (key, value.len()),
                Mutation::Delete { key } => (key, 0),
                Mutation::Add { key, operand } => (key, operand.len()),
            };
            size = self.admit_point(size, key, value_bytes)?;
        }
        self.size = size;
        for mutation in mutations {
            match mutation {
                Mutation::Put { key, value } => self.apply_point(key, Some(value)),
                Mutation::Delete { key } => self.apply_point(key, None),
                Mutation::Add { key, operand } => self.apply_add(key, operand),
            }
        }
        Ok(())
    }

    async fn ingest_bulk_run(&mut self, run: &NoBulkRun) -> Result<()> {
        match *run {}
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        self.backend.hooks.on_clear_range();
        self.stage_clear(range)
    }

    /// Checks conflicts and publishes the buffered write set under one backend lock.
    /// Commit admission and injected outcome handling share this serialized publication boundary.
    async fn commit_with(mut self, start: CommitStart) -> Result<()> {
        let mut state = self.backend.lock()?;
        // No await follows this claim: fault resolution and publication are one
        // serialized native commit operation.
        if let Err(error) = start.begin() {
            self.release_locked(&mut state);
            return Err(error);
        }
        let disposition = Hooks::pop_commit_fault(&mut state.diagnostics);
        match disposition {
            CommitDisposition::Abort => {
                self.release_locked(&mut state);
                self.backend
                    .hooks
                    .record(&mut state, &self, Outcome::Aborted);
                return Err(Error::new(ErrorKind::RetryableAbort));
            }
            CommitDisposition::UnknownNotApplied => {
                self.release_locked(&mut state);
                self.backend
                    .hooks
                    .record(&mut state, &self, Outcome::UnknownNotApplied);
                return Err(Error::new(ErrorKind::CommitOutcomeUnknown));
            }
            CommitDisposition::Proceed | CommitDisposition::UnknownApplied => {}
        }
        let conflict =
            state
                .conflicts
                .has_conflict(self.revision, &self.protected, &self.protected_ranges);
        // Release this writer before recording so `ConflictHistory::record`
        // short-circuits with zero HashMap churn when no older live writer
        // remains, and `Drop` never re-acquires `RwLock::write()`.
        self.release_locked(&mut state);
        if conflict {
            self.backend
                .hooks
                .record(&mut state, &self, Outcome::Aborted);
            return Err(Error::new(ErrorKind::RetryableAbort));
        }
        // Apply to the latest root, preserving unrelated concurrent commits.
        let mut data = state.data.clone();
        for range in &self.clears {
            clear_range_from_map(&mut data, range);
        }
        for (key, value) in &self.writes {
            if let Some(value) = value {
                data.insert(key.clone(), value.clone());
            } else {
                data.remove(key);
            }
        }
        for (key, operands) in &self.adds {
            let previous = data.get(key).cloned();
            let sum = fold_adds(previous.as_deref(), operands);
            data.insert(key.clone(), sum);
        }
        state.conflicts.record(
            self.writes
                .keys()
                .chain(self.adds.keys())
                .cloned()
                .collect(),
            self.clears.clone(),
        );
        state.data = data;
        if matches!(disposition, CommitDisposition::UnknownApplied) {
            self.backend
                .hooks
                .record(&mut state, &self, Outcome::UnknownApplied);
            return Err(Error::new(ErrorKind::CommitOutcomeUnknown));
        }
        self.backend
            .hooks
            .record(&mut state, &self, Outcome::Committed);
        Ok(())
    }

    async fn rollback(self) {}
}

impl MemoryWriteTxn<'_> {
    /// Stages a transactional range clear in the private read view and commit delta.
    fn stage_clear(&mut self, range: &KeyRange) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        self.view.validate_key(range.start())?;
        self.view.validate_key(range.end())?;
        let clears = coalesce_range(&self.clears, range);
        let bytes = range.start().len() + range.end().len();
        let budget = self.backend.admission_budget();
        self.size = self.size.with_charge(1, bytes, budget)?;
        self.writes.retain(|key, _| !range.contains(key));
        self.adds.retain(|key, _| !range.contains(key));
        clear_range_from_map(&mut self.view.data, range);
        self.clears = clears;
        Ok(())
    }
}

impl Drop for MemoryWriteTxn<'_> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        if let Ok(mut state) = self.backend.state.write() {
            state.conflicts.release(self.revision);
        }
    }
}
