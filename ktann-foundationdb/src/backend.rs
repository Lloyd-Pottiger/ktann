//! FoundationDB mapping for KTANN's backend-neutral transactional KV seam.
//!
//! Each adapter instance isolates one [`BackendNamespace`] under the physical
//! prefix `00 "ktann" <len: u8> <namespace> <logical-key>`, subtracting the
//! prefix from FoundationDB's 10,000-byte physical key limit and enforcing
//! 100,000-byte values plus transactional range clear.
//!
//! [`FoundationDbReadTxn`] disables native read-your-writes bookkeeping while
//! retaining its pinned snapshot, and may coalesce up to three adjacent
//! equal-length `batch_get` keys (such as `Record`, `Location`, and `Payload`)
//! into one bounded range read. [`FoundationDbWriteTxn`] retains
//! read-your-writes for [`WriteMode::Standard`] and disables it for
//! [`WriteMode::BlindBulk`], reads at the snapshot, establishes conflicts only
//! through explicit read-conflict ranges ([`WriteTxn::protect`] and
//! [`WriteTxn::protect_range`]), collapses each [`WriteTxn::put_sorted_run`]
//! into one covering write-conflict range `[first, keyAfter(last))`, applies
//! adds with the native `ADD` atomic operation, maps
//! [`TxnPriority::Background`] to `PriorityBatch`, and surfaces native error
//! `1007` (`transaction_too_old`) as `ErrorKind::Backend` and `2101`
//! (`transaction_too_large`) as `ErrorKind::TransactionTooLarge`.

use std::fmt;

use bytes::{Bytes, BytesMut};
use foundationdb::options::{ConflictRangeType, MutationType, StreamingMode, TransactionOption};
use foundationdb::{Database, FdbError, RangeOption, Transaction};
use futures_util::TryStreamExt;
use futures_util::future::{try_join, try_join_all};
use ktann::api::{Error, ErrorKind, Result};
use ktann::storage::TransactionSize;
use ktann::storage::backend::{
    AdmissionBudget, Backend, CommitStart, HardLimits, Mutation, MutationOp, NoBulkRun,
    PhysicalPrefix, PreparedMutation, ReadOps, ReadTxn, ScanLimits, ScanPage, ScanPageBuilder,
    TxnPriority, ValidatedSortedRun, WriteMode, WriteTxn,
};
use ktann::storage::keys::KeyRange;

use crate::observe;

pub use ktann::storage::backend::BackendNamespace;

const FDB_MAX_KEY_BYTES: usize = 10_000;
const FDB_MAX_VALUE_BYTES: usize = 100_000;
const DEFAULT_MAX_MUTATIONS: usize = 10_000;
const DEFAULT_MAX_MUTATION_BYTES: usize = 9_000_000;
const MAX_SCAN_PAGE_BYTES: usize = 4 << 20;
const MAX_SCAN_TARGET_BYTES: usize = MAX_SCAN_PAGE_BYTES * 2;
const MAX_CONCURRENT_READS: usize = 1_024;
const PHYSICAL_PREFIX_HEADER: &[u8] = b"\0ktann";

const FDB_TRANSACTION_TOO_OLD: i32 = 1007;
const FDB_TRANSACTION_TOO_LARGE: i32 = 2101;
const FDB_KEY_TOO_LARGE: i32 = 2102;
const FDB_VALUE_TOO_LARGE: i32 = 2103;

fn fdb_prefix(namespace: &BackendNamespace) -> PhysicalPrefix {
    PhysicalPrefix::new(PHYSICAL_PREFIX_HEADER, namespace, FDB_MAX_KEY_BYTES)
}

fn fdb_budget(prefix: &PhysicalPrefix) -> AdmissionBudget {
    prefix.admission_budget(DEFAULT_MAX_MUTATIONS, DEFAULT_MAX_MUTATION_BYTES)
}

/// Process-local configuration for [`FoundationDbBackend`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct FoundationDbConfig {
    use_grv_cache: bool,
}

impl FoundationDbConfig {
    /// Controls whether read transactions enable FoundationDB's client-side
    /// GRV (GetReadVersion) cache (`TransactionOption::UseGrvCache`).
    ///
    /// Defaults to `false` so every read transaction fetches a fresh cluster
    /// read version and preserves strict read-after-write consistency across
    /// transactions.
    ///
    /// # Consistency trade-off
    ///
    /// Enabling this option allows FoundationDB's client to reuse a cached
    /// read version for up to 5 seconds (the native GRV cache window),
    /// reducing GRV proxy load at the cost of serving snapshots up to 5
    /// seconds stale relative to concurrent commits. Only enable this when
    /// up-to-5-second snapshot staleness on read transactions is acceptable.
    #[must_use]
    pub const fn with_use_grv_cache(mut self, enabled: bool) -> Self {
        self.use_grv_cache = enabled;
        self
    }

    /// Returns whether read transactions enable FoundationDB's GRV cache.
    #[must_use]
    pub const fn use_grv_cache(&self) -> bool {
        self.use_grv_cache
    }
}

/// The FoundationDB adapter for KTANN's backend-neutral transaction seam.
///
/// The caller owns FoundationDB's process-global network lifecycle and passes
/// an already-open [`Database`]. The adapter owns one Backend Namespace within
/// that database and never performs internal transaction retries.
pub struct FoundationDbBackend {
    database: Database,
    namespace: BackendNamespace,
    prefix: PhysicalPrefix,
    config: FoundationDbConfig,
}

impl FoundationDbBackend {
    /// Constructs an adapter over `database` and one Backend Namespace using
    /// [`FoundationDbConfig::default`].
    ///
    /// FoundationDB's network must already be running and must outlive this
    /// adapter and all transactions opened from it.
    #[must_use]
    pub fn new(database: Database, namespace: BackendNamespace) -> Self {
        Self::with_config(database, namespace, FoundationDbConfig::default())
    }

    /// Constructs an adapter over `database` and one Backend Namespace with
    /// explicit [`FoundationDbConfig`] options.
    ///
    /// FoundationDB's network must already be running and must outlive this
    /// adapter and all transactions opened from it.
    #[must_use]
    pub fn with_config(
        database: Database,
        namespace: BackendNamespace,
        config: FoundationDbConfig,
    ) -> Self {
        let prefix = fdb_prefix(&namespace);
        Self {
            database,
            namespace,
            prefix,
            config,
        }
    }

    /// Returns this adapter's Backend Namespace.
    #[must_use]
    pub fn namespace(&self) -> &BackendNamespace {
        &self.namespace
    }

    /// Returns this adapter's process-local configuration.
    #[must_use]
    pub fn config(&self) -> &FoundationDbConfig {
        &self.config
    }

    async fn begin_transaction(
        &self,
        priority: TxnPriority,
        use_grv_cache: bool,
    ) -> Result<Transaction> {
        let transaction = self.database.create_trx().map_err(map_operation_error)?;
        if priority == TxnPriority::Background {
            transaction
                .set_option(TransactionOption::PriorityBatch)
                .map_err(map_operation_error)?;
        }
        if use_grv_cache {
            transaction
                .set_option(TransactionOption::UseGrvCache)
                .map_err(map_operation_error)?;
        }
        transaction
            .get_read_version()
            .await
            .map_err(map_operation_error)?;
        Ok(transaction)
    }
}

impl fmt::Debug for FoundationDbBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FoundationDbBackend")
            .field("namespace", &self.namespace)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// A consistent FoundationDB read transaction.
pub struct FoundationDbReadTxn<'backend> {
    transaction: Transaction,
    prefix: &'backend PhysicalPrefix,
}

impl fmt::Debug for FoundationDbReadTxn<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FoundationDbReadTxn")
            .finish_non_exhaustive()
    }
}

/// An atomic FoundationDB write transaction with read-your-writes behavior.
pub struct FoundationDbWriteTxn<'backend> {
    transaction: Transaction,
    prefix: &'backend PhysicalPrefix,
    size: TransactionSize,
}

impl fmt::Debug for FoundationDbWriteTxn<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FoundationDbWriteTxn")
            .field("mutation_count", &self.size.mutations())
            .field("mutation_bytes", &self.size.bytes())
            .finish_non_exhaustive()
    }
}

impl Backend for FoundationDbBackend {
    type ReadTxn<'backend> = FoundationDbReadTxn<'backend>;

    type WriteTxn<'backend> = FoundationDbWriteTxn<'backend>;

    type BulkRun = NoBulkRun;

    type BulkRunWriter<'backend> = NoBulkRun;

    fn hard_limits(&self) -> HardLimits {
        HardLimits {
            max_key_bytes: self.prefix.max_logical_key_bytes(),
            max_value_bytes: FDB_MAX_VALUE_BYTES,
        }
    }

    fn admission_budget(&self) -> AdmissionBudget {
        fdb_budget(&self.prefix)
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        Ok(None)
    }

    async fn begin_read(&self) -> Result<FoundationDbReadTxn<'_>> {
        self.begin_read_with(TxnPriority::Normal).await
    }

    async fn begin_read_with(&self, priority: TxnPriority) -> Result<FoundationDbReadTxn<'_>> {
        let transaction = self
            .begin_transaction(priority, self.config.use_grv_cache)
            .await?;
        // ReadTxn cannot mutate; avoid native read-your-writes bookkeeping.
        // The read version is pinned, but no key reads have started yet.
        transaction
            .set_option(TransactionOption::ReadYourWritesDisable)
            .map_err(map_operation_error)?;
        Ok(FoundationDbReadTxn {
            transaction,
            prefix: &self.prefix,
        })
    }

    async fn begin_write(&self) -> Result<FoundationDbWriteTxn<'_>> {
        self.begin_write_with(TxnPriority::Normal, WriteMode::Standard)
            .await
    }

    async fn begin_write_with(
        &self,
        priority: TxnPriority,
        mode: WriteMode,
    ) -> Result<FoundationDbWriteTxn<'_>> {
        let transaction = self.begin_transaction(priority, false).await?;
        if mode == WriteMode::BlindBulk {
            transaction
                .set_option(TransactionOption::ReadYourWritesDisable)
                .map_err(map_operation_error)?;
        }
        Ok(FoundationDbWriteTxn {
            transaction,
            prefix: &self.prefix,
            size: TransactionSize::default(),
        })
    }
}

/// Implements the shared snapshot reads of both transaction types.
macro_rules! impl_read_ops {
    ($txn:ident) => {
        impl ReadOps for $txn<'_> {
            async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
                get(&self.transaction, self.prefix, key).await
            }

            async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
                batch_get(&self.transaction, self.prefix, keys).await
            }

            async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
                scan(&self.transaction, self.prefix, range, limits).await
            }

            async fn batch_scan(
                &mut self,
                ranges: &[KeyRange],
                limits: ScanLimits,
            ) -> Result<Vec<ScanPage>> {
                batch_scan(&self.transaction, self.prefix, ranges, limits).await
            }

            async fn batch_get_and_scan(
                &mut self,
                keys: Vec<Bytes>,
                ranges: &[KeyRange],
                limits: ScanLimits,
            ) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
                batch_get_and_scan(&self.transaction, self.prefix, keys, ranges, limits).await
            }
        }
    };
}

impl_read_ops!(FoundationDbReadTxn);
impl_read_ops!(FoundationDbWriteTxn);

impl ReadTxn for FoundationDbReadTxn<'_> {}

impl FoundationDbWriteTxn<'_> {
    fn charge(&mut self, mutation_count: usize, mutation_bytes: usize) -> Result<()> {
        self.size =
            self.size
                .with_charge(mutation_count, mutation_bytes, fdb_budget(self.prefix))?;
        Ok(())
    }

    fn prepare(&self, mutation: Mutation) -> Result<PreparedMutation> {
        PreparedMutation::new(mutation, FDB_MAX_VALUE_BYTES, |key| {
            self.prefix.encode_key(key)
        })
    }
}

impl WriteTxn for FoundationDbWriteTxn<'_> {
    type BulkRun = NoBulkRun;

    /// Adds one native point read-conflict range per key at the pinned read
    /// version, which is exactly the conflict a serializable read would add.
    fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut max_key_len = 0_usize;
        for key in keys {
            self.prefix.check_key_len(key)?;
            max_key_len = max_key_len.max(key.len());
        }
        let prefix = self.prefix.as_bytes();
        let mut scratch = Vec::with_capacity(prefix.len() + max_key_len + 1);
        scratch.extend_from_slice(prefix);
        for key in keys {
            scratch.truncate(prefix.len());
            scratch.extend_from_slice(key);
            let begin_len = scratch.len();
            scratch.push(0x00);
            self.transaction
                .add_conflict_range(&scratch[..begin_len], &scratch, ConflictRangeType::Read)
                .map_err(map_operation_error)?;
        }
        Ok(())
    }

    /// Adds one native half-open read-conflict range `[encode(start), encode(end))`
    /// at the pinned read version.
    fn protect_range(&mut self, range: &KeyRange) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let start = self.prefix.encode_key(range.start())?;
        let end = self.prefix.encode_key(range.end())?;
        self.transaction
            .add_conflict_range(&start, &end, ConflictRangeType::Read)
            .map_err(map_operation_error)
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        let (prepared, size) =
            PreparedMutation::batch(mutations, self.size, fdb_budget(self.prefix), |mutation| {
                self.prepare(mutation)
            })?;
        self.size = size;
        for mutation in prepared {
            apply(&self.transaction, mutation);
        }
        Ok(())
    }

    /// Stages a strictly ascending blind-put run with one covering native
    /// write-conflict range `[encode(first), keyAfter(encode(last)))` instead
    /// of one per key, keeping native commit requests and resolver conflict
    /// work O(1) per run while preserving read-your-writes and admission
    /// accounting.
    async fn put_sorted_run(&mut self, kvs: &[(Bytes, Bytes)]) -> Result<()> {
        let Some(ValidatedSortedRun {
            next_size,
            covering_range,
            max_key_len,
        }) = self.prefix.validate_sorted_run(
            kvs,
            self.size,
            fdb_budget(self.prefix),
            FDB_MAX_VALUE_BYTES,
        )?
        else {
            return Ok(());
        };

        self.transaction
            .add_conflict_range(
                covering_range.start(),
                covering_range.end(),
                ConflictRangeType::Write,
            )
            .map_err(map_operation_error)?;

        let prefix = self.prefix.as_bytes();
        let mut phys_key = Vec::with_capacity(prefix.len() + max_key_len);
        phys_key.extend_from_slice(prefix);
        for (key, value) in kvs {
            phys_key.truncate(prefix.len());
            phys_key.extend_from_slice(key);
            self.transaction
                .set_option(TransactionOption::NextWriteNoWriteConflictRange)
                .map_err(map_operation_error)?;
            self.transaction.set(&phys_key, value);
        }
        self.size = next_size;
        Ok(())
    }

    async fn ingest_bulk_run(&mut self, run: &NoBulkRun) -> Result<()> {
        match *run {}
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let start = self.prefix.encode_key(range.start())?;
        let end = self.prefix.encode_key(range.end())?;
        let charged_bytes = start
            .len()
            .checked_add(end.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        self.charge(1, charged_bytes)?;
        self.transaction.clear_range(&start, &end);
        Ok(())
    }

    async fn commit_with(self, start: CommitStart) -> Result<()> {
        start.begin()?;
        let result = self
            .transaction
            .commit()
            .await
            .map(|_| ())
            .map_err(|error| map_commit_error(error.into()));
        observe::commit(&result);
        result
    }

    async fn rollback(self) {}
}

/// Stages a prevalidated point mutation in the native transaction. Adds use
/// the native `ADD` atomic operation, which establishes no read conflict.
fn apply(transaction: &Transaction, mutation: PreparedMutation) {
    match mutation.op() {
        MutationOp::Put(value) => transaction.set(mutation.key(), value),
        MutationOp::Delete => transaction.clear(mutation.key()),
        MutationOp::Add(operand) => {
            transaction.atomic_op(mutation.key(), operand, MutationType::Add);
        }
    }
}

async fn get(
    transaction: &Transaction,
    prefix: &PhysicalPrefix,
    key: Bytes,
) -> Result<Option<Bytes>> {
    let key = prefix.encode_key(&key)?;
    transaction
        .get(&key, true)
        .await
        .map(|value| value.map(Bytes::from_owner))
        .map_err(map_operation_error)
}

/// Performs bounded batches of snapshot point reads, coalescing consecutive
/// keys when possible. Reads never add conflict ranges; write transactions
/// protect keys explicitly.
async fn batch_get(
    transaction: &Transaction,
    prefix: &PhysicalPrefix,
    keys: Vec<Bytes>,
) -> Result<Vec<Option<Bytes>>> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    for key in &keys {
        prefix.check_key_len(key)?;
    }
    let mut values = Vec::with_capacity(keys.len());
    let mut slab = BytesMut::new();
    let mut spans = Vec::with_capacity(keys.len().min(MAX_CONCURRENT_READS));
    for chunk in keys.chunks(MAX_CONCURRENT_READS) {
        prefix.encode_keys_slab(chunk, &mut slab, &mut spans)?;
        let slab_bytes = slab.as_ref();
        let key_slice = |span: (usize, usize)| &slab_bytes[span.0..span.1];
        // Keep native point futures small when no range coalescing applies.
        if !spans
            .windows(2)
            .any(|pair| consecutive_keys(key_slice(pair[0]), key_slice(pair[1])))
        {
            let reads = spans
                .iter()
                .copied()
                .map(|span| transaction.get(key_slice(span), true));
            values.extend(
                try_join_all(reads)
                    .await
                    .map_err(map_operation_error)?
                    .into_iter()
                    .map(|value| value.map(Bytes::from_owner)),
            );
            continue;
        }
        let mut remaining = spans.as_slice();
        let reads = std::iter::from_fn(|| {
            let &first_span = remaining.first()?;
            let first = key_slice(first_span);
            let second = remaining
                .get(1)
                .map(|&span| key_slice(span))
                .filter(|second| consecutive_keys(first, second));
            let third = second.and_then(|second| {
                remaining
                    .get(2)
                    .map(|&span| key_slice(span))
                    .filter(|third| consecutive_keys(second, third))
            });
            let count = match (second, third) {
                (Some(_), Some(_)) => 3,
                (Some(_), None) => 2,
                _ => 1,
            };
            remaining = &remaining[count..];
            Some(async move {
                match (second, third) {
                    (Some(second), Some(third)) => {
                        read_snapshot_consecutive(transaction, &[first, second, third])
                            .await
                            .map(|values| (values, 3))
                    }
                    (Some(second), None) => {
                        read_snapshot_consecutive(transaction, &[first, second])
                            .await
                            .map(|values| (values, 2))
                    }
                    _ => {
                        let value = transaction
                            .get(first, true)
                            .await
                            .map_err(map_operation_error)?;
                        Ok(([value.map(Bytes::from_owner), None, None], 1))
                    }
                }
            })
        });
        for (part, count) in try_join_all(reads).await? {
            values.extend(part.into_iter().take(count));
        }
    }
    Ok(values)
}

/// Only combine equal-length keys with consecutive final bytes. Extensions of
/// an earlier key can still intervene; the range reader handles that boundedly.
fn consecutive_keys(first: &[u8], second: &[u8]) -> bool {
    let (Some((&left, left_prefix)), Some((&right, right_prefix))) =
        (first.split_last(), second.split_last())
    else {
        return false;
    };
    second.len() < FDB_MAX_KEY_BYTES
        && left.checked_add(1) == Some(right)
        && left_prefix == right_prefix
}

/// Keeps a native range result alive without copying its value bytes.
struct RangeValue(foundationdb::future::FdbValue);

impl AsRef<[u8]> for RangeValue {
    fn as_ref(&self) -> &[u8] {
        self.0.value()
    }
}

/// Reads two or three consecutive equal-length snapshot keys (such as `Record`,
/// `Location`, and `Payload`) with one native range request in the common case.
///
/// Fetches at most `keys.len()` rows, ignores intervening keys, and point-reads
/// any missing targets if the page is incomplete. Never adds range conflicts to
/// a write read.
async fn read_snapshot_consecutive(
    transaction: &Transaction,
    keys: &[&[u8]],
) -> Result<[Option<Bytes>; 3]> {
    debug_assert!(matches!(keys.len(), 2 | 3));
    let first = keys[0];
    let last = keys[keys.len() - 1];
    let mut end = Vec::with_capacity(last.len() + 1);
    end.extend_from_slice(last);
    end.push(0);
    let options = RangeOption {
        limit: Some(keys.len()),
        mode: StreamingMode::WantAll,
        ..RangeOption::from(first..end.as_slice())
    };
    let rows = transaction
        .get_range(&options, 1, true)
        .await
        .map_err(map_operation_error)?;
    let more = rows.more();
    let mut values: [Option<Bytes>; 3] = [None, None, None];
    for row in rows {
        let Some(slot) = keys.iter().position(|&key| row.key() == key) else {
            continue;
        };
        values[slot] = Some(Bytes::from_owner(RangeValue(row)));
    }
    if more {
        let missing: Vec<usize> = (0..keys.len())
            .filter(|&index| values[index].is_none())
            .collect();
        let reads = missing
            .iter()
            .map(|&index| transaction.get(keys[index], true));
        let found = try_join_all(reads).await.map_err(map_operation_error)?;
        for (index, value) in missing.into_iter().zip(found) {
            values[index] = value.map(Bytes::from_owner);
        }
    }
    Ok(values)
}

fn scan_range_option<'a>(
    prefix: &PhysicalPrefix,
    start: &'a [u8],
    end: &'a [u8],
    limits: ScanLimits,
) -> RangeOption<'a> {
    let byte_limit = limits.byte_limit.min(MAX_SCAN_PAGE_BYTES);
    // FoundationDB's C API narrows `limit` and `target_bytes` to `c_int` (`i32`);
    // clamp both to positive `i32` bounds and cap `target_bytes` so wide scans
    // with long namespace prefixes never ask for ~1 GiB in one range request.
    let item_limit = limits.item_limit.saturating_add(1).min(i32::MAX as usize);
    let candidate_items = item_limit.min(byte_limit.saturating_add(1));
    let target_bytes = prefix
        .len()
        .saturating_mul(candidate_items)
        .saturating_add(byte_limit)
        .min(MAX_SCAN_TARGET_BYTES)
        .min(i32::MAX as usize);
    RangeOption {
        limit: Some(item_limit),
        target_bytes,
        mode: StreamingMode::WantAll,
        ..RangeOption::from(start..end)
    }
}

async fn scan(
    transaction: &Transaction,
    prefix: &PhysicalPrefix,
    range: &KeyRange,
    limits: ScanLimits,
) -> Result<ScanPage> {
    let byte_limit = limits.byte_limit.min(MAX_SCAN_PAGE_BYTES);
    let mut page = ScanPageBuilder::new(ScanLimits {
        byte_limit,
        ..limits
    })?;
    if range.is_empty() {
        return Ok(page.terminal());
    }
    let start = prefix.encode_key(range.start())?;
    let end = prefix.encode_key(range.end())?;

    let options = scan_range_option(prefix, start.as_ref(), end.as_ref(), limits);
    let mut batches = transaction.get_ranges(options, true);

    while let Some(batch) = batches.try_next().await.map_err(map_operation_error)? {
        for row in batch {
            // Pack short logical keys into one contiguous `BytesMut` slab per
            // page so cached keys never pin the native range buffer, while
            // transferring values zero-copy via `Bytes::from_owner`.
            if !page.try_push_key_slice_from(
                row,
                |row| prefix.decode_key(row.key()),
                |row| row.value().len(),
                |row| Bytes::from_owner(RangeValue(row)),
            )? {
                return page.continued(prefix.max_logical_key_bytes());
            }
        }
    }
    Ok(page.terminal())
}

/// Serves every range as one snapshot range read, bounding the fan-out per
/// chunk, keeping the per-range paging rules of `scan` and the input order.
async fn batch_scan(
    transaction: &Transaction,
    prefix: &PhysicalPrefix,
    ranges: &[KeyRange],
    limits: ScanLimits,
) -> Result<Vec<ScanPage>> {
    limits.validate()?;
    let mut pages = Vec::with_capacity(ranges.len());
    for ranges in ranges.chunks(MAX_CONCURRENT_READS) {
        let scans = ranges
            .iter()
            .map(|range| scan(transaction, prefix, range, limits));
        pages.extend(try_join_all(scans).await?);
    }
    Ok(pages)
}

/// Dispatches snapshot point reads and range scans concurrently on one
/// transaction in a single network round trip while keeping combined in-flight
/// native futures within [`MAX_CONCURRENT_READS`].
async fn batch_get_and_scan(
    transaction: &Transaction,
    prefix: &PhysicalPrefix,
    keys: Vec<Bytes>,
    ranges: &[KeyRange],
    limits: ScanLimits,
) -> Result<(Vec<Option<Bytes>>, Vec<ScanPage>)> {
    limits.validate()?;
    for key in &keys {
        prefix.check_key_len(key)?;
    }
    if keys.is_empty() {
        let pages = batch_scan(transaction, prefix, ranges, limits).await?;
        return Ok((Vec::new(), pages));
    }
    if ranges.is_empty() {
        let values = batch_get(transaction, prefix, keys).await?;
        return Ok((values, Vec::new()));
    }
    if keys.len().saturating_add(ranges.len()) <= MAX_CONCURRENT_READS {
        return try_join(
            batch_get(transaction, prefix, keys),
            batch_scan(transaction, prefix, ranges, limits),
        )
        .await;
    }
    let half = MAX_CONCURRENT_READS / 2;
    let mut values = Vec::with_capacity(keys.len());
    let mut pages = Vec::with_capacity(ranges.len());
    let mut key_iter = keys.into_iter();
    let mut range_offset = 0;
    while key_iter.len() > 0 || range_offset < ranges.len() {
        let key_chunk: Vec<Bytes> = key_iter.by_ref().take(half).collect();
        let range_end = range_offset.saturating_add(half).min(ranges.len());
        let range_chunk = &ranges[range_offset..range_end];
        range_offset = range_end;
        let (chunk_values, chunk_pages) = try_join(
            batch_get(transaction, prefix, key_chunk),
            batch_scan(transaction, prefix, range_chunk, limits),
        )
        .await?;
        values.extend(chunk_values);
        pages.extend(chunk_pages);
    }
    Ok((values, pages))
}

fn map_operation_error(error: FdbError) -> Error {
    let kind = if error.code() != FDB_TRANSACTION_TOO_OLD && error.is_retryable_not_committed() {
        ErrorKind::RetryableAbort
    } else {
        map_non_commit_error_kind(error.code())
    };
    Error::with_source(kind, error)
}

fn map_commit_error(error: FdbError) -> Error {
    let kind = if error.is_maybe_committed() {
        ErrorKind::CommitOutcomeUnknown
    } else if error.code() != FDB_TRANSACTION_TOO_OLD && error.is_retryable_not_committed() {
        ErrorKind::RetryableAbort
    } else {
        map_non_commit_error_kind(error.code())
    };
    Error::with_source(kind, error)
}

fn map_non_commit_error_kind(code: i32) -> ErrorKind {
    match code {
        FDB_TRANSACTION_TOO_LARGE => ErrorKind::TransactionTooLarge,
        FDB_KEY_TOO_LARGE | FDB_VALUE_TOO_LARGE => ErrorKind::LimitExceeded,
        _ => ErrorKind::Backend,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn physical_prefix_is_length_delimited_and_order_preserving() {
        let a = fdb_prefix(&BackendNamespace::new("a").expect("namespace"));
        let aa = fdb_prefix(&BackendNamespace::new("aa").expect("namespace"));

        assert_ne!(a.as_bytes(), aa.as_bytes());
        assert_eq!(a.as_bytes(), b"\0ktann\x01a");
        assert!(a.encode_key(b"left").expect("key") < a.encode_key(b"right").expect("key"));
        assert!(
            !aa.encode_key(b"key")
                .expect("key")
                .starts_with(a.as_bytes())
        );
    }

    #[test]
    fn logical_key_limit_accounts_for_the_physical_prefix() {
        let prefix = fdb_prefix(&BackendNamespace::new("scope").expect("namespace"));
        let maximum = vec![0; prefix.max_logical_key_bytes()];
        assert_eq!(
            prefix.encode_key(&maximum).expect("maximum").len(),
            FDB_MAX_KEY_BYTES
        );
        assert_eq!(
            prefix
                .encode_key(&[maximum, vec![0]].concat())
                .expect_err("oversized")
                .kind(),
            ErrorKind::LimitExceeded,
        );
    }

    #[test]
    fn fdb_errors_map_to_stable_backend_categories() {
        assert_eq!(
            map_operation_error(FdbError::from_code(FDB_KEY_TOO_LARGE)).kind(),
            ErrorKind::LimitExceeded,
        );
        assert_eq!(
            map_operation_error(FdbError::from_code(FDB_TRANSACTION_TOO_LARGE)).kind(),
            ErrorKind::TransactionTooLarge,
        );
        assert_eq!(
            map_operation_error(FdbError::from_code(1009)).kind(),
            ErrorKind::RetryableAbort,
        );
        assert_eq!(
            map_operation_error(FdbError::from_code(FDB_TRANSACTION_TOO_OLD)).kind(),
            ErrorKind::Backend,
        );
        assert_eq!(
            map_commit_error(FdbError::from_code(1020)).kind(),
            ErrorKind::RetryableAbort,
        );
        assert_eq!(
            map_commit_error(FdbError::from_code(1021)).kind(),
            ErrorKind::CommitOutcomeUnknown,
        );
        assert_eq!(
            map_commit_error(FdbError::from_code(FDB_TRANSACTION_TOO_OLD)).kind(),
            ErrorKind::Backend,
        );
    }

    #[test]
    fn scan_range_option_clamps_c_int_limit_and_target_bytes() {
        let max_namespace = "n".repeat(255);
        let prefix = fdb_prefix(&BackendNamespace::new(max_namespace).expect("max namespace"));
        let start = prefix.encode_key(b"a").expect("start");
        let end = prefix.encode_key(b"z").expect("end");

        let huge = scan_range_option(
            &prefix,
            &start,
            &end,
            ScanLimits {
                item_limit: usize::MAX,
                byte_limit: usize::MAX,
            },
        );
        assert_eq!(huge.limit, Some(i32::MAX as usize));
        assert!(i32::try_from(huge.limit.unwrap()).is_ok_and(|n| n > 0));
        assert_eq!(huge.target_bytes, MAX_SCAN_TARGET_BYTES);
        assert!(i32::try_from(huge.target_bytes).is_ok_and(|n| n > 0));

        let at_i32_max = scan_range_option(
            &prefix,
            &start,
            &end,
            ScanLimits {
                item_limit: i32::MAX as usize,
                byte_limit: MAX_SCAN_PAGE_BYTES,
            },
        );
        assert_eq!(at_i32_max.limit, Some(i32::MAX as usize));
        assert_eq!(at_i32_max.target_bytes, MAX_SCAN_TARGET_BYTES);

        let small = scan_range_option(
            &prefix,
            &start,
            &end,
            ScanLimits {
                item_limit: 10,
                byte_limit: 1_024,
            },
        );
        assert_eq!(small.limit, Some(11));
        assert_eq!(small.target_bytes, prefix.len() * 11 + 1_024);
    }

    #[test]
    fn encode_keys_slab_packs_physical_keys_contiguously_and_checks_limits() {
        let prefix = fdb_prefix(&BackendNamespace::new("slab").expect("namespace"));
        let logical = vec![
            Bytes::from_static(b"k/0"),
            Bytes::from_static(b"k/1"),
            Bytes::from_static(b"long-key-entry"),
        ];
        let mut slab = BytesMut::new();
        let mut spans = Vec::new();
        prefix
            .encode_keys_slab(&logical, &mut slab, &mut spans)
            .expect("slab encode");
        assert_eq!(spans.len(), logical.len());
        let mut offset = 0;
        for (key, &(start, end)) in logical.iter().zip(&spans) {
            assert_eq!(start, offset);
            assert_eq!(&slab[start..end], prefix.encode_key(key).unwrap().as_ref());
            offset = end;
        }
        assert_eq!(offset, slab.len());

        let oversized = vec![
            Bytes::from_static(b"ok"),
            Bytes::from(vec![0; prefix.max_logical_key_bytes() + 1]),
        ];
        assert_eq!(
            prefix
                .encode_keys_slab(&oversized, &mut slab, &mut spans)
                .expect_err("oversized")
                .kind(),
            ErrorKind::LimitExceeded,
        );
    }

    #[test]
    fn foundationdb_config_defaults_grv_cache_off() {
        let default = FoundationDbConfig::default();
        assert!(!default.use_grv_cache());
        assert!(default.with_use_grv_cache(true).use_grv_cache());
    }

    #[test]
    fn consecutive_keys_detects_three_key_record_groups_and_rejects_overflow() {
        assert!(consecutive_keys(b"rec\x00", b"rec\x01"));
        assert!(consecutive_keys(b"rec\x01", b"rec\x02"));
        assert!(!consecutive_keys(b"rec\x00", b"rec\x02"));
        assert!(!consecutive_keys(b"rec\xff", b"rec\x00"));
        assert!(!consecutive_keys(b"a\x00", b"b\x01"));
    }
}
