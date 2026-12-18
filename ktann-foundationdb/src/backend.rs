//! FoundationDB mapping for KTANN's backend-neutral transactional KV seam.
//!
//! Each adapter instance isolates one [`BackendNamespace`] under the physical
//! prefix `00 "ktann" <len: u8> <namespace> <logical-key>`, subtracting the
//! prefix from FoundationDB's 10,000-byte physical key limit and enforcing
//! 100,000-byte values plus transactional range clear.
//!
//! [`FoundationDbReadTxn`] disables native read-your-writes bookkeeping while
//! retaining its pinned snapshot, and may coalesce adjacent equal-length
//! `batch_get` keys (such as `Record` and `Location`) into one bounded range
//! read. [`FoundationDbWriteTxn`] retains read-your-writes, reads at the
//! snapshot, establishes conflicts only through explicit read-conflict
//! ranges ([`WriteTxn::protect`] and [`WriteTxn::protect_range`]), collapses
//! each [`WriteTxn::put_sorted_run`]
//! into one covering write-conflict range `[first, keyAfter(last))`, applies
//! adds with the native `ADD` atomic operation, and surfaces native error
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
    PreparedMutation, ReadOps, ReadTxn, ScanLimits, ScanPage, ScanPageBuilder, WriteTxn,
};
use ktann::storage::keys::KeyRange;

use crate::observe;

pub use ktann::storage::backend::BackendNamespace;

const FDB_MAX_KEY_BYTES: usize = 10_000;
const FDB_MAX_VALUE_BYTES: usize = 100_000;
const DEFAULT_MAX_MUTATIONS: usize = 10_000;
const DEFAULT_MAX_MUTATION_BYTES: usize = 9_000_000;
const MAX_SCAN_PAGE_BYTES: usize = 4 << 20;
const MAX_CONCURRENT_READS: usize = 1_024;
const PHYSICAL_PREFIX_HEADER: &[u8] = b"\0ktann";

const FDB_TRANSACTION_TOO_OLD: i32 = 1007;
const FDB_TRANSACTION_TOO_LARGE: i32 = 2101;
const FDB_KEY_TOO_LARGE: i32 = 2102;
const FDB_VALUE_TOO_LARGE: i32 = 2103;

/// Maps logical keys into one physical namespace and accounts for the prefix in key-size limits.
#[derive(Debug)]
struct PhysicalPrefix {
    bytes: Bytes,
}

impl PhysicalPrefix {
    fn new(namespace: &BackendNamespace) -> Self {
        let namespace = namespace.as_bytes();
        let mut bytes = Vec::with_capacity(PHYSICAL_PREFIX_HEADER.len() + 1 + namespace.len());
        bytes.extend_from_slice(PHYSICAL_PREFIX_HEADER);
        bytes.push(namespace.len() as u8);
        bytes.extend_from_slice(namespace);
        Self {
            bytes: Bytes::from(bytes),
        }
    }

    fn max_logical_key_bytes(&self) -> usize {
        FDB_MAX_KEY_BYTES - self.bytes.len()
    }

    fn admission_budget(&self) -> AdmissionBudget {
        AdmissionBudget {
            max_mutations: DEFAULT_MAX_MUTATIONS,
            max_mutation_bytes: DEFAULT_MAX_MUTATION_BYTES,
            mutation_key_overhead_bytes: self.bytes.len(),
        }
    }

    fn encode_key(&self, logical_key: &[u8]) -> Result<Bytes> {
        if logical_key.len() > self.max_logical_key_bytes() {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        let mut physical_key = Vec::with_capacity(self.bytes.len() + logical_key.len());
        physical_key.extend_from_slice(&self.bytes);
        physical_key.extend_from_slice(logical_key);
        Ok(Bytes::from(physical_key))
    }

    /// Packs a batch of logical keys into one contiguous physical-key `BytesMut`
    /// slab, validating every key against the logical key ceiling before
    /// reserving or writing bytes.
    fn encode_keys_slab(
        &self,
        logical_keys: &[Bytes],
        slab: &mut BytesMut,
        spans: &mut Vec<(usize, usize)>,
    ) -> Result<()> {
        slab.clear();
        spans.clear();
        let max_len = self.max_logical_key_bytes();
        let mut total_bytes = 0_usize;
        for key in logical_keys {
            if key.len() > max_len {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            total_bytes = total_bytes
                .checked_add(self.bytes.len() + key.len())
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
        slab.reserve(total_bytes);
        for key in logical_keys {
            let start = slab.len();
            slab.extend_from_slice(&self.bytes);
            slab.extend_from_slice(key);
            spans.push((start, slab.len()));
        }
        Ok(())
    }

    fn decode_key<'a>(&self, physical_key: &'a [u8]) -> Result<&'a [u8]> {
        physical_key
            .strip_prefix(self.bytes.as_ref())
            .ok_or_else(|| Error::new(ErrorKind::Corruption))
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
}

impl FoundationDbBackend {
    /// Constructs an adapter over `database` and one Backend Namespace.
    ///
    /// FoundationDB's network must already be running and must outlive this
    /// adapter and all transactions opened from it.
    #[must_use]
    pub fn new(database: Database, namespace: BackendNamespace) -> Self {
        let prefix = PhysicalPrefix::new(&namespace);
        Self {
            database,
            namespace,
            prefix,
        }
    }

    /// Returns this adapter's Backend Namespace.
    #[must_use]
    pub fn namespace(&self) -> &BackendNamespace {
        &self.namespace
    }

    async fn begin_transaction(&self) -> Result<Transaction> {
        let transaction = self.database.create_trx().map_err(map_operation_error)?;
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
        self.prefix.admission_budget()
    }

    /// FoundationDB acknowledges a commit only once it is durable.
    async fn sync_commits(&self) -> Result<()> {
        Ok(())
    }

    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>> {
        Ok(None)
    }

    async fn begin_read(&self) -> Result<FoundationDbReadTxn<'_>> {
        let transaction = self.begin_transaction().await?;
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
        let transaction = self.begin_transaction().await?;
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
        self.size = self.size.with_charge(
            mutation_count,
            mutation_bytes,
            self.prefix.admission_budget(),
        )?;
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
        for key in keys {
            let begin = self.prefix.encode_key(key)?;
            let mut end = Vec::with_capacity(begin.len() + 1);
            end.extend_from_slice(&begin);
            end.push(0x00);
            self.transaction
                .add_conflict_range(&begin, &end, ConflictRangeType::Read)
                .map_err(map_operation_error)?;
        }
        Ok(())
    }

    /// Adds one native half-open read-conflict range `[encode(start), encode(end))`
    /// at the pinned read version.
    fn protect_range(&mut self, range: &KeyRange) -> Result<()> {
        if range.start() >= range.end() {
            return Ok(());
        }
        let start = self.prefix.encode_key(range.start())?;
        let end = self.prefix.encode_key(range.end())?;
        self.transaction
            .add_conflict_range(&start, &end, ConflictRangeType::Read)
            .map_err(map_operation_error)
    }

    async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
        let (prepared, size) = PreparedMutation::batch(
            mutations,
            self.size,
            self.prefix.admission_budget(),
            |mutation| self.prepare(mutation),
        )?;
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
    async fn put_sorted_run(&mut self, kvs: Vec<(Bytes, Bytes)>) -> Result<()> {
        let (Some((first, _)), Some((last, _))) = (kvs.first(), kvs.last()) else {
            return Ok(());
        };
        if !kvs.is_sorted_by(|left, right| left.0 < right.0) {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }

        let budget = self.prefix.admission_budget();
        let prefix = self.prefix.bytes.as_ref();
        let max_logical_key = self.prefix.max_logical_key_bytes();
        let mut size = self.size.with_charge(kvs.len(), 0, budget)?;
        let mut max_key_len = 0_usize;
        for (key, value) in &kvs {
            if key.len() > max_logical_key || value.len() > FDB_MAX_VALUE_BYTES {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            let charged = prefix
                .len()
                .checked_add(key.len())
                .and_then(|n| n.checked_add(value.len()))
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            size = size.with_charge(0, charged, budget)?;
            max_key_len = max_key_len.max(key.len());
        }

        // The physical prefix preserves key order, so `[encode(first), keyAfter(encode(last)))`
        // covers every key in `[first, last]` and nothing outside it.
        let mut phys_key = Vec::with_capacity(prefix.len() + max_key_len);
        phys_key.extend_from_slice(prefix);
        phys_key.extend_from_slice(first);
        let mut last_phys_end = Vec::with_capacity(prefix.len() + last.len() + 1);
        last_phys_end.extend_from_slice(prefix);
        last_phys_end.extend_from_slice(last);
        last_phys_end.push(0x00);

        self.transaction
            .add_conflict_range(&phys_key, &last_phys_end, ConflictRangeType::Write)
            .map_err(map_operation_error)?;

        for (key, value) in &kvs {
            phys_key.truncate(prefix.len());
            phys_key.extend_from_slice(key);
            self.transaction
                .set_option(TransactionOption::NextWriteNoWriteConflictRange)
                .map_err(map_operation_error)?;
            self.transaction.set(&phys_key, value);
        }
        self.size = size;
        Ok(())
    }

    async fn ingest_bulk_run(&mut self, run: &NoBulkRun) -> Result<()> {
        match *run {}
    }

    async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        if range.start() >= range.end() {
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
            let count = if second.is_some() { 2 } else { 1 };
            remaining = &remaining[count..];
            Some(async move {
                if let Some(second) = second {
                    read_snapshot_pair(transaction, first, second)
                        .await
                        .map(|values| (values, 2))
                } else {
                    let value = transaction
                        .get(first, true)
                        .await
                        .map_err(map_operation_error)?;
                    Ok(([value.map(Bytes::from_owner), None], 1))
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
/// the first key can still intervene; the pair reader handles that boundedly.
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

/// Reads two nearby snapshot keys with one native request in the common case.
/// Fetch at most two rows, ignore intervening keys, and point-read any missing
/// targets if the page is incomplete. Never add range conflicts to a write read.
async fn read_snapshot_pair(
    transaction: &Transaction,
    first: &[u8],
    second: &[u8],
) -> Result<[Option<Bytes>; 2]> {
    let mut end = second.to_vec();
    end.push(0);
    let options = RangeOption {
        limit: Some(2),
        mode: StreamingMode::WantAll,
        ..RangeOption::from(first..end.as_slice())
    };
    let rows = transaction
        .get_range(&options, 1, true)
        .await
        .map_err(map_operation_error)?;
    let more = rows.more();
    let mut values = [None, None];
    for row in rows {
        let slot = if row.key() == first {
            &mut values[0]
        } else if row.key() == second {
            &mut values[1]
        } else {
            continue;
        };
        *slot = Some(Bytes::from_owner(RangeValue(row)));
    }
    if more {
        let keys = [first, second];
        let missing: Vec<_> = (0..2).filter(|&index| values[index].is_none()).collect();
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
    if range.start() >= range.end() {
        return Ok(page.terminal());
    }
    let start = prefix.encode_key(range.start())?;
    let end = prefix.encode_key(range.end())?;

    let candidate_items = limits
        .item_limit
        .saturating_add(1)
        .min(byte_limit.saturating_add(1));
    let target_bytes = prefix
        .bytes
        .len()
        .saturating_mul(candidate_items)
        .saturating_add(byte_limit);
    let options = RangeOption {
        limit: Some(limits.item_limit.saturating_add(1)),
        target_bytes,
        mode: StreamingMode::WantAll,
        ..RangeOption::from(start.as_ref()..end.as_ref())
    };
    let mut batches = transaction.get_ranges(options, true);

    while let Some(batch) = batches.try_next().await.map_err(map_operation_error)? {
        for row in batch {
            // Detach the short logical key so long-lived keys (such as cached
            // Tree Keys) never pin the native range buffer, while transferring
            // the value zero-copy via `Bytes::from_owner`.
            let logical_key = Bytes::copy_from_slice(prefix.decode_key(row.key())?);
            if !page.try_push(logical_key, Bytes::from_owner(RangeValue(row)))? {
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
    } else if error.is_retryable_not_committed() {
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
        let a = PhysicalPrefix::new(&BackendNamespace::new("a").expect("namespace"));
        let aa = PhysicalPrefix::new(&BackendNamespace::new("aa").expect("namespace"));

        assert_ne!(a.bytes, aa.bytes);
        assert_eq!(a.bytes.as_ref(), b"\0ktann\x01a");
        assert!(a.encode_key(b"left").expect("key") < a.encode_key(b"right").expect("key"));
        assert!(!aa.encode_key(b"key").expect("key").starts_with(&a.bytes));
    }

    #[test]
    fn logical_key_limit_accounts_for_the_physical_prefix() {
        let prefix = PhysicalPrefix::new(&BackendNamespace::new("scope").expect("namespace"));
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
    }

    #[test]
    fn encode_keys_slab_packs_physical_keys_contiguously_and_checks_limits() {
        let prefix = PhysicalPrefix::new(&BackendNamespace::new("slab").expect("namespace"));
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
}
