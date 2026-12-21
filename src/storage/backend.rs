//! Backend-neutral transactional key-value contract.
//!
//! This module is the seam between KTANN's logical storage and any concrete
//! transactional KV backend. It owns no persistent bytes: keys and values are
//! opaque [`bytes::Bytes`], and every adapter prepends its own bounded
//! physical prefix where needed. Concrete backends live in `ktann-foundationdb`,
//! `ktann-rocksdb`, and `ktann-memory`; Memory's optional `test-support` feature
//! provides deterministic fault injection for tests of this same contract.
//!
//! # Snapshot and transaction semantics
//!
//! A [`Backend`] opens a [`ReadTxn`] over one consistent snapshot or a
//! [`WriteTxn`] that additionally sees its own uncommitted writes
//! (read-your-writes) and commits them atomically.
//!
//! Conflicts come only from a write transaction's *protected keys* and
//! *protected ranges*: a commit fails with `ErrorKind::RetryableAbort`
//! exactly when another transaction committed a write (put, delete, add,
//! sorted run, or range clear) to a protected key or overlapping a protected
//! range after this transaction's snapshot. [`WriteTxn::protect`] marks point
//! keys without reading them, [`WriteTxn::protect_range`] marks a half-open
//! `[start, end)` range without reading it, and [`WriteTxn::get_for_update`] /
//! [`WriteTxn::batch_get_for_update`] read and protect point keys. Writes
//! themselves never establish conflicts: two transactions that write the same
//! key without protecting it both commit, the later commit's put or delete
//! winning and adds accumulating. [`Mutation::Add`] is therefore the
//! commutative update for counters shared by concurrent writers. Unprotected
//! scans establish no conflicts; [`WriteTxn::put_sorted_run`] may widen a
//! run's write evidence to its covering key range.
//!
//! A [`WriteTxn`]'s `commit` reports one of three distinguishable outcomes:
//! definite success (`Ok`), definite failure (`ErrorKind::RetryableAbort`),
//! or an unknown outcome (`ErrorKind::CommitOutcomeUnknown`). `rollback`
//! abandons the transaction without persisting any write. Dropping a
//! transaction before commit is equivalent to rollback.
//!
//! # Static dispatch and borrowing
//!
//! [`Backend`] uses generic associated transaction types so that a transaction
//! handle can borrow its backend ([`ReadTxn<'backend>`](ReadTxn) and
//! [`WriteTxn<'backend>`](WriteTxn)), matching native drivers whose
//! transaction lifetime is tied to their database. Trait methods return stable
//! `impl Future + Send` futures directly — no `async_trait`, boxed futures,
//! trait objects, closed enum, or lifetime-erasing `unsafe`. Transaction types
//! are required to be `Send` but deliberately not required to be `Sync`; a
//! backend may hold thread-affine or cell-like state.
//!
//! Every operation takes `&mut self`, serializing access within one
//! transaction; deliberate parallelism is expressed only through the batch
//! primitives ([`ReadOps::batch_get`], [`ReadOps::batch_scan`],
//! [`ReadOps::batch_get_and_scan`], and [`WriteTxn::batch_mutate`]).

use std::fmt;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytes::{Buf, Bytes, BytesMut};
use metrics::{Key, Label, Metadata};

use crate::api::{Error, ErrorKind, Result};
use crate::storage::keys::{self, KeyRange};

mod conflict_history;

pub use conflict_history::{
    ConflictHistory, coalesce_range, ranges_cover_any, ranges_overlap_any, sorted_ranges_contain,
};

/// The maximum length of a [`BackendNamespace`] in bytes.
const MAX_BACKEND_NAMESPACE_BYTES: usize = u8::MAX as usize;

/// A caller-selected storage scope for KTANN Logical Indexes.
///
/// Within a Backend Namespace, Index Names are unique and Logical Index IDs
/// are allocated. Namespace bytes are opaque and may be empty. Every adapter
/// length-delimits them in its physical key prefix, so distinct values always
/// select disjoint key ranges. `Debug` redacts the bytes because callers may
/// treat them as sensitive deployment metadata.
#[derive(Clone, Eq, PartialEq)]
pub struct BackendNamespace(Bytes);

impl BackendNamespace {
    /// Constructs a Backend Namespace from at most 255 opaque bytes.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when the namespace is longer
    /// than 255 bytes.
    pub fn new(bytes: impl AsRef<[u8]>) -> Result<Self> {
        let bytes = bytes.as_ref();
        if bytes.len() > MAX_BACKEND_NAMESPACE_BYTES {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        Ok(Self(Bytes::copy_from_slice(bytes)))
    }

    /// Returns the opaque namespace bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }
}

impl fmt::Debug for BackendNamespace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("BackendNamespace([REDACTED])")
    }
}

/// Stable physical ceilings that a backend declares as storage-engine facts.
///
/// These are the backend's hard limits on encoded keys and values. They are
/// distinct from the conservative [`AdmissionBudget`]: exceeding a hard limit
/// is a native rejection, while the budget bounds KTANN's own work early.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HardLimits {
    /// The maximum encoded key length in bytes.
    pub max_key_bytes: usize,
    /// The maximum value length in bytes.
    pub max_value_bytes: usize,
}

/// A conservative adapter admission budget used to bound KTANN work early.
///
/// This is policy, not a storage-engine fact: staying below the budget does not
/// prove that a backend's native affected-data accounting will accept a
/// transaction. It bounds the mutations one transaction may attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AdmissionBudget {
    /// The maximum number of mutations in one transaction.
    pub max_mutations: usize,
    /// The maximum total physical key plus value bytes mutated in one
    /// transaction.
    pub max_mutation_bytes: usize,
    /// Adapter-specific physical bytes added to every logical mutation key.
    pub mutation_key_overhead_bytes: usize,
}

/// Exact mutation work charged to one backend transaction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TransactionSize {
    pub(super) mutations: usize,
    pub(super) bytes: usize,
}

impl TransactionSize {
    /// Returns the number of mutations, counting a range clear as one.
    #[must_use]
    pub const fn mutations(self) -> usize {
        self.mutations
    }

    /// Returns the charged bytes, including both endpoints of a range clear.
    #[must_use]
    pub const fn bytes(self) -> usize {
        self.bytes
    }

    /// Computes the size after adding mutations, rejecting overflow or a budget
    /// excess before the caller stages the writes. Adapters supply physical
    /// bytes, including any namespace prefix already encoded in their keys.
    pub fn with_charge(
        self,
        mutations: usize,
        bytes: usize,
        budget: AdmissionBudget,
    ) -> Result<Self> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let next = Self {
            mutations: self.mutations.checked_add(mutations).ok_or_else(limit)?,
            bytes: self.bytes.checked_add(bytes).ok_or_else(limit)?,
        };
        next.check_budget(budget)?;
        Ok(next)
    }

    pub(super) fn check_budget(self, budget: AdmissionBudget) -> Result<()> {
        if self.mutations > budget.max_mutations || self.bytes > budget.max_mutation_bytes {
            Err(Error::new(ErrorKind::LimitExceeded))
        } else {
            Ok(())
        }
    }
}

/// The adapter-side right to cross an irreversible commit point.
///
/// A backend adapter must consume this handle with [`CommitStart::begin`]
/// after all cancellation-safe admission waits and immediately before starting
/// its native commit. This lets Runtime cancellation race atomically with the
/// real backend commit point instead of an earlier caller-side approximation.
#[derive(Debug)]
pub struct CommitStart {
    claim: Option<Arc<AtomicBool>>,
}

impl CommitStart {
    pub(crate) fn uncontrolled() -> Self {
        Self { claim: None }
    }

    /// Claims commit ownership immediately before native commit begins.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::Cancelled`] when pre-commit cancellation won the
    /// race. After this succeeds, the adapter must start native commit without
    /// another cancellation-safe wait.
    pub fn begin(self) -> Result<()> {
        let Some(claim) = self.claim else {
            return Ok(());
        };
        claim
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| Error::new(ErrorKind::Cancelled))
    }
}

/// The Runtime-side right to cancel before native commit starts.
#[derive(Debug)]
pub(crate) struct CommitCancellation {
    claim: Arc<AtomicBool>,
}

impl CommitCancellation {
    pub(crate) fn pair() -> (Self, CommitStart) {
        let claim = Arc::new(AtomicBool::new(false));
        (
            Self {
                claim: Arc::clone(&claim),
            },
            CommitStart { claim: Some(claim) },
        )
    }

    pub(crate) fn cancel(&self) -> bool {
        self.claim
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }
}

/// Scheduling priority hint for a backend transaction.
///
/// Distributed backends such as FoundationDB map [`Background`](Self::Background)
/// to lower-priority cluster traffic (`PriorityBatch`) so Bulk Build and
/// asynchronous Structure Maintenance do not starve foreground reads and
/// mutations under cluster load.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TxnPriority {
    /// Foreground user-facing operations (the default).
    #[default]
    Normal,
    /// Background Bulk Build and Structure Maintenance operations.
    Background,
}

/// Write staging mode hint for a write transaction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum WriteMode {
    /// Standard read-your-writes transaction (the default).
    #[default]
    Standard,
    /// Write-only bulk emission after initial fence reads.
    ///
    /// Callers must not read keys written by the same transaction after staging
    /// mutations. Distributed backends such as FoundationDB map this to
    /// `ReadYourWritesDisable` to avoid client-side write-map bookkeeping, and
    /// RocksDB skips `BTreeMap` staging for `put_sorted_run` chunks.
    BlindBulk,
}

/// Explicit bounds on one forward scan page.
///
/// Both limits must be non-zero; [`ReadOps::scan`] rejects a zero limit before
/// doing any work.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScanLimits {
    /// The maximum number of items returned by one page.
    pub item_limit: usize,
    /// The maximum total page bytes (encoded key length plus value length).
    pub byte_limit: usize,
}

impl ScanLimits {
    /// Rejects zero limits, including for an empty range or batch.
    pub fn validate(self) -> Result<()> {
        if self.item_limit == 0 || self.byte_limit == 0 {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        Ok(())
    }
}

/// One item pending materialization from a [`ScanPageBuilder`]'s byte slab.
enum SlabEntry {
    /// Both key and value bytes live consecutively in the page slab.
    KeyAndValue(usize, usize),
    /// Only the key bytes live in the page slab; the value is already owned.
    KeyOnly(usize, Bytes),
    /// Owned item appended after slab entries, preserving caller order.
    Owned(ScanItem),
}

/// Accumulates one adapter scan page, counting logical key and value bytes.
///
/// The adapter supplies ordered items and retains control of range iteration.
/// Borrowed slices pushed via [`try_push_slice`](Self::try_push_slice) or
/// [`try_push_key_slice_from`](Self::try_push_key_slice_from) are packed into
/// one contiguous [`BytesMut`] slab per page and split zero-copy on finish,
/// avoiding per-item heap allocations while enforcing the scan limits once.
pub struct ScanPageBuilder {
    limits: ScanLimits,
    bytes: usize,
    items: Vec<ScanItem>,
    slab: BytesMut,
    pending: Vec<SlabEntry>,
}

impl ScanPageBuilder {
    /// Starts a page using the adapter's effective limits.
    pub fn new(limits: ScanLimits) -> Result<Self> {
        limits.validate()?;
        Ok(Self {
            limits,
            bytes: 0,
            items: Vec::new(),
            slab: BytesMut::new(),
            pending: Vec::new(),
        })
    }

    /// Pre-reserves space for `additional` items.
    pub fn reserve(&mut self, additional: usize) {
        self.items.reserve(additional);
    }

    /// Total logical key plus value bytes admitted into this page so far.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Checks item and byte limits for an incoming item and advances `bytes`
    /// when admitted. An oversized first item is admitted so scans always advance.
    fn admit(&mut self, key_len: usize, value_len: usize) -> Result<bool> {
        let count = self.items.len() + self.pending.len();
        if count >= self.limits.item_limit {
            return Ok(false);
        }
        let bytes = self
            .bytes
            .checked_add(key_len)
            .and_then(|n| n.checked_add(value_len))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        if count > 0 && bytes > self.limits.byte_limit {
            return Ok(false);
        }
        self.bytes = bytes;
        Ok(true)
    }

    /// Returns false when this item proves another page is needed. An oversized
    /// first item is admitted so the scan always advances. Borrowed bytes are
    /// copied only after admission, and owned [`Bytes`] can transfer directly.
    pub fn try_push(&mut self, mut key: impl Buf, mut value: impl Buf) -> Result<bool> {
        let key_len = key.remaining();
        let value_len = value.remaining();
        if !self.admit(key_len, value_len)? {
            return Ok(false);
        }
        let item = ScanItem {
            key: key.copy_to_bytes(key_len),
            value: value.copy_to_bytes(value_len),
        };
        if self.pending.is_empty() {
            self.items.push(item);
        } else {
            self.pending.push(SlabEntry::Owned(item));
        }
        Ok(true)
    }

    /// Admits one borrowed `(key, value)` pair and packs both slices into this
    /// page's contiguous byte slab, returning `false` when the page limits
    /// leave the item for the next page.
    pub fn try_push_slice(&mut self, key: &[u8], value: &[u8]) -> Result<bool> {
        if !self.admit(key.len(), value.len())? {
            return Ok(false);
        }
        self.slab.reserve(key.len() + value.len());
        self.slab.extend_from_slice(key);
        self.slab.extend_from_slice(value);
        self.pending
            .push(SlabEntry::KeyAndValue(key.len(), value.len()));
        Ok(true)
    }

    /// Admits one item whose borrowed key slice is packed into this page's
    /// contiguous key slab while its value transfers zero-copy from `item`.
    ///
    /// Copies the key into the slab before invoking `into_value`, so `key` may
    /// borrow directly from `item` and `into_value` may then consume `item`
    /// without copying value bytes. `into_value` is not called when `key` fails
    /// or when the page limits reject the item.
    pub fn try_push_key_slice_from<T>(
        &mut self,
        item: T,
        key: impl FnOnce(&T) -> Result<&[u8]>,
        value_len: impl FnOnce(&T) -> usize,
        into_value: impl FnOnce(T) -> Bytes,
    ) -> Result<bool> {
        let key_len = {
            let key_bytes = key(&item)?;
            let vlen = value_len(&item);
            if !self.admit(key_bytes.len(), vlen)? {
                return Ok(false);
            }
            self.slab.reserve(key_bytes.len());
            self.slab.extend_from_slice(key_bytes);
            key_bytes.len()
        };
        let value = into_value(item);
        self.pending.push(SlabEntry::KeyOnly(key_len, value));
        Ok(true)
    }

    fn materialize(mut self) -> Vec<ScanItem> {
        if !self.pending.is_empty() {
            let mut frozen = self.slab.freeze();
            self.items.reserve(self.pending.len());
            for entry in self.pending {
                let item = match entry {
                    SlabEntry::KeyAndValue(key_len, value_len) => ScanItem {
                        key: frozen.split_to(key_len),
                        value: frozen.split_to(value_len),
                    },
                    SlabEntry::KeyOnly(key_len, value) => ScanItem {
                        key: frozen.split_to(key_len),
                        value,
                    },
                    SlabEntry::Owned(item) => item,
                };
                self.items.push(item);
            }
        }
        self.items
    }

    /// Finishes a nonempty page after lookahead finds another item. The
    /// continuation must fit the backend's logical key-length limit.
    pub fn continued(self, max_key_bytes: usize) -> Result<ScanPage> {
        let items = self.materialize();
        let last = items.last().ok_or_else(|| Error::new(ErrorKind::Backend))?;
        let next_start = Bytes::from(scan_successor(last.key(), max_key_bytes));
        Ok(ScanPage {
            items,
            next_start: Some(next_start),
        })
    }

    /// Finishes a page after the adapter exhausts its range.
    pub fn terminal(self) -> ScanPage {
        ScanPage {
            items: self.materialize(),
            next_start: None,
        }
    }
}

/// One ordered key/value item returned by a scan.
///
/// `Debug` is redacted because keys and values may carry sensitive bytes.
#[derive(Clone, Eq, PartialEq)]
pub struct ScanItem {
    key: Bytes,
    value: Bytes,
}

impl ScanItem {
    /// The item's key.
    #[must_use]
    pub fn key(&self) -> &Bytes {
        &self.key
    }

    /// The item's value.
    #[must_use]
    pub fn value(&self) -> &Bytes {
        &self.value
    }

    /// Consumes the item and returns its owned `(key, value)` pair without cloning.
    #[must_use]
    pub fn into_parts(self) -> (Bytes, Bytes) {
        (self.key, self.value)
    }
}

impl fmt::Debug for ScanItem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ScanItem")
            .field("key", &"[REDACTED]")
            .field("value", &"[REDACTED]")
            .finish()
    }
}

/// One bounded, strictly ordered page of scan results.
///
/// A page is either terminal (the requested range is exhausted) or
/// non-terminal (more keys follow). A non-terminal page is always non-empty,
/// and its [`next_start`](ScanPage::next_start) is the byte-lexicographic
/// successor of the page's last key — the smallest key strictly greater than
/// it — so a caller that resumes the scan at `next_start` encounters every
/// remaining key exactly once: no eligible key is skipped and no returned key
/// is duplicated. `Debug` is redacted because keys and values may carry
/// sensitive bytes.
#[derive(Clone, Eq, PartialEq)]
pub struct ScanPage {
    items: Vec<ScanItem>,
    next_start: Option<Bytes>,
}

impl ScanPage {
    /// The ordered page items.
    #[must_use]
    pub fn items(&self) -> &[ScanItem] {
        &self.items
    }

    /// The inclusive lower bound of the next page, or `None` when the range is
    /// exhausted.
    ///
    /// When present, this is the byte-lexicographic successor of the page's
    /// last key: the smallest key strictly greater than it within the backend's
    /// key-length limit. Resuming a scan of the same range at this bound
    /// therefore skips no eligible key and re-emits no returned key, independent
    /// of any backend.
    #[must_use]
    pub fn next_start(&self) -> Option<&Bytes> {
        self.next_start.as_ref()
    }

    /// Returns `true` when the page exhausts the requested range.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        self.next_start.is_none()
    }

    /// Consumes the page and returns its owned items and continuation without cloning.
    #[must_use]
    pub fn into_parts(self) -> (Vec<ScanItem>, Option<Bytes>) {
        (self.items, self.next_start)
    }

    /// Borrows every `(key, value)` pair as byte slices without cloning [`Bytes`].
    pub fn iter_slices(&self) -> impl ExactSizeIterator<Item = (&[u8], &[u8])> {
        self.items
            .iter()
            .map(|item| (item.key.as_ref(), item.value.as_ref()))
    }
}

impl fmt::Debug for ScanPage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ScanPage")
            .field("items", &self.items.len())
            .field(
                "next_start",
                &self.next_start.as_ref().map(|_| "[REDACTED]"),
            )
            .finish()
    }
}

/// The byte-lexicographic successor of `key` within a keyspace whose keys are
/// at most `max_key_bytes` long: the smallest key strictly greater than `key`.
///
/// This is the no-skip scan continuation. While `key` is shorter than the
/// ceiling it is `key` followed by a single `0x00` byte, so a key that extends
/// `key` (for example `"aa"` after `"a"`) is never skipped. At the ceiling no
/// key can extend `key`, so the prefix-end successor — increment the last
/// non-`0xFF` byte and truncate — is used instead and never exceeds the limit.
fn scan_successor(key: &[u8], max_key_bytes: usize) -> Vec<u8> {
    if key.len() < max_key_bytes {
        let mut successor = Vec::with_capacity(key.len() + 1);
        successor.extend_from_slice(key);
        successor.push(0x00);
        successor
    } else {
        // The all-`0xFF` maximum key has no successor, but that is unreachable
        // for a non-terminal page: the adapter reports the page terminal
        // instead.
        keys::successor(key)
    }
}

/// One point mutation in an ordered [`WriteTxn::batch_mutate`].
///
/// Batches carry puts, deletes, and adds that take effect in input order.
/// `Debug` is redacted because keys and values may carry sensitive bytes.
#[derive(Clone, Eq, PartialEq)]
pub enum Mutation {
    /// Writes or replaces `key` with `value`.
    Put {
        /// The key.
        key: Bytes,
        /// The value.
        value: Bytes,
    },
    /// Deletes `key`; deleting an absent key succeeds.
    Delete {
        /// The key.
        key: Bytes,
    },
    /// Adds `operand` to the value at `key` as unsigned little-endian integers
    /// of `operand`'s width, wrapping on overflow (see [`add_le`]).
    ///
    /// An absent value reads as zero; the stored result is exactly as wide as
    /// `operand`. Adds commute, never read the value they update, and never
    /// establish conflicts, so concurrent transactions may add to the same
    /// key without aborting one another (FoundationDB's `ADD` atomic
    /// operation). A transaction reading the key afterwards observes the sum.
    Add {
        /// The key.
        key: Bytes,
        /// The little-endian addend; its length fixes the result width.
        operand: Bytes,
    },
}

impl fmt::Debug for Mutation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Put { .. } => "Put([REDACTED])",
            Self::Delete { .. } => "Delete([REDACTED])",
            Self::Add { .. } => "Add([REDACTED])",
        })
    }
}

/// Returns `existing + operand` as unsigned little-endian integers of
/// `operand`'s width, wrapping on overflow: `existing` is zero-extended or
/// truncated to that width and an absent value reads as zero.
///
/// This is the reference semantics of [`Mutation::Add`] (FoundationDB's
/// `ADD`), shared by adapters that apply adds themselves.
#[must_use]
pub fn add_le(existing: Option<&[u8]>, operand: &[u8]) -> Bytes {
    let existing = existing.unwrap_or_default();
    let mut sum = Vec::with_capacity(operand.len());
    sum.extend_from_slice(&existing[..existing.len().min(operand.len())]);
    add_le_assign(&mut sum, operand);
    Bytes::from(sum)
}

/// Folds `operands` in order on top of `base` with [`add_le`] semantics,
/// reusing one buffer; with no operands the result is `base` (absent reads as
/// empty).
#[must_use]
pub fn fold_adds(base: Option<&[u8]>, operands: &[Bytes]) -> Bytes {
    let mut iter = operands.iter();
    let Some(first) = iter.next() else {
        return base.map(Bytes::copy_from_slice).unwrap_or_default();
    };
    let mut sum = Vec::with_capacity(first.len());
    if let Some(existing) = base {
        sum.extend_from_slice(&existing[..existing.len().min(first.len())]);
    }
    add_le_assign(&mut sum, first);
    for operand in iter {
        add_le_assign(&mut sum, operand);
    }
    Bytes::from(sum)
}

/// Replaces `value` in place with [`add_le`]`(Some(value), operand)`.
fn add_le_assign(value: &mut Vec<u8>, operand: &[u8]) {
    value.resize(operand.len(), 0);
    let mut carry = 0_u16;
    for (byte, &addend) in value.iter_mut().zip(operand) {
        let total = u16::from(*byte) + u16::from(addend) + carry;
        *byte = total.to_le_bytes()[0];
        carry = total >> 8;
    }
}

/// The operation of one [`PreparedMutation`].
#[derive(Clone)]
pub enum MutationOp {
    /// Writes the value.
    Put(Bytes),
    /// Deletes the key.
    Delete,
    /// Adds the little-endian operand ([`Mutation::Add`]).
    Add(Bytes),
}

/// A point write with a validated value and an adapter-encoded physical key.
pub struct PreparedMutation {
    key: Bytes,
    op: MutationOp,
}

impl PreparedMutation {
    /// Checks the value ceiling before encoding the logical key. The adapter's
    /// encoder enforces its namespace and physical key-length limit.
    pub fn new(
        mutation: Mutation,
        max_value_bytes: usize,
        encode_key: impl FnOnce(&[u8]) -> Result<Bytes>,
    ) -> Result<Self> {
        let (key, op) = match mutation {
            Mutation::Put { key, value } => (key, MutationOp::Put(value)),
            Mutation::Delete { key } => (key, MutationOp::Delete),
            Mutation::Add { key, operand } => (key, MutationOp::Add(operand)),
        };
        if let MutationOp::Put(value) | MutationOp::Add(value) = &op
            && value.len() > max_value_bytes
        {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(Self {
            key: encode_key(&key)?,
            op,
        })
    }

    /// Checks the batch count before allocating and accounts for physical bytes
    /// as keys are encoded. Returns the new transaction size only on success.
    pub fn batch(
        mutations: Vec<Mutation>,
        used: TransactionSize,
        budget: AdmissionBudget,
        mut prepare: impl FnMut(Mutation) -> Result<Self>,
    ) -> Result<(Vec<Self>, TransactionSize)> {
        let mut size = used.with_charge(mutations.len(), 0, budget)?;
        let mut prepared = Vec::with_capacity(mutations.len());
        for mutation in mutations {
            let mutation = prepare(mutation)?;
            size = size.with_charge(0, mutation.charged_bytes()?, budget)?;
            prepared.push(mutation);
        }
        Ok((prepared, size))
    }

    /// Physical key passed to the native transaction.
    #[must_use]
    pub fn key(&self) -> &Bytes {
        &self.key
    }

    /// The operation to apply at [`key`](Self::key).
    #[must_use]
    pub fn op(&self) -> &MutationOp {
        &self.op
    }

    /// Consumes this prepared mutation into its physical key and operation.
    #[must_use]
    pub fn into_parts(self) -> (Bytes, MutationOp) {
        (self.key, self.op)
    }

    /// Physical key and value bytes charged to the transaction.
    pub fn charged_bytes(&self) -> Result<usize> {
        let value_bytes = match &self.op {
            MutationOp::Put(value) | MutationOp::Add(value) => value.len(),
            MutationOp::Delete => 0,
        };
        self.key
            .len()
            .checked_add(value_bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }
}

/// The shared snapshot read operations.
///
/// A type implementing [`ReadOps`] reads from one consistent snapshot. It must
/// be `Send`; it is not required to be `Sync`. All methods take `&mut self` so
/// callers serialize access within one transaction.
pub trait ReadOps: Send {
    /// Reads the value at `key`, or `None` if absent.
    fn get(&mut self, key: Bytes) -> impl Future<Output = Result<Option<Bytes>>> + Send;

    /// Reads the value for each key, preserving input order and duplicate keys.
    ///
    /// The result has one entry per input key: `Some(value)` when present and
    /// `None` when absent. An empty input succeeds with an empty result.
    fn batch_get(
        &mut self,
        keys: Vec<Bytes>,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>>> + Send;

    /// Scans the half-open `[start, end)` key range in ascending key order.
    ///
    /// The page returns at most `limits.item_limit` items and `limits.byte_limit`
    /// total bytes, where each item counts its encoded key length plus its value
    /// length. Both limits must be non-zero and are checked before any work.
    /// A single oversized first item may be returned alone even when it exceeds
    /// `byte_limit`, so any value within the backend's hard limits remains
    /// readable; no other item may push the page past `byte_limit`.
    ///
    /// A non-terminal page is non-empty and carries a `next_start` that is the
    /// byte-lexicographic successor of its last key — the smallest key strictly
    /// greater than it within the backend's key-length limit. A caller resumes
    /// by passing `next_start` as the next page's start bound together with the
    /// original end bound; because no key lies strictly between the last key and
    /// its successor, this returns every remaining key exactly once, with no
    /// skipped eligible key and no duplicated returned key.
    fn scan(
        &mut self,
        range: &KeyRange,
        limits: ScanLimits,
    ) -> impl Future<Output = Result<ScanPage>> + Send;

    /// Scans one bounded page from each range, preserving input order.
    ///
    /// The result has exactly one page per input range. Every range is read
    /// independently under the identical per-range contract as
    /// [`ReadOps::scan`]: the same non-zero `limits` bound each page, an empty
    /// or inverted range yields a terminal empty page at its position, and a
    /// non-terminal page resumes with its `next_start` and original end bound.
    /// An empty input succeeds with an empty result. Ranges need not be
    /// disjoint; each is read from the same snapshot regardless of the others.
    ///
    /// This is the deliberate-parallelism primitive for scanning many ranges
    /// of one snapshot: a backend serves the whole batch in one interaction
    /// rather than one serialized round trip per range, subject to its own
    /// batch ceiling.
    fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<ScanPage>>> + Send;

    /// Reads point `keys` and scans one bounded page from each range in
    /// `ranges` against the same snapshot, preserving input order for both.
    ///
    /// Equivalent to [`ReadOps::batch_get`] plus [`ReadOps::batch_scan`], while
    /// letting distributed backends dispatch both concurrently in one round
    /// trip and embedded backends share one blocking permit. `limits` is
    /// validated upfront even when `ranges` is empty.
    fn batch_get_and_scan(
        &mut self,
        keys: Vec<Bytes>,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<(Vec<Option<Bytes>>, Vec<ScanPage>)>> + Send {
        async move {
            limits.validate()?;
            let values = if keys.is_empty() {
                Vec::new()
            } else {
                self.batch_get(keys).await?
            };
            let pages = if ranges.is_empty() {
                Vec::new()
            } else {
                self.batch_scan(ranges, limits).await?
            };
            Ok((values, pages))
        }
    }
}

/// A read transaction opened by [`Backend::begin_read`].
///
/// This marker trait carries no mutation capability so read-only index paths
/// can never receive a write transaction. It reads one consistent snapshot.
pub trait ReadTxn: ReadOps {}

/// An opaque, backend-staged sorted KV run ready for atomic, conflict-validated
/// ingestion by [`WriteTxn::ingest_bulk_run`].
///
/// Dropping a staged run without committing releases any backend-local staging
/// resources (such as temporary SST files) without modifying persistent state.
pub trait BulkRun: Send + Sync + 'static {
    /// Number of key-value pairs staged in this run.
    fn len(&self) -> usize;

    /// Returns `true` when no key-value pairs were staged.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Logical key plus value bytes staged in this run.
    fn logical_bytes(&self) -> usize;

    /// Covering logical `[first_key, last_key]` bounds of this run, if non-empty.
    fn key_bounds(&self) -> Option<(&[u8], &[u8])>;
}

/// A synchronous, backend-owned builder streaming strictly ascending logical
/// `(key, value)` pairs into one or more [`BulkRun`] batches without holding a
/// write transaction open.
pub trait BulkRunWriter: Send {
    /// Finished staged run type ingested by the same backend's [`WriteTxn`].
    type Run: BulkRun;

    /// Appends one strictly ascending `(key, value)` pair to the staged run.
    ///
    /// Keys that are not strictly greater than the previous key fail with
    /// [`ErrorKind::InvalidArgument`]; keys or values exceeding the backend's
    /// [`HardLimits`] fail with [`ErrorKind::LimitExceeded`].
    ///
    /// Returns `Ok(Some(run))` when the writer rolled a complete batch (such as
    /// reaching its target file size) ready for fenced ingestion while
    /// continuing to accept subsequent keys; `Ok(None)` otherwise.
    fn push(&mut self, key: &[u8], value: &[u8]) -> Result<Option<Self::Run>>;

    /// Finalizes any remaining staged entries into a [`BulkRun`], or `Ok(None)`
    /// if no entries were appended since the last roll.
    fn finish(self) -> Result<Option<Self::Run>>;
}

/// Uninhabited [`BulkRun`] and [`BulkRunWriter`] marker for backends that emit
/// Bulk Build data solely through [`WriteTxn::put_sorted_run`].
#[derive(Debug)]
pub enum NoBulkRun {}

impl BulkRun for NoBulkRun {
    fn len(&self) -> usize {
        match *self {}
    }

    fn logical_bytes(&self) -> usize {
        match *self {}
    }

    fn key_bounds(&self) -> Option<(&[u8], &[u8])> {
        match *self {}
    }
}

impl BulkRunWriter for NoBulkRun {
    type Run = Self;

    fn push(&mut self, _key: &[u8], _value: &[u8]) -> Result<Option<Self::Run>> {
        match *self {}
    }

    fn finish(self) -> Result<Option<Self::Run>> {
        match self {}
    }
}

/// A write transaction opened by [`Backend::begin_write`].
///
/// A write transaction reads one consistent snapshot, sees its own uncommitted
/// writes, establishes conflicts through update-protected point reads, and
/// commits or rolls back atomically. It is `Send` but not required to be
/// `Sync`.
pub trait WriteTxn: ReadOps {
    /// Staged bulk-run type accepted by [`ingest_bulk_run`](Self::ingest_bulk_run).
    ///
    /// Backends without staged bulk-run ingestion use [`NoBulkRun`].
    type BulkRun: BulkRun;

    /// Protects `keys`: this transaction's commit reports
    /// `ErrorKind::RetryableAbort` if another transaction committed a write to
    /// any of them after this transaction's snapshot.
    ///
    /// Protection performs no I/O and is independent of reading, so a caller
    /// may read keys at the snapshot first and protect only those whose values
    /// its writes depend on. Protecting a key this transaction already read
    /// is equivalent to having read it with [`get_for_update`](Self::get_for_update).
    fn protect(&mut self, keys: &[Bytes]) -> Result<()>;

    /// Protects every key in the half-open `[start, end)` range: this
    /// transaction's commit reports `ErrorKind::RetryableAbort` if another
    /// transaction committed a write (put, delete, add, sorted run, or range
    /// clear) overlapping `[start, end)` after this transaction's snapshot.
    ///
    /// An empty or inverted range (`start >= end`) is a no-op. Protection
    /// performs no I/O and validates non-empty range endpoints against
    /// [`HardLimits::max_key_bytes`]. This method deliberately has no default
    /// so wrapping backends must forward range protection explicitly.
    fn protect_range(&mut self, range: &KeyRange) -> Result<()>;

    /// Reads the value at `key` and [protects](Self::protect) it.
    fn get_for_update(&mut self, key: Bytes) -> impl Future<Output = Result<Option<Bytes>>> + Send {
        async move {
            let value = self.get(key.clone()).await?;
            self.protect(std::slice::from_ref(&key))?;
            Ok(value)
        }
    }

    /// Reads the values for `keys` and [protects](Self::protect) each key,
    /// preserving input order and duplicate keys.
    fn batch_get_for_update(
        &mut self,
        keys: Vec<Bytes>,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>>> + Send {
        async move {
            let values = self.batch_get(keys.clone()).await?;
            self.protect(&keys)?;
            Ok(values)
        }
    }

    /// Writes or replaces `key` with `value`: a one-mutation
    /// [`batch_mutate`](Self::batch_mutate).
    fn put(&mut self, key: Bytes, value: Bytes) -> impl Future<Output = Result<()>> + Send {
        self.batch_mutate(vec![Mutation::Put { key, value }])
    }

    /// Deletes `key`, succeeding for an absent key: a one-mutation
    /// [`batch_mutate`](Self::batch_mutate).
    fn delete(&mut self, key: Bytes) -> impl Future<Output = Result<()>> + Send {
        self.batch_mutate(vec![Mutation::Delete { key }])
    }

    /// Applies point mutations in input order within this transaction.
    ///
    /// An empty batch succeeds. Mutations take effect in the order given, so a
    /// later mutation to the same key supersedes an earlier one.
    fn batch_mutate(&mut self, mutations: Vec<Mutation>)
    -> impl Future<Output = Result<()>> + Send;

    /// Puts `kvs`, whose keys must be strictly ascending, as one blind run.
    ///
    /// The effect equals [`batch_mutate`](Self::batch_mutate) with the same
    /// puts, but a backend may record the run's conflict evidence as its
    /// covering range `[first key, last key]` instead of per key: a concurrent
    /// transaction that protected any key in that range, written or not, may
    /// then fail with `ErrorKind::RetryableAbort`. Use it only for keys no
    /// concurrent transaction protects, such as Bulk Build emission into a
    /// hidden index. Keys that are not strictly ascending fail with
    /// `ErrorKind::InvalidArgument`.
    fn put_sorted_run(
        &mut self,
        kvs: &[(Bytes, Bytes)],
    ) -> impl Future<Output = Result<()>> + Send {
        async move {
            if !kvs.is_sorted_by(|left, right| left.0 < right.0) {
                return Err(Error::new(ErrorKind::InvalidArgument));
            }
            self.batch_mutate(
                kvs.iter()
                    .map(|(key, value)| Mutation::Put {
                        key: key.clone(),
                        value: value.clone(),
                    })
                    .collect(),
            )
            .await
        }
    }

    /// Stages a finished [`BulkRun`] for atomic, conflict-validated ingestion at
    /// commit time.
    ///
    /// Conflict evidence covers `[first_key, last_key]`, matching
    /// [`put_sorted_run`](Self::put_sorted_run), and durability is guaranteed
    /// when commit returns `Ok(())`. A transaction that stages a bulk run cannot
    /// mix point mutations, range clears, or subsequent reads
    /// (`InvalidArgument`). On [`ErrorKind::RetryableAbort`], `run` remains
    /// intact so the caller may retry on a fresh snapshot without rebuilding it;
    /// once native ingestion starts, `run` cannot be ingested again.
    ///
    /// This method deliberately has no default so wrapping backends forward it
    /// explicitly.
    fn ingest_bulk_run(&mut self, run: &Self::BulkRun) -> impl Future<Output = Result<()>> + Send;

    /// Clears every key in the half-open `[start, end)` range transactionally.
    ///
    /// The clear composes with the transaction's other reads and mutations,
    /// takes effect atomically on commit, and conflicts with any concurrent
    /// transaction that protected a key within `[start, end)`.
    fn clear_range(&mut self, range: &KeyRange) -> impl Future<Output = Result<()>> + Send;

    /// Commits this transaction's mutations atomically, consuming it.
    ///
    /// Returns `Ok(())` on definite success, `ErrorKind::RetryableAbort` on a
    /// definite failure that left nothing committed, or
    /// `ErrorKind::CommitOutcomeUnknown` when the result cannot be
    /// determined. A successful commit makes every mutation visible to any
    /// transaction begun after it returns.
    fn commit(self) -> impl Future<Output = Result<()>> + Send
    where
        Self: Sized,
    {
        self.commit_with(CommitStart::uncontrolled())
    }

    /// Commits after coordinating the adapter's actual native commit point.
    ///
    /// Adapters must call [`CommitStart::begin`] after any asynchronous
    /// resource admission and immediately before starting native commit.
    fn commit_with(self, start: CommitStart) -> impl Future<Output = Result<()>> + Send;

    /// Abandons this transaction without persisting any mutation, consuming it.
    ///
    /// Rollback is infallible and equivalent to dropping the transaction.
    fn rollback(self) -> impl Future<Output = ()> + Send;
}

/// A transactional KV backend.
///
/// `Backend` is `Send + Sync + 'static` and exposes generic associated
/// transaction types that borrow the backend, so transaction handles never
/// escape the backend they were opened against. Adapters clone an
/// `Arc<Backend>` and begin transactions on their own async stack.
pub trait Backend: Send + Sync + 'static {
    /// The read transaction type borrowing this backend.
    type ReadTxn<'backend>: ReadTxn + Send + 'backend
    where
        Self: 'backend;

    /// The write transaction type borrowing this backend.
    type WriteTxn<'backend>: WriteTxn<BulkRun = Self::BulkRun> + Send + 'backend
    where
        Self: 'backend;

    /// Finished staged bulk run accepted by [`WriteTxn::ingest_bulk_run`].
    ///
    /// Backends without out-of-band bulk ingestion use [`NoBulkRun`].
    type BulkRun: BulkRun;

    /// Synchronous builder streaming strictly ascending KVs into [`Self::BulkRun`]s.
    ///
    /// Backends without out-of-band bulk ingestion use [`NoBulkRun`].
    type BulkRunWriter<'backend>: BulkRunWriter<Run = Self::BulkRun> + 'backend
    where
        Self: 'backend;

    /// The backend's hard key and value limits.
    fn hard_limits(&self) -> HardLimits;

    /// The backend's conservative admission budget.
    fn admission_budget(&self) -> AdmissionBudget;

    /// Waits for backend-native resources detached from transaction handles.
    ///
    /// Runtime calls this after foreground work drains and before dropping the
    /// backend. Adapters without detached cleanup use the no-op default.
    fn shutdown(&self) -> impl Future<Output = ()> + Send + '_ {
        async {}
    }

    /// Opens a staged bulk-run writer when the backend supports out-of-band
    /// sorted-file ingestion (for example RocksDB SST ingestion), or returns
    /// `Ok(None)` to emit through [`WriteTxn::put_sorted_run`] chunks.
    ///
    /// This method deliberately has no default so wrapping backends forward it
    /// explicitly.
    fn begin_bulk_run(&self) -> Result<Option<Self::BulkRunWriter<'_>>>;

    /// Opens a read transaction over the current consistent snapshot.
    fn begin_read(&self) -> impl Future<Output = Result<Self::ReadTxn<'_>>> + Send + '_;

    /// Opens a read transaction with a scheduling [`TxnPriority`] hint.
    ///
    /// Defaults to [`begin_read`](Self::begin_read) for adapters without
    /// priority differentiation.
    fn begin_read_with(
        &self,
        priority: TxnPriority,
    ) -> impl Future<Output = Result<Self::ReadTxn<'_>>> + Send + '_ {
        let _ = priority;
        self.begin_read()
    }

    /// Opens a write transaction over the current consistent snapshot.
    fn begin_write(&self) -> impl Future<Output = Result<Self::WriteTxn<'_>>> + Send + '_;

    /// Opens a write transaction with scheduling [`TxnPriority`] and staging
    /// [`WriteMode`] hints.
    ///
    /// Defaults to [`begin_write`](Self::begin_write) for adapters that treat
    /// all write transactions identically.
    fn begin_write_with(
        &self,
        priority: TxnPriority,
        mode: WriteMode,
    ) -> impl Future<Output = Result<Self::WriteTxn<'_>>> + Send + '_ {
        let _ = (priority, mode);
        self.begin_write()
    }
}

/// Result of validating and budgeting a strictly ascending sorted put run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidatedSortedRun {
    /// Updated transaction size after charging the run's mutations and physical bytes.
    pub next_size: TransactionSize,
    /// Half-open covering physical range `[encode(first), encode(last) || 0x00)`.
    pub covering_range: KeyRange,
    /// Longest logical key length in the run, for sizing reusable physical buffers.
    pub max_key_len: usize,
}

/// Maps logical keys into one length-delimited physical namespace and enforces
/// the adapter's physical key-length ceiling.
#[derive(Clone)]
pub struct PhysicalPrefix {
    bytes: Bytes,
    max_physical_key_bytes: usize,
}

impl PhysicalPrefix {
    /// Builds a length-delimited physical prefix `[header][namespace.len()][namespace]`
    /// bounded by `max_physical_key_bytes`.
    #[must_use]
    pub fn new(header: &[u8], namespace: &BackendNamespace, max_physical_key_bytes: usize) -> Self {
        let namespace = namespace.as_bytes();
        let mut bytes = Vec::with_capacity(header.len() + 1 + namespace.len());
        bytes.extend_from_slice(header);
        bytes.push(namespace.len() as u8);
        bytes.extend_from_slice(namespace);
        debug_assert!(max_physical_key_bytes >= bytes.len());
        Self {
            bytes: Bytes::from(bytes),
            max_physical_key_bytes,
        }
    }

    /// Returns the raw physical prefix bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the byte length of this physical prefix.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns `true` when this physical prefix is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Returns the maximum logical key length that fits under the physical ceiling.
    #[must_use]
    pub fn max_logical_key_bytes(&self) -> usize {
        self.max_physical_key_bytes.saturating_sub(self.bytes.len())
    }

    /// Builds an [`AdmissionBudget`] carrying this prefix's per-key byte overhead.
    #[must_use]
    pub fn admission_budget(
        &self,
        max_mutations: usize,
        max_mutation_bytes: usize,
    ) -> AdmissionBudget {
        AdmissionBudget {
            max_mutations,
            max_mutation_bytes,
            mutation_key_overhead_bytes: self.bytes.len(),
        }
    }

    /// Rejects a logical key that would exceed the physical key ceiling.
    pub fn check_key_len(&self, logical_key: &[u8]) -> Result<()> {
        if logical_key.len() > self.max_logical_key_bytes() {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(())
    }

    /// Encodes one logical key into a new physical key vector.
    pub fn encode_key_vec(&self, logical_key: &[u8]) -> Result<Vec<u8>> {
        self.check_key_len(logical_key)?;
        let mut physical_key = Vec::with_capacity(self.bytes.len() + logical_key.len());
        physical_key.extend_from_slice(&self.bytes);
        physical_key.extend_from_slice(logical_key);
        Ok(physical_key)
    }

    /// Encodes one logical key into owned physical bytes.
    pub fn encode_key(&self, logical_key: &[u8]) -> Result<Bytes> {
        self.encode_key_vec(logical_key).map(Bytes::from)
    }

    /// Packs a batch of logical keys into one contiguous physical-key slab,
    /// validating every key against the logical key ceiling before writing.
    pub fn encode_keys_slab(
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

    /// Strips this physical prefix from a backend key, failing closed as
    /// [`ErrorKind::Corruption`] if the key lies outside this namespace.
    pub fn decode_key<'a>(&self, physical_key: &'a [u8]) -> Result<&'a [u8]> {
        physical_key
            .strip_prefix(self.bytes.as_ref())
            .ok_or_else(Error::corruption)
    }

    /// Encodes a logical half-open range into a physical [`KeyRange`].
    pub fn encode_key_range(&self, range: &KeyRange) -> Result<KeyRange> {
        Ok(KeyRange::new(
            self.encode_key_vec(range.start())?,
            self.encode_key_vec(range.end())?,
        ))
    }

    /// Validates strict ascending logical key order, per-entry hard limits,
    /// and transaction budget for [`WriteTxn::put_sorted_run`], returning the
    /// updated transaction size and covering physical range
    /// `[encode(first), encode(last) || 0x00)`. Returns `Ok(None)` when `kvs`
    /// is empty.
    pub fn validate_sorted_run(
        &self,
        kvs: &[(Bytes, Bytes)],
        current_size: TransactionSize,
        budget: AdmissionBudget,
        max_value_bytes: usize,
    ) -> Result<Option<ValidatedSortedRun>> {
        let (Some((first, _)), Some((last, _))) = (kvs.first(), kvs.last()) else {
            return Ok(None);
        };
        if !kvs.is_sorted_by(|left, right| left.0 < right.0) {
            return Err(Error::invalid_argument());
        }
        let max_logical_key = self.max_logical_key_bytes();
        let prefix_len = self.bytes.len();
        let mut next_size = current_size.with_charge(kvs.len(), 0, budget)?;
        let mut max_key_len = 0_usize;
        for (key, value) in kvs {
            if key.len() > max_logical_key || value.len() > max_value_bytes {
                return Err(Error::new(ErrorKind::LimitExceeded));
            }
            let charged = prefix_len
                .checked_add(key.len())
                .and_then(|n| n.checked_add(value.len()))
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            next_size = next_size.with_charge(0, charged, budget)?;
            max_key_len = max_key_len.max(key.len());
        }
        let start = self.encode_key_vec(first)?;
        let mut end = Vec::with_capacity(prefix_len + last.len() + 1);
        end.extend_from_slice(&self.bytes);
        end.extend_from_slice(last);
        end.push(0x00);
        Ok(Some(ValidatedSortedRun {
            next_size,
            covering_range: KeyRange::new(start, end),
            max_key_len,
        }))
    }
}

impl fmt::Debug for PhysicalPrefix {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PhysicalPrefix")
            .field("len", &self.bytes.len())
            .field("max_physical_key_bytes", &self.max_physical_key_bytes)
            .finish()
    }
}

/// Metric name for native adapter commit outcomes.
pub const BACKEND_COMMIT_METRIC: &str = "ktann.backend.commit";

/// Bounded outcome categories for native adapter commits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum AdapterCommitOutcome {
    /// The commit succeeded.
    Committed,
    /// The commit aborted with [`ErrorKind::RetryableAbort`].
    Retryable,
    /// The commit ended with [`ErrorKind::CommitOutcomeUnknown`].
    Unknown,
    /// The commit failed with any other error category.
    Failed,
}

impl AdapterCommitOutcome {
    /// All bounded commit outcomes in canonical slot order.
    pub const ALL: [Self; 4] = [
        Self::Committed,
        Self::Retryable,
        Self::Unknown,
        Self::Failed,
    ];

    /// Classifies one commit result into its bounded outcome label.
    #[must_use]
    pub fn from_result(result: &Result<()>) -> Self {
        match result {
            Ok(()) => Self::Committed,
            Err(error) => match error.kind() {
                ErrorKind::RetryableAbort => Self::Retryable,
                ErrorKind::CommitOutcomeUnknown => Self::Unknown,
                _ => Self::Failed,
            },
        }
    }

    /// Returns the fixed metric label value for this outcome.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Committed => "committed",
            Self::Retryable => "retryable",
            Self::Unknown => "unknown",
            Self::Failed => "failed",
        }
    }

    /// Returns the slot index matching [`adapter_commit_keys`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Committed => 0,
            Self::Retryable => 1,
            Self::Unknown => 2,
            Self::Failed => 3,
        }
    }
}

/// Builds the compile-time static label sets for an adapter's commit counter.
#[must_use]
pub const fn adapter_commit_labels(backend: &'static str) -> [[Label; 2]; 4] {
    [
        [
            Label::from_static_parts("backend", backend),
            Label::from_static_parts("outcome", AdapterCommitOutcome::Committed.as_str()),
        ],
        [
            Label::from_static_parts("backend", backend),
            Label::from_static_parts("outcome", AdapterCommitOutcome::Retryable.as_str()),
        ],
        [
            Label::from_static_parts("backend", backend),
            Label::from_static_parts("outcome", AdapterCommitOutcome::Unknown.as_str()),
        ],
        [
            Label::from_static_parts("backend", backend),
            Label::from_static_parts("outcome", AdapterCommitOutcome::Failed.as_str()),
        ],
    ]
}

/// Builds the compile-time static metric keys for an adapter's commit counter.
#[must_use]
pub const fn adapter_commit_keys(labels: &'static [[Label; 2]; 4]) -> [Key; 4] {
    [
        Key::from_static_parts(BACKEND_COMMIT_METRIC, &labels[0]),
        Key::from_static_parts(BACKEND_COMMIT_METRIC, &labels[1]),
        Key::from_static_parts(BACKEND_COMMIT_METRIC, &labels[2]),
        Key::from_static_parts(BACKEND_COMMIT_METRIC, &labels[3]),
    ]
}

/// Counts one native adapter commit using prebuilt static metric keys.
pub fn record_adapter_commit(
    keys: &'static [Key; 4],
    metadata: &'static Metadata<'static>,
    result: &Result<()>,
) {
    let key = &keys[AdapterCommitOutcome::from_result(result).index()];
    metrics::with_recorder(|recorder| recorder.register_counter(key, metadata)).increment(1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_le_wraps_at_operand_width_and_zero_extends_or_truncates_existing() {
        assert_eq!(add_le(None, &[5, 0]).as_ref(), &[5, 0]);
        assert_eq!(
            add_le(Some(&[0xff, 0x01]), &[0x01, 0x00]).as_ref(),
            &[0x00, 0x02]
        );
        assert_eq!(
            add_le(Some(&[0xff, 0xff]), &[0x01, 0x00]).as_ref(),
            &[0x00, 0x00]
        );
        assert_eq!(add_le(Some(&[0x01]), &[0x01, 0x01]).as_ref(), &[0x02, 0x01]);
        assert_eq!(add_le(Some(&[0x01, 0x07, 0x09]), &[0x01]).as_ref(), &[0x02]);
        // Two's-complement operands subtract.
        assert_eq!(
            add_le(Some(&[0x03, 0x00]), &[0xff, 0xff]).as_ref(),
            &[0x02, 0x00]
        );
    }

    #[test]
    fn batch_stops_encoding_when_physical_bytes_exceed_the_remaining_budget() {
        let budget = AdmissionBudget {
            max_mutations: 4,
            max_mutation_bytes: 5,
            mutation_key_overhead_bytes: 1,
        };
        let used = TransactionSize::default()
            .with_charge(1, 2, budget)
            .unwrap();
        let delete = Mutation::Delete {
            key: Bytes::from_static(b"k"),
        };
        let mut encoded = 0;
        let result = PreparedMutation::batch(vec![delete; 3], used, budget, |mutation| {
            PreparedMutation::new(mutation, 0, |_| {
                encoded += 1;
                Ok(Bytes::from_static(b"pk"))
            })
        });
        assert_eq!(result.err().unwrap().kind(), ErrorKind::LimitExceeded);
        assert_eq!(encoded, 2);
    }

    #[test]
    fn scan_successor_extends_below_the_ceiling_and_increments_at_it() {
        for (key, ceiling, next) in [
            // Below the ceiling the successor appends a zero byte.
            (&b""[..], 16, &b"\x00"[..]),
            (b"a", 16, b"a\x00"),
            (b"a\xff", 16, b"a\xff\x00"),
            // A key at the ceiling has no room for an extension, so the
            // successor must increment the last non-0xFF byte and truncate.
            (b"ab", 2, b"ac"),
            (b"a\xff", 2, b"b"),
            (b"\x01\xff\xff", 3, b"\x02"),
        ] {
            assert_eq!(scan_successor(key, ceiling), next, "{key:?} at {ceiling}");
        }
    }

    #[test]
    fn page_continuation_respects_the_key_ceiling_and_requires_an_item() {
        let page_of = |key: &[u8]| {
            let mut page = ScanPageBuilder::new(ScanLimits {
                item_limit: 1,
                byte_limit: 8,
            })
            .unwrap();
            if !key.is_empty() {
                assert!(page.try_push(key, &b"1"[..]).unwrap());
            }
            page
        };
        for (key, limit, next) in [
            (b"a".as_slice(), 1024, b"a\x00".as_slice()),
            (b"ab".as_slice(), 2, b"ac".as_slice()),
        ] {
            let page = page_of(key).continued(limit).unwrap();
            assert!(!page.is_terminal());
            assert_eq!(page.next_start().unwrap().as_ref(), next);
        }

        // A terminal page has no continuation.
        let page = page_of(b"a").terminal();
        assert!(page.is_terminal());
        assert!(page.next_start().is_none());

        // An empty page cannot continue.
        assert_eq!(
            page_of(b"").continued(1024).unwrap_err().kind(),
            ErrorKind::Backend
        );
    }

    #[test]
    fn scan_page_iter_slices_and_into_parts_preserve_items() {
        let mut builder = ScanPageBuilder::new(ScanLimits {
            item_limit: 4,
            byte_limit: 64,
        })
        .unwrap();
        builder.reserve(2);
        assert!(
            builder
                .try_push(Bytes::from_static(b"k1"), Bytes::from_static(b"v1"))
                .unwrap()
        );
        assert!(
            builder
                .try_push(Bytes::from_static(b"k2"), Bytes::from_static(b"v2"))
                .unwrap()
        );
        let page = builder.continued(1024).unwrap();

        let slices: Vec<(&[u8], &[u8])> = page.iter_slices().collect();
        assert_eq!(
            slices,
            vec![(&b"k1"[..], &b"v1"[..]), (&b"k2"[..], &b"v2"[..])]
        );

        let (items, next_start) = page.into_parts();
        assert_eq!(next_start.as_deref(), Some(&b"k2\x00"[..]));
        let pairs: Vec<(Bytes, Bytes)> = items.into_iter().map(ScanItem::into_parts).collect();
        assert_eq!(
            pairs,
            vec![
                (Bytes::from_static(b"k1"), Bytes::from_static(b"v1")),
                (Bytes::from_static(b"k2"), Bytes::from_static(b"v2")),
            ]
        );
    }

    #[test]
    fn slab_backed_scan_page_builder_packs_slices_and_enforces_limits() {
        let mut builder = ScanPageBuilder::new(ScanLimits {
            item_limit: 3,
            byte_limit: 10,
        })
        .unwrap();
        assert!(builder.try_push_slice(b"k1", b"val1").unwrap());
        assert_eq!(builder.bytes(), 6);
        assert!(
            builder
                .try_push_key_slice_from(
                    (b"k2".as_slice(), Bytes::from_static(b"v2")),
                    |&(key, _)| Ok(key),
                    |(_, val)| val.len(),
                    |(_, val)| val,
                )
                .unwrap()
        );
        assert_eq!(builder.bytes(), 10);
        // Next item exceeds byte_limit (10) -> rejected without running `into_value`.
        let mut called = false;
        assert!(
            !builder
                .try_push_key_slice_from(
                    (b"k3".as_slice(), Bytes::from_static(b"x")),
                    |&(key, _)| Ok(key),
                    |(_, val)| val.len(),
                    |(_, val)| {
                        called = true;
                        val
                    },
                )
                .unwrap()
        );
        assert!(!called);
        let page = builder.continued(1024).unwrap();
        assert_eq!(
            page.iter_slices().collect::<Vec<_>>(),
            vec![(&b"k1"[..], &b"val1"[..]), (&b"k2"[..], &b"v2"[..])]
        );
        assert_eq!(page.next_start().map(Bytes::as_ref), Some(&b"k2\x00"[..]));

        // Oversized first slice is admitted so scans always advance.
        let mut oversized = ScanPageBuilder::new(ScanLimits {
            item_limit: 2,
            byte_limit: 2,
        })
        .unwrap();
        assert!(oversized.try_push_slice(b"long-key", b"long-val").unwrap());
        assert!(!oversized.try_push_slice(b"z", b"1").unwrap());
        let page = oversized.terminal();
        assert_eq!(
            page.iter_slices().collect::<Vec<_>>(),
            vec![(&b"long-key"[..], &b"long-val"[..])]
        );
    }

    #[test]
    fn namespace_is_bounded_and_debug_is_redacted() {
        let namespace = BackendNamespace::new(Bytes::from_static(b"secret")).expect("namespace");
        assert_eq!(format!("{namespace:?}"), "BackendNamespace([REDACTED])");
        assert_eq!(
            BackendNamespace::new(vec![0; MAX_BACKEND_NAMESPACE_BYTES + 1])
                .expect_err("oversized")
                .kind(),
            ErrorKind::InvalidArgument,
        );
    }

    #[test]
    fn physical_prefix_is_length_delimited_order_preserving_and_bounds_logical_keys() {
        let prefix = |name: &'static str| {
            PhysicalPrefix::new(
                b"\0hdr",
                &BackendNamespace::new(name).expect("namespace"),
                16,
            )
        };
        let (a, aa) = (prefix("a"), prefix("aa"));
        assert_eq!(a.as_bytes(), b"\0hdr\x01a");
        // A namespace that extends another never shares its physical prefix.
        assert!(
            !aa.encode_key(b"key")
                .expect("key")
                .starts_with(a.as_bytes())
        );
        assert!(a.encode_key(b"left").expect("key") < a.encode_key(b"right").expect("key"));

        let maximum = vec![0; a.max_logical_key_bytes()];
        assert_eq!(a.encode_key(&maximum).expect("maximum").len(), 16);
        assert_eq!(
            a.encode_key(&[maximum, vec![0]].concat())
                .expect_err("oversized")
                .kind(),
            ErrorKind::LimitExceeded,
        );
    }

    #[test]
    fn adapter_commit_keys_match_outcome_slots_names_labels_and_hashes() {
        static LABELS: [[Label; 2]; 4] = adapter_commit_labels("test");
        static KEYS: [Key; 4] = adapter_commit_keys(&LABELS);
        for outcome in AdapterCommitOutcome::ALL {
            let expected = Key::from_parts(
                BACKEND_COMMIT_METRIC,
                vec![
                    Label::new("backend", "test"),
                    Label::new("outcome", outcome.as_str()),
                ],
            );
            let actual = &KEYS[outcome.index()];
            assert_eq!(actual, &expected);
            assert_eq!(actual.get_hash(), expected.get_hash());
        }
    }
}
