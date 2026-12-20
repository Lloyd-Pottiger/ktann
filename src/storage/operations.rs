//! Unified logical storage transactions over backend primitives and canonical codecs.
//!
//! Only the storage module composes raw logical keys. Callers construct typed
//! keys and [`KeyRange`]s via [`crate::storage::keys`], encode and decode values
//! directly on value structs in [`crate::storage::values`], and execute bounded
//! snapshot reads and atomic writes through [`ReadLogicalTxn`],
//! [`WriteLogicalTxn`], and [`MutationBuilder`].
//!
//! Transaction boundaries enforce Logical Index ID, Tree ID, and Tree Key
//! schema scope on every key and range.

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::fmt;
use std::future::Future;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};

use super::backend::{
    AdmissionBudget, BulkRun, CommitStart, HardLimits, Mutation, MutationOp, ReadOps, ScanItem,
    ScanLimits, ScanPage, TransactionSize, WriteTxn, add_le,
};
use super::keys::{KeyRange, PartitionMetaKey, TreeKey};
use super::logical_keys as keys;
use super::values::{IndexManifest, LeafCounterDelta, OpaquePayload, RecordLocation, VectorRecord};

/// One validated raw key/value scan page and optional `next_start` continuation.
pub type RawScanPage = (Vec<(Bytes, Bytes)>, Option<Bytes>);

/// Scope state bound either to namespace bootstrap data or one Logical Index.
#[derive(Clone, Copy)]
struct LogicalBinding<'manifest> {
    manifest: Option<&'manifest IndexManifest>,
    allow_name_mapping: bool,
}

impl LogicalBinding<'static> {
    fn bootstrap() -> Self {
        Self {
            manifest: None,
            allow_name_mapping: true,
        }
    }
}

impl<'manifest> LogicalBinding<'manifest> {
    fn for_index(manifest: &'manifest IndexManifest) -> Self {
        Self {
            manifest: Some(manifest),
            allow_name_mapping: false,
        }
    }

    /// A drop transition may atomically update the Index Name mapping and the
    /// complete index-owned range in one transaction, so it needs both the
    /// namespace name key and the bound index keyspace.
    fn for_drop(manifest: &'manifest IndexManifest) -> Self {
        Self {
            manifest: Some(manifest),
            allow_name_mapping: true,
        }
    }

    fn validate_key(&self, key: &[u8]) -> Result<()> {
        match self.manifest {
            None => {
                if !keys::is_bootstrap_key(key) {
                    return Err(Error::invalid_argument());
                }
            }
            Some(manifest) => {
                if keys::is_index_key(manifest.logical_index_id(), key) {
                    if let Some(tree_id) = keys::key_tree_id(key)
                        && !manifest.allows_tree_id(tree_id)
                    {
                        return Err(Error::invalid_argument());
                    }
                    if let Some(tk_bytes) = keys::key_tree_manifest_bytes(key) {
                        let (types, count) = manifest.tree_key_types();
                        TreeKey::validate_encoded(&types[..count], tk_bytes)
                            .map_err(|_| Error::invalid_argument())?;
                    }
                } else if !(self.allow_name_mapping && keys::is_name_directory_key(key)) {
                    return Err(Error::invalid_argument());
                }
            }
        }
        Ok(())
    }

    fn validate_keys(&self, keys: &[Bytes]) -> Result<()> {
        for key in keys {
            self.validate_key(key)?;
        }
        Ok(())
    }

    fn validate_range(&self, range: &KeyRange) -> Result<()> {
        let Some(manifest) = self.manifest else {
            return Err(Error::invalid_argument());
        };
        if !keys::range_in_index(manifest.logical_index_id(), range) {
            return Err(Error::invalid_argument());
        }
        if let Some(tree_id) = keys::key_tree_id(range.start())
            && !manifest.allows_tree_id(tree_id)
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    fn compatible_with(&self, other: &LogicalBinding<'_>) -> bool {
        self.manifest == other.manifest && self.allow_name_mapping == other.allow_name_mapping
    }
}

/// Computes the effective raw scan range for `(range, cursor)` after verifying
/// index scope and cursor containment.
fn scan_raw_range(
    binding: &LogicalBinding<'_>,
    range: &KeyRange,
    cursor: Option<&Bytes>,
) -> Result<KeyRange> {
    binding.validate_range(range)?;
    match cursor {
        Some(next_start) => {
            let next = next_start.as_ref();
            if next < range.start() || next >= range.end() {
                return Err(Error::invalid_argument());
            }
            Ok(KeyRange::new(next.to_vec(), range.end().to_vec()))
        }
        None => Ok(range.clone()),
    }
}

/// Validates one raw page's range bounds, strict key monotonicity, and
/// advancing `next_start` fail-closed over borrowed `&[u8]` slices, then moves
/// its owned items and optional continuation out without cloning [`Bytes`].
pub(crate) fn validate_raw_scan_page(
    raw_range: &KeyRange,
    raw_page: ScanPage,
) -> Result<RawScanPage> {
    let mut previous: Option<&[u8]> = None;
    for (key, _) in raw_page.iter_slices() {
        if key < raw_range.start()
            || key >= raw_range.end()
            || previous.is_some_and(|prev| prev >= key)
        {
            return Err(Error::new(ErrorKind::Backend));
        }
        previous = Some(key);
    }
    if let Some(next_start) = raw_page.next_start() {
        let next_bytes = next_start.as_ref();
        if !previous.is_some_and(|last| next_bytes > last) || next_bytes >= raw_range.end() {
            return Err(Error::new(ErrorKind::Backend));
        }
    }
    let (raw_items, next_start) = raw_page.into_parts();
    // `ScanItem` and `(Bytes, Bytes)` have identical size and alignment, so
    // `IntoIter::map(..).collect()` transfers items in place without cloning
    // any `Bytes` refcount or reallocating the backing buffer.
    let items = raw_items.into_iter().map(ScanItem::into_parts).collect();
    Ok((items, next_start))
}

async fn batch_get_and_scan_raw_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    encoded_keys: Vec<Bytes>,
    legs: &[(&KeyRange, Option<&Bytes>)],
    limits: ScanLimits,
) -> Result<(Vec<Option<Bytes>>, Vec<RawScanPage>)> {
    let expected_keys = encoded_keys.len();
    let mut raw_ranges = Vec::with_capacity(legs.len());
    for &(range, cursor) in legs {
        raw_ranges.push(scan_raw_range(binding, range, cursor)?);
    }
    let (values, raw_pages) = raw
        .batch_get_and_scan(encoded_keys, &raw_ranges, limits)
        .await?;
    if values.len() != expected_keys || raw_pages.len() != legs.len() {
        return Err(Error::new(ErrorKind::Backend));
    }
    let pages = raw_ranges
        .iter()
        .zip(raw_pages)
        .map(|(raw_range, raw_page)| validate_raw_scan_page(raw_range, raw_page))
        .collect::<Result<Vec<_>>>()?;
    Ok((values, pages))
}

async fn scan_raw_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    range: &KeyRange,
    cursor: Option<&Bytes>,
    limits: ScanLimits,
) -> Result<RawScanPage> {
    let raw_range = scan_raw_range(binding, range, cursor)?;
    let raw_page = raw.scan(&raw_range, limits).await?;
    validate_raw_scan_page(&raw_range, raw_page)
}

async fn batch_scan_raw_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    legs: &[(&KeyRange, Option<&Bytes>)],
    limits: ScanLimits,
) -> Result<Vec<RawScanPage>> {
    match legs {
        [] => Ok(Vec::new()),
        &[(range, cursor)] => Ok(vec![
            scan_raw_logical(raw, binding, range, cursor, limits).await?,
        ]),
        many => {
            let mut raw_ranges = Vec::with_capacity(many.len());
            for &(range, cursor) in many {
                raw_ranges.push(scan_raw_range(binding, range, cursor)?);
            }
            let raw_pages = raw.batch_scan(&raw_ranges, limits).await?;
            if raw_pages.len() != many.len() {
                return Err(Error::new(ErrorKind::Backend));
            }
            raw_ranges
                .iter()
                .zip(raw_pages)
                .map(|(raw_range, raw_page)| validate_raw_scan_page(raw_range, raw_page))
                .collect()
        }
    }
}

/// The closed read of one existing Vector Record group.
///
/// The group contains the Vector Record body and the authoritative Record
/// Location read from one transaction snapshot. The Opaque Payload is `None`
/// when the payload was not requested by the read operation; a requested but
/// absent payload is also `None`, and callers distinguish the two cases from
/// the request itself.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct RecordGroupRead {
    record: VectorRecord,
    location: RecordLocation,
    payload: Option<OpaquePayload>,
}

impl RecordGroupRead {
    /// Returns the canonical Vector Record body.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn record(&self) -> &VectorRecord {
        &self.record
    }

    /// Returns the authoritative Record Location.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn location(&self) -> &RecordLocation {
        &self.location
    }

    /// Returns the Opaque Payload when it was requested and present.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn payload(&self) -> Option<&OpaquePayload> {
        self.payload.as_ref()
    }

    /// Consumes the read and returns its owned parts.
    #[must_use]
    pub fn into_parts(self) -> (VectorRecord, RecordLocation, Option<OpaquePayload>) {
        (self.record, self.location, self.payload)
    }
}

/// Encodes every requested Record Group key for `ids` into one contiguous slab.
pub(crate) fn encode_record_group_keys(
    manifest: &IndexManifest,
    ids: &[Bytes],
    include_payload: bool,
) -> Result<Vec<Bytes>> {
    keys::encode_record_group_keys_slab(manifest.logical_index_id(), ids, include_payload)
}

/// Decodes and validates Record Groups from raw backend values matching
/// [`encode_record_group_keys`], enforcing exact Record/Location/Payload
/// presence invariants fail-closed.
pub(crate) fn decode_record_groups(
    manifest: &IndexManifest,
    values: Vec<Option<Bytes>>,
    ids_len: usize,
    include_payload: bool,
) -> Result<Vec<Option<RecordGroupRead>>> {
    let stride = 2 + usize::from(include_payload);
    if values.len() != ids_len.saturating_mul(stride) {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut iter = values.into_iter();
    let mut groups = Vec::with_capacity(ids_len);
    for _ in 0..ids_len {
        let record = iter.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
        let location = iter.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
        let payload = if include_payload {
            iter.next().ok_or_else(|| Error::new(ErrorKind::Backend))?
        } else {
            None
        };
        groups.push(match (record, location, payload) {
            (None, None, None) => None,
            (Some(record_bytes), Some(location_bytes), payload_bytes) => {
                let record = VectorRecord::decode(manifest, &record_bytes)?;
                let location = RecordLocation::decode(manifest, &location_bytes)?;
                let payload = payload_bytes
                    .map(|bytes| OpaquePayload::decode(&bytes))
                    .transpose()?;
                Some(RecordGroupRead {
                    record,
                    location,
                    payload,
                })
            }
            _ => return Err(Error::new(ErrorKind::Corruption)),
        });
    }
    Ok(groups)
}

/// A read transaction exposing scope-validated raw primitives.
pub struct ReadLogicalTxn<'manifest, T> {
    raw: T,
    binding: LogicalBinding<'manifest>,
}

impl<T> ReadLogicalTxn<'static, T> {
    /// Binds a read transaction to namespace, Manifest, and Bulk Build metadata;
    /// serving keys require an index-bound transaction.
    #[must_use]
    pub fn bootstrap(raw: T) -> Self {
        Self {
            raw,
            binding: LogicalBinding::bootstrap(),
        }
    }
}

impl<'manifest, T> ReadLogicalTxn<'manifest, T> {
    /// Binds a read transaction to one supported Index Manifest.
    #[must_use]
    pub fn for_index(raw: T, manifest: &'manifest IndexManifest) -> Self {
        Self {
            raw,
            binding: LogicalBinding::for_index(manifest),
        }
    }

    /// Unwraps the raw transaction so a manifest-validated read can rebind it.
    pub(crate) fn into_raw(self) -> T {
        self.raw
    }

    /// Returns the Index Manifest this transaction is bound to, if any.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn bound_manifest(&self) -> Option<&'manifest IndexManifest> {
        self.binding.manifest
    }

    /// Returns the Index Manifest this transaction is bound to, if any.
    #[cfg(not(feature = "test-support"))]
    pub(crate) fn bound_manifest(&self) -> Option<&'manifest IndexManifest> {
        self.binding.manifest
    }

    /// Returns the bound Index Manifest, rejecting a bootstrap binding.
    pub(crate) fn require_manifest(&self) -> Result<&'manifest IndexManifest> {
        self.bound_manifest().ok_or_else(Error::invalid_argument)
    }
}

impl<T> fmt::Debug for ReadLogicalTxn<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReadLogicalTxn")
            .field(
                "index",
                &self.binding.manifest.map(IndexManifest::logical_index_id),
            )
            .finish_non_exhaustive()
    }
}

impl<T: ReadOps> ReadLogicalTxn<'_, T> {
    /// Reads one raw value after validating key scope, returning `None` when absent.
    pub async fn get_raw(&mut self, key: impl Into<Bytes>) -> Result<Option<Bytes>> {
        let key = key.into();
        self.binding.validate_key(&key)?;
        self.raw.get(key).await
    }

    /// Reads raw values in input order after validating key scope, preserving
    /// duplicates and gaps. Dispatches 0 keys as a no-op and 1 key to `get`.
    pub async fn batch_get_raw(&mut self, mut keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        match keys.len() {
            0 => Ok(Vec::new()),
            1 => Ok(vec![self.get_raw(keys.swap_remove(0)).await?]),
            expected => {
                self.binding.validate_keys(&keys)?;
                let values = self.raw.batch_get(keys).await?;
                if values.len() != expected {
                    return Err(Error::new(ErrorKind::Backend));
                }
                Ok(values)
            }
        }
    }

    /// Reads raw `VectorRecord` value bytes for `ids` in input order from this
    /// transaction's snapshot using one contiguous key slab.
    pub(crate) async fn batch_get_raw_records<I>(&mut self, ids: I) -> Result<Vec<Option<Bytes>>>
    where
        I: ExactSizeIterator + Clone,
        I::Item: AsRef<[u8]>,
    {
        let index = self.require_manifest()?.logical_index_id();
        let encoded = keys::encode_record_keys(index, ids)?;
        let expected_len = encoded.len();
        let values = self.raw.batch_get(encoded).await?;
        if values.len() != expected_len {
            return Err(Error::new(ErrorKind::Backend));
        }
        Ok(values)
    }

    /// Encodes `meta_keys` into one contiguous key slab after validating tree
    /// scope against this transaction's Manifest.
    fn encode_meta_keys_slab(
        &self,
        manifest: &IndexManifest,
        meta_keys: &[PartitionMetaKey],
    ) -> Result<Vec<Bytes>> {
        let mut slab_bytes = 0_usize;
        for &meta in meta_keys {
            if !manifest.allows_tree_id(meta.tree_id) {
                return Err(Error::invalid_argument());
            }
            slab_bytes = slab_bytes
                .checked_add(meta.encoded_len())
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
        keys::encode_partition_meta_keys_slab(manifest.logical_index_id(), meta_keys, slab_bytes)
    }

    /// Reads raw partition-metadata values (`Header` or `LeafCounter`) in input
    /// order and scans one bounded raw page per `(range, cursor)` leg in a
    /// single pipelined backend round trip. Keys are packed into one contiguous
    /// slab; an empty request issues no backend call.
    pub(crate) async fn batch_get_and_scan_raw(
        &mut self,
        meta_keys: &[PartitionMetaKey],
        legs: &[(&KeyRange, Option<&Bytes>)],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<RawScanPage>)> {
        let manifest = self.require_manifest()?;
        if meta_keys.is_empty() && legs.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let encoded_keys = if meta_keys.is_empty() {
            Vec::new()
        } else {
            self.encode_meta_keys_slab(manifest, meta_keys)?
        };
        batch_get_and_scan_raw_logical(&mut self.raw, &self.binding, encoded_keys, legs, limits)
            .await
    }

    /// Reads Vector Record groups in input order while preserving duplicates.
    ///
    /// Every input Record ID yields `None` for a fully absent group, the
    /// validated group when `VectorRecord` and `RecordLocation` exist (plus
    /// `OpaquePayload` when requested), or [`ErrorKind::Corruption`] for any
    /// partial group.
    pub async fn read_record_groups(
        &mut self,
        ids: &[Bytes],
        include_payload: bool,
    ) -> Result<Vec<Option<RecordGroupRead>>> {
        let manifest = self.require_manifest()?;
        let encoded = encode_record_group_keys(manifest, ids, include_payload)?;
        let values = self.raw.batch_get(encoded).await?;
        decode_record_groups(manifest, values, ids.len(), include_payload)
    }

    /// Scans one bounded raw page from `range`, enforcing index scope,
    /// range-bound, strict-monotonicity, and advancing-cursor checks.
    pub async fn scan_raw(
        &mut self,
        range: &KeyRange,
        cursor: Option<&Bytes>,
        limits: ScanLimits,
    ) -> Result<RawScanPage> {
        scan_raw_logical(&mut self.raw, &self.binding, range, cursor, limits).await
    }

    /// Scans one bounded raw page from each `(range, cursor)` leg in input order.
    pub(crate) async fn batch_scan_raw(
        &mut self,
        legs: &[(&KeyRange, Option<&Bytes>)],
        limits: ScanLimits,
    ) -> Result<Vec<RawScanPage>> {
        batch_scan_raw_logical(&mut self.raw, &self.binding, legs, limits).await
    }
}

fn op_value(op: &MutationOp) -> Option<&Bytes> {
    match op {
        MutationOp::Put(bytes) | MutationOp::Add(bytes) => Some(bytes),
        MutationOp::Delete => None,
    }
}

/// A deterministic, bounded set of point mutations and optional range clears.
pub struct MutationBuilder<'manifest> {
    binding: LogicalBinding<'manifest>,
    hard_limits: HardLimits,
    budget: AdmissionBudget,
    max_affected_bytes: usize,
    entries: BTreeMap<Bytes, MutationOp>,
    clear_ranges: Vec<KeyRange>,
    size: TransactionSize,
    affected_bytes: usize,
}

impl MutationBuilder<'static> {
    /// Creates a builder for namespace, Manifest, and Bulk Build metadata;
    /// serving keys require an index-bound builder.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn bootstrap(hard_limits: HardLimits, budget: AdmissionBudget) -> Self {
        Self::new(LogicalBinding::bootstrap(), hard_limits, budget)
    }
}

impl<'manifest> MutationBuilder<'manifest> {
    /// Creates a builder bound to one supported Index Manifest.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn for_index(
        manifest: &'manifest IndexManifest,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
    ) -> Self {
        Self::new(LogicalBinding::for_index(manifest), hard_limits, budget)
    }

    #[cfg(any(test, feature = "test-support"))]
    fn new(
        binding: LogicalBinding<'manifest>,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
    ) -> Self {
        Self::with_max_affected(binding, hard_limits, budget, MAX_TXN_AFFECTED_BYTES)
    }

    fn with_max_affected(
        binding: LogicalBinding<'manifest>,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
        max_affected_bytes: usize,
    ) -> Self {
        Self {
            binding,
            hard_limits,
            budget,
            max_affected_bytes,
            entries: BTreeMap::new(),
            clear_ranges: Vec::new(),
            size: TransactionSize::default(),
            affected_bytes: 0,
        }
    }

    fn check_budget_with(
        budget: AdmissionBudget,
        max_affected_bytes: usize,
        next: TransactionSize,
        next_clear_ranges: usize,
        next_affected: usize,
    ) -> Result<()> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        if next_affected > max_affected_bytes {
            return Err(limit());
        }
        let endpoints = next
            .mutations
            .checked_add(next_clear_ranges)
            .ok_or_else(limit)?;
        let physical_bytes = endpoints
            .checked_mul(budget.mutation_key_overhead_bytes)
            .and_then(|overhead| next.bytes.checked_add(overhead))
            .ok_or_else(limit)?;
        TransactionSize {
            mutations: next.mutations,
            bytes: physical_bytes,
        }
        .check_budget(budget)
    }

    /// Returns the exact final size of this builder's queued mutations.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn size(&self) -> TransactionSize {
        self.size
    }

    /// Returns the backend hard limits bound to this builder.
    #[must_use]
    pub(crate) const fn hard_limits(&self) -> HardLimits {
        self.hard_limits
    }

    /// Returns the bound Index Manifest, rejecting a bootstrap builder.
    pub(crate) fn require_manifest(&self) -> Result<&'manifest IndexManifest> {
        self.binding.manifest.ok_or_else(Error::invalid_argument)
    }

    /// Conservative affected-data cost of this builder's queued writes and range
    /// clears, including physical key prefixes, conflict endpoints, and framing.
    pub(crate) fn affected_bytes(&self) -> Result<usize> {
        Ok(self.affected_bytes)
    }

    /// Queues a scope-validated put of canonical bytes, superseding an earlier
    /// mutation to the same key.
    pub fn put_bytes(&mut self, key: impl Into<Bytes>, value: impl Into<Bytes>) -> Result<()> {
        let key = key.into();
        self.binding.validate_key(&key)?;
        self.queue(key, MutationOp::Put(value.into()))
    }

    /// Queues a scope-validated delete, superseding an earlier mutation to the
    /// same key.
    pub fn delete_bytes(&mut self, key: impl Into<Bytes>) -> Result<()> {
        let key = key.into();
        self.binding.validate_key(&key)?;
        self.queue(key, MutationOp::Delete)
    }

    /// Queues one scope-validated commutative little-endian add, folding into
    /// an earlier add or put of the same key. Adding to a key this builder
    /// deletes returns `Corruption`.
    pub fn add_bytes(&mut self, key: impl Into<Bytes>, operand: Bytes) -> Result<()> {
        let key = key.into();
        self.binding.validate_key(&key)?;
        let write = match self.entries.get(&key) {
            None => MutationOp::Add(operand),
            Some(MutationOp::Add(previous)) => MutationOp::Add(add_le(Some(previous), &operand)),
            Some(MutationOp::Put(previous)) => MutationOp::Put(add_le(Some(previous), &operand)),
            Some(MutationOp::Delete) => return Err(Error::new(ErrorKind::Corruption)),
        };
        self.queue(key, write)
    }

    /// Queues one commutative change to a leaf's `LeafCounter`, folding into an
    /// earlier add or put of the same counter.
    pub(crate) fn add_leaf_counter(
        &mut self,
        index: LogicalIndexId,
        tree_id: TreeId,
        partition: PartitionKey,
        delta: LeafCounterDelta,
    ) -> Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        let key = keys::leaf_counter_key(index, tree_id, partition);
        self.add_bytes(key, delta.operand())
    }

    /// Queues a scope-validated transactional range clear, charging its exact
    /// endpoint bytes, per-endpoint key overhead, and conservative affected
    /// bytes against the builder's hard limits and admission budget.
    pub fn clear_range(&mut self, range: KeyRange) -> Result<()> {
        self.binding.validate_range(&range)?;
        check_hard_limits(self.hard_limits, range.start(), None)?;
        check_hard_limits(self.hard_limits, range.end(), None)?;
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let bytes = range
            .start()
            .len()
            .checked_add(range.end().len())
            .ok_or_else(limit)?;
        let delta_affected = clear_range_affected_bytes(
            range.start().len(),
            range.end().len(),
            self.budget.mutation_key_overhead_bytes,
        )?;
        let next = TransactionSize {
            mutations: self.size.mutations.checked_add(1).ok_or_else(limit)?,
            bytes: self.size.bytes.checked_add(bytes).ok_or_else(limit)?,
        };
        let next_clear_ranges = self.clear_ranges.len().checked_add(1).ok_or_else(limit)?;
        let next_affected = self
            .affected_bytes
            .checked_add(delta_affected)
            .ok_or_else(limit)?;
        Self::check_budget_with(
            self.budget,
            self.max_affected_bytes,
            next,
            next_clear_ranges,
            next_affected,
        )?;
        self.clear_ranges.push(range);
        self.size = next;
        self.affected_bytes = next_affected;
        Ok(())
    }

    /// Coalesces mutations by key while charging only their final buffered footprint.
    /// Admission failure leaves both the previous mutation and its accounting unchanged.
    fn queue(&mut self, key: Bytes, write: MutationOp) -> Result<()> {
        check_hard_limits(self.hard_limits, &key, op_value(&write))?;
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let new_bytes = mutation_bytes(&key, op_value(&write))?;
        let new_affected = mutation_affected_bytes(
            key.len(),
            op_value(&write).map_or(0, Bytes::len),
            self.budget.mutation_key_overhead_bytes,
        )?;
        let (next, next_affected) = match self.entries.entry(key) {
            Entry::Occupied(mut entry) => {
                let old_bytes = mutation_bytes(entry.key(), op_value(entry.get()))?;
                let old_affected = mutation_affected_bytes(
                    entry.key().len(),
                    op_value(entry.get()).map_or(0, Bytes::len),
                    self.budget.mutation_key_overhead_bytes,
                )?;
                let bytes = self
                    .size
                    .bytes
                    .checked_sub(old_bytes)
                    .and_then(|bytes| bytes.checked_add(new_bytes))
                    .ok_or_else(limit)?;
                let affected = self
                    .affected_bytes
                    .checked_sub(old_affected)
                    .and_then(|bytes| bytes.checked_add(new_affected))
                    .ok_or_else(limit)?;
                let next = TransactionSize {
                    mutations: self.size.mutations,
                    bytes,
                };
                Self::check_budget_with(
                    self.budget,
                    self.max_affected_bytes,
                    next,
                    self.clear_ranges.len(),
                    affected,
                )?;
                entry.insert(write);
                (next, affected)
            }
            Entry::Vacant(entry) => {
                let next = TransactionSize {
                    mutations: self.size.mutations.checked_add(1).ok_or_else(limit)?,
                    bytes: self.size.bytes.checked_add(new_bytes).ok_or_else(limit)?,
                };
                let affected = self
                    .affected_bytes
                    .checked_add(new_affected)
                    .ok_or_else(limit)?;
                Self::check_budget_with(
                    self.budget,
                    self.max_affected_bytes,
                    next,
                    self.clear_ranges.len(),
                    affected,
                )?;
                entry.insert(write);
                (next, affected)
            }
        };
        self.size = next;
        self.affected_bytes = next_affected;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn into_backend_mutations(self) -> Vec<Mutation> {
        self.entries
            .into_iter()
            .map(|(key, write)| match write {
                MutationOp::Put(value) => Mutation::Put { key, value },
                MutationOp::Delete => Mutation::Delete { key },
                MutationOp::Add(operand) => Mutation::Add { key, operand },
            })
            .collect()
    }

    fn into_parts(self) -> (Vec<Mutation>, Vec<KeyRange>) {
        let clear_ranges = self.clear_ranges;
        let mutations = self
            .entries
            .into_iter()
            .map(|(key, write)| match write {
                MutationOp::Put(value) => Mutation::Put { key, value },
                MutationOp::Delete => Mutation::Delete { key },
                MutationOp::Add(operand) => Mutation::Add { key, operand },
            })
            .collect();
        (mutations, clear_ranges)
    }
}

impl fmt::Debug for MutationBuilder<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MutationBuilder")
            .field(
                "index",
                &self.binding.manifest.map(IndexManifest::logical_index_id),
            )
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

/// Conservative affected-data byte ceiling per write transaction (`8 MiB`),
/// leaving headroom below FoundationDB's `10 MB` hard affected-data limit.
pub(crate) const MAX_TXN_AFFECTED_BYTES: usize = 8 * 1024 * 1024;

pub(crate) fn mutation_affected_bytes(
    key_len: usize,
    value_len: usize,
    key_overhead: usize,
) -> Result<usize> {
    key_len
        .checked_add(key_overhead)
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_add(value_len))
        .and_then(|n| n.checked_add(64))
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
}

/// Conservative affected-data bytes for one transactional range clear.
pub(crate) fn clear_range_affected_bytes(
    start_len: usize,
    end_len: usize,
    key_overhead: usize,
) -> Result<usize> {
    let endpoints = start_len
        .checked_add(end_len)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    endpoints
        .checked_add(
            key_overhead
                .checked_mul(2)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
        )
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_add(64))
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
}

fn mutation_bytes(key: &Bytes, value: Option<&Bytes>) -> Result<usize> {
    key.len()
        .checked_add(value.map_or(0, Bytes::len))
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
}

fn check_hard_limits(limits: HardLimits, key: &[u8], value: Option<&Bytes>) -> Result<()> {
    if key.len() > limits.max_key_bytes
        || value.is_some_and(|value| value.len() > limits.max_value_bytes)
    {
        Err(Error::new(ErrorKind::LimitExceeded))
    } else {
        Ok(())
    }
}

/// A write transaction exposing scope-validated raw reads, conflict protection,
/// and terminal [`MutationBuilder`] application.
///
/// Point reads are served through a transaction-local snapshot cache: the first
/// read of a key hits the backend, and later reads reuse the cached raw bytes.
/// Conflict protection is tracked separately from reads, so an update-protected
/// read of a cached key protects it locally without a second backend read.
/// Applying writes via [`apply_final`](Self::apply_final) clears `read_cache`
/// so any subsequent read falls through to the backend's native
/// read-your-writes view; [`clear_range`](Self::clear_range) invalidates only
/// cached entries inside the cleared range.
pub struct WriteLogicalTxn<'manifest, T> {
    raw: T,
    binding: LogicalBinding<'manifest>,
    hard_limits: HardLimits,
    budget: AdmissionBudget,
    size: TransactionSize,
    /// Number of `clear_range` operations already staged in this transaction.
    /// Each `clear_range` counts as one logical mutation in `size.mutations`
    /// but carries two physical key endpoints (`2 * mutation_key_overhead_bytes`).
    clear_ranges: usize,
    affected_bytes: usize,
    read_cache: BTreeMap<Bytes, Option<Bytes>>,
    /// Encoded keys already protected in the backend transaction.
    protected: BTreeSet<Bytes>,
}

impl<T> WriteLogicalTxn<'static, T> {
    /// Binds a write transaction to namespace, Manifest, and Bulk Build metadata;
    /// serving keys require an index-bound transaction.
    #[must_use]
    pub fn bootstrap(raw: T, hard_limits: HardLimits, budget: AdmissionBudget) -> Self {
        Self::new(raw, LogicalBinding::bootstrap(), hard_limits, budget)
    }

    /// Rebinds a bootstrap write transaction to atomically drop one Logical Index,
    /// preserving already-established read conflicts, cached reads, and budget accounting.
    pub(crate) fn rebind_for_drop<'manifest>(
        self,
        manifest: &'manifest IndexManifest,
    ) -> WriteLogicalTxn<'manifest, T> {
        WriteLogicalTxn {
            raw: self.raw,
            binding: LogicalBinding::for_drop(manifest),
            hard_limits: self.hard_limits,
            budget: self.budget,
            size: self.size,
            clear_ranges: self.clear_ranges,
            affected_bytes: self.affected_bytes,
            read_cache: self.read_cache,
            protected: self.protected,
        }
    }
}

impl<'manifest, T> WriteLogicalTxn<'manifest, T> {
    /// Binds a write transaction to one supported Index Manifest.
    #[must_use]
    pub fn for_index(
        raw: T,
        manifest: &'manifest IndexManifest,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
    ) -> Self {
        Self::new(
            raw,
            LogicalBinding::for_index(manifest),
            hard_limits,
            budget,
        )
    }

    fn new(
        raw: T,
        binding: LogicalBinding<'manifest>,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
    ) -> Self {
        Self {
            raw,
            binding,
            hard_limits,
            budget,
            size: TransactionSize::default(),
            clear_ranges: 0,
            affected_bytes: 0,
            read_cache: BTreeMap::new(),
            protected: BTreeSet::new(),
        }
    }

    /// Seeds the transaction-local read cache with raw snapshot values fetched
    /// alongside Manifest validation in RTT 1.
    pub(crate) fn seed_read_cache(&mut self, keys: Vec<Bytes>, values: Vec<Option<Bytes>>) {
        debug_assert_eq!(keys.len(), values.len());
        for (key, value) in keys.into_iter().zip(values) {
            self.read_cache.insert(key, value);
        }
    }

    /// Returns the exact mutation work already applied to this transaction.
    #[must_use]
    pub const fn size(&self) -> TransactionSize {
        self.size
    }

    /// Conservative affected-data work already issued, including physical key
    /// prefixes, protected-read conflict endpoints, and mutation framing.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn affected_bytes(&self) -> usize {
        self.affected_bytes
    }

    fn affected_key_bytes(&self, key: &[u8], copies: usize) -> Result<usize> {
        key.len()
            .checked_add(self.budget.mutation_key_overhead_bytes)
            .and_then(|n| n.checked_mul(copies))
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    fn add_affected(&self, bytes: usize) -> Result<usize> {
        let next = self
            .affected_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        if next > MAX_TXN_AFFECTED_BYTES {
            return Err(Error::new(ErrorKind::LimitExceeded));
        }
        Ok(next)
    }

    fn physical_bytes(&self) -> usize {
        self.size
            .mutations
            .saturating_add(self.clear_ranges)
            .saturating_mul(self.budget.mutation_key_overhead_bytes)
            .saturating_add(self.size.bytes)
    }

    /// Returns the Index Manifest this transaction is bound to, if any.
    #[cfg(feature = "test-support")]
    #[must_use]
    pub fn bound_manifest(&self) -> Option<&'manifest IndexManifest> {
        self.binding.manifest
    }

    /// Returns the Index Manifest this transaction is bound to, if any.
    #[cfg(not(feature = "test-support"))]
    pub(crate) fn bound_manifest(&self) -> Option<&'manifest IndexManifest> {
        self.binding.manifest
    }

    /// Returns the bound Index Manifest, rejecting a bootstrap binding.
    pub(crate) fn require_manifest(&self) -> Result<&'manifest IndexManifest> {
        self.bound_manifest().ok_or_else(Error::invalid_argument)
    }

    /// Unwraps the raw transaction for white-box unit-test inspection.
    #[cfg(test)]
    pub(crate) fn into_raw(self) -> T {
        self.raw
    }

    /// Creates a builder bounded by this transaction's remaining budget.
    #[must_use]
    pub fn mutations(&self) -> MutationBuilder<'manifest> {
        let remaining = AdmissionBudget {
            max_mutations: self
                .budget
                .max_mutations
                .saturating_sub(self.size.mutations),
            max_mutation_bytes: self
                .budget
                .max_mutation_bytes
                .saturating_sub(self.physical_bytes()),
            mutation_key_overhead_bytes: self.budget.mutation_key_overhead_bytes,
        };
        let remaining_affected = MAX_TXN_AFFECTED_BYTES.saturating_sub(self.affected_bytes);
        MutationBuilder::with_max_affected(
            self.binding,
            self.hard_limits,
            remaining,
            remaining_affected,
        )
    }

    fn check_stage(
        &self,
        extra_mutations: usize,
        extra_logical_bytes: usize,
        extra_key_endpoints: usize,
        extra_affected_bytes: usize,
    ) -> Result<(TransactionSize, usize)> {
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let next_mutations = self
            .size
            .mutations
            .checked_add(extra_mutations)
            .ok_or_else(limit)?;
        if next_mutations > self.budget.max_mutations {
            return Err(limit());
        }
        let next_logical_bytes = self
            .size
            .bytes
            .checked_add(extra_logical_bytes)
            .ok_or_else(limit)?;
        let total_endpoints = self
            .size
            .mutations
            .checked_add(self.clear_ranges)
            .and_then(|n| n.checked_add(extra_key_endpoints))
            .ok_or_else(limit)?;
        let total_physical = total_endpoints
            .checked_mul(self.budget.mutation_key_overhead_bytes)
            .and_then(|overhead| next_logical_bytes.checked_add(overhead))
            .ok_or_else(limit)?;
        if total_physical > self.budget.max_mutation_bytes {
            return Err(limit());
        }
        let next_affected = self.add_affected(extra_affected_bytes)?;
        Ok((
            TransactionSize {
                mutations: next_mutations,
                bytes: next_logical_bytes,
            },
            next_affected,
        ))
    }

    fn can_stage(
        &self,
        extra_mutations: usize,
        extra_logical_bytes: usize,
        extra_key_endpoints: usize,
        extra_affected_bytes: usize,
    ) -> bool {
        self.check_stage(
            extra_mutations,
            extra_logical_bytes,
            extra_key_endpoints,
            extra_affected_bytes,
        )
        .is_ok()
    }

    fn clear_range_cost(&self, range: &KeyRange) -> Result<(usize, usize)> {
        let start_len = range.start().len();
        let end_len = range.end().len();
        let bytes = start_len
            .checked_add(end_len)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let affected = clear_range_affected_bytes(
            start_len,
            end_len,
            self.budget.mutation_key_overhead_bytes,
        )?;
        Ok((bytes, affected))
    }

    /// Checks whether applying `builder` plus an optional trailing `clear_range`
    /// fits within this transaction's remaining mutation count, physical mutation
    /// bytes (including adapter per-key overhead), and conservative affected-data
    /// ceiling without mutating transaction state.
    pub(crate) fn can_apply_with_clear(
        &self,
        builder: &MutationBuilder<'_>,
        clear_range: Option<&KeyRange>,
    ) -> bool {
        self.can_protect_and_apply_with_clear(&[], builder, clear_range)
    }

    /// Like [`Self::can_apply_with_clear`], also accounting for the affected-data
    /// cost of protecting `protect_keys` before applying `builder`.
    pub(crate) fn can_protect_and_apply_with_clear(
        &self,
        protect_keys: &[&[u8]],
        builder: &MutationBuilder<'_>,
        clear_range: Option<&KeyRange>,
    ) -> bool {
        let check = || -> Option<bool> {
            let mut protect_affected = 0_usize;
            for (idx, &key) in protect_keys.iter().enumerate() {
                if self.protected.contains(key) || protect_keys[..idx].contains(&key) {
                    continue;
                }
                protect_affected =
                    protect_affected.checked_add(self.affected_key_bytes(key, 2).ok()?)?;
            }
            let clear_count = usize::from(clear_range.is_some());
            let extra_mutations = builder.size.mutations.checked_add(clear_count)?;
            let (clear_bytes, clear_endpoints, clear_affected) = match clear_range {
                Some(range) => {
                    let (bytes, affected) = self.clear_range_cost(range).ok()?;
                    (bytes, 2, affected)
                }
                None => (0, 0, 0),
            };
            let extra_logical_bytes = builder.size.bytes.checked_add(clear_bytes)?;
            let extra_key_endpoints = builder
                .size
                .mutations
                .checked_add(builder.clear_ranges.len())?
                .checked_add(clear_endpoints)?;
            let extra_affected = builder
                .affected_bytes()
                .ok()?
                .checked_add(clear_affected)?
                .checked_add(protect_affected)?;
            Some(self.can_stage(
                extra_mutations,
                extra_logical_bytes,
                extra_key_endpoints,
                extra_affected,
            ))
        };
        check().unwrap_or(false)
    }

    /// Returns the backend's declared per-key and per-value hard limits.
    pub(crate) const fn hard_limits(&self) -> HardLimits {
        self.hard_limits
    }
}

impl<T> fmt::Debug for WriteLogicalTxn<'_, T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WriteLogicalTxn")
            .field(
                "index",
                &self.binding.manifest.map(IndexManifest::logical_index_id),
            )
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

impl<T: WriteTxn> WriteLogicalTxn<'_, T> {
    /// Reads one raw value from the transaction snapshot (serving repeats from
    /// `read_cache`), without establishing a conflict.
    pub async fn get_raw(&mut self, key: impl Into<Bytes>) -> Result<Option<Bytes>> {
        let key = key.into();
        self.binding.validate_key(&key)?;
        self.get_raw_inner(key, false).await
    }

    /// Reads one raw value and establishes a point conflict on its key.
    pub async fn get_raw_for_update(&mut self, key: impl Into<Bytes>) -> Result<Option<Bytes>> {
        let key = key.into();
        self.binding.validate_key(&key)?;
        self.get_raw_inner(key, true).await
    }

    /// Reads raw values in input order without establishing conflicts, serving
    /// cache hits locally and fetching only misses.
    pub async fn batch_get_raw(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.binding.validate_keys(&keys)?;
        self.batch_get_raw_inner(keys, false).await
    }

    /// Reads raw values and establishes point conflicts in input order.
    pub async fn batch_get_raw_for_update(
        &mut self,
        keys: Vec<Bytes>,
    ) -> Result<Vec<Option<Bytes>>> {
        self.binding.validate_keys(&keys)?;
        self.batch_get_raw_inner(keys, true).await
    }

    /// Protects `keys` without reading them; already protected keys cost nothing.
    pub fn protect(&mut self, keys: Vec<Bytes>) -> Result<()> {
        self.binding.validate_keys(&keys)?;
        self.protect_encoded(keys)
    }

    /// Protects every key in `range` without reading it.
    pub(crate) fn protect_range(&mut self, range: &KeyRange) -> Result<()> {
        self.binding.validate_range(range)?;
        if range.is_empty() {
            return Ok(());
        }
        let range_affected = range
            .start()
            .len()
            .checked_add(range.end().len())
            .and_then(|n| n.checked_add(self.budget.mutation_key_overhead_bytes.checked_mul(2)?))
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let next_affected = self.add_affected(range_affected)?;
        self.raw.protect_range(range)?;
        self.affected_bytes = next_affected;
        Ok(())
    }

    fn protect_encoded(&mut self, keys: Vec<Bytes>) -> Result<()> {
        let mut fresh: Vec<Bytes> = keys
            .into_iter()
            .filter(|key| !self.protected.contains(key))
            .collect();
        fresh.sort_unstable();
        fresh.dedup();
        if fresh.is_empty() {
            return Ok(());
        }
        let delta_affected = fresh.iter().try_fold(0_usize, |total, key| {
            total
                .checked_add(self.affected_key_bytes(key, 2)?)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
        })?;
        let next_affected = self.add_affected(delta_affected)?;
        self.raw.protect(&fresh)?;
        self.affected_bytes = next_affected;
        self.protected.extend(fresh);
        Ok(())
    }

    async fn get_raw_inner(&mut self, key: Bytes, for_update: bool) -> Result<Option<Bytes>> {
        let value = match self.read_cache.get(&key) {
            Some(value) => value.clone(),
            None => {
                let value = self.raw.get(key.clone()).await?;
                self.read_cache.insert(key.clone(), value.clone());
                value
            }
        };
        if for_update {
            self.protect_encoded(vec![key])?;
        }
        Ok(value)
    }

    async fn batch_get_raw_inner(
        &mut self,
        keys: Vec<Bytes>,
        for_update: bool,
    ) -> Result<Vec<Option<Bytes>>> {
        let mut values: Vec<Option<Bytes>> = Vec::with_capacity(keys.len());
        let mut missing = Vec::new();
        for (index, key) in keys.iter().enumerate() {
            match self.read_cache.get(key) {
                Some(value) => values.push(value.clone()),
                None => {
                    missing.push((index, key.clone()));
                    values.push(None);
                }
            }
        }
        if !missing.is_empty() {
            missing.sort_unstable_by(|a, b| a.1.cmp(&b.1));
            let mut missing_keys: Vec<_> = missing.iter().map(|(_, key)| key.clone()).collect();
            missing_keys.dedup();
            let missing_count = missing_keys.len();
            let fetched = self.raw.batch_get(missing_keys).await?;
            if fetched.len() != missing_count {
                return Err(Error::new(ErrorKind::Backend));
            }
            for (positions, value) in missing.chunk_by(|a, b| a.1 == b.1).zip(fetched) {
                self.read_cache
                    .insert(positions[0].1.clone(), value.clone());
                for (index, _) in positions {
                    values[*index] = value.clone();
                }
            }
        }
        if for_update {
            self.protect_encoded(keys)?;
        }
        Ok(values)
    }

    /// Scans one bounded raw page from `range`.
    pub async fn scan_raw(
        &mut self,
        range: &KeyRange,
        cursor: Option<&Bytes>,
        limits: ScanLimits,
    ) -> Result<RawScanPage> {
        scan_raw_logical(&mut self.raw, &self.binding, range, cursor, limits).await
    }

    /// Reads uncached `keys` into `read_cache` (without protecting them) and
    /// scans one bounded raw page per `(range, cursor)` leg in one pipelined
    /// backend round trip. Already cached keys are served directly from
    /// `read_cache` without re-reading them from the backend.
    pub(crate) async fn batch_get_and_scan_raw(
        &mut self,
        keys: Vec<Bytes>,
        legs: &[(&KeyRange, Option<&Bytes>)],
        limits: ScanLimits,
    ) -> Result<(Vec<Option<Bytes>>, Vec<RawScanPage>)> {
        self.binding.validate_keys(&keys)?;
        let mut values: Vec<Option<Bytes>> = Vec::with_capacity(keys.len());
        let mut missing = Vec::new();
        for (index, key) in keys.iter().enumerate() {
            match self.read_cache.get(key) {
                Some(value) => values.push(value.clone()),
                None => {
                    missing.push((index, key.clone()));
                    values.push(None);
                }
            }
        }
        missing.sort_unstable_by(|a, b| a.1.cmp(&b.1));
        let mut missing_keys: Vec<_> = missing.iter().map(|(_, key)| key.clone()).collect();
        missing_keys.dedup();
        let (fetched, pages) = batch_get_and_scan_raw_logical(
            &mut self.raw,
            &self.binding,
            missing_keys,
            legs,
            limits,
        )
        .await?;
        for (positions, value) in missing.chunk_by(|a, b| a.1 == b.1).zip(fetched) {
            self.read_cache
                .insert(positions[0].1.clone(), value.clone());
            for (index, _) in positions {
                values[*index] = value.clone();
            }
        }
        Ok((values, pages))
    }

    /// Scans one bounded raw page from each `(range, cursor)` leg in input order.
    pub(crate) async fn batch_scan_raw(
        &mut self,
        legs: &[(&KeyRange, Option<&Bytes>)],
        limits: ScanLimits,
    ) -> Result<Vec<RawScanPage>> {
        batch_scan_raw_logical(&mut self.raw, &self.binding, legs, limits).await
    }

    /// Applies one scope-validated put via [`Self::apply_final`].
    pub async fn put_bytes(
        &mut self,
        key: impl Into<Bytes>,
        value: impl Into<Bytes>,
    ) -> Result<()> {
        let mut mutations = self.mutations();
        mutations.put_bytes(key, value)?;
        self.apply_final(mutations).await
    }

    /// Applies one scope-validated delete via [`Self::apply_final`].
    pub async fn delete_bytes(&mut self, key: impl Into<Bytes>) -> Result<()> {
        let mut mutations = self.mutations();
        mutations.delete_bytes(key)?;
        self.apply_final(mutations).await
    }

    /// Checks whether staging one point `delete_bytes(key)` fits within this
    /// transaction's remaining mutation, physical byte, hard-limit, and
    /// affected-data budgets without mutating transaction state.
    pub(crate) fn can_delete(&self, key: &[u8]) -> bool {
        let check = || -> Option<bool> {
            self.binding.validate_key(key).ok()?;
            check_hard_limits(self.hard_limits, key, None).ok()?;
            let affected =
                mutation_affected_bytes(key.len(), 0, self.budget.mutation_key_overhead_bytes)
                    .ok()?;
            Some(self.can_stage(1, key.len(), 1, affected))
        };
        check().unwrap_or(false)
    }

    /// Checks whether staging `clear_range(range)` fits within this
    /// transaction's remaining mutation, physical byte, hard-limit, and
    /// affected-data budgets without mutating transaction state.
    pub(crate) fn can_clear_range(&self, range: &KeyRange) -> bool {
        let check = || -> Option<bool> {
            self.binding.validate_range(range).ok()?;
            check_hard_limits(self.hard_limits, range.start(), None).ok()?;
            check_hard_limits(self.hard_limits, range.end(), None).ok()?;
            let (logical_bytes, affected) = self.clear_range_cost(range).ok()?;
            Some(self.can_stage(1, logical_bytes, 2, affected))
        };
        check().unwrap_or(false)
    }

    /// Validates `builder` against this transaction's binding, hard limits,
    /// and remaining admission budget, returning `(next_size, next_affected,
    /// extra_clear_ranges)` when non-empty.
    fn prepare_apply(
        &self,
        builder: &MutationBuilder<'_>,
    ) -> Result<Option<(TransactionSize, usize, usize)>> {
        if !self.binding.compatible_with(&builder.binding) {
            return Err(Error::invalid_argument());
        }
        if builder.entries.is_empty() && builder.clear_ranges.is_empty() {
            return Ok(None);
        }
        if builder.hard_limits.max_key_bytes > self.hard_limits.max_key_bytes
            || builder.hard_limits.max_value_bytes > self.hard_limits.max_value_bytes
        {
            for (key, write) in &builder.entries {
                check_hard_limits(self.hard_limits, key, op_value(write))?;
            }
            for range in &builder.clear_ranges {
                check_hard_limits(self.hard_limits, range.start(), None)?;
                check_hard_limits(self.hard_limits, range.end(), None)?;
            }
        }
        let extra_endpoints = builder
            .size
            .mutations
            .checked_add(builder.clear_ranges.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let (next, next_affected) = self.check_stage(
            builder.size.mutations,
            builder.size.bytes,
            extra_endpoints,
            builder.affected_bytes()?,
        )?;
        Ok(Some((next, next_affected, builder.clear_ranges.len())))
    }

    /// Applies a validated [`MutationBuilder`] in canonical encoded-key order,
    /// executing any queued point mutations followed by any queued range clears,
    /// and clears `read_cache` so any subsequent read falls through to the
    /// backend's native read-your-writes view.
    pub async fn apply_final(&mut self, builder: MutationBuilder<'_>) -> Result<()> {
        let Some((next, next_affected, clear_count)) = self.prepare_apply(&builder)? else {
            return Ok(());
        };
        let (mutations, clear_ranges) = builder.into_parts();
        if !mutations.is_empty() {
            self.raw.batch_mutate(mutations).await?;
        }
        for range in &clear_ranges {
            self.raw.clear_range(range).await?;
        }
        self.read_cache.clear();
        self.size = next;
        self.clear_ranges = self.clear_ranges.saturating_add(clear_count);
        self.affected_bytes = next_affected;
        Ok(())
    }

    /// Applies a pre-encoded, strictly key-sorted batch of blind puts directly
    /// without rebuilding a `BTreeMap` or populating `read_cache`.
    pub async fn apply_sorted_blind_puts(&mut self, kvs: &[(Bytes, Bytes)]) -> Result<()> {
        let (Some((first, _)), Some((last, _))) = (kvs.first(), kvs.last()) else {
            return Ok(());
        };
        let Some(manifest) = self.binding.manifest else {
            return Err(Error::invalid_argument());
        };
        let serving = keys::serving_data_range(manifest.logical_index_id());
        if first.as_ref() < serving.start() || last.as_ref() >= serving.end() {
            return Err(Error::invalid_argument());
        }
        let mut total_bytes = 0_usize;
        let mut total_affected = 0_usize;
        let mut prev_key: Option<&Bytes> = None;
        for (key, value) in kvs {
            if prev_key.is_some_and(|prev| prev >= key) {
                return Err(Error::invalid_argument());
            }
            prev_key = Some(key);
            check_hard_limits(self.hard_limits, key, Some(value))?;
            total_bytes = total_bytes
                .checked_add(mutation_bytes(key, Some(value))?)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let item_affected = mutation_affected_bytes(
                key.len(),
                value.len(),
                self.budget.mutation_key_overhead_bytes,
            )?;
            total_affected = total_affected
                .checked_add(item_affected)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
        let (next, next_affected) =
            self.check_stage(kvs.len(), total_bytes, kvs.len(), total_affected)?;
        self.raw.put_sorted_run(kvs).await?;
        self.read_cache.retain(|cached, _| {
            cached < first || cached > last || kvs.binary_search_by(|(k, _)| k.cmp(cached)).is_err()
        });
        self.size = next;
        self.affected_bytes = next_affected;
        Ok(())
    }

    /// Stages a backend-built [`BulkRun`] for atomic, conflict-validated
    /// ingestion at commit time.
    pub async fn ingest_bulk_run(&mut self, run: &T::BulkRun) -> Result<()> {
        let Some((first, last)) = run.key_bounds() else {
            return Ok(());
        };
        let Some(manifest) = self.binding.manifest else {
            return Err(Error::invalid_argument());
        };
        let serving = keys::serving_data_range(manifest.logical_index_id());
        if first > last || first < serving.start() || last >= serving.end() {
            return Err(Error::invalid_argument());
        }
        self.raw.ingest_bulk_run(run).await?;
        self.read_cache.clear();
        Ok(())
    }

    /// Clears one scope-validated key range transactionally.
    pub async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
        self.binding.validate_range(range)?;
        check_hard_limits(self.hard_limits, range.start(), None)?;
        check_hard_limits(self.hard_limits, range.end(), None)?;
        let (bytes, range_affected) = self.clear_range_cost(range)?;
        let (next, next_affected) = self.check_stage(1, bytes, 2, range_affected)?;
        self.raw.clear_range(range).await?;
        self.affected_bytes = next_affected;
        self.read_cache.retain(|k, _| !range.contains(k.as_ref()));
        self.size = next;
        self.clear_ranges = self.clear_ranges.saturating_add(1);
        Ok(())
    }

    /// Commits every read and mutation atomically, consuming the transaction.
    pub async fn commit(self) -> Result<()> {
        self.raw.commit().await
    }

    /// Commits after coordinating the Runtime's native commit boundary.
    pub async fn commit_with(self, start: CommitStart) -> Result<()> {
        self.raw.commit_with(start).await
    }

    /// Abandons every mutation, consuming the transaction.
    pub async fn rollback(self) {
        self.raw.rollback().await;
    }
}

/// The raw read surface both logical transaction kinds expose.
pub(crate) trait LogicalReader {
    /// Reads raw values in input order while preserving duplicates and gaps.
    fn batch_get_raw(
        &mut self,
        keys: Vec<Bytes>,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>>> + Send;

    /// Scans one bounded raw page from each `(range, cursor)` leg in input order.
    fn batch_scan_raw(
        &mut self,
        legs: &[(&KeyRange, Option<&Bytes>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<RawScanPage>>> + Send;
}

impl<T: ReadOps> LogicalReader for ReadLogicalTxn<'_, T> {
    fn batch_get_raw(
        &mut self,
        keys: Vec<Bytes>,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>>> + Send {
        ReadLogicalTxn::batch_get_raw(self, keys)
    }

    fn batch_scan_raw(
        &mut self,
        legs: &[(&KeyRange, Option<&Bytes>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<RawScanPage>>> + Send {
        ReadLogicalTxn::batch_scan_raw(self, legs, limits)
    }
}

impl<T: WriteTxn> LogicalReader for WriteLogicalTxn<'_, T> {
    fn batch_get_raw(
        &mut self,
        keys: Vec<Bytes>,
    ) -> impl Future<Output = Result<Vec<Option<Bytes>>>> + Send {
        WriteLogicalTxn::batch_get_raw(self, keys)
    }

    fn batch_scan_raw(
        &mut self,
        legs: &[(&KeyRange, Option<&Bytes>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<RawScanPage>>> + Send {
        WriteLogicalTxn::batch_scan_raw(self, legs, limits)
    }
}

#[cfg(test)]
mod tests {
    use crate::api::IndexName;
    use crate::storage::values::{IndexLifecycle, StoredHeader};

    use super::*;

    #[test]
    fn mutation_builder_emits_canonical_key_order() {
        let mut builder = MutationBuilder::bootstrap(
            HardLimits {
                max_key_bytes: 1_024,
                max_value_bytes: 1_024,
            },
            AdmissionBudget {
                max_mutations: 2,
                max_mutation_bytes: 2_048,
                mutation_key_overhead_bytes: 0,
            },
        );
        let key_z = keys::name_directory_key(&IndexName::new("z").expect("valid name"));
        let key_a = keys::name_directory_key(&IndexName::new("a").expect("valid name"));
        builder.delete_bytes(key_z.clone()).expect("queue z");
        builder.delete_bytes(key_a.clone()).expect("queue a");

        let keys = builder
            .into_backend_mutations()
            .into_iter()
            .map(|mutation| match mutation {
                Mutation::Put { key, .. }
                | Mutation::Delete { key }
                | Mutation::Add { key, .. } => key,
            })
            .collect::<Vec<_>>();
        assert_eq!(keys, vec![Bytes::from(key_a), Bytes::from(key_z)]);
    }

    #[tokio::test]
    async fn apply_sorted_blind_puts_validates_scope_order_limits_and_skips_read_cache() {
        use crate::api::{IndexConfig, Metric};
        use crate::storage::test_support::{RecordingWriteTxn, id, test_manifest};

        let limits = HardLimits {
            max_key_bytes: 16,
            max_value_bytes: 16,
        };
        let budget = AdmissionBudget {
            max_mutations: 3,
            max_mutation_bytes: 64,
            mutation_key_overhead_bytes: 4,
        };
        let manifest = test_manifest(1, IndexConfig::new(2, Metric::L2).unwrap(), [1; 32]);
        let serving = keys::serving_data_range(id(1));
        let k = |suffix: &[u8]| Bytes::from([serving.start(), suffix].concat());
        let b = Bytes::from_static;

        let mut unbound = WriteLogicalTxn::bootstrap(RecordingWriteTxn::default(), limits, budget);
        assert_eq!(
            unbound
                .apply_sorted_blind_puts(&[(k(b"a"), b(b"1"))])
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );

        let mut txn =
            WriteLogicalTxn::for_index(RecordingWriteTxn::default(), &manifest, limits, budget);
        let fence = Bytes::from(serving.end().to_vec());
        for (key, value) in [(fence.clone(), b(b"keep")), (k(b"b"), b(b"old"))] {
            txn.read_cache.insert(key, Some(value));
        }

        let below = Bytes::from(serving.start()[..serving.start().len() - 1].to_vec());
        for (batch, expected) in [
            (
                vec![(k(b"b"), b(b"1")), (k(b"a"), b(b"2"))],
                ErrorKind::InvalidArgument,
            ),
            (
                vec![(k(b"a"), b(b"1")), (k(b"a"), b(b"2"))],
                ErrorKind::InvalidArgument,
            ),
            (
                vec![(below, b(b"1")), (k(b"a"), b(b"2"))],
                ErrorKind::InvalidArgument,
            ),
            (
                vec![(k(b"a"), b(b"1")), (fence.clone(), b(b"2"))],
                ErrorKind::InvalidArgument,
            ),
            (
                vec![
                    (k(b"a"), b(b"1")),
                    (k(b"b"), b(b"2")),
                    (k(b"c"), b(b"3")),
                    (k(b"d"), b(b"4")),
                ],
                ErrorKind::LimitExceeded,
            ),
        ] {
            assert_eq!(
                txn.apply_sorted_blind_puts(&batch)
                    .await
                    .unwrap_err()
                    .kind(),
                expected
            );
        }

        txn.apply_sorted_blind_puts(&[(k(b"a"), b(b"v1")), (k(b"b"), b(b"v2"))])
            .await
            .unwrap();
        assert_eq!(txn.size().mutations, 2);
        assert_eq!(txn.size().bytes, 2 * (serving.start().len() + 3));
        assert!(txn.affected_bytes() > 0);
        assert!(txn.read_cache.contains_key(&fence));
        assert!(!txn.read_cache.contains_key(&k(b"a")));
        assert!(!txn.read_cache.contains_key(&k(b"b")));
        assert_eq!(txn.raw.get(k(b"b")).await.unwrap(), Some(b(b"v2")));
        txn.commit().await.unwrap();
    }

    #[tokio::test]
    async fn clear_range_invalidates_only_cached_keys_inside_cleared_range() {
        use crate::api::{IndexConfig, Metric};
        use crate::storage::test_support::{RecordingWriteTxn, id, pk};

        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [1; 32]).unwrap();
        let tree_id = TreeId::INITIAL;
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 1_024,
        };
        let budget = AdmissionBudget {
            max_mutations: 16,
            max_mutation_bytes: 4_096,
            mutation_key_overhead_bytes: 0,
        };
        let mut txn =
            WriteLogicalTxn::for_index(RecordingWriteTxn::default(), &manifest, limits, budget);

        let before = Bytes::from(keys::header_key(id(1), tree_id, pk(1)));
        let inside_a = Bytes::from(keys::header_key(id(1), tree_id, pk(2)));
        let inside_b = Bytes::from(keys::leaf_center_key(id(1), tree_id, pk(2)));
        let after = Bytes::from(keys::header_key(id(1), tree_id, pk(3)));
        for key in [&before, &inside_a, &inside_b, &after] {
            txn.read_cache
                .insert(key.clone(), Some(Bytes::from_static(b"cached")));
        }

        let range = keys::partition_range(id(1), tree_id, pk(2));
        txn.clear_range(&range).await.expect("clear range");

        assert!(txn.read_cache.contains_key(&before));
        assert!(!txn.read_cache.contains_key(&inside_a));
        assert!(!txn.read_cache.contains_key(&inside_b));
        assert!(txn.read_cache.contains_key(&after));
    }

    #[tokio::test]
    async fn apply_final_applies_mutations_without_populating_read_cache() {
        use crate::api::{IndexConfig, Metric};
        use crate::storage::test_support::{RecordingWriteTxn, id, pk};
        use crate::storage::values::{PartitionHeader, PartitionTransition};

        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [3; 32]).unwrap();
        let tree_id = TreeId::INITIAL;
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 8,
            max_mutation_bytes: 4_096,
            mutation_key_overhead_bytes: 4,
        };
        let mut txn =
            WriteLogicalTxn::for_index(RecordingWriteTxn::default(), &manifest, limits, budget);

        let cached_key = Bytes::from(keys::header_key(id(1), tree_id, pk(1)));
        txn.read_cache
            .insert(cached_key.clone(), Some(Bytes::from_static(b"old")));
        let empty_builder = txn.mutations();
        txn.apply_final(empty_builder).await.expect("empty final");
        assert_eq!(txn.size().mutations, 0);
        assert!(txn.read_cache.contains_key(&cached_key));

        let wrong_builder = MutationBuilder::bootstrap(limits, budget);
        assert_eq!(
            txn.apply_final(wrong_builder).await.unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );

        let header = PartitionHeader::new(1, 3, 2, None, PartitionTransition::Ready).unwrap();
        let stored = StoredHeader::from(header);
        let key = Bytes::from(keys::header_key(id(1), tree_id, pk(1)));
        let mut builder = txn.mutations();
        builder
            .put_bytes(key.clone(), stored.encode().expect("encode header"))
            .expect("stage header");
        let expected_size = builder.size();
        let expected_affected = builder.affected_bytes().unwrap();

        txn.apply_final(builder).await.expect("apply_final");
        assert_eq!(txn.size(), expected_size);
        assert_eq!(txn.affected_bytes(), expected_affected);
        assert!(txn.read_cache.is_empty());
        let back = txn
            .get_raw(key)
            .await
            .expect("read back")
            .map(|b| StoredHeader::decode_for_partition(pk(1), &b))
            .transpose()
            .expect("decode");
        assert_eq!(back, Some(stored));
        txn.commit().await.expect("commit");
    }

    #[tokio::test]
    async fn mutation_builder_validates_tree_keys_and_stages_raw_bytes() {
        use crate::api::{DataType, FieldId, FieldSchema, IndexConfig, Metric, Value};
        use crate::storage::test_support::{id, pk};
        use crate::storage::values::{LeafEntry, TreeManifest};

        let config = IndexConfig::new(2, Metric::L2)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("tenant", DataType::I64).expect("field"),
            ])
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("tree key");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [4; 32]).unwrap();
        let tk1 = TreeKey::encode(&[DataType::I64], &[Value::I64(1)]).unwrap();
        let bad_tk = TreeKey::encode(&[], &[]).unwrap();
        let tid1 = TreeId::new(1).unwrap();
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 8,
            max_mutation_bytes: 4_096,
            mutation_key_overhead_bytes: 0,
        };

        let code = crate::search::rabitq::ValidatedRaBitQ::encode_origin(&[1.0_f32, 0.5_f32])
            .unwrap()
            .into_bytes();
        let entry = LeafEntry::new(Vec::<Value>::new(), code);
        let raw_entry = Bytes::from(entry.encode(&manifest).unwrap());

        let mut builder = MutationBuilder::for_index(&manifest, limits, budget);
        builder
            .put_bytes(
                keys::tree_manifest_key(id(1), &tk1),
                TreeManifest::new(tid1, pk(1)).encode(),
            )
            .expect("first manifest put");
        assert_eq!(
            builder
                .put_bytes(
                    keys::tree_manifest_key(id(1), &bad_tk),
                    TreeManifest::new(tid1, pk(1)).encode(),
                )
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        builder
            .put_bytes(
                keys::leaf_entry_key(id(1), tid1, pk(2), &Bytes::from_static(b"rec-1")).unwrap(),
                raw_entry,
            )
            .expect("raw leaf put");
        assert_eq!(builder.size().mutations, 2);
    }

    #[tokio::test]
    async fn batch_get_raw_records_reads_only_record_keys_and_validates_contract() {
        use crate::api::{IndexConfig, Metric};
        use crate::storage::test_support::{MockReadTxn, id};

        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [2; 32]).unwrap();
        let id_a = Bytes::from_static(b"a");
        let id_b = Bytes::from_static(b"b");
        let key_a = keys::record_key(id(1), &id_a).unwrap();
        let val_a = b"raw-record-a".to_vec();
        let mock = MockReadTxn::new(vec![(key_a, val_a.clone())]).with_failing_scans();
        let mut txn = ReadLogicalTxn::for_index(mock, &manifest);

        let ids = [id_a.clone(), id_b.clone(), id_a.clone()];
        let fetched = txn
            .batch_get_raw_records(ids.iter())
            .await
            .expect("raw record batch");
        assert_eq!(
            fetched,
            vec![
                Some(Bytes::from(val_a.clone())),
                None,
                Some(Bytes::from(val_a)),
            ]
        );
        assert_eq!(txn.raw.batch_sizes, vec![3]);
        assert_eq!(txn.raw.gets, 0);

        let empty = [Bytes::new()];
        assert_eq!(
            txn.batch_get_raw_records(empty.iter())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        let mut bootstrap = ReadLogicalTxn::bootstrap(MockReadTxn::new(vec![]));
        assert_eq!(
            bootstrap
                .batch_get_raw_records([id_a].iter())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[tokio::test]
    async fn ingest_bulk_run_validates_bounds_and_clears_read_cache() {
        use crate::api::{IndexConfig, Metric};
        use crate::storage::backend::{
            AdmissionBudget, BulkRun, CommitStart, HardLimits, Mutation, ReadOps, ScanLimits,
            ScanPage, WriteTxn,
        };
        use crate::storage::test_support::id;

        #[derive(Debug)]
        struct TestRun(Bytes, Bytes);

        impl BulkRun for TestRun {
            fn len(&self) -> usize {
                1
            }

            fn logical_bytes(&self) -> usize {
                self.0.len() + self.1.len()
            }

            fn key_bounds(&self) -> Option<(&[u8], &[u8])> {
                Some((&self.0, &self.1))
            }
        }

        struct StrictBulkTxn {
            ingested: bool,
            manifest_key: Bytes,
            manifest_val: Bytes,
        }

        impl ReadOps for StrictBulkTxn {
            async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
                if self.ingested {
                    return Err(Error::invalid_argument());
                }
                if key == self.manifest_key {
                    return Ok(Some(self.manifest_val.clone()));
                }
                Ok(None)
            }

            async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
                if self.ingested {
                    return Err(Error::invalid_argument());
                }
                let mut out = Vec::with_capacity(keys.len());
                for key in keys {
                    out.push(self.get(key).await?);
                }
                Ok(out)
            }

            async fn scan(&mut self, _: &KeyRange, _: ScanLimits) -> Result<ScanPage> {
                Err(Error::invalid_argument())
            }

            async fn batch_scan(&mut self, _: &[KeyRange], _: ScanLimits) -> Result<Vec<ScanPage>> {
                Err(Error::invalid_argument())
            }
        }

        impl WriteTxn for StrictBulkTxn {
            type BulkRun = TestRun;

            fn protect(&mut self, _: &[Bytes]) -> Result<()> {
                Ok(())
            }

            fn protect_range(&mut self, _: &KeyRange) -> Result<()> {
                Ok(())
            }

            async fn batch_mutate(&mut self, _: Vec<Mutation>) -> Result<()> {
                Err(Error::invalid_argument())
            }

            async fn ingest_bulk_run(&mut self, _: &TestRun) -> Result<()> {
                self.ingested = true;
                Ok(())
            }

            async fn clear_range(&mut self, _: &KeyRange) -> Result<()> {
                Err(Error::invalid_argument())
            }

            async fn commit_with(self, start: CommitStart) -> Result<()> {
                start.begin()
            }

            async fn rollback(self) {}
        }

        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest =
            IndexManifest::new(IndexLifecycle::Building, id(1), config, [3; 32]).unwrap();
        let manifest_key = Bytes::from(keys::manifest_key(id(1)));
        let manifest_val = Bytes::from(manifest.encode().unwrap());
        let limits = HardLimits {
            max_key_bytes: 10_000,
            max_value_bytes: 100_000,
        };
        let budget = AdmissionBudget {
            max_mutations: 100,
            max_mutation_bytes: 1_000_000,
            mutation_key_overhead_bytes: 0,
        };

        let raw = StrictBulkTxn {
            ingested: false,
            manifest_key: manifest_key.clone(),
            manifest_val,
        };
        let mut txn = WriteLogicalTxn::for_index(raw, &manifest, limits, budget);
        let loaded = txn.get_raw_for_update(manifest_key.clone()).await.unwrap();
        assert!(loaded.is_some());

        let k1 = Bytes::from(keys::record_key(id(1), &Bytes::from_static(b"a")).unwrap());
        let k2 = Bytes::from(keys::record_key(id(1), &Bytes::from_static(b"b")).unwrap());
        assert_eq!(
            txn.ingest_bulk_run(&TestRun(k2.clone(), k1.clone()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            txn.ingest_bulk_run(&TestRun(manifest_key.clone(), manifest_key.clone()))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );

        txn.ingest_bulk_run(&TestRun(k1, k2)).await.unwrap();
        assert_eq!(
            txn.get_raw(manifest_key).await.unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[tokio::test]
    async fn can_delete_and_can_clear_range_enforce_physical_overhead_and_affected_ceiling() {
        use crate::api::{IndexConfig, Metric};
        use crate::storage::test_support::{RecordingWriteTxn, id, pk};

        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [7; 32]).unwrap();
        let tree_id = TreeId::INITIAL;
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let r1 = keys::partition_range(id(1), tree_id, pk(1));
        let r2 = keys::partition_range(id(1), tree_id, pk(2));
        let del_key = keys::header_key(id(1), tree_id, pk(3));
        let del_len = del_key.len();
        let r1_logical = r1.start().len() + r1.end().len();
        let r2_logical = r2.start().len() + r2.end().len();
        let overhead = 256_usize;

        let r1_phys = r1_logical + 2 * overhead;
        let r2_phys = r2_logical + 2 * overhead;
        let budget = AdmissionBudget {
            max_mutations: 16,
            max_mutation_bytes: r1_phys + r2_phys - 1,
            mutation_key_overhead_bytes: overhead,
        };
        let mut txn =
            WriteLogicalTxn::for_index(RecordingWriteTxn::default(), &manifest, limits, budget);
        assert!(txn.can_clear_range(&r1));
        txn.clear_range(&r1).await.unwrap();
        assert!(!txn.can_clear_range(&r2));

        let del_phys = del_len + overhead;
        let exact_del_budget = AdmissionBudget {
            max_mutations: 16,
            max_mutation_bytes: r1_phys + del_phys,
            mutation_key_overhead_bytes: overhead,
        };
        let mut exact_txn = WriteLogicalTxn::for_index(
            RecordingWriteTxn::default(),
            &manifest,
            limits,
            exact_del_budget,
        );
        exact_txn.clear_range(&r1).await.unwrap();
        assert!(exact_txn.can_delete(&del_key));

        let tight_del_budget = AdmissionBudget {
            max_mutation_bytes: r1_phys + del_phys - 1,
            ..exact_del_budget
        };
        let mut tight_txn = WriteLogicalTxn::for_index(
            RecordingWriteTxn::default(),
            &manifest,
            limits,
            tight_del_budget,
        );
        tight_txn.clear_range(&r1).await.unwrap();
        assert!(!tight_txn.can_delete(&del_key));

        let generous = AdmissionBudget {
            max_mutations: 10_000,
            max_mutation_bytes: 64 * 1024 * 1024,
            mutation_key_overhead_bytes: overhead,
        };
        let mut aff_txn =
            WriteLogicalTxn::for_index(RecordingWriteTxn::default(), &manifest, limits, generous);
        aff_txn.affected_bytes = MAX_TXN_AFFECTED_BYTES;
        assert!(!aff_txn.can_clear_range(&r1));
        assert!(!aff_txn.can_delete(&del_key));
        assert_eq!(
            aff_txn.clear_range(&r1).await.unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            aff_txn
                .protect(vec![del_key.clone().into()])
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );

        // `MutationBuilder` and `WriteLogicalTxn` enforce `mutation_key_overhead_bytes`
        // consistently with `can_stage`, and `can_protect_and_apply_with_clear`
        // includes the extra protected key's affected bytes.
        let mut overhead_builder = MutationBuilder::for_index(
            &manifest,
            limits,
            AdmissionBudget {
                max_mutations: 16,
                max_mutation_bytes: del_phys - 1,
                mutation_key_overhead_bytes: overhead,
            },
        );
        assert_eq!(
            overhead_builder
                .delete_bytes(del_key.clone())
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        let mut exact_builder = MutationBuilder::for_index(
            &manifest,
            limits,
            AdmissionBudget {
                max_mutations: 16,
                max_mutation_bytes: del_phys,
                mutation_key_overhead_bytes: overhead,
            },
        );
        exact_builder.delete_bytes(del_key.clone()).unwrap();

        let mut near_cap =
            WriteLogicalTxn::for_index(RecordingWriteTxn::default(), &manifest, limits, generous);
        let empty_builder = near_cap.mutations();
        let protect_cost = near_cap.affected_key_bytes(&del_key, 2).unwrap();
        near_cap.affected_bytes = MAX_TXN_AFFECTED_BYTES - protect_cost + 1;
        assert!(near_cap.can_apply_with_clear(&empty_builder, None));
        assert!(!near_cap.can_protect_and_apply_with_clear(
            &[del_key.as_slice()],
            &empty_builder,
            None,
        ));
    }
}
