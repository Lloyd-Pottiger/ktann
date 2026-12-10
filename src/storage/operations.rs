//! Typed logical operations over backend transactions and canonical codecs.
//!
//! Only the storage module composes raw `LogicalKey` bytes. Algorithm modules
//! interact through `ReadLogicalTxn`, `WriteLogicalTxn`, and [`LogicalRange`],
//! which binds the `LogicalIndexId` and `TreeKeySchema` (or bootstrap scope)
//! so scans and cursors stay inside authorized index bounds.
//!
//! Includes raw slab batch point reads (`batch_get_raw`,
//! `batch_get_raw_records`), validated multi-range scans
//! (`batch_scan_raw_validated`), `MutationBuilder` with `affected_bytes`
//! tracking, and `apply_sorted_blind_puts` for pre-encoded Bulk Build serving
//! KV batches.

use std::collections::{BTreeMap, BTreeSet, HashSet, btree_map::Entry};
use std::fmt;
use std::future::Future;

use bytes::Bytes;

use crate::api::{DataType, Error, ErrorKind, LogicalIndexId, MAX_FIELDS, Result};

use super::backend::{
    AdmissionBudget, CommitStart, HardLimits, Mutation, ReadOps, ScanItem, ScanLimits, ScanPage,
    TransactionSize, WriteTxn, add_le,
};
use super::keys::{self, KeyRange, LogicalKey, TreeKey};
use super::values::{
    IndexLifecycle, IndexManifest, LeafCounterDelta, OpaquePayload, PersistentValue,
    RecordLocation, ValueCodec, VectorRecord,
};

/// The ordered Tree Key field types of one Logical Index.
///
/// The schema is the authority for splitting an encoded Tree Key from its
/// trailing key components, so a range and its cursors carry it alongside the
/// index ID rather than trusting a caller to re-derive it from the same
/// Manifest. Ranges built under one schema cannot be reused under another.
#[derive(Clone, Copy, Eq, PartialEq)]
struct TreeKeySchema {
    types: [DataType; MAX_FIELDS],
    count: usize,
}

impl TreeKeySchema {
    /// The empty namespace schema for bootstrap metadata ranges.
    const fn empty() -> Self {
        Self {
            types: [DataType::Bool; MAX_FIELDS],
            count: 0,
        }
    }

    /// The Tree Key schema declared by one Index Manifest.
    fn for_index(manifest: &IndexManifest) -> Self {
        let (types, count) = manifest.tree_key_types();
        Self { types, count }
    }

    /// The ordered field types.
    fn types(&self) -> &[DataType] {
        &self.types[..self.count]
    }
}

/// A typed half-open range over one Logical Index or bootstrap metadata namespace.
///
/// Raw range bounds remain private so algorithm modules cannot compose logical
/// keys or resume a scan outside the range that produced its cursor. Index-bound
/// serving ranges bind both the Logical Index ID and the Tree Key schema required
/// to decode their keys; bootstrap metadata ranges bind `index = None` (and an
/// optional `bootstrap_index` so both bootstrap and index-bound transactions can
/// scan index-scoped `BuildUnit` metadata).
#[derive(Clone, Eq, PartialEq)]
pub struct LogicalRange {
    index: Option<LogicalIndexId>,
    bootstrap_index: Option<LogicalIndexId>,
    schema: TreeKeySchema,
    raw: KeyRange,
}

impl LogicalRange {
    /// Selects every key owned by one Logical Index.
    #[must_use]
    pub fn index(manifest: &IndexManifest) -> Self {
        Self::bind(manifest, keys::index_range(manifest.logical_index_id()))
    }

    /// Selects serving data (`RecordGroup`, `TreeManifest`, and `Partition` keys `[0x01..0x05)`)
    /// owned by one Logical Index, excluding `Manifest` (`0x00`) and `Build*` (`0x05..`).
    #[must_use]
    pub(crate) fn serving_data(manifest: &IndexManifest) -> Self {
        Self::bind(
            manifest,
            keys::serving_data_range(manifest.logical_index_id()),
        )
    }

    /// Selects all index-scoped Bulk Build metadata (`[0x05..0x07)`: `BuildState`
    /// and `BuildUnit`) owned by one Logical Index.
    #[must_use]
    pub(crate) fn transient_build_state(manifest: &IndexManifest) -> Self {
        Self::bind(
            manifest,
            keys::build_metadata_range(manifest.logical_index_id()),
        )
    }

    /// Selects all index-scoped Bulk Build metadata (`[0x05..0x07)`) for bootstrap or index-bound scans.
    #[must_use]
    pub(crate) fn build_metadata_all(index: LogicalIndexId) -> Self {
        Self {
            index: None,
            bootstrap_index: Some(index),
            schema: TreeKeySchema::empty(),
            raw: keys::build_metadata_range(index),
        }
    }

    /// Selects all `BuildUnit`s in one stage of `index` for bootstrap or index-bound scans.
    #[must_use]
    pub(crate) fn build_units(index: LogicalIndexId, stage: u8) -> Self {
        Self::build_units_from(index, stage, 0)
    }

    /// Selects `BuildUnit`s in one stage of `index` starting at `from_unit`.
    #[must_use]
    pub(crate) fn build_units_from(index: LogicalIndexId, stage: u8, from_unit: u32) -> Self {
        Self {
            index: None,
            bootstrap_index: Some(index),
            schema: TreeKeySchema::empty(),
            raw: keys::build_unit_stage_range_from(index, stage, from_unit),
        }
    }

    /// Selects all `BuildUnit`s across every stage of `index` for bootstrap or index-bound scans.
    #[must_use]
    pub(crate) fn build_units_all(index: LogicalIndexId) -> Self {
        Self {
            index: None,
            bootstrap_index: Some(index),
            schema: TreeKeySchema::empty(),
            raw: keys::transient_build_unit_range(index),
        }
    }

    /// Selects namespace `BuildWorkspace` entries strictly after `after`.
    #[must_use]
    pub(crate) fn build_workspaces(after: Option<LogicalIndexId>) -> Self {
        Self {
            index: None,
            bootstrap_index: None,
            schema: TreeKeySchema::empty(),
            raw: keys::build_workspace_range(after),
        }
    }

    /// Selects one disjoint validation slice `[start, end)` inside `manifest`'s serving-data range.
    pub(crate) fn validation_slice(
        manifest: &IndexManifest,
        start: Vec<u8>,
        end: Vec<u8>,
    ) -> Result<Self> {
        let full = keys::serving_data_range(manifest.logical_index_id());
        if start.as_slice() < full.start() || end.as_slice() > full.end() || start >= end {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(Self::bind(manifest, KeyRange::new(start, end)))
    }

    /// Selects every Tree Manifest in one Logical Index.
    #[must_use]
    pub fn tree_manifests(manifest: &IndexManifest) -> Self {
        Self::bind(
            manifest,
            keys::tree_manifest_range(manifest.logical_index_id()),
        )
    }

    /// Selects every persistent Structure Maintenance hint in one Logical Index.
    #[must_use]
    pub fn maintenance_hints(manifest: &IndexManifest) -> Self {
        Self::bind(
            manifest,
            keys::maintenance_hint_range(manifest.logical_index_id()),
        )
    }

    /// Selects persistent Structure Maintenance hints in hash-sharding buckets
    /// `[start_bucket, end_bucket)` (or `[start_bucket, 0xFFFF]` inclusive when
    /// `end_bucket` is `None`).
    #[must_use]
    pub(crate) fn maintenance_hints_bucket_range(
        manifest: &IndexManifest,
        start_bucket: u16,
        end_bucket: Option<u16>,
    ) -> Self {
        Self::bind(
            manifest,
            keys::maintenance_hint_bucket_range(
                manifest.logical_index_id(),
                start_bucket,
                end_bucket,
            ),
        )
    }

    /// Selects Tree Manifests within one planned raw directory range.
    ///
    /// The Tree Key planner owns the bytes of `raw`; this constructor only
    /// binds them to the exact Logical Index ID and Tree Key schema needed to
    /// decode the returned keys.
    pub(crate) fn tree_manifest_plan(manifest: &IndexManifest, raw: KeyRange) -> Self {
        Self::bind(manifest, raw)
    }

    /// Selects every value owned by one partition.
    ///
    /// Returns `InvalidArgument` when `tree_key` does not match the Manifest's
    /// declared Tree Key schema.
    pub fn partition(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        partition: crate::api::PartitionKey,
    ) -> Result<Self> {
        Self::bind_partition(
            manifest,
            tree_key,
            keys::partition_range(manifest.logical_index_id(), tree_key, partition),
        )
    }

    /// Selects every Leaf Entry owned by one partition.
    ///
    /// Returns `InvalidArgument` when `tree_key` does not match the Manifest's
    /// declared Tree Key schema.
    pub fn leaf_entries(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        partition: crate::api::PartitionKey,
    ) -> Result<Self> {
        Self::bind_partition(
            manifest,
            tree_key,
            keys::leaf_entry_range(manifest.logical_index_id(), tree_key, partition),
        )
    }

    /// Selects one leaf's `LeafCenter` and then every Leaf Entry, so a single
    /// range read returns a complete leaf body.
    ///
    /// Returns `InvalidArgument` when `tree_key` does not match the Manifest's
    /// declared Tree Key schema.
    pub(crate) fn leaf_body(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        partition: crate::api::PartitionKey,
    ) -> Result<Self> {
        Self::bind_partition(
            manifest,
            tree_key,
            keys::leaf_body_range(manifest.logical_index_id(), tree_key, partition),
        )
    }

    /// Selects every Child Entry owned by one partition.
    ///
    /// Returns `InvalidArgument` when `tree_key` does not match the Manifest's
    /// declared Tree Key schema.
    pub fn child_entries(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        partition: crate::api::PartitionKey,
    ) -> Result<Self> {
        Self::bind_partition(
            manifest,
            tree_key,
            keys::child_entry_range(manifest.logical_index_id(), tree_key, partition),
        )
    }

    /// Scans the complete numbered chunk range of one partition-local graph.
    pub fn graph_chunks(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        partition: crate::api::PartitionKey,
    ) -> Result<Self> {
        Self::bind_partition(
            manifest,
            tree_key,
            keys::graph_chunk_range(manifest.logical_index_id(), tree_key, partition),
        )
    }

    /// Selects every persisted `ChildDelta` owned by one internal partition.
    pub fn child_deltas(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        partition: crate::api::PartitionKey,
    ) -> Result<Self> {
        Self::bind_partition(
            manifest,
            tree_key,
            keys::child_delta_range(manifest.logical_index_id(), tree_key, partition),
        )
    }

    /// Selects the exact inclusive `ChildDelta` epoch window `from_epoch..=to_epoch`
    /// owned by one internal partition.
    pub(crate) fn child_deltas_window(
        manifest: &IndexManifest,
        tree_key: &TreeKey,
        partition: crate::api::PartitionKey,
        from_epoch: u64,
        to_epoch: u64,
    ) -> Result<Self> {
        let raw = keys::child_delta_epoch_range(
            manifest.logical_index_id(),
            tree_key,
            partition,
            from_epoch,
            to_epoch,
        )
        .ok_or_else(Error::invalid_argument)?;
        Self::bind_partition(manifest, tree_key, raw)
    }

    /// Binds one raw range to the Manifest's Logical Index ID and Tree Key
    /// schema.
    fn bind(manifest: &IndexManifest, raw: KeyRange) -> Self {
        Self {
            index: Some(manifest.logical_index_id()),
            bootstrap_index: None,
            schema: TreeKeySchema::for_index(manifest),
            raw,
        }
    }

    /// Binds one partition-scoped raw range, rejecting a Tree Key that does
    /// not match the Manifest's declared Tree Key schema.
    fn bind_partition(manifest: &IndexManifest, tree_key: &TreeKey, raw: KeyRange) -> Result<Self> {
        tree_key
            .validate(TreeKeySchema::for_index(manifest).types())
            .map_err(|_| Error::invalid_argument())?;
        Ok(Self::bind(manifest, raw))
    }

    /// Returns the inclusive start prefix of this logical range for in-place
    /// raw-key validation on prefix-scoped body scans.
    #[must_use]
    pub(crate) fn prefix(&self) -> &[u8] {
        self.raw.start()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn raw(&self) -> &KeyRange {
        &self.raw
    }
}

impl fmt::Debug for LogicalRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LogicalRange")
            .field("index", &self.index)
            .field("bounds", &"[REDACTED]")
            .finish()
    }
}

/// An opaque continuation for one exact [`LogicalRange`].
#[derive(Clone, Eq, PartialEq)]
pub struct LogicalScanCursor {
    range: LogicalRange,
    next_start: Bytes,
}

impl fmt::Debug for LogicalScanCursor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LogicalScanCursor")
            .field("index", &self.range.index)
            .field("next_start", &"[REDACTED]")
            .finish()
    }
}

/// One decoded key/value item returned by a logical scan.
#[derive(Clone, PartialEq)]
pub struct LogicalScanItem {
    key: LogicalKey,
    value: PersistentValue,
}

impl LogicalScanItem {
    /// Returns the decoded Logical Key.
    #[must_use]
    pub const fn key(&self) -> &LogicalKey {
        &self.key
    }

    /// Returns the decoded persistent value.
    #[must_use]
    pub const fn value(&self) -> &PersistentValue {
        &self.value
    }

    /// Consumes the item and returns the decoded persistent value.
    #[must_use]
    pub fn into_value(self) -> PersistentValue {
        self.value
    }
}

impl fmt::Debug for LogicalScanItem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LogicalScanItem")
            .field("key", &self.key)
            .field("value_kind", &self.value.kind())
            .finish()
    }
}

/// One bounded decoded page from a logical scan.
#[derive(Clone, PartialEq)]
pub struct LogicalScanPage {
    items: Vec<LogicalScanItem>,
    next_cursor: Option<LogicalScanCursor>,
}

impl LogicalScanPage {
    /// Returns the ordered decoded items.
    #[must_use]
    pub fn items(&self) -> &[LogicalScanItem] {
        &self.items
    }

    /// Returns the continuation for the same range, if more data remains.
    #[must_use]
    pub const fn next_cursor(&self) -> Option<&LogicalScanCursor> {
        self.next_cursor.as_ref()
    }

    /// Consumes the page and returns the ordered decoded items.
    #[must_use]
    pub fn into_items(self) -> Vec<LogicalScanItem> {
        self.items
    }

    /// Consumes the page and returns its continuation, if any.
    #[must_use]
    pub fn into_next_cursor(self) -> Option<LogicalScanCursor> {
        self.next_cursor
    }

    /// Consumes the page and returns its owned items and continuation.
    #[must_use]
    pub fn into_parts(self) -> (Vec<LogicalScanItem>, Option<LogicalScanCursor>) {
        (self.items, self.next_cursor)
    }
}

impl fmt::Debug for LogicalScanPage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LogicalScanPage")
            .field("items", &self.items.len())
            .field("has_next_cursor", &self.next_cursor.is_some())
            .finish()
    }
}

/// Codec state bound either to namespace bootstrap data or one Logical Index.
#[derive(Clone, Copy)]
struct LogicalBinding<'manifest> {
    manifest: Option<&'manifest IndexManifest>,
    schema: TreeKeySchema,
    allow_name_mapping: bool,
}

impl LogicalBinding<'static> {
    fn bootstrap() -> Self {
        Self {
            manifest: None,
            // The empty namespace schema; bootstrap keys carry no Tree Key.
            schema: TreeKeySchema::empty(),
            allow_name_mapping: true,
        }
    }
}

impl<'manifest> LogicalBinding<'manifest> {
    fn for_index(manifest: &'manifest IndexManifest) -> Self {
        Self {
            manifest: Some(manifest),
            schema: TreeKeySchema::for_index(manifest),
            allow_name_mapping: false,
        }
    }

    /// A drop transition may atomically update the Index Name mapping and the
    /// complete index-owned range in one transaction, so it needs both the
    /// namespace name key and the bound index keyspace.
    fn for_drop(manifest: &'manifest IndexManifest) -> Self {
        Self {
            manifest: Some(manifest),
            schema: TreeKeySchema::for_index(manifest),
            allow_name_mapping: true,
        }
    }

    fn tree_key_types(&self) -> &[DataType] {
        self.schema.types()
    }

    fn codec(&self) -> ValueCodec<'manifest> {
        match self.manifest {
            Some(manifest) => ValueCodec::for_index(manifest),
            None => ValueCodec::bootstrap(),
        }
    }

    fn validate_input_key_scope(&self, key: &LogicalKey) -> Result<()> {
        let valid = match (self.manifest, key.index()) {
            (None, None) => true,
            (None, Some(_)) => matches!(
                key,
                LogicalKey::Manifest(_) | LogicalKey::BuildState(_) | LogicalKey::BuildUnit { .. }
            ),
            (Some(manifest), Some(index)) => index == manifest.logical_index_id(),
            (Some(manifest), None) => match key {
                LogicalKey::BuildWorkspace(id) => *id == manifest.logical_index_id(),
                _ => self.allow_name_mapping && matches!(key, LogicalKey::IndexNameDirectory(_)),
            },
        };
        if !valid {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    fn validate_input_key(&self, key: &LogicalKey) -> Result<()> {
        self.validate_input_key_scope(key)?;
        if let Some(tree_key) = key.tree_key() {
            self.validate_tree_key(tree_key)?;
        }
        Ok(())
    }

    fn validate_tree_key(&self, tree_key: &TreeKey) -> Result<()> {
        if self.manifest.is_none() {
            return Err(Error::invalid_argument());
        }
        tree_key
            .validate(self.schema.types())
            .map_err(|_| Error::invalid_argument())
    }

    fn validate_range(&self, range: &LogicalRange) -> Result<()> {
        match (self.manifest, range.index) {
            (Some(manifest), Some(index))
                if manifest.logical_index_id() == index && self.schema == range.schema =>
            {
                Ok(())
            }
            (None, None) if self.schema == range.schema => Ok(()),
            (Some(manifest), None)
                if range.bootstrap_index == Some(manifest.logical_index_id()) =>
            {
                Ok(())
            }
            _ => Err(Error::invalid_argument()),
        }
    }

    fn compatible_with(&self, other: &LogicalBinding<'_>) -> bool {
        self.manifest == other.manifest && self.allow_name_mapping == other.allow_name_mapping
    }
}

fn encode_input_key(binding: &LogicalBinding<'_>, key: &LogicalKey) -> Result<Bytes> {
    binding.validate_input_key(key)?;
    keys::encode_key(key).map(Bytes::from)
}

/// Deduplicating `TreeKey` validator for batched logical key encoding.
///
/// Tracks the previous raw Tree Key in a single borrowed slice (avoiding any
/// `HashSet` allocation on single-tree batches) and lazily promotes to a
/// bounded `HashSet` once distinct Tree Keys appear in one batch.
struct TreeKeyValidator<'a, 'b> {
    binding: &'a LogicalBinding<'b>,
    last: Option<&'a [u8]>,
    seen: Option<HashSet<&'a [u8]>>,
}

impl<'a, 'b> TreeKeyValidator<'a, 'b> {
    const fn new(binding: &'a LogicalBinding<'b>) -> Self {
        Self {
            binding,
            last: None,
            seen: None,
        }
    }

    fn validate(&mut self, tree_key: &'a TreeKey) -> Result<()> {
        let raw = tree_key.as_bytes();
        let already_validated = match self.last {
            Some(prev) if prev == raw => true,
            Some(prev) => {
                let seen = match &mut self.seen {
                    Some(seen) => seen,
                    None => {
                        let mut set = HashSet::new();
                        set.try_reserve(2)
                            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
                        set.insert(prev);
                        self.seen.insert(set)
                    }
                };
                seen.contains(raw)
            }
            None => false,
        };
        if !already_validated {
            self.binding.validate_tree_key(tree_key)?;
            if let Some(seen) = &mut self.seen {
                seen.try_reserve(1)
                    .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
                seen.insert(raw);
            }
        }
        self.last = Some(raw);
        Ok(())
    }
}

/// Validates and encodes a batch of logical keys, running `TreeKey::validate`
/// once per distinct `TreeKey` while still checking scope on every key.
fn encode_input_keys(binding: &LogicalBinding<'_>, keys: &[LogicalKey]) -> Result<Vec<Bytes>> {
    let mut encoded = Vec::with_capacity(keys.len());
    let mut tree_keys = TreeKeyValidator::new(binding);
    for key in keys {
        binding.validate_input_key_scope(key)?;
        if let Some(tree_key) = key.tree_key() {
            tree_keys.validate(tree_key)?;
        }
        encoded.push(Bytes::from(keys::encode_key(key)?));
    }
    Ok(encoded)
}

fn decode_value(
    binding: &LogicalBinding<'_>,
    key: &LogicalKey,
    bytes: Option<Bytes>,
) -> Result<Option<PersistentValue>> {
    bytes
        .map(|bytes| binding.codec().decode(key, bytes))
        .transpose()
}

fn decode_batch(
    binding: &LogicalBinding<'_>,
    keys: &[LogicalKey],
    values: Vec<Option<Bytes>>,
) -> Result<Vec<Option<PersistentValue>>> {
    if keys.len() != values.len() {
        return Err(Error::new(ErrorKind::Backend));
    }
    keys.iter()
        .zip(values)
        .map(|(key, value)| decode_value(binding, key, value))
        .collect()
}

/// Builds the effective raw range for one typed scan leg: the range is
/// validated against the binding and the cursor must be bound to this exact
/// range, resuming at its `next_start`.
fn scan_raw_range(
    binding: &LogicalBinding<'_>,
    range: &LogicalRange,
    cursor: Option<&LogicalScanCursor>,
) -> Result<KeyRange> {
    binding.validate_range(range)?;
    match cursor {
        Some(cursor) if cursor.range == *range => Ok(KeyRange::new(
            cursor.next_start.to_vec(),
            range.raw.end().to_vec(),
        )),
        Some(_) => Err(Error::invalid_argument()),
        None => Ok(range.raw.clone()),
    }
}

/// One validated raw key/value scan page and optional continuation cursor.
pub(crate) type RawScanPage = (Vec<(Bytes, Bytes)>, Option<LogicalScanCursor>);

/// Validates one raw page's range bounds, strict key monotonicity, and
/// continuation cursor fail-closed over borrowed `&[u8]` slices, then
/// moves its owned items and optional cursor out without cloning [`Bytes`].
fn take_validated_scan_page(
    range: &LogicalRange,
    raw_range: &KeyRange,
    raw_page: ScanPage,
) -> Result<(Vec<ScanItem>, Option<LogicalScanCursor>)> {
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
        if !previous.is_some_and(|last| next_bytes > last) || next_bytes >= range.raw.end() {
            return Err(Error::new(ErrorKind::Backend));
        }
    }
    let (items, next_start) = raw_page.into_parts();
    let next_cursor = next_start.map(|next_start| LogicalScanCursor {
        range: range.clone(),
        next_start,
    });
    Ok((items, next_cursor))
}

/// Decodes one raw page against its effective raw range and exact logical
/// range, deriving the continuation fail-closed without cloning values.
fn decode_scan_page(
    binding: &LogicalBinding<'_>,
    range: &LogicalRange,
    raw_range: &KeyRange,
    raw_page: ScanPage,
) -> Result<LogicalScanPage> {
    let (raw_items, next_cursor) = take_validated_scan_page(range, raw_range, raw_page)?;
    let mut items = Vec::with_capacity(raw_items.len());
    let tree_key_types = binding.tree_key_types();
    let codec = binding.codec();
    for item in raw_items {
        let (key_bytes, value_bytes) = item.into_parts();
        let key = keys::decode_key(tree_key_types, &key_bytes)?;
        let value = codec.decode(&key, value_bytes)?;
        items.push(LogicalScanItem { key, value });
    }
    Ok(LogicalScanPage { items, next_cursor })
}

/// Validates one raw page against its effective range and logical range
/// without decoding `LogicalKey` or `PersistentValue` wrappers and without
/// cloning any [`Bytes`] items.
fn validate_raw_scan_page(
    range: &LogicalRange,
    raw_range: &KeyRange,
    raw_page: ScanPage,
) -> Result<RawScanPage> {
    let (raw_items, next_cursor) = take_validated_scan_page(range, raw_range, raw_page)?;
    // `ScanItem` and `(Bytes, Bytes)` have identical size and alignment, so
    // `IntoIter::map(..).collect()` transfers items in place without cloning
    // any `Bytes` refcount or reallocating the backing buffer.
    let items = raw_items.into_iter().map(ScanItem::into_parts).collect();
    Ok((items, next_cursor))
}

async fn batch_scan_mapped<T: ReadOps, P>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
    limits: ScanLimits,
    mut map_page: impl FnMut(&LogicalRange, &KeyRange, ScanPage) -> Result<P>,
) -> Result<Vec<P>> {
    let mut raw_ranges = Vec::with_capacity(legs.len());
    for (range, cursor) in legs {
        raw_ranges.push(scan_raw_range(binding, range, *cursor)?);
    }
    let raw_pages = raw.batch_scan(&raw_ranges, limits).await?;
    if raw_pages.len() != legs.len() {
        return Err(Error::new(ErrorKind::Backend));
    }
    legs.iter()
        .zip(&raw_ranges)
        .zip(raw_pages)
        .map(|((&(range, _), raw_range), raw_page)| map_page(range, raw_range, raw_page))
        .collect()
}

async fn scan_raw_validated_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    range: &LogicalRange,
    cursor: Option<&LogicalScanCursor>,
    limits: ScanLimits,
) -> Result<RawScanPage> {
    let raw_range = scan_raw_range(binding, range, cursor)?;
    let raw_page = raw.scan(&raw_range, limits).await?;
    validate_raw_scan_page(range, &raw_range, raw_page)
}

async fn batch_scan_raw_validated_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
    limits: ScanLimits,
) -> Result<Vec<RawScanPage>> {
    match legs {
        [] => Ok(Vec::new()),
        &[(range, cursor)] => Ok(vec![
            scan_raw_validated_logical(raw, binding, range, cursor, limits).await?,
        ]),
        many => batch_scan_mapped(raw, binding, many, limits, validate_raw_scan_page).await,
    }
}

async fn scan_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    range: &LogicalRange,
    cursor: Option<&LogicalScanCursor>,
    limits: ScanLimits,
) -> Result<LogicalScanPage> {
    let raw_range = scan_raw_range(binding, range, cursor)?;
    let raw_page = raw.scan(&raw_range, limits).await?;
    decode_scan_page(binding, range, &raw_range, raw_page)
}

#[cfg(any(test, feature = "test-support"))]
async fn batch_scan_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
    limits: ScanLimits,
) -> Result<Vec<LogicalScanPage>> {
    batch_scan_mapped(raw, binding, legs, limits, |range, raw_range, raw_page| {
        decode_scan_page(binding, range, raw_range, raw_page)
    })
    .await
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
    #[must_use]
    pub const fn record(&self) -> &VectorRecord {
        &self.record
    }

    /// Returns the authoritative Record Location.
    #[must_use]
    pub const fn location(&self) -> &RecordLocation {
        &self.location
    }

    /// Returns the Opaque Payload when it was requested and present.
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

/// A read transaction that exposes only typed logical operations.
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
    ///
    /// The raw transaction retains its snapshot. Manifest validation reads the
    /// Manifest with a bootstrap binding and then rebinds the same raw
    /// transaction to the validated Manifest, so the Record Group reads that
    /// follow share one consistent snapshot.
    pub(crate) fn into_raw(self) -> T {
        self.raw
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

impl<'manifest, T> ReadLogicalTxn<'manifest, T> {
    /// Returns the Index Manifest this transaction is bound to, if any.
    pub(crate) fn bound_manifest(&self) -> Option<&'manifest IndexManifest> {
        self.binding.manifest
    }

    /// Returns the bound Index Manifest, rejecting a bootstrap binding.
    pub(crate) fn require_manifest(&self) -> Result<&'manifest IndexManifest> {
        self.bound_manifest().ok_or_else(Error::invalid_argument)
    }
}

impl<T: ReadOps> ReadLogicalTxn<'_, T> {
    /// Reads one typed value, returning `None` when the key is absent.
    pub async fn get(&mut self, key: LogicalKey) -> Result<Option<PersistentValue>> {
        let encoded = encode_input_key(&self.binding, &key)?;
        let value = self.raw.get(encoded).await?;
        decode_value(&self.binding, &key, value)
    }

    /// Reads typed values in input order while preserving duplicates and gaps.
    ///
    /// Dispatches 0 keys as a no-op and 1 key to point `get`, so callers need
    /// no single-key special case.
    pub async fn batch_get(
        &mut self,
        mut keys: Vec<LogicalKey>,
    ) -> Result<Vec<Option<PersistentValue>>> {
        match keys.len() {
            0 => Ok(Vec::new()),
            1 => Ok(vec![self.get(keys.swap_remove(0)).await?]),
            _ => {
                let encoded = encode_input_keys(&self.binding, &keys)?;
                let values = self.raw.batch_get(encoded).await?;
                decode_batch(&self.binding, &keys, values)
            }
        }
    }

    /// Reads raw `VectorRecord` value bytes for `ids` in input order from this
    /// transaction's snapshot, without reading `RecordLocation` or allocating
    /// decoded `LogicalKey`/`PersistentValue` wrappers.
    ///
    /// Returns one `Option<Bytes>` per input ID, preserving input order and
    /// duplicates. Rejects bootstrap bindings and invalid Record IDs with
    /// `InvalidArgument`, and rejects a mismatched backend batch length with
    /// `Backend`.
    pub(crate) async fn batch_get_raw_records<'a>(
        &mut self,
        ids: impl ExactSizeIterator<Item = &'a Bytes> + Clone,
    ) -> Result<Vec<Option<Bytes>>> {
        let index = match self.binding.manifest {
            Some(manifest) => manifest.logical_index_id(),
            None => return Err(Error::invalid_argument()),
        };
        let encoded = keys::encode_record_keys(index, ids)?;
        let expected_len = encoded.len();
        let values = self.raw.batch_get(encoded).await?;
        if values.len() != expected_len {
            return Err(Error::new(ErrorKind::Backend));
        }
        Ok(values)
    }

    /// Reads raw partition-metadata values (`Header`, `LeafCounter`, or
    /// `Synopsis`) in input order from this transaction's snapshot without
    /// allocating `LogicalKey` or `PersistentValue` wrappers.
    ///
    /// Dispatches 0 keys as a no-op, 1 key to point `get`, and 2+ keys packed
    /// into one contiguous `BytesMut` slab to `batch_get`.
    pub(crate) async fn batch_get_raw(
        &mut self,
        meta_keys: &[keys::PartitionMetaKey<'_>],
    ) -> Result<Vec<Option<Bytes>>> {
        let index = match self.binding.manifest {
            Some(manifest) => manifest.logical_index_id(),
            None => return Err(Error::invalid_argument()),
        };
        match meta_keys {
            [] => Ok(Vec::new()),
            [single] => {
                self.binding.validate_tree_key(single.tree_key)?;
                let encoded = keys::encode_partition_meta_key(index, *single);
                Ok(vec![self.raw.get(encoded).await?])
            }
            many => {
                let mut tree_keys = TreeKeyValidator::new(&self.binding);
                let mut slab_bytes = 0_usize;
                for meta in many {
                    tree_keys.validate(meta.tree_key)?;
                    slab_bytes = slab_bytes
                        .checked_add(keys::partition_metadata_key_len(meta.tree_key))
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                }
                let encoded = keys::encode_partition_meta_keys_slab(index, many, slab_bytes)?;
                let expected_len = encoded.len();
                let values = self.raw.batch_get(encoded).await?;
                if values.len() != expected_len {
                    return Err(Error::new(ErrorKind::Backend));
                }
                Ok(values)
            }
        }
    }

    /// Reads one Vector Record group from this transaction's snapshot.
    ///
    /// Returns `None` when the Record ID is absent: neither the Vector Record
    /// nor its Record Location exists. A Record ID with only one side of the
    /// Record/Location pair present is [`ErrorKind::Corruption`], as is an
    /// Opaque Payload without its Vector Record.
    pub async fn read_record_group(
        &mut self,
        id: Bytes,
        include_payload: bool,
    ) -> Result<Option<RecordGroupRead>> {
        let mut groups = self
            .read_record_groups(std::slice::from_ref(&id), include_payload)
            .await?;
        groups.pop().ok_or_else(|| Error::new(ErrorKind::Backend))
    }

    /// Reads Vector Record groups in input order while preserving duplicates.
    ///
    /// The whole request reads from this transaction's one snapshot in a
    /// single bounded batch. Every input Record ID yields one result: `None`
    /// for a fully absent group, the validated group when the Vector Record
    /// and Record Location exist (plus the Opaque Payload when requested), or
    /// [`ErrorKind::Corruption`] for any partial group.
    pub async fn read_record_groups(
        &mut self,
        ids: &[Bytes],
        include_payload: bool,
    ) -> Result<Vec<Option<RecordGroupRead>>> {
        let index = match self.binding.manifest {
            Some(manifest) => manifest.logical_index_id(),
            None => return Err(Error::invalid_argument()),
        };
        let keys_per_id = if include_payload { 3 } else { 2 };
        let key_count = ids
            .len()
            .checked_mul(keys_per_id)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let mut keys = Vec::with_capacity(key_count);
        for id in ids {
            keys.push(LogicalKey::Record {
                index,
                id: id.clone(),
            });
            keys.push(LogicalKey::Location {
                index,
                id: id.clone(),
            });
            if include_payload {
                keys.push(LogicalKey::Payload {
                    index,
                    id: id.clone(),
                });
            }
        }

        let encoded = keys
            .iter()
            .map(|key| encode_input_key(&self.binding, key))
            .collect::<Result<Vec<_>>>()?;
        // Guard the batch byte accounting with checked arithmetic; the backend
        // enforces its own hard key limits and batch ceiling on the raw call.
        encoded
            .iter()
            .try_fold(0_usize, |bytes, key| bytes.checked_add(key.len()))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let values = self.raw.batch_get(encoded).await?;
        let values = decode_batch(&self.binding, &keys, values)?;

        let mut iter = values.into_iter();
        let mut groups = Vec::with_capacity(ids.len());
        for _ in ids {
            let record = iter.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
            let location = iter.next().ok_or_else(|| Error::new(ErrorKind::Backend))?;
            let payload = if include_payload {
                iter.next().ok_or_else(|| Error::new(ErrorKind::Backend))?
            } else {
                None
            };
            groups.push(match (record, location, payload) {
                (None, None, None) => None,
                (
                    Some(PersistentValue::VectorRecord(record)),
                    Some(PersistentValue::RecordLocation(location)),
                    payload,
                ) => {
                    let payload = match payload {
                        Some(PersistentValue::OpaquePayload(payload)) => Some(payload),
                        None => None,
                        Some(_) => return Err(Error::new(ErrorKind::Corruption)),
                    };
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

    /// Scans one bounded typed page from an exact Logical Range.
    pub async fn scan(
        &mut self,
        range: &LogicalRange,
        cursor: Option<&LogicalScanCursor>,
        limits: ScanLimits,
    ) -> Result<LogicalScanPage> {
        scan_logical(&mut self.raw, &self.binding, range, cursor, limits).await
    }

    /// Scans one bounded typed page from each leg, preserving input order.
    ///
    /// Every `(range, cursor)` leg is read exactly like [`Self::scan`]: the
    /// cursor must be bound to its range, and each page is validated and
    /// decoded fail-closed. The result has one page per leg; an empty input
    /// succeeds with an empty result.
    #[cfg(any(test, feature = "test-support"))]
    pub async fn batch_scan(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> Result<Vec<LogicalScanPage>> {
        batch_scan_logical(&mut self.raw, &self.binding, legs, limits).await
    }

    /// Scans one bounded raw page from `range`, enforcing range-bound,
    /// strict-monotonicity, and advancing-cursor checks without allocating
    /// `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) async fn scan_raw_validated(
        &mut self,
        range: &LogicalRange,
        cursor: Option<&LogicalScanCursor>,
        limits: ScanLimits,
    ) -> Result<RawScanPage> {
        scan_raw_validated_logical(&mut self.raw, &self.binding, range, cursor, limits).await
    }

    /// Scans one bounded raw page from each `(range, cursor)` leg in input order,
    /// enforcing range-bound, strict-monotonicity, and advancing-cursor checks
    /// without allocating `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) async fn batch_scan_raw_validated(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> Result<Vec<RawScanPage>> {
        batch_scan_raw_validated_logical(&mut self.raw, &self.binding, legs, limits).await
    }
}

/// One buffered point write in a [`MutationBuilder`].
#[derive(Clone)]
enum PendingWrite {
    Put(Bytes),
    Delete,
    /// A commutative little-endian add operand ([`Mutation::Add`]).
    Add(Bytes),
}

impl PendingWrite {
    /// The buffered value or operand bytes, `None` for a delete.
    fn value(&self) -> Option<&Bytes> {
        match self {
            Self::Put(bytes) | Self::Add(bytes) => Some(bytes),
            Self::Delete => None,
        }
    }

    fn value_len(&self) -> usize {
        self.value().map_or(0, Bytes::len)
    }
}

/// A deterministic, bounded set of typed point mutations.
pub struct MutationBuilder<'manifest> {
    binding: LogicalBinding<'manifest>,
    hard_limits: HardLimits,
    budget: AdmissionBudget,
    entries: BTreeMap<Bytes, PendingWrite>,
    size: TransactionSize,
    last_validated_tree_key: Option<TreeKey>,
}

impl MutationBuilder<'static> {
    /// Creates a builder for namespace, Manifest, and Bulk Build metadata;
    /// serving keys require an index-bound builder.
    #[must_use]
    pub fn bootstrap(hard_limits: HardLimits, budget: AdmissionBudget) -> Self {
        Self::new(LogicalBinding::bootstrap(), hard_limits, budget)
    }
}

impl<'manifest> MutationBuilder<'manifest> {
    /// Creates a builder bound to one supported Index Manifest.
    #[must_use]
    pub fn for_index(
        manifest: &'manifest IndexManifest,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
    ) -> Self {
        Self::new(LogicalBinding::for_index(manifest), hard_limits, budget)
    }

    fn new(
        binding: LogicalBinding<'manifest>,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
    ) -> Self {
        Self {
            binding,
            hard_limits,
            budget,
            entries: BTreeMap::new(),
            size: TransactionSize::default(),
            last_validated_tree_key: None,
        }
    }

    /// Returns the exact final size of this builder's point mutations.
    #[must_use]
    pub const fn size(&self) -> TransactionSize {
        self.size
    }

    /// Conservative affected-data cost of these point writes, including physical
    /// key prefixes, write-conflict endpoints and per-mutation framing. Protected
    /// reads are charged separately by the operation that owns them.
    pub(crate) fn affected_bytes(&self) -> Result<usize> {
        self.entries
            .iter()
            .try_fold(0_usize, |total, (key, write)| {
                let item = mutation_affected_bytes(
                    key.len(),
                    write.value_len(),
                    self.budget.mutation_key_overhead_bytes,
                )?;
                total
                    .checked_add(item)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
            })
    }

    /// Validates key scope and caches the most recently validated `TreeKey`
    /// so single-tree mutation and drain batches avoid re-validating the same
    /// `TreeKey` bytes on every queued write.
    fn encode_key(&mut self, key: &LogicalKey) -> Result<Bytes> {
        self.binding.validate_input_key_scope(key)?;
        if let Some(tree_key) = key.tree_key() {
            let already_validated = self
                .last_validated_tree_key
                .as_ref()
                .is_some_and(|cached| cached.as_bytes() == tree_key.as_bytes());
            if !already_validated {
                self.binding.validate_tree_key(tree_key)?;
                self.last_validated_tree_key = Some(tree_key.clone());
            }
        }
        keys::encode_key(key).map(Bytes::from)
    }

    /// Queues a typed put, superseding an earlier mutation to the same key.
    pub fn put(&mut self, key: LogicalKey, value: PersistentValue) -> Result<()> {
        let encoded_key = self.encode_key(&key)?;
        let encoded_value = Bytes::from(self.binding.codec().encode_for_key(&key, &value)?);
        self.queue(encoded_key, PendingWrite::Put(encoded_value))
    }

    /// Queues pre-validated canonical value bytes verbatim for `key`,
    /// superseding an earlier mutation to the same key without re-encoding.
    ///
    /// Callers must pass only canonical bytes already produced or validated by
    /// [`ValueCodec`] for `key`'s value family and embedded identity under this
    /// builder's bound [`IndexManifest`].
    pub(crate) fn put_raw_validated(
        &mut self,
        key: LogicalKey,
        encoded_value: Bytes,
    ) -> Result<()> {
        let encoded_key = self.encode_key(&key)?;
        debug_assert!(
            self.binding
                .codec()
                .decode(&key, encoded_value.clone())
                .is_ok(),
            "put_raw_validated requires canonical encoded value matching key and bound manifest"
        );
        self.queue(encoded_key, PendingWrite::Put(encoded_value))
    }

    /// Queues a typed delete, superseding an earlier mutation to the same key.
    pub fn delete(&mut self, key: LogicalKey) -> Result<()> {
        let encoded_key = self.encode_key(&key)?;
        self.queue(encoded_key, PendingWrite::Delete)
    }

    /// Queues one commutative change to a leaf's `LeafCounter`, folding into an
    /// earlier add or put of the same counter.
    ///
    /// The counter must exist when the add commits; adding to a counter this
    /// builder deletes is Corruption.
    pub(crate) fn add_leaf_counter(
        &mut self,
        key: LogicalKey,
        delta: LeafCounterDelta,
    ) -> Result<()> {
        if !matches!(key, LogicalKey::LeafCounter { .. }) {
            return Err(Error::invalid_argument());
        }
        if delta.is_empty() {
            return Ok(());
        }
        let encoded_key = self.encode_key(&key)?;
        let operand = delta.operand();
        let write = match self.entries.get(&encoded_key) {
            None => PendingWrite::Add(operand),
            Some(PendingWrite::Add(previous)) => {
                PendingWrite::Add(add_le(Some(previous), &operand))
            }
            Some(PendingWrite::Put(previous)) => {
                PendingWrite::Put(add_le(Some(previous), &operand))
            }
            Some(PendingWrite::Delete) => return Err(Error::new(ErrorKind::Corruption)),
        };
        self.queue(encoded_key, write)
    }

    /// Coalesces mutations by key while charging only their final buffered footprint.
    /// Admission failure leaves both the previous mutation and its accounting unchanged.
    fn queue(&mut self, key: Bytes, write: PendingWrite) -> Result<()> {
        check_hard_limits(self.hard_limits, &key, write.value())?;
        let new_bytes = mutation_bytes(&key, write.value())?;
        let next = match self.entries.entry(key) {
            Entry::Occupied(mut entry) => {
                let old_bytes = mutation_bytes(entry.key(), entry.get().value())?;
                let bytes = self
                    .size
                    .bytes
                    .checked_sub(old_bytes)
                    .and_then(|bytes| bytes.checked_add(new_bytes))
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
                let next = TransactionSize {
                    mutations: self.size.mutations,
                    bytes,
                };
                next.check_budget(self.budget)?;
                entry.insert(write);
                next
            }
            Entry::Vacant(entry) => {
                let next = self.size.with_charge(1, new_bytes, self.budget)?;
                entry.insert(write);
                next
            }
        };
        self.size = next;
        Ok(())
    }

    fn into_backend_mutations(self) -> Vec<Mutation> {
        self.entries
            .into_iter()
            .map(|(key, write)| match write {
                PendingWrite::Put(value) => Mutation::Put { key, value },
                PendingWrite::Delete => Mutation::Delete { key },
                PendingWrite::Add(operand) => Mutation::Add { key, operand },
            })
            .collect()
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

fn check_hard_limits(limits: HardLimits, key: &Bytes, value: Option<&Bytes>) -> Result<()> {
    if key.len() > limits.max_key_bytes
        || value.is_some_and(|value| value.len() > limits.max_value_bytes)
    {
        Err(Error::new(ErrorKind::LimitExceeded))
    } else {
        Ok(())
    }
}

/// A write transaction that exposes typed logical reads and mutations.
///
/// Point reads are served through a transaction-local cache: the first read
/// of a key goes to the backend, and later reads of the same key reuse the
/// cached value, which is always consistent with this transaction's snapshot
/// and pending writes. Conflict protection is tracked separately from reads:
/// an update-protected read of a cached key only protects it, without a
/// second backend read, and `protect` fences keys without
/// reading them. Every put or delete of a key refreshes its cache entry with
/// the written value, so reads after a write observe this transaction's own
/// write without another backend call; an add invalidates the entry so a
/// later read observes the backend's sum, and a range clear invalidates only
/// cached entries inside the cleared range. The cache is bounded by the
/// transaction's own read and write volume and is dropped when the
/// transaction is.
pub struct WriteLogicalTxn<'manifest, T> {
    raw: T,
    binding: LogicalBinding<'manifest>,
    hard_limits: HardLimits,
    budget: AdmissionBudget,
    size: TransactionSize,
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
        Self {
            raw,
            binding: LogicalBinding::bootstrap(),
            hard_limits,
            budget,
            size: TransactionSize::default(),
            affected_bytes: 0,
            read_cache: BTreeMap::new(),
            protected: BTreeSet::new(),
        }
    }

    /// Rebinds a bootstrap write transaction to one Dropping Manifest transition,
    /// preserving already-established read conflicts, cached reads, and budget accounting.
    pub(crate) fn rebind_for_drop<'manifest>(
        self,
        manifest: &'manifest IndexManifest,
    ) -> Result<WriteLogicalTxn<'manifest, T>> {
        if manifest.lifecycle() != IndexLifecycle::Dropping {
            return Err(Error::invalid_argument());
        }
        Ok(WriteLogicalTxn {
            raw: self.raw,
            binding: LogicalBinding::for_drop(manifest),
            hard_limits: self.hard_limits,
            budget: self.budget,
            size: self.size,
            affected_bytes: self.affected_bytes,
            read_cache: self.read_cache,
            protected: self.protected,
        })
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
        Self {
            raw,
            binding: LogicalBinding::for_index(manifest),
            hard_limits,
            budget,
            size: TransactionSize::default(),
            affected_bytes: 0,
            read_cache: BTreeMap::new(),
            protected: BTreeSet::new(),
        }
    }

    /// Returns the exact mutation work already applied to this transaction.
    #[must_use]
    pub const fn size(&self) -> TransactionSize {
        self.size
    }

    /// Conservative affected-data work already issued, including physical key
    /// prefixes, protected-read conflict endpoints, and mutation framing. Repeated
    /// native operations are charged again; cached reads add no native work.
    #[must_use]
    pub const fn affected_bytes(&self) -> usize {
        self.affected_bytes
    }

    fn affected_key_bytes(&self, key: &Bytes, copies: usize) -> Result<usize> {
        key.len()
            .checked_add(self.budget.mutation_key_overhead_bytes)
            .and_then(|n| n.checked_mul(copies))
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    fn add_affected(&self, bytes: usize) -> Result<usize> {
        self.affected_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    /// Returns the Index Manifest this transaction is bound to, if any.
    pub(crate) fn bound_manifest(&self) -> Option<&'manifest IndexManifest> {
        self.binding.manifest
    }

    /// Returns the bound Index Manifest, rejecting a bootstrap binding.
    pub(crate) fn require_manifest(&self) -> Result<&'manifest IndexManifest> {
        self.bound_manifest().ok_or_else(Error::invalid_argument)
    }

    /// Returns the conservative admission budget bound to this transaction.
    #[must_use]
    pub(crate) const fn admission_budget(&self) -> AdmissionBudget {
        self.budget
    }

    /// Unwraps the raw transaction so a lifecycle transition can rebind it.
    ///
    /// The raw transaction retains its snapshot, update-protected read set,
    /// and any pending mutations. Lifecycle drop uses this only before any
    /// mutation is queued, so the replacement typed binding starts with an
    /// exact zero mutation charge.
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
                .saturating_sub(self.size.bytes),
            mutation_key_overhead_bytes: self.budget.mutation_key_overhead_bytes,
        };
        MutationBuilder::new(self.binding, self.hard_limits, remaining)
    }

    /// Checks whether applying `builder` plus an optional trailing `clear_range`
    /// fits within this transaction's remaining mutation count, physical mutation
    /// bytes (including adapter per-key overhead), and conservative affected-data
    /// ceiling without mutating transaction state.
    pub(crate) fn can_apply_with_clear(
        &self,
        builder: &MutationBuilder<'_>,
        clear_range: Option<&LogicalRange>,
    ) -> bool {
        let overhead = self.budget.mutation_key_overhead_bytes;
        let check = || -> Option<bool> {
            let clear_count = usize::from(clear_range.is_some());
            let total_mutations = self
                .size
                .mutations
                .checked_add(builder.size.mutations)?
                .checked_add(clear_count)?;
            if total_mutations > self.budget.max_mutations {
                return Some(false);
            }
            // Account for adapter physical key overhead on previously applied
            // point mutations, this builder's point mutations, and both
            // endpoints of any trailing range clear.
            let prev_physical = self
                .size
                .bytes
                .checked_add(self.size.mutations.checked_mul(overhead)?)?;
            let builder_physical = builder
                .size
                .bytes
                .checked_add(builder.size.mutations.checked_mul(overhead)?)?;
            let (clear_physical, clear_affected) = match clear_range {
                Some(range) => {
                    let start_len = range.raw.start().len();
                    let end_len = range.raw.end().len();
                    let physical = start_len
                        .checked_add(end_len)?
                        .checked_add(overhead.checked_mul(2)?)?;
                    let affected = clear_range_affected_bytes(start_len, end_len, overhead).ok()?;
                    (physical, affected)
                }
                None => (0, 0),
            };
            let total_physical = prev_physical
                .checked_add(builder_physical)?
                .checked_add(clear_physical)?;
            if total_physical > self.budget.max_mutation_bytes {
                return Some(false);
            }
            let total_affected = self
                .affected_bytes
                .checked_add(builder.affected_bytes().ok()?)?
                .checked_add(clear_affected)?;
            Some(total_affected <= MAX_TXN_AFFECTED_BYTES)
        };
        check().unwrap_or(false)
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
    /// Reads one typed value from the transaction snapshot and pending writes.
    pub async fn get(&mut self, key: LogicalKey) -> Result<Option<PersistentValue>> {
        let encoded = encode_input_key(&self.binding, &key)?;
        let value = self.get_raw(encoded, false).await?;
        decode_value(&self.binding, &key, value)
    }

    /// Reads typed values in input order from the transaction snapshot.
    pub async fn batch_get(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> Result<Vec<Option<PersistentValue>>> {
        let encoded = encode_input_keys(&self.binding, &keys)?;
        let values = self.batch_get_raw(encoded, false).await?;
        decode_batch(&self.binding, &keys, values)
    }

    /// Reads one typed value and establishes a point conflict on its key.
    ///
    /// A repeat read of an already conflict-established key is served from the
    /// transaction-local cache without a second backend read; the conflict
    /// from the first read still guards the commit.
    pub async fn get_for_update(&mut self, key: LogicalKey) -> Result<Option<PersistentValue>> {
        let encoded = encode_input_key(&self.binding, &key)?;
        let value = self.get_raw(encoded, true).await?;
        decode_value(&self.binding, &key, value)
    }

    /// Reads typed values and establishes point conflicts in input order.
    pub async fn batch_get_for_update(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> Result<Vec<Option<PersistentValue>>> {
        let encoded = encode_input_keys(&self.binding, &keys)?;
        let values = self.batch_get_raw(encoded, true).await?;
        decode_batch(&self.binding, &keys, values)
    }

    /// Reads raw value bytes in input order without update protection,
    /// populating `read_cache` without decoding `PersistentValue` wrappers.
    pub(crate) async fn batch_get_raw_plain(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> Result<Vec<Option<Bytes>>> {
        let encoded = encode_input_keys(&self.binding, &keys)?;
        self.batch_get_raw(encoded, false).await
    }

    /// Reads raw value bytes and establishes point conflicts in input order,
    /// populating `read_cache` without decoding `PersistentValue` wrappers.
    pub(crate) async fn batch_get_raw_for_update(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> Result<Vec<Option<Bytes>>> {
        let encoded = encode_input_keys(&self.binding, &keys)?;
        self.batch_get_raw(encoded, true).await
    }

    /// Checks whether `key` exists with update protection and validates its
    /// raw persistent bytes fail-closed without materializing owned
    /// `VectorRecord` or `LeafEntry` allocations.
    pub(crate) async fn exists_validated_for_update(&mut self, key: LogicalKey) -> Result<bool> {
        let encoded = encode_input_key(&self.binding, &key)?;
        let Some(raw) = self.get_raw(encoded, true).await? else {
            return Ok(false);
        };
        let codec = self.binding.codec();
        match &key {
            LogicalKey::Record { .. } => codec.validate_vector_record(&raw)?,
            LogicalKey::LeafEntry { .. } => codec.validate_leaf_entry(&raw)?,
            _ => {
                let _ = codec.decode(&key, raw)?;
            }
        }
        Ok(true)
    }

    /// Warms the read cache for `keys` with batched update-protected reads,
    /// caching the raw bytes without decoding them.
    ///
    /// Each key's conflict is established exactly as the typed
    /// [`batch_get_for_update`](Self::batch_get_for_update) establishes it; a
    /// later typed read of a warmed key decodes the cached bytes. This serves
    /// advisory prefetching, where the caller's checked path performs the
    /// decode and validation.
    ///
    /// # Errors
    ///
    /// Returns the backend's error; keys read before the failure stay cached.
    pub(crate) async fn warm_for_update(&mut self, keys: Vec<LogicalKey>) -> Result<()> {
        let encoded = encode_input_keys(&self.binding, &keys)?;
        self.batch_get_raw(encoded, true).await?;
        Ok(())
    }

    /// Protects `keys` without reading them: this transaction's commit aborts
    /// if another transaction committed a write to any of them after its
    /// snapshot. Already protected keys cost nothing.
    pub(crate) fn protect(&mut self, keys: &[LogicalKey]) -> Result<()> {
        let encoded = encode_input_keys(&self.binding, keys)?;
        self.protect_encoded(encoded)
    }

    /// Protects not-yet-protected encoded keys, charging their conflict
    /// ranges to the affected-data budget before touching the backend.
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
        let next_affected = fresh.iter().try_fold(self.affected_bytes, |total, key| {
            total
                .checked_add(self.affected_key_bytes(key, 2)?)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
        })?;
        self.raw.protect(&fresh)?;
        self.affected_bytes = next_affected;
        self.protected.extend(fresh);
        Ok(())
    }

    /// Reads one raw value, serving repeats from the transaction-local cache
    /// and protecting the key when `for_update`.
    async fn get_raw(&mut self, key: Bytes, for_update: bool) -> Result<Option<Bytes>> {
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

    /// Reads raw values in input order, fetching only keys the cache cannot
    /// serve, merging cached and native values at their input positions, and
    /// protecting every key when `for_update`.
    async fn batch_get_raw(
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
            // Group repeated misses before the native read. Sorting the
            // existing position buffer avoids a second lookup map and
            // preserves caller order when the results are scattered back.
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

    /// Scans one bounded typed page from this transaction's snapshot.
    pub async fn scan(
        &mut self,
        range: &LogicalRange,
        cursor: Option<&LogicalScanCursor>,
        limits: ScanLimits,
    ) -> Result<LogicalScanPage> {
        scan_logical(&mut self.raw, &self.binding, range, cursor, limits).await
    }

    /// Scans one bounded raw page from each `(range, cursor)` leg in input order,
    /// enforcing range-bound, strict-monotonicity, and advancing-cursor checks
    /// without allocating `LogicalKey` or `PersistentValue` wrappers.
    pub(crate) async fn batch_scan_raw_validated(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> Result<Vec<RawScanPage>> {
        batch_scan_raw_validated_logical(&mut self.raw, &self.binding, legs, limits).await
    }

    /// Applies one typed put and charges its exact encoded size.
    pub async fn put(&mut self, key: LogicalKey, value: PersistentValue) -> Result<()> {
        let mut mutations = self.mutations();
        mutations.put(key, value)?;
        self.apply(mutations).await
    }

    /// Applies one typed delete and charges its exact encoded size.
    pub async fn delete(&mut self, key: LogicalKey) -> Result<()> {
        let mut mutations = self.mutations();
        mutations.delete(key)?;
        self.apply(mutations).await
    }

    /// Validates `builder` against this transaction's binding, hard limits,
    /// and remaining admission budget, returning the updated accounting when
    /// `builder` is non-empty.
    fn prepare_apply(
        &self,
        builder: &MutationBuilder<'_>,
    ) -> Result<Option<(TransactionSize, usize)>> {
        if !self.binding.compatible_with(&builder.binding) {
            return Err(Error::invalid_argument());
        }
        // An empty builder carries no writes; skip the native call.
        if builder.entries.is_empty() {
            return Ok(None);
        }
        // Every entry was already checked against `builder.hard_limits` inside
        // `MutationBuilder::queue`; re-check only when a standalone builder
        // used looser limits than this transaction.
        if builder.hard_limits.max_key_bytes > self.hard_limits.max_key_bytes
            || builder.hard_limits.max_value_bytes > self.hard_limits.max_value_bytes
        {
            for (key, write) in &builder.entries {
                check_hard_limits(self.hard_limits, key, write.value())?;
            }
        }
        let next =
            self.size
                .with_charge(builder.size.mutations, builder.size.bytes, self.budget)?;
        let next_affected = self.add_affected(builder.affected_bytes()?)?;
        Ok(Some((next, next_affected)))
    }

    /// Applies a validated builder in canonical encoded-key order.
    pub async fn apply(&mut self, builder: MutationBuilder<'_>) -> Result<()> {
        let Some((next, next_affected)) = self.prepare_apply(&builder)? else {
            return Ok(());
        };
        let written: Vec<(Bytes, PendingWrite)> = builder
            .entries
            .iter()
            .map(|(key, write)| (key.clone(), write.clone()))
            .collect();
        self.raw
            .batch_mutate(builder.into_backend_mutations())
            .await?;
        for (key, write) in written {
            self.cache_write(key, &write);
        }
        self.size = next;
        self.affected_bytes = next_affected;
        Ok(())
    }

    /// Applies a terminal validated builder in canonical encoded-key order
    /// right before commit, skipping cloning written payloads into `read_cache`.
    ///
    /// Clears `read_cache` after the backend write succeeds so any unexpected
    /// subsequent read falls through to the backend's native read-your-writes
    /// view rather than observing stale cached bytes.
    pub(crate) async fn apply_final(&mut self, builder: MutationBuilder<'_>) -> Result<()> {
        let Some((next, next_affected)) = self.prepare_apply(&builder)? else {
            return Ok(());
        };
        self.raw
            .batch_mutate(builder.into_backend_mutations())
            .await?;
        self.read_cache.clear();
        self.size = next;
        self.affected_bytes = next_affected;
        Ok(())
    }

    /// Applies a pre-encoded, strictly key-sorted batch of blind puts directly
    /// without rebuilding a `BTreeMap` or populating `read_cache` for newly written keys.
    pub(crate) async fn apply_sorted_blind_puts(&mut self, kvs: Vec<(Bytes, Bytes)>) -> Result<()> {
        if kvs.is_empty() {
            return Ok(());
        }
        let mut total_bytes = 0_usize;
        let mut total_affected = 0_usize;
        let mut prev_key: Option<&Bytes> = None;
        for (key, value) in &kvs {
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
        let next = self.size.with_charge(kvs.len(), total_bytes, self.budget)?;
        let next_affected = self.add_affected(total_affected)?;
        let overlap_keys: Vec<Bytes> = self
            .read_cache
            .keys()
            .filter(|cached| kvs.binary_search_by(|(k, _)| k.cmp(cached)).is_ok())
            .cloned()
            .collect();
        let mutations = kvs
            .into_iter()
            .map(|(key, value)| Mutation::Put { key, value })
            .collect();
        self.raw.batch_mutate(mutations).await?;
        for key in overlap_keys {
            self.read_cache.remove(&key);
        }
        self.size = next;
        self.affected_bytes = next_affected;
        Ok(())
    }

    /// Records this transaction's own put or delete in the read cache, so a
    /// later read observes exactly these bytes (read-your-writes) without
    /// another backend call; an add drops the entry so a later read observes
    /// the backend's sum.
    fn cache_write(&mut self, key: Bytes, write: &PendingWrite) {
        match write {
            PendingWrite::Put(value) => {
                self.read_cache.insert(key, Some(value.clone()));
            }
            PendingWrite::Delete => {
                self.read_cache.insert(key, None);
            }
            PendingWrite::Add(_) => {
                self.read_cache.remove(&key);
            }
        }
    }

    /// Clears one typed range when the backend supports transactional clear.
    pub async fn clear_range(&mut self, range: &LogicalRange) -> Result<()> {
        self.binding.validate_range(range)?;
        let bytes = range
            .raw
            .start()
            .len()
            .checked_add(range.raw.end().len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let next = self.size.with_charge(1, bytes, self.budget)?;
        let range_affected = clear_range_affected_bytes(
            range.raw.start().len(),
            range.raw.end().len(),
            self.budget.mutation_key_overhead_bytes,
        )?;
        let next_affected = self.add_affected(range_affected)?;
        self.raw.clear_range(&range.raw).await?;
        self.affected_bytes = next_affected;
        // Invalidate only cached entries inside `[start, end)` so
        // conflict-established reads outside the cleared range remain cached.
        let start = range.raw.start();
        let end = range.raw.end();
        self.read_cache
            .retain(|k, _| k.as_ref() < start || k.as_ref() >= end);
        self.size = next;
        Ok(())
    }

    /// Commits every read and mutation atomically, consuming the transaction.
    pub async fn commit(self) -> Result<()> {
        self.raw.commit().await
    }

    /// Commits after coordinating the Runtime's native commit boundary.
    ///
    /// The first commit attempt of one foreground operation uses the
    /// cancellation-guarded boundary; later attempts in a resumable lifecycle
    /// operation commit without re-arming the already-consumed boundary.
    pub async fn commit_with(self, start: CommitStart) -> Result<()> {
        self.raw.commit_with(start).await
    }

    /// Abandons every mutation, consuming the transaction.
    pub async fn rollback(self) {
        self.raw.rollback().await;
    }
}

/// The typed read surface both logical transaction kinds expose.
///
/// Read-only and write logical transactions decode the same typed `get`,
/// `batch_get` and `batch_scan` operations; this trait lets algorithm
/// modules write one read helper or traversal that serves both transaction
/// kinds without duplicating the logic. It grants no update protection: write
/// transactions establish conflicts only through the `for_update` operations,
/// which stay `WriteLogicalTxn`-only.
pub(crate) trait LogicalReader {
    /// Reads typed values in input order while preserving duplicates and gaps.
    fn batch_get(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> impl Future<Output = Result<Vec<Option<PersistentValue>>>> + Send;

    /// Scans one bounded raw page from each `(range, cursor)` leg in input order
    /// without allocating decoded key/value wrappers.
    fn batch_scan_raw_validated(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<RawScanPage>>> + Send;
}

impl<T: ReadOps> LogicalReader for ReadLogicalTxn<'_, T> {
    fn batch_get(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> impl Future<Output = Result<Vec<Option<PersistentValue>>>> + Send {
        ReadLogicalTxn::batch_get(self, keys)
    }

    fn batch_scan_raw_validated(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<RawScanPage>>> + Send {
        ReadLogicalTxn::batch_scan_raw_validated(self, legs, limits)
    }
}

impl<T: WriteTxn> LogicalReader for WriteLogicalTxn<'_, T> {
    fn batch_get(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> impl Future<Output = Result<Vec<Option<PersistentValue>>>> + Send {
        WriteLogicalTxn::batch_get(self, keys)
    }

    fn batch_scan_raw_validated(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<RawScanPage>>> + Send {
        WriteLogicalTxn::batch_scan_raw_validated(self, legs, limits)
    }
}

#[cfg(test)]
mod tests {
    use crate::api::IndexName;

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
        builder
            .delete(LogicalKey::IndexNameDirectory(
                IndexName::new("z").expect("valid name"),
            ))
            .expect("queue z");
        builder
            .delete(LogicalKey::IndexNameDirectory(
                IndexName::new("a").expect("valid name"),
            ))
            .expect("queue a");

        let keys = builder
            .into_backend_mutations()
            .into_iter()
            .map(|mutation| match mutation {
                Mutation::Put { key, .. }
                | Mutation::Delete { key }
                | Mutation::Add { key, .. } => key,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            keys,
            vec![
                Bytes::from(keys::name_directory_key(
                    &IndexName::new("a").expect("valid name")
                )),
                Bytes::from(keys::name_directory_key(
                    &IndexName::new("z").expect("valid name")
                )),
            ]
        );
    }

    #[derive(Default)]
    struct StubTxn {
        data: BTreeMap<Bytes, Bytes>,
        gets: usize,
        protected: usize,
    }

    impl ReadOps for StubTxn {
        async fn get(&mut self, k: Bytes) -> Result<Option<Bytes>> {
            self.gets += 1;
            Ok(self.data.get(&k).cloned())
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
            Ok(keys.iter().map(|k| self.data.get(k).cloned()).collect())
        }

        async fn scan(&mut self, _: &KeyRange, _: ScanLimits) -> Result<ScanPage> {
            unreachable!()
        }

        async fn batch_scan(&mut self, _: &[KeyRange], _: ScanLimits) -> Result<Vec<ScanPage>> {
            unreachable!()
        }
    }

    impl WriteTxn for StubTxn {
        fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
            self.protected += keys.len();
            Ok(())
        }

        async fn put(&mut self, k: Bytes, v: Bytes) -> Result<()> {
            self.data.insert(k, v);
            Ok(())
        }

        async fn delete(&mut self, k: Bytes) -> Result<()> {
            self.data.remove(&k);
            Ok(())
        }

        async fn batch_mutate(&mut self, muts: Vec<Mutation>) -> Result<()> {
            for m in muts {
                match m {
                    Mutation::Put { key, value } => {
                        self.data.insert(key, value);
                    }
                    Mutation::Delete { key } => {
                        self.data.remove(&key);
                    }
                    Mutation::Add { key, operand } => {
                        let sum = crate::storage::backend::add_le(
                            self.data.get(&key).map(Bytes::as_ref),
                            &operand,
                        );
                        self.data.insert(key, sum);
                    }
                }
            }
            Ok(())
        }

        async fn clear_range(&mut self, range: &KeyRange) -> Result<()> {
            self.data
                .retain(|k, _| k.as_ref() < range.start() || k.as_ref() >= range.end());
            Ok(())
        }

        async fn commit_with(self, start: crate::storage::backend::CommitStart) -> Result<()> {
            start.begin()
        }

        async fn rollback(self) {}
    }

    #[tokio::test]
    async fn apply_sorted_blind_puts_validates_order_limits_and_skips_read_cache() {
        let limits = HardLimits {
            max_key_bytes: 16,
            max_value_bytes: 16,
        };
        let budget = AdmissionBudget {
            max_mutations: 3,
            max_mutation_bytes: 64,
            mutation_key_overhead_bytes: 4,
        };
        let mut txn = WriteLogicalTxn::bootstrap(StubTxn::default(), limits, budget);
        let b = Bytes::from_static;

        for (k, v) in [(b(b"0_fence"), b(b"keep")), (b(b"b"), b(b"old"))] {
            txn.read_cache.insert(k, Some(v));
        }

        for (batch, expected) in [
            (
                vec![(b(b"b"), b(b"1")), (b(b"a"), b(b"2"))],
                ErrorKind::InvalidArgument,
            ),
            (
                vec![(b(b"a"), b(b"1")), (b(b"a"), b(b"2"))],
                ErrorKind::InvalidArgument,
            ),
            (
                vec![
                    (b(b"a"), b(b"1")),
                    (b(b"b"), b(b"2")),
                    (b(b"c"), b(b"3")),
                    (b(b"d"), b(b"4")),
                ],
                ErrorKind::LimitExceeded,
            ),
        ] {
            assert_eq!(
                txn.apply_sorted_blind_puts(batch).await.unwrap_err().kind(),
                expected
            );
        }

        txn.apply_sorted_blind_puts(vec![(b(b"a"), b(b"v1")), (b(b"b"), b(b"v2"))])
            .await
            .unwrap();
        assert_eq!(txn.size().mutations, 2);
        assert_eq!(txn.size().bytes, 6);
        assert!(txn.affected_bytes() > 0);
        assert!(txn.read_cache.contains_key(&b(b"0_fence")));
        assert!(!txn.read_cache.contains_key(&b(b"a")));
        assert!(!txn.read_cache.contains_key(&b(b"b")));
        assert_eq!(txn.raw.get(b(b"b")).await.unwrap(), Some(b(b"v2")));
        txn.commit().await.unwrap();
    }

    #[tokio::test]
    async fn clear_range_invalidates_only_cached_keys_inside_cleared_range() {
        use crate::api::{IndexConfig, Metric};
        use crate::storage::test_support::{empty_tree_key, id, pk};

        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [1; 32]).unwrap();
        let tree_key = empty_tree_key();
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 1_024,
        };
        let budget = AdmissionBudget {
            max_mutations: 16,
            max_mutation_bytes: 4_096,
            mutation_key_overhead_bytes: 0,
        };
        let mut txn = WriteLogicalTxn::for_index(StubTxn::default(), &manifest, limits, budget);

        let before = Bytes::from(keys::header_key(id(1), &tree_key, pk(1)));
        let inside_a = Bytes::from(keys::header_key(id(1), &tree_key, pk(2)));
        let inside_b = Bytes::from(keys::synopsis_key(id(1), &tree_key, pk(2)));
        let after = Bytes::from(keys::header_key(id(1), &tree_key, pk(3)));
        for key in [&before, &inside_a, &inside_b, &after] {
            txn.read_cache
                .insert(key.clone(), Some(Bytes::from_static(b"cached")));
        }

        let range = LogicalRange::partition(&manifest, &tree_key, pk(2)).expect("partition range");
        txn.clear_range(&range).await.expect("clear range");

        assert!(txn.read_cache.contains_key(&before));
        assert!(!txn.read_cache.contains_key(&inside_a));
        assert!(!txn.read_cache.contains_key(&inside_b));
        assert!(txn.read_cache.contains_key(&after));
    }

    #[tokio::test]
    async fn apply_final_applies_mutations_without_populating_read_cache() {
        use crate::api::{IndexConfig, Metric};
        use crate::storage::test_support::{empty_tree_key, id, pk};
        use crate::storage::values::{PartitionHeader, PartitionTransition};

        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [3; 32]).unwrap();
        let tree_key = empty_tree_key();
        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 8,
            max_mutation_bytes: 4_096,
            mutation_key_overhead_bytes: 4,
        };
        let mut txn = WriteLogicalTxn::for_index(StubTxn::default(), &manifest, limits, budget);

        // Empty builder is a no-op and preserves existing read cache.
        let cached_key = Bytes::from(keys::header_key(id(1), &tree_key, pk(1)));
        txn.read_cache
            .insert(cached_key.clone(), Some(Bytes::from_static(b"old")));
        let empty_builder = txn.mutations();
        txn.apply_final(empty_builder).await.expect("empty final");
        assert_eq!(txn.size().mutations, 0);
        assert!(txn.read_cache.contains_key(&cached_key));

        // Incompatible binding fails closed without clearing cache or writing.
        let wrong_builder = MutationBuilder::bootstrap(limits, budget);
        assert_eq!(
            txn.apply_final(wrong_builder).await.unwrap_err().kind(),
            ErrorKind::InvalidArgument
        );

        let header = PartitionHeader::new(1, 3, 2, None, PartitionTransition::Ready).unwrap();
        let key = LogicalKey::Header {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(1),
        };
        let mut builder = txn.mutations();
        builder
            .put(
                key.clone(),
                PersistentValue::PartitionHeader(crate::storage::values::StoredHeader::from(
                    header,
                )),
            )
            .expect("stage header");
        let expected_size = builder.size();
        let expected_affected = builder.affected_bytes().unwrap();

        txn.apply_final(builder).await.expect("apply_final");
        assert_eq!(txn.size(), expected_size);
        assert_eq!(txn.affected_bytes(), expected_affected);
        assert!(txn.read_cache.is_empty());
        // Native read-your-writes still observes the written value on fallback.
        assert_eq!(
            txn.get(key).await.expect("read back"),
            Some(PersistentValue::PartitionHeader(
                crate::storage::values::StoredHeader::from(header)
            ))
        );
        txn.commit().await.expect("commit");
    }

    #[tokio::test]
    async fn mutation_builder_caches_tree_key_and_stages_raw_validated_values() {
        use crate::api::{FieldId, FieldSchema, IndexConfig, Metric, Value};
        use crate::storage::test_support::{id, pk};
        use crate::storage::values::LeafEntry;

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
        let tk2 = TreeKey::encode(&[DataType::I64], &[Value::I64(2)]).unwrap();
        let bad_tk = TreeKey::encode(&[], &[]).unwrap();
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
        let raw_entry = Bytes::from(
            ValueCodec::for_index(&manifest)
                .encode(&PersistentValue::LeafEntry(entry.clone()))
                .unwrap(),
        );

        let key1 = LogicalKey::LeafEntry {
            index: id(1),
            tree_key: tk1.clone(),
            partition: pk(2),
            id: Bytes::from_static(b"rec-1"),
        };
        let key2 = LogicalKey::LeafEntry {
            index: id(1),
            tree_key: tk1.clone(),
            partition: pk(3),
            id: Bytes::from_static(b"rec-1"),
        };
        let key3 = LogicalKey::LeafEntry {
            index: id(1),
            tree_key: tk2.clone(),
            partition: pk(2),
            id: Bytes::from_static(b"rec-1"),
        };
        let bad_key = LogicalKey::LeafEntry {
            index: id(1),
            tree_key: bad_tk,
            partition: pk(2),
            id: Bytes::from_static(b"rec-1"),
        };

        let mut raw_builder = MutationBuilder::for_index(&manifest, limits, budget);
        raw_builder
            .put_raw_validated(key1.clone(), raw_entry.clone())
            .expect("first raw put");
        assert_eq!(
            raw_builder
                .last_validated_tree_key
                .as_ref()
                .map(TreeKey::as_bytes),
            Some(tk1.as_bytes())
        );
        // Repeat same tree key hits cache; invalid tree key is still rejected.
        raw_builder
            .put_raw_validated(key2.clone(), raw_entry.clone())
            .expect("second raw put same tree key");
        assert_eq!(
            raw_builder
                .put_raw_validated(bad_key, raw_entry.clone())
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            raw_builder
                .last_validated_tree_key
                .as_ref()
                .map(TreeKey::as_bytes),
            Some(tk1.as_bytes())
        );
        raw_builder
            .put_raw_validated(key3.clone(), raw_entry)
            .expect("switch to second valid tree key");
        assert_eq!(
            raw_builder
                .last_validated_tree_key
                .as_ref()
                .map(TreeKey::as_bytes),
            Some(tk2.as_bytes())
        );

        let mut typed_builder = MutationBuilder::for_index(&manifest, limits, budget);
        for key in [key1, key2, key3] {
            typed_builder
                .put(key, PersistentValue::LeafEntry(entry.clone()))
                .expect("typed put");
        }
        assert_eq!(raw_builder.size(), typed_builder.size());
        assert_eq!(
            raw_builder.into_backend_mutations(),
            typed_builder.into_backend_mutations()
        );
    }

    #[tokio::test]
    async fn exists_validated_for_update_validates_raw_records_and_leaf_entries_zero_alloc() {
        use crate::api::{IndexConfig, Metric, Value};
        use crate::storage::test_support::{empty_tree_key, id, pk};
        use crate::storage::values::LeafEntry;

        let config = IndexConfig::new(2, Metric::L2).expect("config");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [5; 32]).unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let tree_key = empty_tree_key();
        let rec_id = Bytes::from_static(b"rec-1");
        let rec = VectorRecord::new([1.0_f32, -2.0_f32], Vec::<Value>::new());
        let code = crate::search::rabitq::ValidatedRaBitQ::encode_origin(&[1.0_f32, -2.0_f32])
            .unwrap()
            .into_bytes();
        let leaf = LeafEntry::new(Vec::<Value>::new(), code);

        let rec_key = LogicalKey::Record {
            index: id(1),
            id: rec_id.clone(),
        };
        let leaf_key = LogicalKey::LeafEntry {
            index: id(1),
            tree_key: tree_key.clone(),
            partition: pk(1),
            id: rec_id.clone(),
        };
        let bad_rec_key = LogicalKey::Record {
            index: id(1),
            id: Bytes::from_static(b"bad"),
        };

        let mut stub = StubTxn::default();
        stub.data.insert(
            Bytes::from(keys::encode_key(&rec_key).unwrap()),
            Bytes::from(codec.encode(&PersistentValue::VectorRecord(rec)).unwrap()),
        );
        stub.data.insert(
            Bytes::from(keys::encode_key(&leaf_key).unwrap()),
            Bytes::from(codec.encode(&PersistentValue::LeafEntry(leaf)).unwrap()),
        );
        stub.data.insert(
            Bytes::from(keys::encode_key(&bad_rec_key).unwrap()),
            Bytes::from_static(b"malformed"),
        );

        let limits = HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        };
        let budget = AdmissionBudget {
            max_mutations: 8,
            max_mutation_bytes: 4_096,
            mutation_key_overhead_bytes: 0,
        };
        let mut txn = WriteLogicalTxn::for_index(stub, &manifest, limits, budget);

        assert!(
            txn.exists_validated_for_update(rec_key.clone())
                .await
                .unwrap()
        );
        assert!(
            txn.exists_validated_for_update(leaf_key.clone())
                .await
                .unwrap()
        );
        assert_eq!((txn.raw.gets, txn.raw.protected), (2, 2));
        // Repeat calls hit the update-protected read cache with no extra
        // backend read or protection.
        assert!(txn.exists_validated_for_update(rec_key).await.unwrap());
        assert!(txn.exists_validated_for_update(leaf_key).await.unwrap());
        assert_eq!((txn.raw.gets, txn.raw.protected), (2, 2));

        assert!(
            !txn.exists_validated_for_update(LogicalKey::Record {
                index: id(1),
                id: Bytes::from_static(b"missing"),
            })
            .await
            .unwrap()
        );
        assert_eq!(
            txn.exists_validated_for_update(bad_rec_key)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn encode_input_keys_dedups_repeated_tree_keys_and_rejects_invalid_ones() {
        use crate::api::{FieldId, FieldSchema, IndexConfig, Metric, Value};
        use crate::storage::test_support::{id, pk};

        let fields = vec![FieldSchema::new("tenant", DataType::I64).expect("field")];
        let config = IndexConfig::new(2, Metric::L2)
            .expect("config")
            .with_fields(fields)
            .expect("fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("tree key");
        let manifest = IndexManifest::new(IndexLifecycle::Active, id(1), config, [1; 32]).unwrap();
        let binding = LogicalBinding::for_index(&manifest);
        let tk1 = TreeKey::encode(&[DataType::I64], &[Value::I64(1)]).unwrap();
        let tk2 = TreeKey::encode(&[DataType::I64], &[Value::I64(2)]).unwrap();
        let invalid = TreeKey::encode(&[], &[]).unwrap();

        // Single-tree and interleaved multi-tree batches encode identically to single-key encoding.
        let keys = vec![
            LogicalKey::Header {
                index: id(1),
                tree_key: tk1.clone(),
                partition: pk(1),
            },
            LogicalKey::Synopsis {
                index: id(1),
                tree_key: tk1.clone(),
                partition: pk(1),
            },
            LogicalKey::Header {
                index: id(1),
                tree_key: tk2.clone(),
                partition: pk(2),
            },
            LogicalKey::Header {
                index: id(1),
                tree_key: tk1.clone(),
                partition: pk(3),
            },
            LogicalKey::Synopsis {
                index: id(1),
                tree_key: tk2.clone(),
                partition: pk(2),
            },
        ];
        let batch = encode_input_keys(&binding, &keys).expect("valid batch");
        let individual: Vec<Bytes> = keys
            .iter()
            .map(|key| encode_input_key(&binding, key).expect("valid key"))
            .collect();
        assert_eq!(batch, individual);

        // An invalid TreeKey is rejected regardless of position in the batch.
        for pos in 0..=2 {
            let mut bad_keys = vec![
                LogicalKey::Header {
                    index: id(1),
                    tree_key: tk1.clone(),
                    partition: pk(1),
                },
                LogicalKey::Header {
                    index: id(1),
                    tree_key: tk2.clone(),
                    partition: pk(2),
                },
            ];
            bad_keys.insert(
                pos,
                LogicalKey::Header {
                    index: id(1),
                    tree_key: invalid.clone(),
                    partition: pk(3),
                },
            );
            assert_eq!(
                encode_input_keys(&binding, &bad_keys).unwrap_err().kind(),
                ErrorKind::InvalidArgument
            );
        }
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

        // Rejects empty Record IDs and bootstrap bindings.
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
}
