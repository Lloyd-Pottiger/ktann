//! Typed logical operations over backend transactions and canonical codecs.

use std::collections::{BTreeMap, btree_map::Entry};
use std::fmt;
use std::future::Future;

use bytes::Bytes;

use crate::api::{DataType, Error, ErrorKind, LogicalIndexId, MAX_FIELDS, Result, Value};

use super::backend::{
    AdmissionBudget, CommitStart, HardLimits, InsertOutcome, Mutation, ReadOps, ScanLimits,
    ScanPage, TransactionSize, WriteTxn,
};
use super::keys::{self, KeyRange, LogicalKey, TreeKey};
use super::values::{
    IndexLifecycle, IndexManifest, OpaquePayload, PersistentValue, RecordLocation, ValueCodec,
    VectorRecord,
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

    /// Selects Tree Manifests matching leading Tree Key field values.
    pub fn tree_manifests_with_prefix(manifest: &IndexManifest, prefix: &[Value]) -> Result<Self> {
        let raw = keys::tree_manifest_prefix_range(
            manifest.logical_index_id(),
            TreeKeySchema::for_index(manifest).types(),
            prefix,
        )?;
        Ok(Self::bind(manifest, raw))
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

    fn validate_input_key(&self, key: &LogicalKey) -> Result<()> {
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

async fn get_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    key: LogicalKey,
) -> Result<Option<PersistentValue>> {
    let encoded = encode_input_key(binding, &key)?;
    let value = raw.get(encoded).await?;
    decode_value(binding, &key, value)
}

async fn batch_get_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    keys: Vec<LogicalKey>,
) -> Result<Vec<Option<PersistentValue>>> {
    let encoded = keys
        .iter()
        .map(|key| encode_input_key(binding, key))
        .collect::<Result<Vec<_>>>()?;
    let values = raw.batch_get(encoded).await?;
    decode_batch(binding, &keys, values)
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

/// Decodes one raw page against its effective raw range and exact logical
/// range, deriving the continuation fail-closed.
fn decode_scan_page(
    binding: &LogicalBinding<'_>,
    range: &LogicalRange,
    raw_range: &KeyRange,
    raw_page: ScanPage,
) -> Result<LogicalScanPage> {
    let mut items = Vec::with_capacity(raw_page.items().len());
    let mut previous: Option<&Bytes> = None;
    for item in raw_page.items() {
        if item.key().as_ref() < raw_range.start()
            || item.key().as_ref() >= raw_range.end()
            || previous.is_some_and(|previous| previous >= item.key())
        {
            return Err(Error::new(ErrorKind::Backend));
        }
        let key = keys::decode_key(binding.tree_key_types(), item.key())?;
        let value = binding.codec().decode(&key, item.value().clone())?;
        items.push(LogicalScanItem { key, value });
        previous = Some(item.key());
    }

    let next_cursor = match raw_page.next_start() {
        Some(next_start)
            if previous.is_some_and(|last| next_start > last)
                && next_start.as_ref() < range.raw.end() =>
        {
            Some(LogicalScanCursor {
                range: range.clone(),
                next_start: next_start.clone(),
            })
        }
        Some(_) => return Err(Error::new(ErrorKind::Backend)),
        None => None,
    };

    Ok(LogicalScanPage { items, next_cursor })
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

async fn batch_scan_logical<T: ReadOps>(
    raw: &mut T,
    binding: &LogicalBinding<'_>,
    legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
    limits: ScanLimits,
) -> Result<Vec<LogicalScanPage>> {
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
        .map(|((&(range, _), raw_range), raw_page)| {
            decode_scan_page(binding, range, raw_range, raw_page)
        })
        .collect()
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
        get_logical(&mut self.raw, &self.binding, key).await
    }

    /// Reads typed values in input order while preserving duplicates and gaps.
    pub async fn batch_get(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> Result<Vec<Option<PersistentValue>>> {
        batch_get_logical(&mut self.raw, &self.binding, keys).await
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
        let mut groups = self.read_record_groups(vec![id], include_payload).await?;
        Ok(groups
            .pop()
            .expect("one input Record ID yields exactly one group read"))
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
        ids: Vec<Bytes>,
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
        for id in &ids {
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
        for _ in &ids {
            let record = iter
                .next()
                .expect("the decoded batch has one entry per input key");
            let location = iter
                .next()
                .expect("the decoded batch has one entry per input key");
            let payload = if include_payload {
                iter.next()
                    .expect("the decoded batch has one entry per input key")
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

    /// Scans one bounded raw page from `range`, enforcing `decode_scan_page`'s exact
    /// range-bound, strict-monotonicity, and advancing-cursor checks while returning raw
    /// `(key, value)` pairs for parallel off-thread codec + `LtHash` verification.
    pub(crate) async fn scan_raw_validated(
        &mut self,
        range: &LogicalRange,
        cursor: Option<&LogicalScanCursor>,
        limits: ScanLimits,
    ) -> Result<(Vec<(Bytes, Bytes)>, Option<LogicalScanCursor>)> {
        let raw_range = scan_raw_range(&self.binding, range, cursor)?;
        let raw_page = self.raw.scan(&raw_range, limits).await?;
        let mut items = Vec::with_capacity(raw_page.items().len());
        let mut previous: Option<&Bytes> = None;
        for item in raw_page.items() {
            if item.key().as_ref() < raw_range.start()
                || item.key().as_ref() >= raw_range.end()
                || previous.is_some_and(|prev| prev >= item.key())
            {
                return Err(Error::new(ErrorKind::Backend));
            }
            previous = Some(item.key());
            items.push((item.key().clone(), item.value().clone()));
        }
        let next_cursor = match raw_page.next_start() {
            Some(next_start)
                if previous.is_some_and(|last| next_start > last)
                    && next_start.as_ref() < range.raw.end() =>
            {
                Some(LogicalScanCursor {
                    range: range.clone(),
                    next_start: next_start.clone(),
                })
            }
            Some(_) => return Err(Error::new(ErrorKind::Backend)),
            None => None,
        };
        Ok((items, next_cursor))
    }

    /// Scans one bounded typed page from each leg, preserving input order.
    ///
    /// Every `(range, cursor)` leg is read exactly like [`Self::scan`]: the
    /// cursor must be bound to its range, and each page is validated and
    /// decoded fail-closed. The result has one page per leg; an empty input
    /// succeeds with an empty result.
    pub async fn batch_scan(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> Result<Vec<LogicalScanPage>> {
        batch_scan_logical(&mut self.raw, &self.binding, legs, limits).await
    }
}

/// A deterministic, bounded set of typed point mutations.
pub struct MutationBuilder<'manifest> {
    binding: LogicalBinding<'manifest>,
    hard_limits: HardLimits,
    budget: AdmissionBudget,
    entries: BTreeMap<Bytes, Option<Bytes>>,
    size: TransactionSize,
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
            .try_fold(0_usize, |total, (key, value)| {
                let key_bytes = key
                    .len()
                    .checked_add(self.budget.mutation_key_overhead_bytes)?;
                total
                    .checked_add(key_bytes.checked_mul(3)?)?
                    .checked_add(value.as_ref().map_or(0, Bytes::len))?
                    .checked_add(64)
            })
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
    }

    /// Queues a typed put, superseding an earlier mutation to the same key.
    pub fn put(&mut self, key: LogicalKey, value: PersistentValue) -> Result<()> {
        let encoded_key = encode_input_key(&self.binding, &key)?;
        let encoded_value = Bytes::from(self.binding.codec().encode_for_key(&key, &value)?);
        self.queue(encoded_key, Some(encoded_value))
    }

    /// Queues a typed delete, superseding an earlier mutation to the same key.
    pub fn delete(&mut self, key: LogicalKey) -> Result<()> {
        let encoded_key = encode_input_key(&self.binding, &key)?;
        self.queue(encoded_key, None)
    }

    /// Coalesces mutations by key while charging only their final buffered footprint.
    /// Admission failure leaves both the previous mutation and its accounting unchanged.
    fn queue(&mut self, key: Bytes, value: Option<Bytes>) -> Result<()> {
        check_hard_limits(self.hard_limits, &key, value.as_ref())?;
        let new_bytes = mutation_bytes(&key, value.as_ref())?;
        let next = match self.entries.entry(key) {
            Entry::Occupied(mut entry) => {
                let old_bytes = mutation_bytes(entry.key(), entry.get().as_ref())?;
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
                entry.insert(value);
                next
            }
            Entry::Vacant(entry) => {
                let next = self.size.with_charge(1, new_bytes, self.budget)?;
                entry.insert(value);
                next
            }
        };
        self.size = next;
        Ok(())
    }

    fn into_backend_mutations(self) -> Vec<Mutation> {
        self.entries
            .into_iter()
            .map(|(key, value)| match value {
                Some(value) => Mutation::Put { key, value },
                None => Mutation::Delete { key },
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
/// and pending writes. A cached value serves an update-protected read only
/// when the native read that populated it already established the conflict;
/// otherwise the read goes to the backend so the conflict is established.
/// Every mutation of a key refreshes its cache entry with the written value,
/// so reads after a write observe this transaction's own write without
/// another backend call; a range clear drops the whole cache. The cache is
/// bounded by the transaction's own read and write volume and is dropped when
/// the transaction is.
pub struct WriteLogicalTxn<'manifest, T> {
    raw: T,
    binding: LogicalBinding<'manifest>,
    hard_limits: HardLimits,
    budget: AdmissionBudget,
    size: TransactionSize,
    affected_bytes: usize,
    read_cache: BTreeMap<Bytes, ReadCacheEntry>,
}

/// One cached point-read value.
struct ReadCacheEntry {
    value: Option<Bytes>,
    /// Whether the native read that produced this entry established a
    /// conflict on the key.
    update_protected: bool,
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
        }
    }

    /// Binds a write transaction to one Dropping Manifest transition.
    ///
    /// Drop completion must atomically remove the Index Name mapping and the
    /// index-owned range. This binding accepts the exact bound index keyspace
    /// plus the Index Name directory key, while rejecting the allocator and
    /// every other namespace key.
    pub fn for_drop(
        raw: T,
        manifest: &'manifest IndexManifest,
        hard_limits: HardLimits,
        budget: AdmissionBudget,
    ) -> Result<Self> {
        if manifest.lifecycle() != IndexLifecycle::Dropping {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            raw,
            binding: LogicalBinding::for_drop(manifest),
            hard_limits,
            budget,
            size: TransactionSize::default(),
            affected_bytes: 0,
            read_cache: BTreeMap::new(),
        })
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
        let encoded = keys
            .iter()
            .map(|key| encode_input_key(&self.binding, key))
            .collect::<Result<Vec<_>>>()?;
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
        let encoded = keys
            .iter()
            .map(|key| encode_input_key(&self.binding, key))
            .collect::<Result<Vec<_>>>()?;
        let values = self.batch_get_raw(encoded, true).await?;
        decode_batch(&self.binding, &keys, values)
    }

    /// Warms the read cache for `keys` with batched plain snapshot reads,
    /// caching the raw bytes without decoding them or establishing conflicts.
    pub(crate) async fn warm(&mut self, keys: Vec<LogicalKey>) -> Result<()> {
        self.warm_raw(keys, false).await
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
        self.warm_raw(keys, true).await
    }

    async fn warm_raw(&mut self, keys: Vec<LogicalKey>, for_update: bool) -> Result<()> {
        let encoded = keys
            .iter()
            .map(|key| encode_input_key(&self.binding, key))
            .collect::<Result<Vec<_>>>()?;
        self.batch_get_raw(encoded, for_update).await?;
        Ok(())
    }

    /// Reads one raw value, serving repeats from the transaction-local cache.
    ///
    /// A cached entry serves the read when it is conflict-established or the
    /// caller only needs a plain read; otherwise the read goes to the backend
    /// so the conflict is established natively.
    async fn get_raw(&mut self, key: Bytes, for_update: bool) -> Result<Option<Bytes>> {
        if let Some(entry) = self.read_cache.get(&key)
            && (entry.update_protected || !for_update)
        {
            return Ok(entry.value.clone());
        }
        let next_affected = if for_update {
            self.add_affected(self.affected_key_bytes(&key, 2)?)?
        } else {
            self.affected_bytes
        };
        let value = if for_update {
            self.raw.get_for_update(key.clone()).await?
        } else {
            self.raw.get(key.clone()).await?
        };
        self.affected_bytes = next_affected;
        self.read_cache.insert(
            key,
            ReadCacheEntry {
                value: value.clone(),
                update_protected: for_update,
            },
        );
        Ok(value)
    }

    /// Reads raw values in input order, fetching only keys the cache cannot
    /// serve and merging cached and native values at their input positions.
    async fn batch_get_raw(
        &mut self,
        keys: Vec<Bytes>,
        for_update: bool,
    ) -> Result<Vec<Option<Bytes>>> {
        let mut values: Vec<Option<Bytes>> = Vec::with_capacity(keys.len());
        let mut missing = Vec::new();
        for (index, key) in keys.into_iter().enumerate() {
            match self.read_cache.get(&key) {
                Some(entry) if entry.update_protected || !for_update => {
                    values.push(entry.value.clone());
                }
                _ => {
                    missing.push((index, key));
                    values.push(None);
                }
            }
        }
        if missing.is_empty() {
            return Ok(values);
        }
        // Group repeated misses before the native read. Sorting the existing
        // position buffer avoids a second lookup map and preserves caller order
        // when the results are scattered back below.
        missing.sort_unstable_by(|a, b| a.1.cmp(&b.1));
        let mut missing_keys: Vec<_> = missing.iter().map(|(_, key)| key.clone()).collect();
        missing_keys.dedup();
        let missing_count = missing_keys.len();
        let next_affected = if for_update {
            missing_keys
                .iter()
                .try_fold(self.affected_bytes, |total, key| {
                    total
                        .checked_add(self.affected_key_bytes(key, 2)?)
                        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))
                })?
        } else {
            self.affected_bytes
        };
        let fetched = if for_update {
            self.raw.batch_get_for_update(missing_keys).await?
        } else {
            self.raw.batch_get(missing_keys).await?
        };
        if fetched.len() != missing_count {
            return Err(Error::new(ErrorKind::Backend));
        }
        self.affected_bytes = next_affected;
        for (positions, value) in missing.chunk_by(|a, b| a.1 == b.1).zip(fetched) {
            self.read_cache.insert(
                positions[0].1.clone(),
                ReadCacheEntry {
                    value: value.clone(),
                    update_protected: for_update,
                },
            );
            for (index, _) in positions {
                values[*index] = value.clone();
            }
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

    /// Scans one bounded typed page from each leg, preserving input order.
    ///
    /// Every `(range, cursor)` leg is read exactly like [`Self::scan`]: the
    /// cursor must be bound to its range, and each page is validated and
    /// decoded fail-closed. The result has one page per leg; an empty input
    /// succeeds with an empty result.
    pub async fn batch_scan(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> Result<Vec<LogicalScanPage>> {
        batch_scan_logical(&mut self.raw, &self.binding, legs, limits).await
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

    /// Inserts a typed value only when its key is absent.
    pub async fn insert(
        &mut self,
        key: LogicalKey,
        value: PersistentValue,
    ) -> Result<InsertOutcome> {
        let encoded_key = encode_input_key(&self.binding, &key)?;
        let encoded_value = Bytes::from(self.binding.codec().encode_for_key(&key, &value)?);
        check_hard_limits(self.hard_limits, &encoded_key, Some(&encoded_value))?;
        let bytes = mutation_bytes(&encoded_key, Some(&encoded_value))?;

        // An update-protected read both establishes a conflict on the target key
        // and decodes the existing value fail-closed, so a duplicate insert is
        // always validated and conflict-safe regardless of the remaining budget.
        // The read is served from the transaction-local cache when this
        // transaction already conflict-established the key.
        if let Some(existing) = self.get_raw(encoded_key.clone(), true).await? {
            self.binding.codec().decode(&key, existing)?;
            return Ok(InsertOutcome::AlreadyExists);
        }

        let next = self.size.with_charge(1, bytes, self.budget)?;
        let next_affected = self.add_affected(
            self.affected_key_bytes(&encoded_key, 3)?
                .checked_add(encoded_value.len())
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
        )?;
        let outcome = self
            .raw
            .insert(encoded_key.clone(), encoded_value.clone())
            .await?;
        if outcome == InsertOutcome::Inserted {
            self.affected_bytes = next_affected;
            self.size = next;
            self.cache_write(encoded_key, Some(encoded_value));
        }
        Ok(outcome)
    }

    /// Applies a validated builder in canonical encoded-key order.
    pub async fn apply(&mut self, builder: MutationBuilder<'_>) -> Result<()> {
        if !self.binding.compatible_with(&builder.binding) {
            return Err(Error::invalid_argument());
        }
        // An empty builder carries no writes; skip the native call.
        if builder.entries.is_empty() {
            return Ok(());
        }
        for (key, value) in &builder.entries {
            check_hard_limits(self.hard_limits, key, value.as_ref())?;
        }
        let next =
            self.size
                .with_charge(builder.size.mutations, builder.size.bytes, self.budget)?;
        let next_affected = self.add_affected(builder.affected_bytes()?)?;
        let written: Vec<(Bytes, Option<Bytes>)> = builder
            .entries
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        self.raw
            .batch_mutate(builder.into_backend_mutations())
            .await?;
        for (key, value) in written {
            self.cache_write(key, value);
        }
        self.size = next;
        self.affected_bytes = next_affected;
        Ok(())
    }

    /// Applies a pre-encoded, strictly key-sorted batch of blind puts directly
    /// to the backend write batch without rebuilding a `BTreeMap` or populating
    /// `read_cache` for keys that will not be read again before `commit`.
    ///
    /// Rejects unsorted or duplicate keys with [`ErrorKind::InvalidArgument`],
    /// enforces adapter hard limits, mutation/byte budgets, and affected-data
    /// accounting identically to [`Self::apply`], and invalidates any overlapping
    /// `read_cache` entries so read-your-writes stays exact if the transaction
    /// performs subsequent reads before committing.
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
            let key_bytes = key
                .len()
                .checked_add(self.budget.mutation_key_overhead_bytes)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            let item_affected = key_bytes
                .checked_mul(3)
                .and_then(|n| n.checked_add(value.len()))
                .and_then(|n| n.checked_add(64))
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
            total_affected = total_affected
                .checked_add(item_affected)
                .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        }
        let next = self.size.with_charge(kvs.len(), total_bytes, self.budget)?;
        let next_affected = self.add_affected(total_affected)?;
        let overlap_keys: Vec<Bytes> = if self.read_cache.is_empty() {
            Vec::new()
        } else {
            self.read_cache
                .keys()
                .filter(|cached_key| kvs.binary_search_by(|(k, _)| k.cmp(cached_key)).is_ok())
                .cloned()
                .collect()
        };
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

    /// Records this transaction's own write in the read cache.
    ///
    /// A later read must observe exactly these bytes through the backend
    /// overlay (read-your-writes), so re-fetching them would be redundant. A
    /// key that was never conflict-read keeps `update_protected` unset, so a
    /// later update-protected read still establishes the conflict natively.
    fn cache_write(&mut self, key: Bytes, value: Option<Bytes>) {
        match self.read_cache.entry(key) {
            Entry::Occupied(mut entry) => entry.get_mut().value = value,
            Entry::Vacant(entry) => {
                entry.insert(ReadCacheEntry {
                    value,
                    update_protected: false,
                });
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
        let range_affected = bytes
            .checked_add(
                self.budget
                    .mutation_key_overhead_bytes
                    .checked_mul(2)
                    .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?,
            )
            .and_then(|n| n.checked_mul(3))
            .and_then(|n| n.checked_add(64))
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        let next_affected = self.add_affected(range_affected)?;
        self.raw.clear_range(&range.raw).await?;
        self.affected_bytes = next_affected;
        // A range clear invalidates every cached value in the range; the
        // cache is small and drops are rare, so the whole cache is dropped.
        self.read_cache.clear();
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
    /// Reads one typed value, returning `None` when the key is absent.
    fn get(
        &mut self,
        key: LogicalKey,
    ) -> impl Future<Output = Result<Option<PersistentValue>>> + Send;

    /// Reads typed values in input order while preserving duplicates and gaps.
    fn batch_get(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> impl Future<Output = Result<Vec<Option<PersistentValue>>>> + Send;

    /// Scans one bounded page, preserving the backend's single-range semantics.
    fn scan(
        &mut self,
        range: &LogicalRange,
        cursor: Option<&LogicalScanCursor>,
        limits: ScanLimits,
    ) -> impl Future<Output = Result<LogicalScanPage>> + Send;

    /// Scans one bounded typed page from each `(range, cursor)` leg,
    /// preserving input order.
    fn batch_scan(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<LogicalScanPage>>> + Send;
}

impl<T: ReadOps> LogicalReader for ReadLogicalTxn<'_, T> {
    fn get(
        &mut self,
        key: LogicalKey,
    ) -> impl Future<Output = Result<Option<PersistentValue>>> + Send {
        ReadLogicalTxn::get(self, key)
    }

    fn batch_get(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> impl Future<Output = Result<Vec<Option<PersistentValue>>>> + Send {
        ReadLogicalTxn::batch_get(self, keys)
    }

    fn scan(
        &mut self,
        range: &LogicalRange,
        cursor: Option<&LogicalScanCursor>,
        limits: ScanLimits,
    ) -> impl Future<Output = Result<LogicalScanPage>> + Send {
        ReadLogicalTxn::scan(self, range, cursor, limits)
    }

    fn batch_scan(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<LogicalScanPage>>> + Send {
        ReadLogicalTxn::batch_scan(self, legs, limits)
    }
}

impl<T: WriteTxn> LogicalReader for WriteLogicalTxn<'_, T> {
    fn get(
        &mut self,
        key: LogicalKey,
    ) -> impl Future<Output = Result<Option<PersistentValue>>> + Send {
        WriteLogicalTxn::get(self, key)
    }

    fn batch_get(
        &mut self,
        keys: Vec<LogicalKey>,
    ) -> impl Future<Output = Result<Vec<Option<PersistentValue>>>> + Send {
        WriteLogicalTxn::batch_get(self, keys)
    }

    fn scan(
        &mut self,
        range: &LogicalRange,
        cursor: Option<&LogicalScanCursor>,
        limits: ScanLimits,
    ) -> impl Future<Output = Result<LogicalScanPage>> + Send {
        WriteLogicalTxn::scan(self, range, cursor, limits)
    }

    fn batch_scan(
        &mut self,
        legs: &[(&LogicalRange, Option<&LogicalScanCursor>)],
        limits: ScanLimits,
    ) -> impl Future<Output = Result<Vec<LogicalScanPage>>> + Send {
        WriteLogicalTxn::batch_scan(self, legs, limits)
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
                Mutation::Put { key, .. } | Mutation::Delete { key } => key,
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
    struct RecordingWriteTxn {
        batches: Vec<Vec<Mutation>>,
    }

    impl ReadOps for RecordingWriteTxn {
        async fn get(&mut self, _key: Bytes) -> Result<Option<Bytes>> {
            Ok(None)
        }

        async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
            Ok(vec![None; keys.len()])
        }

        async fn scan(&mut self, _range: &KeyRange, _limits: ScanLimits) -> Result<ScanPage> {
            Err(Error::new(ErrorKind::Backend))
        }

        async fn batch_scan(
            &mut self,
            _ranges: &[KeyRange],
            _limits: ScanLimits,
        ) -> Result<Vec<ScanPage>> {
            Err(Error::new(ErrorKind::Backend))
        }
    }

    impl WriteTxn for RecordingWriteTxn {
        async fn get_for_update(&mut self, _key: Bytes) -> Result<Option<Bytes>> {
            Ok(None)
        }

        async fn batch_get_for_update(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
            Ok(vec![None; keys.len()])
        }

        async fn put(&mut self, key: Bytes, value: Bytes) -> Result<()> {
            self.batches.push(vec![Mutation::Put { key, value }]);
            Ok(())
        }

        async fn insert(&mut self, key: Bytes, value: Bytes) -> Result<InsertOutcome> {
            self.batches.push(vec![Mutation::Put { key, value }]);
            Ok(InsertOutcome::Inserted)
        }

        async fn delete(&mut self, key: Bytes) -> Result<()> {
            self.batches.push(vec![Mutation::Delete { key }]);
            Ok(())
        }

        async fn batch_mutate(&mut self, mutations: Vec<Mutation>) -> Result<()> {
            self.batches.push(mutations);
            Ok(())
        }

        async fn clear_range(&mut self, _range: &KeyRange) -> Result<()> {
            Ok(())
        }

        async fn commit_with(self, _start: CommitStart) -> Result<()> {
            Ok(())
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
        let mut txn = WriteLogicalTxn::bootstrap(RecordingWriteTxn::default(), limits, budget);

        // Pre-populate read_cache with one disjoint key and one overlapping key.
        txn.read_cache.insert(
            Bytes::from_static(b"0_fence"),
            ReadCacheEntry {
                value: Some(Bytes::from_static(b"keep")),
                update_protected: true,
            },
        );
        txn.read_cache.insert(
            Bytes::from_static(b"b"),
            ReadCacheEntry {
                value: Some(Bytes::from_static(b"old")),
                update_protected: true,
            },
        );

        // Unsorted or duplicate keys fail closed with InvalidArgument without mutating state.
        let unsorted = txn
            .apply_sorted_blind_puts(vec![
                (Bytes::from_static(b"b"), Bytes::from_static(b"1")),
                (Bytes::from_static(b"a"), Bytes::from_static(b"2")),
            ])
            .await;
        assert_eq!(unsorted.unwrap_err().kind(), ErrorKind::InvalidArgument);

        let dup = txn
            .apply_sorted_blind_puts(vec![
                (Bytes::from_static(b"a"), Bytes::from_static(b"1")),
                (Bytes::from_static(b"a"), Bytes::from_static(b"2")),
            ])
            .await;
        assert_eq!(dup.unwrap_err().kind(), ErrorKind::InvalidArgument);

        // Over-budget batch fails closed with LimitExceeded.
        let over_muts = txn
            .apply_sorted_blind_puts(vec![
                (Bytes::from_static(b"a"), Bytes::from_static(b"1")),
                (Bytes::from_static(b"b"), Bytes::from_static(b"2")),
                (Bytes::from_static(b"c"), Bytes::from_static(b"3")),
                (Bytes::from_static(b"d"), Bytes::from_static(b"4")),
            ])
            .await;
        assert_eq!(over_muts.unwrap_err().kind(), ErrorKind::LimitExceeded);
        assert!(txn.raw.batches.is_empty());

        // Valid sorted blind puts write directly, invalidate overlapping cache entry, and do not
        // populate read_cache with newly written blind keys.
        txn.apply_sorted_blind_puts(vec![
            (Bytes::from_static(b"a"), Bytes::from_static(b"v1")),
            (Bytes::from_static(b"b"), Bytes::from_static(b"v2")),
        ])
        .await
        .expect("sorted blind puts");

        assert_eq!(txn.raw.batches.len(), 1);
        assert_eq!(txn.raw.batches[0].len(), 2);
        assert_eq!(txn.size().mutations, 2);
        assert_eq!(txn.size().bytes, 6);
        assert!(txn.affected_bytes() > 0);
        assert!(txn.read_cache.contains_key(&Bytes::from_static(b"0_fence")));
        assert!(!txn.read_cache.contains_key(&Bytes::from_static(b"a")));
        assert!(!txn.read_cache.contains_key(&Bytes::from_static(b"b")));
    }
}
