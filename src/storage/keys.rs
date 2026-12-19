//! Namespace and ordered families for Logical Keys.
//!
//! This module owns the logical keyspace: the namespace/index scope tags, typed
//! entry-kind discriminators, raw identity and name components, and bounded ranges. It embeds canonical Tree
//! Key bytes without interpreting or re-escaping them. It defines no persistent
//! values and no backend physical prefixes; adapters prepend their own bounded
//! prefix and value codecs live in a sibling module.
//!
//! See `docs/design/storage.md` section 5 for the authoritative logical
//! keyspace byte layout, scope/kind/subkind tags, and ordering contract.
//!
//! # Fail closed
//!
//! Decoders reject an unknown scope, an unknown kind or subkind,
//! truncated or overlong components, noncanonical scalars (including `-0.0`),
//! invalid UTF-8, and trailing bytes after a terminal component. Every decode
//! failure returns [`ErrorKind::Corruption`]; encode-time rejection of invalid
//! caller input returns [`ErrorKind::InvalidArgument`].
//!
//! Decoding is zero-copy: decoded Tree Key and Record ID components borrow the
//! input key's allocation, and validation walks the canonical encoding without
//! materializing field values. Only a Record ID containing `0x00` bytes, whose
//! escaped form is not contiguous in the key, decodes into one owned buffer.

use std::fmt;
use std::ops::Bound;

use bytes::{BufMut, Bytes, BytesMut};
use xxhash_rust::xxh3::xxh3_64;

use crate::api::{
    DataType, Error, ErrorKind, IndexName, LogicalIndexId, PartitionKey, Result, TreeId,
};

#[cfg(any(test, feature = "test-support"))]
#[doc(inline)]
pub use super::tree_key::MAX_STRING_BYTES;
#[doc(inline)]
pub use super::tree_key::{MAX_TREE_KEY_BYTES, TreeKey};

use super::tree_key::take_array;
pub(crate) use super::tree_key::tree_key_hash;
pub(crate) use super::tree_key::{
    decode_escaped_terminated, push_escaped_terminated, scan_escaped_terminated,
};

/// The fixed encoded width of a [`LogicalIndexId`] in bytes.
pub const LOGICAL_INDEX_ID_BYTES: usize = 8;
/// The fixed encoded width of a [`TreeId`] in bytes.
pub const TREE_ID_BYTES: usize = 8;
/// The fixed encoded width of a [`PartitionKey`] in bytes.
pub const PARTITION_KEY_BYTES: usize = 8;

/// The maximum encoded length of a Record ID in bytes.
pub const MAX_RECORD_ID_BYTES: usize = crate::api::MAX_RECORD_ID_BYTES;
const SCOPE_NAMESPACE: u8 = 0x00;
const SCOPE_INDEX: u8 = 0x01;

const NS_INDEX_ID_ALLOCATOR: u8 = 0x00;
const NS_INDEX_NAME_DIRECTORY: u8 = 0x01;

const KIND_MANIFEST: u8 = 0x00;
pub(super) const KIND_RECORD_GROUP: u8 = 0x01;
pub(super) const KIND_LEAF_COUNTER: u8 = 0x02;
pub(super) const KIND_TREE_MANIFEST: u8 = 0x03;
pub(super) const KIND_TREE_REVERSE: u8 = 0x04;
pub(super) const KIND_PARTITION: u8 = 0x05;
const KIND_BUILD_STATE: u8 = 0x06;
const KIND_KEY_ALLOCATOR: u8 = 0x07;
const KIND_MAINTENANCE_HINT: u8 = 0x08;
const KIND_UNIT_ATTEMPT: u8 = 0x09;

/// The fixed encoded width of a Build Unit ID in bytes.
const UNIT_ID_BYTES: usize = 4;

/// Returns the logical family tag byte of an encoded index-scoped key, if present.
pub(super) fn index_key_family(key: &[u8]) -> Option<u8> {
    (key.first() == Some(&SCOPE_INDEX))
        .then(|| key.get(1 + LOGICAL_INDEX_ID_BYTES).copied())
        .flatten()
}

pub(super) const RECORD_VALUE: u8 = 0x00;
pub(super) const RECORD_LOCATION: u8 = 0x01;
pub(super) const RECORD_PAYLOAD: u8 = 0x02;

const SUB_HEADER: u8 = 0x00;
// `LeafCenter` sorts directly before `LeafEntry` so one range read returns
// a leaf's center followed by its entries.
const SUB_LEAF_CENTER: u8 = 0x01;
const SUB_LEAF_ENTRY: u8 = 0x02;
const SUB_CHILD_ENTRY: u8 = 0x03;
const SUB_CHILD_DELTA: u8 = 0x04;

/// A decoded index-scoped key used strictly by offline verification and
/// full-index audit walks over heterogeneous keyspaces.
///
/// `Debug` redacts Record ID and Tree Key components while retaining safe
/// Logical Index ID, Tree ID, and Partition Key identifiers.
#[derive(Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum VerifyKey {
    /// The Index Manifest of one Logical Index.
    Manifest(LogicalIndexId),
    /// Bulk Build claimed epoch, `map_epoch`, Shard Map binding, unit count, and `total_items`.
    BuildState(LogicalIndexId),
    /// The index-scoped monotonic `TreeId` / `PartitionKey` allocator high-water mark.
    KeyAllocator(LogicalIndexId),
    /// A Vector Record.
    Record {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The raw Record ID.
        id: Bytes,
    },
    /// A Record Location.
    Location {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The raw Record ID.
        id: Bytes,
    },
    /// An Opaque Payload.
    Payload {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The raw Record ID.
        id: Bytes,
    },
    /// A Tree Manifest directory entry (`0x03 / [tree_key]`).
    TreeManifest {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The canonical Tree Key.
        tree_key: TreeKey,
    },
    /// An immutable `TreeId -> TreeKey` reverse binding (`0x04 / [tree_id]`).
    TreeReverse {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The immutable Tree ID.
        tree_id: TreeId,
    },
    /// A partition Header.
    Header {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The owning Tree ID.
        tree_id: TreeId,
        /// The Partition Key.
        partition: PartitionKey,
    },
    /// A leaf's commutative exact entry count and cache epoch.
    LeafCounter {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The owning Tree ID.
        tree_id: TreeId,
        /// The Partition Key.
        partition: PartitionKey,
    },
    /// A leaf's immutable encoding center.
    LeafCenter {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The owning Tree ID.
        tree_id: TreeId,
        /// The Partition Key.
        partition: PartitionKey,
    },
    /// A Leaf Entry.
    LeafEntry {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The owning Tree ID.
        tree_id: TreeId,
        /// The Partition Key.
        partition: PartitionKey,
        /// The raw Record ID.
        id: Bytes,
    },
    /// A Child Entry.
    ChildEntry {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The owning Tree ID.
        tree_id: TreeId,
        /// The Partition Key.
        partition: PartitionKey,
        /// The child Partition Key.
        child: PartitionKey,
    },
    /// One internal partition membership delta at a committed epoch.
    ChildDelta {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The owning Tree ID.
        tree_id: TreeId,
        /// The owning internal Partition Key.
        partition: PartitionKey,
        /// The committed internal `cache_epoch` (`>= 1`).
        epoch: u64,
    },
    /// A lightweight persistent Structure Maintenance hint for one partition.
    MaintenanceHint {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The owning Tree ID.
        tree_id: TreeId,
        /// The Partition Key.
        partition: PartitionKey,
    },
    /// The monotonic current attempt counter of one Bulk Build Unit (`0x09 / [unit]`).
    UnitAttempt {
        /// The owning Logical Index ID.
        index: LogicalIndexId,
        /// The dense Build Unit ID within the bound Shard Map.
        unit: u32,
    },
}

impl VerifyKey {
    /// Returns the owning Logical Index ID.
    pub(crate) const fn index(&self) -> LogicalIndexId {
        match self {
            Self::Manifest(index)
            | Self::BuildState(index)
            | Self::KeyAllocator(index)
            | Self::Record { index, .. }
            | Self::Location { index, .. }
            | Self::Payload { index, .. }
            | Self::TreeManifest { index, .. }
            | Self::TreeReverse { index, .. }
            | Self::Header { index, .. }
            | Self::LeafCounter { index, .. }
            | Self::LeafCenter { index, .. }
            | Self::LeafEntry { index, .. }
            | Self::ChildEntry { index, .. }
            | Self::ChildDelta { index, .. }
            | Self::MaintenanceHint { index, .. }
            | Self::UnitAttempt { index, .. } => *index,
        }
    }

    /// Returns the embedded Tree ID for a tree-scoped key.
    pub(crate) const fn tree_id(&self) -> Option<TreeId> {
        match self {
            Self::TreeReverse { tree_id, .. }
            | Self::Header { tree_id, .. }
            | Self::LeafCounter { tree_id, .. }
            | Self::LeafCenter { tree_id, .. }
            | Self::LeafEntry { tree_id, .. }
            | Self::ChildEntry { tree_id, .. }
            | Self::ChildDelta { tree_id, .. }
            | Self::MaintenanceHint { tree_id, .. } => Some(*tree_id),
            Self::Manifest(_)
            | Self::BuildState(_)
            | Self::KeyAllocator(_)
            | Self::Record { .. }
            | Self::Location { .. }
            | Self::Payload { .. }
            | Self::TreeManifest { .. }
            | Self::UnitAttempt { .. } => None,
        }
    }
}

impl fmt::Debug for VerifyKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Manifest(index) => formatter.debug_tuple("Manifest").field(index).finish(),
            Self::BuildState(index) => formatter.debug_tuple("BuildState").field(index).finish(),
            Self::KeyAllocator(index) => {
                formatter.debug_tuple("KeyAllocator").field(index).finish()
            }
            Self::Record { index, .. } => formatter
                .debug_struct("Record")
                .field("index", index)
                .field("id", &"[REDACTED]")
                .finish(),
            Self::Location { index, .. } => formatter
                .debug_struct("Location")
                .field("index", index)
                .field("id", &"[REDACTED]")
                .finish(),
            Self::Payload { index, .. } => formatter
                .debug_struct("Payload")
                .field("index", index)
                .field("id", &"[REDACTED]")
                .finish(),
            Self::TreeManifest { index, .. } => formatter
                .debug_struct("TreeManifest")
                .field("index", index)
                .field("tree_key", &"[REDACTED]")
                .finish(),
            Self::TreeReverse { index, tree_id } => formatter
                .debug_struct("TreeReverse")
                .field("index", index)
                .field("tree_id", tree_id)
                .finish(),
            Self::Header {
                index,
                tree_id,
                partition,
            } => formatter
                .debug_struct("Header")
                .field("index", index)
                .field("tree_id", tree_id)
                .field("partition", partition)
                .finish(),
            Self::LeafCounter {
                index,
                tree_id,
                partition,
            } => formatter
                .debug_struct("LeafCounter")
                .field("index", index)
                .field("tree_id", tree_id)
                .field("partition", partition)
                .finish(),
            Self::LeafCenter {
                index,
                tree_id,
                partition,
            } => formatter
                .debug_struct("LeafCenter")
                .field("index", index)
                .field("tree_id", tree_id)
                .field("partition", partition)
                .finish(),
            Self::LeafEntry {
                index,
                tree_id,
                partition,
                ..
            } => formatter
                .debug_struct("LeafEntry")
                .field("index", index)
                .field("tree_id", tree_id)
                .field("partition", partition)
                .field("id", &"[REDACTED]")
                .finish(),
            Self::ChildEntry {
                index,
                tree_id,
                partition,
                child,
            } => formatter
                .debug_struct("ChildEntry")
                .field("index", index)
                .field("tree_id", tree_id)
                .field("partition", partition)
                .field("child", child)
                .finish(),
            Self::ChildDelta {
                index,
                tree_id,
                partition,
                epoch,
            } => formatter
                .debug_struct("ChildDelta")
                .field("index", index)
                .field("tree_id", tree_id)
                .field("partition", partition)
                .field("epoch", epoch)
                .finish(),
            Self::MaintenanceHint {
                index,
                tree_id,
                partition,
            } => formatter
                .debug_struct("MaintenanceHint")
                .field("index", index)
                .field("tree_id", tree_id)
                .field("partition", partition)
                .finish(),
            Self::UnitAttempt { index, unit } => formatter
                .debug_struct("UnitAttempt")
                .field("index", index)
                .field("unit", unit)
                .finish(),
        }
    }
}

/// A half-open `[start, end)` byte range over the logical keyspace.
///
/// `start` is inclusive and `end` is exclusive. `Debug` is redacted because a
/// range may embed Tree Key and Record ID bytes.
#[derive(Clone, Eq, PartialEq)]
pub struct KeyRange {
    start: Vec<u8>,
    end: Vec<u8>,
}

impl KeyRange {
    /// Constructs a half-open `[start, end)` range from explicit byte bounds.
    ///
    /// A range whose `start` is not less than `end` is empty and yields no
    /// keys. This is the generic constructor used for scan pagination; the
    /// codec range helpers below build their exact prefix ends themselves.
    #[must_use]
    pub fn new(start: Vec<u8>, end: Vec<u8>) -> Self {
        Self { start, end }
    }

    /// Selects every key under one encoded KTANN prefix. Its scope tag
    /// guarantees the prefix has a finite exclusive end.
    fn for_prefix(start: Vec<u8>) -> Self {
        let end = successor(&start);
        Self { start, end }
    }

    /// The inclusive start bound.
    #[must_use]
    pub fn start(&self) -> &[u8] {
        &self.start
    }

    /// The exclusive end bound.
    #[must_use]
    pub fn end(&self) -> &[u8] {
        &self.end
    }

    /// Returns `true` when this half-open range contains no keys (`start >= end`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Returns `true` when `key` lies within `[start, end)`.
    #[must_use]
    pub fn contains(&self, key: &[u8]) -> bool {
        self.start.as_slice() <= key && key < self.end.as_slice()
    }
}

impl fmt::Debug for KeyRange {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KeyRange")
            .field("start", &"[REDACTED]")
            .field("end", &"[REDACTED]")
            .finish()
    }
}

/// The smallest byte string strictly greater than every string with `prefix`.
///
/// Returns an empty slice only when `prefix` is all `0xFF`; no logical key
/// prefix is, because every key begins with a `0x00` or `0x01` scope tag.
pub(crate) fn successor(prefix: &[u8]) -> Vec<u8> {
    successor_in_place(prefix.to_vec())
}

/// Computes the prefix successor in place, reusing the caller's allocation.
fn successor_in_place(mut bytes: Vec<u8>) -> Vec<u8> {
    while let Some(last) = bytes.last_mut() {
        if *last == 0xFF {
            bytes.pop();
        } else {
            *last += 1;
            return bytes;
        }
    }
    Vec::new()
}

/// Rejects an invalid Record ID on the encode path.
fn check_record_id(id: &[u8]) -> Result<()> {
    if id.is_empty() || id.len() > MAX_RECORD_ID_BYTES {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

/// Validates and shares the terminal Record ID starting at `offset` in `key`.
fn slice_terminal_record_id(key: &Bytes, offset: usize) -> Result<Bytes> {
    let id = key.get(offset..).ok_or_else(Error::corruption)?;
    if id.is_empty() || id.len() > MAX_RECORD_ID_BYTES {
        return Err(Error::corruption());
    }
    Ok(key.slice(offset..))
}

/// Decodes a nonzero big-endian [`TreeId`] from the start of `bytes`.
fn decode_tree_id(bytes: &[u8]) -> Result<TreeId> {
    TreeId::new(u64::from_be_bytes(take_array::<8>(bytes)?)).map_err(|_| Error::corruption())
}

/// Decodes a nonzero big-endian [`PartitionKey`] from the start of `bytes`.
fn decode_partition_key_id(bytes: &[u8]) -> Result<PartitionKey> {
    PartitionKey::new(u64::from_be_bytes(take_array::<8>(bytes)?)).map_err(|_| Error::corruption())
}

/// Returns `true` when `key` begins with the exact `[SCOPE_INDEX][index]` prefix.
pub(super) fn is_index_key(index: LogicalIndexId, key: &[u8]) -> bool {
    key.len() > INDEX_PREFIX_BYTES
        && key[0] == SCOPE_INDEX
        && key[1..INDEX_PREFIX_BYTES] == index.get().to_be_bytes()
}

/// Returns `true` when `key` is a valid bootstrap-scope key (namespace scope or
/// index-scoped `Manifest`, `BuildState`, `KeyAllocator`, or `UnitAttempt`).
pub(super) fn is_bootstrap_key(key: &[u8]) -> bool {
    match key.first() {
        Some(&SCOPE_NAMESPACE) => match key.get(1) {
            Some(&NS_INDEX_ID_ALLOCATOR) => key.len() == 2,
            Some(&NS_INDEX_NAME_DIRECTORY) => key.len() > 2,
            _ => false,
        },
        Some(&SCOPE_INDEX) => matches!(
            key.get(INDEX_PREFIX_BYTES),
            Some(&(KIND_MANIFEST | KIND_BUILD_STATE | KIND_KEY_ALLOCATOR | KIND_UNIT_ATTEMPT))
        ),
        _ => false,
    }
}

/// Returns `true` when `key` is an `IndexNameDirectory` key (`0x00 / 0x01 / ...`).
pub(super) fn is_name_directory_key(key: &[u8]) -> bool {
    key.len() > 2 && key[0] == SCOPE_NAMESPACE && key[1] == NS_INDEX_NAME_DIRECTORY
}

/// Returns `true` when every key in `[range.start(), range.end())` falls inside
/// `index_range(index)`.
pub(super) fn range_in_index(index: LogicalIndexId, range: &KeyRange) -> bool {
    let bounds = index_range(index);
    range.start() >= bounds.start() && range.end() <= bounds.end()
}

/// Extracts the embedded `TreeId` from a tree-scoped index key, if present.
pub(super) fn key_tree_id(key: &[u8]) -> Option<TreeId> {
    if key.first() != Some(&SCOPE_INDEX) {
        return None;
    }
    let kind = *key.get(INDEX_PREFIX_BYTES)?;
    let offset = match kind {
        KIND_LEAF_COUNTER | KIND_TREE_REVERSE | KIND_PARTITION => INDEX_PREFIX_BYTES + 1,
        KIND_MAINTENANCE_HINT => INDEX_PREFIX_BYTES + 1 + 2,
        _ => return None,
    };
    let slice = key.get(offset..offset + TREE_ID_BYTES)?;
    TreeId::new(u64::from_be_bytes(slice.try_into().ok()?)).ok()
}

/// Returns the encoded `TreeKey` suffix of a `TreeManifest` key, if `key` is one.
pub(super) fn key_tree_manifest_bytes(key: &[u8]) -> Option<&[u8]> {
    (key.first() == Some(&SCOPE_INDEX) && key.get(INDEX_PREFIX_BYTES) == Some(&KIND_TREE_MANIFEST))
        .then(|| &key[INDEX_PREFIX_BYTES + 1..])
}

const INDEX_PREFIX_BYTES: usize = 1 + LOGICAL_INDEX_ID_BYTES;

/// Builds the common `[ index scope ][ index id ]` key prefix with upfront
/// capacity for `extra` trailing bytes so callers encode in one allocation.
fn index_prefix_with_extra(index: LogicalIndexId, extra: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(INDEX_PREFIX_BYTES + extra);
    bytes.push(SCOPE_INDEX);
    bytes.extend_from_slice(&index.get().to_be_bytes());
    bytes
}

/// Builds the common `[ index scope ][ index id ]` key prefix.
fn index_prefix(index: LogicalIndexId) -> Vec<u8> {
    index_prefix_with_extra(index, 0)
}

/// Builds the common `[ index prefix ][ partition ][ tree id ][ partition key ]`
/// prefix shared by every partition-local key with upfront capacity for `extra`
/// trailing bytes.
fn partition_prefix_with_extra(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    extra: usize,
) -> Vec<u8> {
    let mut bytes = index_prefix_with_extra(index, 1 + TREE_ID_BYTES + PARTITION_KEY_BYTES + extra);
    bytes.push(KIND_PARTITION);
    bytes.extend_from_slice(&tree_id.get().to_be_bytes());
    bytes.extend_from_slice(&partition.get().to_be_bytes());
    bytes
}

/// Builds one terminal partition metadata key with a single subkind byte.
fn partition_subkind_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    subkind: u8,
) -> Vec<u8> {
    let mut bytes = partition_prefix_with_extra(index, tree_id, partition, 1);
    bytes.push(subkind);
    bytes
}

/// The single Logical Index ID allocator key.
#[must_use]
pub fn index_id_allocator_key() -> Vec<u8> {
    vec![SCOPE_NAMESPACE, NS_INDEX_ID_ALLOCATOR]
}

/// The Index Name directory key for `name`.
#[must_use]
pub fn name_directory_key(name: &IndexName) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(2 + name.as_str().len());
    bytes.push(SCOPE_NAMESPACE);
    bytes.push(NS_INDEX_NAME_DIRECTORY);
    bytes.extend_from_slice(name.as_str().as_bytes());
    bytes
}

/// The Index Manifest key for `index`.
#[must_use]
pub fn manifest_key(index: LogicalIndexId) -> Vec<u8> {
    let mut bytes = index_prefix_with_extra(index, 1);
    bytes.push(KIND_MANIFEST);
    bytes
}

/// The unified Bulk Build state key for `index`.
#[must_use]
pub fn build_state_key(index: LogicalIndexId) -> Vec<u8> {
    let mut bytes = index_prefix_with_extra(index, 1);
    bytes.push(KIND_BUILD_STATE);
    bytes
}

/// The index-scoped monotonic `TreeId` / `PartitionKey` allocator key for `index`.
#[must_use]
pub fn key_allocator_key(index: LogicalIndexId) -> Vec<u8> {
    let mut bytes = index_prefix_with_extra(index, 1);
    bytes.push(KIND_KEY_ALLOCATOR);
    bytes
}

/// The exact encoded length of every `UnitAttempt` key (`14` bytes).
pub(crate) const UNIT_ATTEMPT_KEY_LEN: usize = INDEX_PREFIX_BYTES + 1 + UNIT_ID_BYTES;

/// The per-unit Bulk Build attempt key `[ index prefix ][ 0x09 ][ unit: u32 BE ]`.
#[must_use]
pub fn unit_attempt_key(index: LogicalIndexId, unit: u32) -> Vec<u8> {
    let mut bytes = index_prefix_with_extra(index, UNIT_ATTEMPT_KEY_LEN - INDEX_PREFIX_BYTES);
    bytes.push(KIND_UNIT_ATTEMPT);
    bytes.extend_from_slice(&unit.to_be_bytes());
    bytes
}

/// The contiguous range of every `UnitAttempt` (`0x09`) key owned by `index`.
#[must_use]
pub(crate) fn unit_attempts_range(index: LogicalIndexId) -> KeyRange {
    KeyRange::for_prefix(index_family_prefix(index, KIND_UNIT_ATTEMPT))
}

/// Contiguous serving-data range (`RecordGroup`, `LeafCounter`, `TreeManifest`,
/// `TreeReverse`, and `Partition` keys `[0x01..0x06)`) owned by `index`,
/// excluding `Manifest` (`0x00`), `BuildState` (`0x06`), and `UnitAttempt` (`0x09`).
#[must_use]
pub(crate) fn serving_data_range(index: LogicalIndexId) -> KeyRange {
    KeyRange::new(
        index_family_prefix(index, KIND_RECORD_GROUP),
        index_family_prefix(index, KIND_BUILD_STATE),
    )
}

/// The Vector Record key for `id` in `index`.
pub fn record_key(index: LogicalIndexId, id: &Bytes) -> Result<Vec<u8>> {
    record_group_key(index, id, RECORD_VALUE)
}

/// Encodes a batch of Vector Record keys into one contiguous `BytesMut` slab,
/// returning one zero-copy `Bytes` slice per input ID in input order.
pub(crate) fn encode_record_keys<I>(index: LogicalIndexId, ids: I) -> Result<Vec<Bytes>>
where
    I: ExactSizeIterator + Clone,
    I::Item: AsRef<[u8]>,
{
    encode_record_subkinds_slab(index, ids, &[RECORD_VALUE])
}

/// Encodes every requested Record Group subkind key (`Record`, `Location`, and
/// optionally `Payload`) for `ids` into one contiguous `BytesMut` slab.
pub(crate) fn encode_record_group_keys_slab(
    index: LogicalIndexId,
    ids: &[Bytes],
    include_payload: bool,
) -> Result<Vec<Bytes>> {
    let subkinds: &[u8] = if include_payload {
        &[RECORD_VALUE, RECORD_LOCATION, RECORD_PAYLOAD]
    } else {
        &[RECORD_VALUE, RECORD_LOCATION]
    };
    encode_record_subkinds_slab(index, ids.iter(), subkinds)
}

fn encode_record_subkinds_slab<I>(
    index: LogicalIndexId,
    ids: I,
    subkinds: &[u8],
) -> Result<Vec<Bytes>>
where
    I: ExactSizeIterator + Clone,
    I::Item: AsRef<[u8]>,
{
    let count = ids
        .len()
        .checked_mul(subkinds.len())
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let mut encoded = Vec::new();
    encoded
        .try_reserve_exact(count)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    if count == 0 {
        return Ok(encoded);
    }
    let mut slab_bytes = 0_usize;
    for id in ids.clone() {
        let id = id.as_ref();
        check_record_id(id)?;
        let zeros = id.iter().filter(|&&byte| byte == 0x00).count();
        let key_len = INDEX_PREFIX_BYTES + 1 + id.len() + zeros + 2 + 1;
        let group_bytes = key_len
            .checked_mul(subkinds.len())
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        slab_bytes = slab_bytes
            .checked_add(group_bytes)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    }
    let mut slab = BytesMut::with_capacity(slab_bytes);
    let mut prefix = [0_u8; INDEX_PREFIX_BYTES + 1];
    prefix[0] = SCOPE_INDEX;
    prefix[1..1 + LOGICAL_INDEX_ID_BYTES].copy_from_slice(&index.get().to_be_bytes());
    prefix[INDEX_PREFIX_BYTES] = KIND_RECORD_GROUP;
    for id in ids {
        let id = id.as_ref();
        for &subkind in subkinds {
            slab.extend_from_slice(&prefix);
            push_escaped_terminated(&mut slab, id);
            slab.put_u8(subkind);
            encoded.push(slab.split().freeze());
        }
    }
    Ok(encoded)
}

/// The Record Location key for `id` in `index`.
pub fn location_key(index: LogicalIndexId, id: &Bytes) -> Result<Vec<u8>> {
    record_group_key(index, id, RECORD_LOCATION)
}

/// The Opaque Payload key for `id` in `index`.
pub fn payload_key(index: LogicalIndexId, id: &Bytes) -> Result<Vec<u8>> {
    record_group_key(index, id, RECORD_PAYLOAD)
}

fn record_group_key(index: LogicalIndexId, id: &Bytes, subkind: u8) -> Result<Vec<u8>> {
    check_record_id(id)?;
    let zeros = id.iter().filter(|&&byte| byte == 0x00).count();
    // Record-group kind, tuple-escaped Record ID (`id.len() + zeros + 2`), and subkind.
    let mut bytes = index_prefix_with_extra(index, 1 + id.len() + zeros + 2 + 1);
    bytes.push(KIND_RECORD_GROUP);
    push_escaped_terminated(&mut bytes, id);
    bytes.push(subkind);
    Ok(bytes)
}

/// The exact encoded length of `TreeManifest` for `tree_key`.
#[must_use]
pub(crate) fn tree_manifest_key_len(tree_key: &TreeKey) -> usize {
    INDEX_PREFIX_BYTES + 1 + tree_key.as_bytes().len()
}

/// The Tree Manifest directory key for `tree_key` in `index`.
#[must_use]
pub fn tree_manifest_key(index: LogicalIndexId, tree_key: &TreeKey) -> Vec<u8> {
    let tree_key_bytes = tree_key.as_bytes();
    let mut bytes = index_prefix_with_extra(index, 1 + tree_key_bytes.len());
    bytes.push(KIND_TREE_MANIFEST);
    bytes.extend_from_slice(tree_key_bytes);
    bytes
}

/// The exact encoded length of every `TreeReverse` key (`18` bytes).
pub(crate) const TREE_REVERSE_KEY_LEN: usize = INDEX_PREFIX_BYTES + 1 + TREE_ID_BYTES;

/// The immutable reverse binding key `[ index prefix ][ 0x04 ][ tree_id ]`,
/// sorting directly after `TreeManifest` (`0x03`) and before `Partition` (`0x05`).
#[must_use]
pub fn tree_reverse_key(index: LogicalIndexId, tree_id: TreeId) -> Vec<u8> {
    let mut bytes = index_prefix_with_extra(index, TREE_REVERSE_KEY_LEN - INDEX_PREFIX_BYTES);
    bytes.push(KIND_TREE_REVERSE);
    bytes.extend_from_slice(&tree_id.get().to_be_bytes());
    bytes
}

/// The partition Header key.
#[must_use]
pub fn header_key(index: LogicalIndexId, tree_id: TreeId, partition: PartitionKey) -> Vec<u8> {
    partition_subkind_key(index, tree_id, partition, SUB_HEADER)
}

/// The exact encoded length of every `LeafCounter` key (`26` bytes).
pub(crate) const LEAF_COUNTER_KEY_LEN: usize =
    INDEX_PREFIX_BYTES + 1 + TREE_ID_BYTES + PARTITION_KEY_BYTES;

/// The exact encoded length of every partition-body metadata key (`Header` / `LeafCenter`, `27` bytes).
pub(crate) const PARTITION_METADATA_KEY_LEN: usize = LEAF_COUNTER_KEY_LEN + 1;

/// The exact encoded length of every `ChildEntry` or `ChildDelta` key (`35` bytes).
pub(crate) const PARTITION_CHILD_KEY_LEN: usize = PARTITION_METADATA_KEY_LEN + PARTITION_KEY_BYTES;

/// The exact encoded length of every `MaintenanceHint` key (`28` bytes).
pub(crate) const MAINTENANCE_HINT_KEY_LEN: usize =
    INDEX_PREFIX_BYTES + 1 + 2 + TREE_ID_BYTES + PARTITION_KEY_BYTES;

/// The worst-case encoded length of a `RecordGroup` key (`RecordLocation` / `VectorRecord` /
/// `OpaquePayload`) when every Record ID byte is `0x00` and requires escaping.
pub(crate) const MAX_RECORD_GROUP_KEY_LEN: usize =
    INDEX_PREFIX_BYTES + 1 + 2 * MAX_RECORD_ID_BYTES + 2 + 1;

/// The worst-case encoded length of a `LeafEntry` key (`27 + MAX_RECORD_ID_BYTES`).
pub(crate) const MAX_LEAF_ENTRY_KEY_LEN: usize = PARTITION_METADATA_KEY_LEN + MAX_RECORD_ID_BYTES;

/// The leaf counter key `[ index prefix ][ 0x02 ][ tree id ][ partition key ]`.
#[must_use]
pub fn leaf_counter_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Vec<u8> {
    let mut bytes = index_prefix_with_extra(index, LEAF_COUNTER_KEY_LEN - INDEX_PREFIX_BYTES);
    push_leaf_counter_suffix(&mut bytes, tree_id, partition);
    bytes
}

/// Appends the `LeafCounter` kind, Tree ID, and Partition Key after an index prefix.
fn push_leaf_counter_suffix(bytes: &mut impl BufMut, tree_id: TreeId, partition: PartitionKey) {
    bytes.put_u8(KIND_LEAF_COUNTER);
    bytes.put_slice(&tree_id.get().to_be_bytes());
    bytes.put_slice(&partition.get().to_be_bytes());
}

/// The contiguous range of every `LeafCounter` in one index, ordered by
/// `(tree id, partition key)` exactly like the partition bodies.
#[must_use]
pub fn leaf_counter_range(index: LogicalIndexId) -> KeyRange {
    let mut start = index_prefix_with_extra(index, 1);
    start.push(KIND_LEAF_COUNTER);
    KeyRange::for_prefix(start)
}

/// The contiguous range of every `LeafCounter` belonging to one tree.
pub(crate) fn tree_leaf_counter_range(index: LogicalIndexId, tree_id: TreeId) -> KeyRange {
    let mut start = index_prefix_with_extra(index, 1 + TREE_ID_BYTES);
    start.push(KIND_LEAF_COUNTER);
    start.extend_from_slice(&tree_id.get().to_be_bytes());
    KeyRange::for_prefix(start)
}

/// Whether the scanned `LeafCounter` key `counter` belongs at or before the
/// index-owned key `key` in a merged `(tree id, partition key)` walk of the
/// partition bodies.
///
/// Partition keys (`0x05`) embed `[ tree id ][ partition key ]` right after
/// their kind byte, so a counter precedes or shares the owner of a partition
/// key exactly when its suffix is byte-wise `<=` the partition key's suffix.
/// Keys sorting before the partition family (including `TreeReverse` at `0x04`)
/// never follow a counter; keys after it follow every one.
pub(crate) fn leaf_counter_precedes(counter: &[u8], key: &[u8]) -> bool {
    let Some(&kind) = key.get(INDEX_PREFIX_BYTES) else {
        // A bare 9-byte `index_prefix` key lacks a kind byte and sorts before
        // `0x00` (`Manifest`), strictly before `KIND_PARTITION`.
        return false;
    };
    let Some(counter_suffix) = counter.get(INDEX_PREFIX_BYTES + 1..) else {
        return kind >= KIND_PARTITION;
    };
    match kind.cmp(&KIND_PARTITION) {
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Equal => counter_suffix <= &key[INDEX_PREFIX_BYTES + 1..],
    }
}

/// Whether the scanned `TreeReverse` (`0x04`) key `reverse` belongs at or
/// before `key` when merging `TreeReverse` ahead of `LeafCounter` (`0x02`) and
/// `Partition` (`0x05`) keys by `TreeId`.
///
/// Both `LeafCounter` and `Partition` embed `[ tree id ]` directly after their
/// kind byte, so a `TreeReverse` key precedes every key of its own tree and all
/// later trees exactly when its suffix is byte-wise `<=` the target key's
/// suffix. Keys sorting before `Partition` other than `LeafCounter` (`0x00`,
/// `0x01`, `0x03`, `0x04`, or a bare `index_prefix` missing a kind byte) never
/// follow a merged `TreeReverse`; keys after `Partition` (`0x06..`) follow
/// every remaining `TreeReverse`.
pub(crate) fn tree_reverse_precedes(reverse: &[u8], key: &[u8]) -> bool {
    let Some(&kind) = key.get(INDEX_PREFIX_BYTES) else {
        return false;
    };
    let Some(reverse_suffix) = reverse.get(INDEX_PREFIX_BYTES + 1..) else {
        return matches!(kind, KIND_LEAF_COUNTER) || kind >= KIND_PARTITION;
    };
    match kind {
        KIND_LEAF_COUNTER | KIND_PARTITION => reverse_suffix <= &key[INDEX_PREFIX_BYTES + 1..],
        k if k < KIND_PARTITION => false,
        _ => true,
    }
}

/// Returns `true` when `key` has reached or passed the `Partition` (`0x05`)
/// family, so merged partition cursors (`LeafCounter` / `TreeReverse`) should
/// start advancing rather than buffering pages during earlier families.
pub(crate) fn key_reaches_partition(key: &[u8]) -> bool {
    key.get(INDEX_PREFIX_BYTES)
        .is_some_and(|&kind| kind >= KIND_PARTITION)
}

/// Terminal subkind of a partition metadata key read via zero-wrapper raw reads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PartitionMetaKind {
    Header,
    LeafCounter,
}

impl PartitionMetaKind {
    /// The partition-body subkind byte, or `None` for the separate
    /// `LeafCounter` family.
    const fn subkind_byte(self) -> Option<u8> {
        match self {
            Self::Header => Some(SUB_HEADER),
            Self::LeafCounter => None,
        }
    }
}

/// Fixed-size partition metadata key specification for zero-wrapper raw reads.
#[derive(Clone, Copy)]
pub(crate) struct PartitionMetaKey {
    pub(crate) tree_id: TreeId,
    pub(crate) partition: PartitionKey,
    pub(crate) kind: PartitionMetaKind,
}

impl PartitionMetaKey {
    /// This key's exact encoded length.
    pub(crate) const fn encoded_len(self) -> usize {
        match self.kind.subkind_byte() {
            Some(_) => PARTITION_METADATA_KEY_LEN,
            None => LEAF_COUNTER_KEY_LEN,
        }
    }
}

/// Packs `meta_keys` into one contiguous `BytesMut` slab and splits out zero-copy
/// `Bytes` keys in input order without per-key heap allocations.
pub(crate) fn encode_partition_meta_keys_slab(
    index: LogicalIndexId,
    meta_keys: &[PartitionMetaKey],
    slab_bytes: usize,
) -> Result<Vec<Bytes>> {
    let mut encoded = Vec::new();
    encoded
        .try_reserve_exact(meta_keys.len())
        .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    let mut slab = BytesMut::with_capacity(slab_bytes);
    let mut prefix = [0_u8; INDEX_PREFIX_BYTES];
    prefix[0] = SCOPE_INDEX;
    prefix[1..].copy_from_slice(&index.get().to_be_bytes());
    for &meta in meta_keys {
        slab.extend_from_slice(&prefix);
        match meta.kind.subkind_byte() {
            Some(subkind) => {
                slab.put_u8(KIND_PARTITION);
                slab.extend_from_slice(&meta.tree_id.get().to_be_bytes());
                slab.extend_from_slice(&meta.partition.get().to_be_bytes());
                slab.put_u8(subkind);
            }
            None => push_leaf_counter_suffix(&mut slab, meta.tree_id, meta.partition),
        }
    }
    let mut frozen = slab.freeze();
    for &meta in meta_keys {
        encoded.push(frozen.split_to(meta.encoded_len()));
    }
    Ok(encoded)
}

/// Validates one raw `ChildEntry` key against its `SUB_CHILD_ENTRY` prefix and
/// returns the child [`PartitionKey`].
pub fn parse_raw_child_key(prefix: &[u8], raw_key: &[u8]) -> Result<PartitionKey> {
    let suffix = raw_key.strip_prefix(prefix).ok_or_else(Error::corruption)?;
    let bytes: [u8; 8] = suffix.try_into().map_err(|_| Error::corruption())?;
    PartitionKey::new(u64::from_be_bytes(bytes)).map_err(|_| Error::corruption())
}

/// Validates one raw `ChildDelta` key against its `SUB_CHILD_DELTA` prefix and
/// returns the nonzero big-endian `u64` epoch.
pub fn parse_raw_child_delta_key(prefix: &[u8], raw_key: &[u8]) -> Result<u64> {
    child_delta_epoch(raw_key.strip_prefix(prefix).ok_or_else(Error::corruption)?)
}

/// Validates one raw `LeafEntry` key against its `SUB_LEAF_ENTRY` prefix and
/// returns the zero-copy terminal Record ID.
pub fn parse_raw_leaf_entry_id(prefix: &[u8], raw_key: &Bytes) -> Result<Bytes> {
    if !raw_key.starts_with(prefix) {
        return Err(Error::corruption());
    }
    slice_terminal_record_id(raw_key, prefix.len())
}

/// Validates one raw `TreeManifest` key for `index` and returns its zero-copy
/// canonical [`TreeKey`].
pub fn parse_tree_manifest_key(
    index: LogicalIndexId,
    types: &[DataType],
    raw_key: &Bytes,
) -> Result<TreeKey> {
    if !is_index_key(index, raw_key) || raw_key[INDEX_PREFIX_BYTES] != KIND_TREE_MANIFEST {
        return Err(Error::corruption());
    }
    TreeKey::from_encoded(types, raw_key.slice(INDEX_PREFIX_BYTES + 1..))
}

/// Validates one raw `TreeReverse` key for `index` and returns its [`TreeId`].
pub fn parse_tree_reverse_key(index: LogicalIndexId, raw_key: &[u8]) -> Result<TreeId> {
    if !is_index_key(index, raw_key)
        || raw_key[INDEX_PREFIX_BYTES] != KIND_TREE_REVERSE
        || raw_key.len() != TREE_REVERSE_KEY_LEN
    {
        return Err(Error::corruption());
    }
    decode_tree_id(&raw_key[INDEX_PREFIX_BYTES + 1..])
}

/// Validates one raw `MaintenanceHint` key for `index`, enforcing hash-bucket
/// agreement, and returns `(TreeId, PartitionKey)`.
pub fn parse_maintenance_hint_key(
    index: LogicalIndexId,
    raw_key: &[u8],
) -> Result<(TreeId, PartitionKey)> {
    if !is_index_key(index, raw_key)
        || raw_key[INDEX_PREFIX_BYTES] != KIND_MAINTENANCE_HINT
        || raw_key.len() != MAINTENANCE_HINT_KEY_LEN
    {
        return Err(Error::corruption());
    }
    let tail = &raw_key[INDEX_PREFIX_BYTES + 1..];
    let bucket = u16::from_be_bytes(take_array::<2>(tail)?);
    let tree_id = decode_tree_id(&tail[2..])?;
    let partition = decode_partition_key_id(&tail[2 + TREE_ID_BYTES..])?;
    if bucket != maintenance_hint_bucket(tree_id, partition) {
        return Err(Error::corruption());
    }
    Ok((tree_id, partition))
}

/// Validates one raw `UnitAttempt` key for `index` and returns its `unit` ID.
pub fn parse_unit_attempt_key(index: LogicalIndexId, raw_key: &[u8]) -> Result<u32> {
    if !is_index_key(index, raw_key)
        || raw_key[INDEX_PREFIX_BYTES] != KIND_UNIT_ATTEMPT
        || raw_key.len() != UNIT_ATTEMPT_KEY_LEN
    {
        return Err(Error::corruption());
    }
    Ok(u32::from_be_bytes(take_array::<4>(
        &raw_key[INDEX_PREFIX_BYTES + 1..],
    )?))
}

/// Decodes a `ChildDelta` key terminal: exactly one nonzero big-endian `u64` epoch.
fn child_delta_epoch(terminal: &[u8]) -> Result<u64> {
    let bytes: [u8; 8] = terminal.try_into().map_err(|_| Error::corruption())?;
    match u64::from_be_bytes(bytes) {
        0 => Err(Error::corruption()),
        epoch => Ok(epoch),
    }
}

/// Returns the exact `SUB_CHILD_DELTA` prefix bytes for raw `ChildDelta` scans.
#[must_use]
pub(crate) fn child_delta_prefix(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Vec<u8> {
    // Reserve the epoch terminal so `child_delta_key` extends without reallocating.
    let mut bytes = partition_prefix_with_extra(index, tree_id, partition, 1 + 8);
    bytes.push(SUB_CHILD_DELTA);
    bytes
}

/// A leaf's encoding-center key.
#[must_use]
pub fn leaf_center_key(index: LogicalIndexId, tree_id: TreeId, partition: PartitionKey) -> Vec<u8> {
    partition_subkind_key(index, tree_id, partition, SUB_LEAF_CENTER)
}

/// The Leaf Entry key for `id` in `partition`.
pub fn leaf_entry_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    id: &Bytes,
) -> Result<Vec<u8>> {
    check_record_id(id)?;
    let mut bytes = partition_prefix_with_extra(index, tree_id, partition, 1 + id.len());
    bytes.push(SUB_LEAF_ENTRY);
    bytes.extend_from_slice(id);
    Ok(bytes)
}

/// The Child Entry key for child partition `child` in `partition`.
#[must_use]
pub fn child_entry_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    child: PartitionKey,
) -> Vec<u8> {
    let mut bytes = partition_prefix_with_extra(index, tree_id, partition, 1 + PARTITION_KEY_BYTES);
    bytes.push(SUB_CHILD_ENTRY);
    bytes.extend_from_slice(&child.get().to_be_bytes());
    bytes
}

/// One internal partition's membership delta key at `epoch` (`>= 1`).
#[must_use]
pub fn child_delta_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    epoch: u64,
) -> Vec<u8> {
    let mut bytes = child_delta_prefix(index, tree_id, partition);
    bytes.extend_from_slice(&epoch.to_be_bytes());
    bytes
}

/// Range containing every persisted `ChildDelta` key for one internal partition.
#[must_use]
fn child_delta_range(index: LogicalIndexId, tree_id: TreeId, partition: PartitionKey) -> KeyRange {
    partition_subkind_range(index, tree_id, partition, SUB_CHILD_DELTA)
}

/// Half-open byte range covering inclusive `ChildDelta` epochs
/// `from_epoch..=to_epoch` for one internal partition.
///
/// Returns `None` when `from_epoch == 0` or `from_epoch > to_epoch`.
#[must_use]
pub(crate) fn child_delta_epoch_range(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    from_epoch: u64,
    to_epoch: u64,
) -> Option<KeyRange> {
    if from_epoch == 0 || from_epoch > to_epoch {
        return None;
    }
    let start = child_delta_key(index, tree_id, partition, from_epoch);
    let end = match to_epoch.checked_add(1) {
        Some(next) => child_delta_key(index, tree_id, partition, next),
        None => child_delta_range(index, tree_id, partition).end,
    };
    Some(KeyRange::new(start, end))
}

/// Computes the deterministic `u16` hash-sharding bucket for a `MaintenanceHint`
/// key (`xxh3_64(tree_id_be || partition_be) as u16`).
#[must_use]
pub fn maintenance_hint_bucket(tree_id: TreeId, partition: PartitionKey) -> u16 {
    let mut buf = [0_u8; TREE_ID_BYTES + PARTITION_KEY_BYTES];
    buf[..TREE_ID_BYTES].copy_from_slice(&tree_id.get().to_be_bytes());
    buf[TREE_ID_BYTES..].copy_from_slice(&partition.get().to_be_bytes());
    xxh3_64(&buf) as u16
}

/// The persistent Structure Maintenance hint key for `partition` in `tree_id`.
#[must_use]
pub fn maintenance_hint_key(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Vec<u8> {
    let bucket = maintenance_hint_bucket(tree_id, partition);
    let mut bytes = index_prefix_with_extra(index, MAINTENANCE_HINT_KEY_LEN - INDEX_PREFIX_BYTES);
    bytes.push(KIND_MAINTENANCE_HINT);
    bytes.extend_from_slice(&bucket.to_be_bytes());
    bytes.extend_from_slice(&tree_id.get().to_be_bytes());
    bytes.extend_from_slice(&partition.get().to_be_bytes());
    bytes
}

/// The exact encoded length of the `Manifest(index)` key.
pub(crate) const MANIFEST_KEY_LEN: usize = INDEX_PREFIX_BYTES + 1;

/// Returns the exact encoded length of `Location { index, id }` without
/// allocating the key.
pub(crate) fn location_key_len(id: &[u8]) -> usize {
    let zeros = id.iter().filter(|&&byte| byte == 0x00).count();
    // Record-group kind, tuple-escaped Record ID, and subkind.
    INDEX_PREFIX_BYTES + 1 + id.len() + zeros + 2 + 1
}

/// Decodes one complete index-scoped logical key for offline verification and
/// heterogeneous keyspace audits.
///
/// `types` is the ordered Tree Key field types required to validate
/// [`VerifyKey::TreeManifest`] keys; all other index keys use fixed-offset
/// numeric identifiers (`TreeId` and `PartitionKey`). Decoding is zero-copy:
/// decoded Tree Key and Record ID components share `key`'s allocation.
pub fn decode_for_verify(types: &[DataType], key: &Bytes) -> Result<VerifyKey> {
    let scope = *key.first().ok_or_else(Error::corruption)?;
    if scope != SCOPE_INDEX {
        return Err(Error::corruption());
    }
    decode_index_key(types, key, 1)
}

/// Decodes an index-scope key body starting at `offset` in `key`.
fn decode_index_key(types: &[DataType], key: &Bytes, offset: usize) -> Result<VerifyKey> {
    let body = &key[offset..];
    let index = LogicalIndexId::new(u64::from_be_bytes(take_array::<8>(body)?))
        .map_err(|_| Error::corruption())?;
    let kind = *body
        .get(LOGICAL_INDEX_ID_BYTES)
        .ok_or_else(Error::corruption)?;
    let rest = offset + LOGICAL_INDEX_ID_BYTES + 1;

    match kind {
        KIND_BUILD_STATE if body.len() == LOGICAL_INDEX_ID_BYTES + 1 => {
            Ok(VerifyKey::BuildState(index))
        }
        KIND_KEY_ALLOCATOR if body.len() == LOGICAL_INDEX_ID_BYTES + 1 => {
            Ok(VerifyKey::KeyAllocator(index))
        }
        KIND_MANIFEST if body.len() == LOGICAL_INDEX_ID_BYTES + 1 => Ok(VerifyKey::Manifest(index)),
        KIND_RECORD_GROUP => decode_record_group(index, key, rest),
        KIND_LEAF_COUNTER => {
            let tail = &key[rest..];
            if tail.len() != TREE_ID_BYTES + PARTITION_KEY_BYTES {
                return Err(Error::corruption());
            }
            let tree_id = decode_tree_id(tail)?;
            let partition = decode_partition_key_id(&tail[TREE_ID_BYTES..])?;
            Ok(VerifyKey::LeafCounter {
                index,
                tree_id,
                partition,
            })
        }
        KIND_TREE_MANIFEST => Ok(VerifyKey::TreeManifest {
            index,
            tree_key: TreeKey::from_encoded(types, key.slice(rest..))?,
        }),
        KIND_TREE_REVERSE => {
            let tail = &key[rest..];
            if tail.len() != TREE_ID_BYTES {
                return Err(Error::corruption());
            }
            let tree_id = decode_tree_id(tail)?;
            Ok(VerifyKey::TreeReverse { index, tree_id })
        }
        KIND_PARTITION => decode_partition_key(index, key, rest),
        KIND_MAINTENANCE_HINT => decode_maintenance_hint_key(index, key, rest),
        KIND_UNIT_ATTEMPT => {
            let tail = &key[rest..];
            if tail.len() != UNIT_ID_BYTES {
                return Err(Error::corruption());
            }
            let unit = u32::from_be_bytes(take_array::<4>(tail)?);
            Ok(VerifyKey::UnitAttempt { index, unit })
        }
        _ => Err(Error::corruption()),
    }
}

fn decode_record_group(index: LogicalIndexId, key: &Bytes, offset: usize) -> Result<VerifyKey> {
    let body = key.get(offset..).ok_or_else(Error::corruption)?;
    let scan = scan_escaped_terminated(body, MAX_RECORD_ID_BYTES)?;
    let id = if scan.escaped {
        // An escaped Record ID is not contiguous in the key, so decode it into
        // one owned buffer. IDs without a `0x00` byte take the borrowed path.
        Bytes::from(decode_escaped_terminated(body, &scan))
    } else {
        key.slice(offset..offset + scan.decoded_len)
    };
    if id.is_empty() {
        return Err(Error::corruption());
    }
    match key.get(offset + scan.consumed..) {
        Some([RECORD_VALUE]) => Ok(VerifyKey::Record { index, id }),
        Some([RECORD_LOCATION]) => Ok(VerifyKey::Location { index, id }),
        Some([RECORD_PAYLOAD]) => Ok(VerifyKey::Payload { index, id }),
        _ => Err(Error::corruption()),
    }
}

/// Decodes the remainder of a partition-scoped key body starting at `offset`
/// in `key`.
fn decode_partition_key(index: LogicalIndexId, key: &Bytes, offset: usize) -> Result<VerifyKey> {
    let tail = &key[offset..];
    let tree_id = decode_tree_id(tail)?;
    let after_tree = tail.get(TREE_ID_BYTES..).ok_or_else(Error::corruption)?;
    let partition = decode_partition_key_id(after_tree)?;
    let subkind = *after_tree
        .get(PARTITION_KEY_BYTES)
        .ok_or_else(Error::corruption)?;
    let terminal_offset = offset + TREE_ID_BYTES + PARTITION_KEY_BYTES + 1;
    let terminal = key.get(terminal_offset..).ok_or_else(Error::corruption)?;

    match subkind {
        SUB_HEADER if terminal.is_empty() => Ok(VerifyKey::Header {
            index,
            tree_id,
            partition,
        }),
        SUB_LEAF_CENTER if terminal.is_empty() => Ok(VerifyKey::LeafCenter {
            index,
            tree_id,
            partition,
        }),
        SUB_LEAF_ENTRY => Ok(VerifyKey::LeafEntry {
            index,
            tree_id,
            partition,
            id: slice_terminal_record_id(key, terminal_offset)?,
        }),
        SUB_CHILD_ENTRY => {
            if terminal.len() != PARTITION_KEY_BYTES {
                return Err(Error::corruption());
            }
            let child = decode_partition_key_id(terminal)?;
            Ok(VerifyKey::ChildEntry {
                index,
                tree_id,
                partition,
                child,
            })
        }
        SUB_CHILD_DELTA => Ok(VerifyKey::ChildDelta {
            index,
            tree_id,
            partition,
            epoch: child_delta_epoch(terminal)?,
        }),
        _ => Err(Error::corruption()),
    }
}

/// Decodes the remainder of a persistent Structure Maintenance hint key starting
/// at `offset` in `key`, failing closed when the embedded hash bucket disagrees
/// with `(tree_id, partition)`.
fn decode_maintenance_hint_key(
    index: LogicalIndexId,
    key: &Bytes,
    offset: usize,
) -> Result<VerifyKey> {
    let tail = key.get(offset..).ok_or_else(Error::corruption)?;
    if tail.len() != 2 + TREE_ID_BYTES + PARTITION_KEY_BYTES {
        return Err(Error::corruption());
    }
    let bucket = u16::from_be_bytes(take_array::<2>(tail)?);
    let tree_id = decode_tree_id(&tail[2..])?;
    let partition = decode_partition_key_id(&tail[2 + TREE_ID_BYTES..])?;
    if bucket != maintenance_hint_bucket(tree_id, partition) {
        return Err(Error::corruption());
    }
    Ok(VerifyKey::MaintenanceHint {
        index,
        tree_id,
        partition,
    })
}

/// The contiguous range of every key owned by one Logical Index.
#[must_use]
pub fn index_range(index: LogicalIndexId) -> KeyRange {
    KeyRange::for_prefix(index_prefix(index))
}

/// The contiguous range of every Tree Manifest directory key in one index.
#[must_use]
pub fn tree_manifest_range(index: LogicalIndexId) -> KeyRange {
    KeyRange::for_prefix(index_family_prefix(index, KIND_TREE_MANIFEST))
}

/// The contiguous range of every `TreeReverse` (`0x04`) key in one index.
pub(crate) fn tree_reverse_range(index: LogicalIndexId) -> KeyRange {
    KeyRange::for_prefix(index_family_prefix(index, KIND_TREE_REVERSE))
}

/// Builds `[index prefix][kind]` for one index-scoped key family.
fn index_family_prefix(index: LogicalIndexId, kind: u8) -> Vec<u8> {
    let mut bytes = index_prefix_with_extra(index, 1);
    bytes.push(kind);
    bytes
}

/// Encodes an order-preserving Record Group shard boundary `[0x01][idx][0x01][escaped(id)]`
/// without the `0x00 0x00` terminator.
///
/// Every key for `id` (`Record`, `Location`, `Payload`) sorts `>=` this bound,
/// while every key for any Record ID strictly less than `id` sorts `<` this
/// bound, so slicing `RecordGroup` at these boundaries never splits a Record
/// Group across shards.
pub(crate) fn record_group_bound(index: LogicalIndexId, id: &Bytes) -> Result<Vec<u8>> {
    check_record_id(id)?;
    let zeros = id.iter().filter(|&&byte| byte == 0x00).count();
    let mut bytes = index_prefix_with_extra(index, 1 + id.len() + zeros);
    bytes.push(KIND_RECORD_GROUP);
    super::tree_key::push_escaped(&mut bytes, id);
    Ok(bytes)
}

/// The half-open `RecordGroup` (`0x01`) byte range for Record IDs in
/// `[start, end)`, where `None` reaches the exact family boundary.
pub(crate) fn record_group_slice(
    index: LogicalIndexId,
    start: Option<&Bytes>,
    end: Option<&Bytes>,
) -> Result<KeyRange> {
    let start_bytes = match start {
        Some(id) => record_group_bound(index, id)?,
        None => index_family_prefix(index, KIND_RECORD_GROUP),
    };
    let end_bytes = match end {
        Some(id) => record_group_bound(index, id)?,
        None => successor_in_place(index_family_prefix(index, KIND_RECORD_GROUP)),
    };
    Ok(KeyRange::new(start_bytes, end_bytes))
}

/// The aligned `Partition` (`0x05`), `LeafCounter` (`0x02`), and read-only
/// `TreeReverse` (`0x04`) lookup ranges for a `(TreeId, PartitionKey)` slice
/// `[start, end)`.
pub(crate) fn partition_slice_ranges(
    index: LogicalIndexId,
    start: Option<(TreeId, PartitionKey)>,
    end: Option<(TreeId, PartitionKey)>,
) -> (KeyRange, KeyRange, KeyRange) {
    let bound_for = |kind: u8, bound: Option<(TreeId, PartitionKey)>, is_end: bool| match bound {
        Some((tree_id, partition)) => {
            let mut bytes = index_prefix_with_extra(index, 1 + TREE_ID_BYTES + PARTITION_KEY_BYTES);
            bytes.push(kind);
            bytes.extend_from_slice(&tree_id.get().to_be_bytes());
            bytes.extend_from_slice(&partition.get().to_be_bytes());
            bytes
        }
        None if is_end => successor_in_place(index_family_prefix(index, kind)),
        None => index_family_prefix(index, kind),
    };
    let partitions = KeyRange::new(
        bound_for(KIND_PARTITION, start, false),
        bound_for(KIND_PARTITION, end, true),
    );
    let counters = KeyRange::new(
        bound_for(KIND_LEAF_COUNTER, start, false),
        bound_for(KIND_LEAF_COUNTER, end, true),
    );
    let reverse_start = match start {
        Some((tree_id, _)) => tree_reverse_key(index, tree_id),
        None => index_family_prefix(index, KIND_TREE_REVERSE),
    };
    let reverse_end = match end {
        Some((tree_id, partition)) if partition == PartitionKey::INITIAL_ROOT => {
            tree_reverse_key(index, tree_id)
        }
        Some((tree_id, _)) => successor_in_place(tree_reverse_key(index, tree_id)),
        None => successor_in_place(index_family_prefix(index, KIND_TREE_REVERSE)),
    };
    (
        partitions,
        counters,
        KeyRange::new(reverse_start, reverse_end),
    )
}

/// The three disjoint index segments owned by a `VerifyShardRange::Metadata`
/// audit: `[index_prefix, 0x01)`, `[0x03, 0x05)`, and `[0x06, index_end)`.
///
/// Together with the full `RecordGroup` (`0x01`) range and the full
/// `LeafCounter` (`0x02`) + `Partition` (`0x05`) ranges, these segments
/// partition `index_range(index)` with zero gaps and zero overlaps.
pub(crate) fn verify_metadata_segments(index: LogicalIndexId) -> [KeyRange; 3] {
    let full = index_range(index);
    [
        KeyRange::new(
            full.start().to_vec(),
            index_family_prefix(index, KIND_RECORD_GROUP),
        ),
        KeyRange::new(
            index_family_prefix(index, KIND_TREE_MANIFEST),
            index_family_prefix(index, KIND_PARTITION),
        ),
        KeyRange::new(
            index_family_prefix(index, KIND_BUILD_STATE),
            full.end().to_vec(),
        ),
    ]
}

/// The three disjoint main-scan segments of a full single-process
/// `Index::verify`: skips `LeafCounter` (`0x02`) and `TreeReverse` (`0x04`),
/// which streaming cursors merge in ahead of `Partition` (`0x05`).
pub(crate) fn verify_full_segments(index: LogicalIndexId) -> [KeyRange; 3] {
    let full = index_range(index);
    [
        KeyRange::new(
            full.start().to_vec(),
            index_family_prefix(index, KIND_LEAF_COUNTER),
        ),
        KeyRange::new(
            index_family_prefix(index, KIND_TREE_MANIFEST),
            index_family_prefix(index, KIND_TREE_REVERSE),
        ),
        KeyRange::new(
            index_family_prefix(index, KIND_PARTITION),
            full.end().to_vec(),
        ),
    ]
}

/// The contiguous range of every persistent Structure Maintenance hint in one index.
#[cfg(any(test, feature = "test-support"))]
#[must_use]
pub fn maintenance_hint_range(index: LogicalIndexId) -> KeyRange {
    KeyRange::for_prefix(hint_bucket_prefix(index, None))
}

/// The half-open byte range covering `MaintenanceHint` hash buckets
/// `[start_bucket, end_bucket)` (or `[start_bucket, 0xFFFF]` inclusive when
/// `end_bucket` is `None`).
///
/// Starting at bucket `0` aligns the lower bound to the exact hint family
/// prefix so any corrupt truncated hint key sorts inside bucket `0` and fails
/// closed during ring scans.
#[must_use]
pub fn maintenance_hint_bucket_range(
    index: LogicalIndexId,
    start_bucket: u16,
    end_bucket: Option<u16>,
) -> KeyRange {
    let start = hint_bucket_prefix(index, (start_bucket != 0).then_some(start_bucket));
    let end = match end_bucket {
        Some(end_bucket) => hint_bucket_prefix(index, Some(end_bucket)),
        None => successor_in_place(hint_bucket_prefix(index, None)),
    };
    KeyRange::new(start, end)
}

/// The `MaintenanceHint` family prefix, optionally extended by one big-endian
/// hash bucket.
fn hint_bucket_prefix(index: LogicalIndexId, bucket: Option<u16>) -> Vec<u8> {
    let mut prefix = index_prefix_with_extra(index, 1 + 2);
    prefix.push(KIND_MAINTENANCE_HINT);
    if let Some(bucket) = bucket {
        prefix.extend_from_slice(&bucket.to_be_bytes());
    }
    prefix
}

/// The contiguous range of every partition key owned by one tree in the
/// `Partition` (`0x05`) family.
pub(crate) fn tree_partition_range(index: LogicalIndexId, tree_id: TreeId) -> KeyRange {
    let mut start = index_prefix_with_extra(index, 1 + TREE_ID_BYTES);
    start.push(KIND_PARTITION);
    start.extend_from_slice(&tree_id.get().to_be_bytes());
    KeyRange::for_prefix(start)
}

/// Half-open `[start_pk, end_pk)` slice inside one `(index, kind, tree_id)` family
/// (`KIND_LEAF_COUNTER` or `KIND_PARTITION`); `end_pk == None` reaches the exact tree end.
fn tree_pk_slice_range(
    index: LogicalIndexId,
    kind: u8,
    tree_id: TreeId,
    start_pk: u64,
    end_pk: Option<u64>,
) -> KeyRange {
    let mut start = index_prefix_with_extra(index, 1 + TREE_ID_BYTES + PARTITION_KEY_BYTES);
    start.push(kind);
    start.extend_from_slice(&tree_id.get().to_be_bytes());
    start.extend_from_slice(&start_pk.to_be_bytes());
    let end = match end_pk {
        Some(end_pk) => {
            let mut end = index_prefix_with_extra(index, 1 + TREE_ID_BYTES + PARTITION_KEY_BYTES);
            end.push(kind);
            end.extend_from_slice(&tree_id.get().to_be_bytes());
            end.extend_from_slice(&end_pk.to_be_bytes());
            end
        }
        None => {
            let mut tree_prefix = index_prefix_with_extra(index, 1 + TREE_ID_BYTES);
            tree_prefix.push(kind);
            tree_prefix.extend_from_slice(&tree_id.get().to_be_bytes());
            successor_in_place(tree_prefix)
        }
    };
    KeyRange::new(start, end)
}

/// Half-open `[start_pk, end_pk)` `LeafCounter` (`0x02`) slice for one tree.
pub(crate) fn leaf_counter_pk_slice_range(
    index: LogicalIndexId,
    tree_id: TreeId,
    start_pk: u64,
    end_pk: Option<u64>,
) -> KeyRange {
    tree_pk_slice_range(index, KIND_LEAF_COUNTER, tree_id, start_pk, end_pk)
}

/// Half-open `[start_pk, end_pk)` `Partition` (`0x05`) slice for one tree.
pub(crate) fn partition_pk_slice_range(
    index: LogicalIndexId,
    tree_id: TreeId,
    start_pk: u64,
    end_pk: Option<u64>,
) -> KeyRange {
    tree_pk_slice_range(index, KIND_PARTITION, tree_id, start_pk, end_pk)
}

/// Half-open `[start_tid, end_tid)` slice over one `TreeId`-keyed family
/// (`KIND_LEAF_COUNTER`, `KIND_TREE_REVERSE`, or `KIND_PARTITION`).
fn tree_id_slice_range(index: LogicalIndexId, kind: u8, start_tid: u64, end_tid: u64) -> KeyRange {
    let mut start = index_prefix_with_extra(index, 1 + TREE_ID_BYTES);
    start.push(kind);
    start.extend_from_slice(&start_tid.to_be_bytes());
    let mut end = index_prefix_with_extra(index, 1 + TREE_ID_BYTES);
    end.push(kind);
    end.extend_from_slice(&end_tid.to_be_bytes());
    KeyRange::new(start, end)
}

/// Half-open `[start_tid, end_tid)` `LeafCounter` (`0x02`) slice across a range of `TreeId`s.
pub(crate) fn tree_id_leaf_counter_range(
    index: LogicalIndexId,
    start_tid: u64,
    end_tid: u64,
) -> KeyRange {
    tree_id_slice_range(index, KIND_LEAF_COUNTER, start_tid, end_tid)
}

/// Half-open `[start_tid, end_tid)` `TreeReverse` (`0x04`) slice across a range of `TreeId`s.
pub(crate) fn tree_id_reverse_range(
    index: LogicalIndexId,
    start_tid: u64,
    end_tid: u64,
) -> KeyRange {
    tree_id_slice_range(index, KIND_TREE_REVERSE, start_tid, end_tid)
}

/// Half-open `[start_tid, end_tid)` `Partition` (`0x05`) slice across a range of `TreeId`s.
pub(crate) fn tree_id_partition_range(
    index: LogicalIndexId,
    start_tid: u64,
    end_tid: u64,
) -> KeyRange {
    tree_id_slice_range(index, KIND_PARTITION, start_tid, end_tid)
}

/// Splits the `TreeManifest` (`0x03`) half-open byte interval `[lo, hi)` around
/// strictly ascending canonical `excluded` Tree Keys, omitting any empty sub-ranges.
///
/// Canonical Tree Key encodings for one schema are prefix-free, so advancing past
/// an excluded key `k` with `successor(tree_manifest_key(index, k))` excludes `k`
/// without skipping any valid Tree Key strictly greater than `k` and never exceeds
/// `k`'s encoded byte length.
pub(crate) fn tree_manifest_excluded_ranges(
    index: LogicalIndexId,
    lo: Option<&[u8]>,
    hi: Option<&[u8]>,
    excluded: &[&[u8]],
) -> Vec<KeyRange> {
    let encode_bound = |tk: &[u8]| {
        let mut bytes = index_prefix_with_extra(index, 1 + tk.len());
        bytes.push(KIND_TREE_MANIFEST);
        bytes.extend_from_slice(tk);
        bytes
    };
    let mut start = match lo {
        Some(lo) => encode_bound(lo),
        None => index_family_prefix(index, KIND_TREE_MANIFEST),
    };
    let end = match hi {
        Some(hi) => encode_bound(hi),
        None => successor_in_place(index_family_prefix(index, KIND_TREE_MANIFEST)),
    };
    if start >= end {
        return Vec::new();
    }
    let mut ranges = Vec::with_capacity(excluded.len().saturating_add(1));
    for &ex in excluded {
        let ex_key = encode_bound(ex);
        if ex_key >= end {
            break;
        }
        if start < ex_key {
            ranges.push(KeyRange::new(start, ex_key.clone()));
            start = successor_in_place(ex_key);
        } else {
            let next = successor_in_place(ex_key);
            if next > start {
                start = next;
            }
        }
    }
    if start < end {
        ranges.push(KeyRange::new(start, end));
    }
    ranges
}

/// The contiguous range of every key owned by one partition.
#[must_use]
pub fn partition_range(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> KeyRange {
    KeyRange::for_prefix(partition_prefix_with_extra(index, tree_id, partition, 0))
}

/// Builds the range for one partition-local subkind.
fn partition_subkind_range(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
    subkind: u8,
) -> KeyRange {
    KeyRange::for_prefix(partition_subkind_key(index, tree_id, partition, subkind))
}

/// The contiguous range of every Leaf Entry in one partition.
#[must_use]
pub fn leaf_entry_range(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> KeyRange {
    partition_subkind_range(index, tree_id, partition, SUB_LEAF_ENTRY)
}

/// The contiguous range of a leaf's `LeafCenter` followed by every Leaf
/// Entry: `[.. pk | LeafCenter, .. pk | LeafEntry + 1)`.
pub(crate) fn leaf_body_range(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> KeyRange {
    let start = partition_subkind_key(index, tree_id, partition, SUB_LEAF_CENTER);
    let end = partition_subkind_key(index, tree_id, partition, SUB_LEAF_ENTRY + 1);
    KeyRange::new(start, end)
}

/// The contiguous range of every Child Entry in one partition.
#[must_use]
pub fn child_entry_range(
    index: LogicalIndexId,
    tree_id: TreeId,
    partition: PartitionKey,
) -> KeyRange {
    partition_subkind_range(index, tree_id, partition, SUB_CHILD_ENTRY)
}

/// The Tree Manifest directory range for one planned field expansion.
///
/// `prefix` carries the already encoded leading exact field values and `lower`
/// and `upper` carry the already encoded bounds of the next field;
/// [`Bound::Unbounded`] is unbounded within that field. Because Tree Key scalar
/// encodings are strictly order-preserving and prefix-free:
///
/// - [`Bound::Included`] lower starts at `prefix || lo`;
/// - [`Bound::Excluded`] lower starts at `successor(prefix || lo)`;
/// - [`Bound::Included`] upper ends at `successor(prefix || hi)`;
/// - [`Bound::Excluded`] upper ends at `prefix || hi`, excluding boundary keys
///   equal to `hi`.
///
/// Returns `None` when the resulting half-open byte range is empty
/// (`start >= end`).
pub(crate) fn tree_manifest_plan_range(
    index: LogicalIndexId,
    prefix: &[u8],
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
) -> Option<KeyRange> {
    let mut base = index_prefix_with_extra(index, 1 + prefix.len());
    base.push(KIND_TREE_MANIFEST);
    base.extend_from_slice(prefix);

    let concat = |tail: &[u8]| {
        let mut bytes = Vec::with_capacity(base.len() + tail.len());
        bytes.extend_from_slice(&base);
        bytes.extend_from_slice(tail);
        bytes
    };
    let start = match lower {
        Bound::Unbounded => base.clone(),
        Bound::Included(lo) => concat(lo),
        Bound::Excluded(lo) => successor_in_place(concat(lo)),
    };
    let end = match upper {
        Bound::Unbounded => successor(&base),
        Bound::Included(hi) => successor_in_place(concat(hi)),
        Bound::Excluded(hi) => concat(hi),
    };
    (start < end).then_some(KeyRange { start, end })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::Value;

    #[test]
    fn key_length_helpers_match_encoded_keys() {
        let index = LogicalIndexId::new(7).unwrap();
        let tree_id = TreeId::new(3).unwrap();
        let partition = PartitionKey::new(9).unwrap();
        assert_eq!(manifest_key(index).len(), MANIFEST_KEY_LEN);
        for id in [&b"r"[..], b"a\x00b\x00", b""] {
            let id = Bytes::copy_from_slice(id);
            if let Ok(key) = location_key(index, &id) {
                assert_eq!(key.len(), location_key_len(&id));
            }
        }
        assert_eq!(
            leaf_counter_key(index, tree_id, partition).len(),
            LEAF_COUNTER_KEY_LEN
        );
        assert_eq!(
            header_key(index, tree_id, partition).len(),
            PARTITION_METADATA_KEY_LEN
        );
        assert_eq!(
            child_entry_key(index, tree_id, partition, partition).len(),
            PARTITION_CHILD_KEY_LEN
        );
        assert_eq!(
            child_delta_key(index, tree_id, partition, 5).len(),
            PARTITION_CHILD_KEY_LEN
        );
        assert_eq!(
            maintenance_hint_key(index, tree_id, partition).len(),
            MAINTENANCE_HINT_KEY_LEN
        );
        assert_eq!(tree_reverse_key(index, tree_id).len(), TREE_REVERSE_KEY_LEN);
        assert_eq!(unit_attempt_key(index, 7).len(), UNIT_ATTEMPT_KEY_LEN);
        let max_zero_id = Bytes::from(vec![0_u8; MAX_RECORD_ID_BYTES]);
        assert_eq!(
            location_key(index, &max_zero_id).unwrap().len(),
            MAX_RECORD_GROUP_KEY_LEN
        );
        assert_eq!(
            leaf_entry_key(index, tree_id, partition, &max_zero_id)
                .unwrap()
                .len(),
            MAX_LEAF_ENTRY_KEY_LEN
        );
    }

    #[test]
    fn successor_increments_the_last_non_ff_byte() {
        assert_eq!(successor(b"\x01\x02\x03"), b"\x01\x02\x04");
        assert_eq!(successor(b"\x01\xff\xff"), b"\x02");
        assert_eq!(successor(b"\xff"), Vec::<u8>::new());
    }

    #[test]
    fn plan_range_without_bounds_is_the_directory_prefix() {
        let index = LogicalIndexId::new(7).expect("nonzero");
        let range = tree_manifest_plan_range(index, b"", Bound::Unbounded, Bound::Unbounded)
            .expect("non-empty directory range");
        assert_eq!(range.start(), tree_manifest_range(index).start());
        assert_eq!(range.end(), tree_manifest_range(index).end());
    }

    #[test]
    fn plan_range_exclusive_upper_bound_excludes_boundary_keys() {
        let index = LogicalIndexId::new(7).expect("nonzero");
        let range = tree_manifest_plan_range(
            index,
            b"\x01",
            Bound::Unbounded,
            Bound::Excluded(b"\x05\x00"),
        )
        .expect("non-empty range");
        let mut expected_end = index_prefix(index);
        expected_end.push(KIND_TREE_MANIFEST);
        expected_end.extend_from_slice(b"\x01\x05\x00");
        // Exclusive upper bound stops directly at prefix || upper, so boundary
        // keys starting with prefix || upper are excluded from the KV scan.
        assert_eq!(range.end(), expected_end);
    }

    #[test]
    fn plan_range_inclusive_upper_bound_uses_the_byte_successor() {
        let index = LogicalIndexId::new(7).expect("nonzero");
        let range = tree_manifest_plan_range(
            index,
            b"\x01",
            Bound::Unbounded,
            Bound::Included(b"\x05\x00"),
        )
        .expect("non-empty range");
        let mut bound = index_prefix(index);
        bound.push(KIND_TREE_MANIFEST);
        bound.extend_from_slice(b"\x01\x05\x00");
        assert_eq!(range.end(), successor(&bound));
    }

    #[test]
    fn plan_range_exclusive_lower_bound_starts_at_byte_successor() {
        let index = LogicalIndexId::new(7).expect("nonzero");
        let range = tree_manifest_plan_range(
            index,
            b"\x01",
            Bound::Excluded(b"\x05\x00"),
            Bound::Unbounded,
        )
        .expect("non-empty range");
        let mut bound = index_prefix(index);
        bound.push(KIND_TREE_MANIFEST);
        bound.extend_from_slice(b"\x01\x05\x00");
        assert_eq!(range.start(), successor(&bound));
    }

    #[test]
    fn plan_range_with_only_a_lower_bound_ends_at_the_prefix_successor() {
        let index = LogicalIndexId::new(7).expect("nonzero");
        let range =
            tree_manifest_plan_range(index, b"\x01", Bound::Included(b"\x05"), Bound::Unbounded)
                .expect("non-empty range");
        let mut expected_start = index_prefix(index);
        expected_start.push(KIND_TREE_MANIFEST);
        expected_start.extend_from_slice(b"\x01\x05");
        assert_eq!(range.start(), expected_start);
        // Without an upper bound the range reaches the end of the whole prefix,
        // so every field value above the lower bound stays covered.
        let mut prefix = index_prefix(index);
        prefix.push(KIND_TREE_MANIFEST);
        prefix.extend_from_slice(b"\x01");
        assert_eq!(range.end(), successor(&prefix));
    }

    #[test]
    fn plan_range_drops_empty_byte_ranges() {
        let index = LogicalIndexId::new(7).expect("nonzero");
        let one = TreeKey::encode(&[DataType::I64], &[Value::I64(1)]).expect("one");
        let two = TreeKey::encode(&[DataType::I64], &[Value::I64(2)]).expect("two");
        let max = TreeKey::encode(&[DataType::I64], &[Value::I64(i64::MAX)]).expect("max");

        assert!(
            tree_manifest_plan_range(
                index,
                b"",
                Bound::Included(one.as_bytes()),
                Bound::Excluded(one.as_bytes()),
            )
            .is_none()
        );
        assert!(
            tree_manifest_plan_range(
                index,
                b"",
                Bound::Excluded(one.as_bytes()),
                Bound::Included(one.as_bytes()),
            )
            .is_none()
        );
        assert!(
            tree_manifest_plan_range(
                index,
                b"",
                Bound::Excluded(one.as_bytes()),
                Bound::Excluded(two.as_bytes()),
            )
            .is_none()
        );
        assert!(
            tree_manifest_plan_range(
                index,
                b"",
                Bound::Excluded(max.as_bytes()),
                Bound::Unbounded,
            )
            .is_none()
        );
    }

    #[test]
    fn record_group_bounds_preserve_order_and_never_split_a_group() {
        let index = LogicalIndexId::new(7).expect("nonzero");
        let ids: Vec<Bytes> = [
            &b"\x00"[..],
            b"\x00\x00",
            b"\x00\x01",
            b"a",
            b"a\x00",
            b"a\x00\x00",
            b"a\x00\x01",
            b"aa",
            b"b",
            b"\xff",
        ]
        .into_iter()
        .map(Bytes::copy_from_slice)
        .collect();
        let bounds: Vec<Vec<u8>> = ids
            .iter()
            .map(|id| record_group_bound(index, id).expect("bound"))
            .collect();
        assert!(bounds.windows(2).all(|w| w[0] < w[1]));
        for (i, id) in ids.iter().enumerate() {
            let rec = record_key(index, id).expect("rec");
            let loc = location_key(index, id).expect("loc");
            let pay = payload_key(index, id).expect("pay");
            assert!(bounds[i] <= rec && rec < loc && loc < pay);
            if let Some(next_bound) = bounds.get(i + 1) {
                assert!(pay < *next_bound);
            }
        }
    }

    #[test]
    fn verify_shard_segments_partition_index_range_without_gaps_or_overlaps() {
        let index = LogicalIndexId::new(9).expect("nonzero");
        let full = index_range(index);
        let [m0, m1, m2] = verify_metadata_segments(index);
        let rec = record_group_slice(index, None, None).expect("rec");
        let (part, cnt, _) = partition_slice_ranges(index, None, None);
        // Contiguous chain across all six keyspace slices covers index_range exactly.
        let ordered = [&m0, &rec, &cnt, &m1, &part, &m2];
        assert_eq!(ordered[0].start(), full.start());
        assert_eq!(ordered[ordered.len() - 1].end(), full.end());
        for w in ordered.windows(2) {
            assert_eq!(w[0].end(), w[1].start());
        }
    }

    #[test]
    fn tree_reverse_precedes_orders_ahead_of_counters_and_partitions() {
        let index = LogicalIndexId::new(3).expect("nonzero");
        let t1 = TreeId::new(1).expect("t1");
        let t2 = TreeId::new(2).expect("t2");
        let p1 = PartitionKey::new(1).expect("p1");
        let rev1 = tree_reverse_key(index, t1);
        let rev2 = tree_reverse_key(index, t2);
        let hdr1 = header_key(index, t1, p1);
        let cnt1 = leaf_counter_key(index, t1, p1);
        let rec = record_key(index, &Bytes::from_static(b"a")).expect("rec");
        let alloc = key_allocator_key(index);

        assert!(!tree_reverse_precedes(&rev1, &rec));
        assert!(tree_reverse_precedes(&rev1, &cnt1));
        assert!(tree_reverse_precedes(&rev1, &hdr1));
        assert!(!tree_reverse_precedes(&rev2, &cnt1));
        assert!(!tree_reverse_precedes(&rev2, &hdr1));
        assert!(tree_reverse_precedes(&rev2, &alloc));

        // A bare 9-byte `index_prefix` key (missing kind byte) sorts before
        // `0x00 Manifest` and must never drain partition cursors early.
        let bare = index_prefix(index);
        assert!(!key_reaches_partition(&bare));
        assert!(!leaf_counter_precedes(&cnt1, &bare));
        assert!(!tree_reverse_precedes(&rev1, &bare));
    }

    #[test]
    fn tree_manifest_excluded_ranges_preserve_excluded_keys_and_cover_all_neighbors() {
        let index = LogicalIndexId::new(4).expect("nonzero");
        let i64_tk = |v: i64| TreeKey::encode(&[DataType::I64], &[Value::I64(v)]).unwrap();
        let in_ranges = |ranges: &[KeyRange], key: &[u8]| {
            ranges.iter().any(|r| r.start() <= key && key < r.end())
        };

        // Adjacent integer Tree Keys (`1, 2, 3`, `i64::MAX`) with `2` and `i64::MAX` excluded:
        // `successor(key(2)) == key(3)` covers `3` without touching `2`, and `successor(key(MAX))`
        // reaches the exact `0x03` family end so no empty trailing range is emitted.
        let k1 = i64_tk(1);
        let k2 = i64_tk(2);
        let k3 = i64_tk(3);
        let k_prev_max = i64_tk(i64::MAX - 1);
        let k_max = i64_tk(i64::MAX);
        let ranges =
            tree_manifest_excluded_ranges(index, None, None, &[k2.as_bytes(), k_max.as_bytes()]);
        assert_eq!(ranges.len(), 2);
        assert!(in_ranges(&ranges, &tree_manifest_key(index, &k1)));
        assert!(!in_ranges(&ranges, &tree_manifest_key(index, &k2)));
        assert!(in_ranges(&ranges, &tree_manifest_key(index, &k3)));
        assert!(in_ranges(&ranges, &tree_manifest_key(index, &k_prev_max)));
        assert!(!in_ranges(&ranges, &tree_manifest_key(index, &k_max)));

        // String Tree Keys with embedded NULs inside `[lo, hi)`.
        let str_tk =
            |s: &str| TreeKey::encode(&[DataType::String], &[Value::string(s).unwrap()]).unwrap();
        let lo = str_tk("a");
        let heavy = str_tk("a\0");
        let after_heavy = str_tk("a\0a");
        let hi = str_tk("b");
        let str_ranges = tree_manifest_excluded_ranges(
            index,
            Some(lo.as_bytes()),
            Some(hi.as_bytes()),
            &[heavy.as_bytes()],
        );
        assert!(in_ranges(&str_ranges, &tree_manifest_key(index, &lo)));
        assert!(!in_ranges(&str_ranges, &tree_manifest_key(index, &heavy)));
        assert!(in_ranges(
            &str_ranges,
            &tree_manifest_key(index, &after_heavy)
        ));
        assert!(!in_ranges(&str_ranges, &tree_manifest_key(index, &hi)));
    }
}
