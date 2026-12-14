//! Atomic Tree Manifest creation and index-wide `TreeId` / `PartitionKey` allocation.
//!
//! Creation installs one `TreeManifest` (`0x03 / [tree_key] -> (tree_id, root)`),
//! its immutable `TreeReverse` binding (`0x04 / [tree_id] -> tree_key`),
//! and the initial level-1 leaf root (`PartitionKey::INITIAL_ROOT`) in one atomic
//! transaction. Update-protected reservations advance the index-wide `KeyAllocator`
//! (`0x07`) high-water mark shared by never-reused `TreeId`s and `PartitionKey`s.

use std::num::NonZeroU64;

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result, TreeId};
use crate::search::rabitq::LeafCenter;
use crate::storage::LogicalReader;
#[cfg(any(test, feature = "test-support"))]
use crate::storage::ReadLogicalTxn;
use crate::storage::WriteLogicalTxn;
#[cfg(any(test, feature = "test-support"))]
use crate::storage::backend::ReadOps;
use crate::storage::backend::WriteTxn;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::topology;
use crate::storage::values::{
    IndexManifest, KeyAllocator, LeafCenterValue, PartitionHeader, PartitionTransition,
    PersistentValue, TreeManifest, TreeReverse, expect_key_allocator, expect_tree_manifest,
    expect_tree_reverse,
};

/// The outcome of lazily creating one Tree Key's tree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TreeCreation {
    /// This transaction installed the Tree Manifest, reverse binding, and
    /// initial leaf root under the returned immutable `TreeId`.
    Created(TreeId),
    /// Another committed transaction already created the tree.
    AlreadyExists(TreeManifest),
}

/// One transactionally reserved range of never-reused index-local IDs
/// (`TreeId` or `PartitionKey`).
///
/// The reservation is the inclusive range `[next, last]` (`next >= 2`). A later
/// reservation starts strictly after `last`, so ranges from concurrent or
/// sequential reservations are disjoint and monotonic; unused IDs remain valid
/// gaps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KeyReservation {
    next: NonZeroU64,
    last: NonZeroU64,
}

impl KeyReservation {
    /// Returns the first reserved integer ID (`>= 2`).
    #[must_use]
    pub const fn next_raw(self) -> u64 {
        self.next.get()
    }

    /// Returns the last reserved integer ID, inclusive.
    #[must_use]
    pub const fn last_raw(self) -> u64 {
        self.last.get()
    }

    /// Returns the first reserved ID as a [`PartitionKey`].
    #[must_use]
    pub const fn next_partition(self) -> PartitionKey {
        PartitionKey::from_non_zero(self.next)
    }

    /// Returns the last reserved ID as a [`PartitionKey`], inclusive.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn last_partition(self) -> PartitionKey {
        PartitionKey::from_non_zero(self.last)
    }

    /// Returns the first reserved ID as a [`TreeId`].
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn next_tree_id(self) -> TreeId {
        TreeId::from_non_zero(self.next)
    }

    /// Returns the number of reserved IDs.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub const fn count(self) -> u64 {
        self.last.get() - self.next.get() + 1
    }
}

/// Reads one Tree Manifest from any logical reader snapshot.
pub(crate) async fn read_tree_manifest_with<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
) -> Result<Option<TreeManifest>> {
    let key = LogicalKey::TreeManifest {
        index,
        tree_key: tree_key.clone(),
    };
    let mut values = reader.batch_get(vec![key]).await?.into_iter();
    let value = values
        .next()
        .ok_or_else(|| Error::new(ErrorKind::Backend))?;
    expect_tree_manifest(value)
}

/// Reads the immutable `TreeKey` bound to `tree_id` via `TreeReverse`, failing
/// closed with `Corruption` if absent.
pub(crate) async fn read_tree_key_by_id<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_id: TreeId,
) -> Result<TreeKey> {
    let key = LogicalKey::TreeReverse { index, tree_id };
    let mut values = reader.batch_get(vec![key]).await?.into_iter();
    let value = values
        .next()
        .ok_or_else(|| Error::new(ErrorKind::Backend))?;
    expect_tree_reverse(value)?
        .map(TreeReverse::into_tree_key)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))
}

/// Reads the authoritative root Partition Key for `tree_id`.
///
/// Zero-Tree-Key indexes short-circuit directly to the empty `TreeManifest`
/// without an extra `TreeReverse` round trip; keyed indexes validate
/// `TreeReverse(tree_id) <-> TreeManifest(tree_key)` agreement fail-closed.
pub(crate) async fn read_root_by_id<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_id: TreeId,
) -> Result<PartitionKey> {
    if !manifest.allows_tree_id(tree_id) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let index = manifest.logical_index_id();
    let tree_key = if manifest.is_zero_tree_key() {
        TreeKey::encode(&[], &[])?
    } else {
        read_tree_key_by_id(reader, index, tree_id).await?
    };
    let tree_manifest = read_tree_manifest_with(reader, index, &tree_key)
        .await?
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    if tree_manifest.tree_id() != tree_id {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok(tree_manifest.root())
}

/// Reads one Tree Manifest and update-protects its key.
async fn read_tree_manifest_for_update<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    index: LogicalIndexId,
    tree_key: &TreeKey,
) -> Result<Option<TreeManifest>> {
    let key = LogicalKey::TreeManifest {
        index,
        tree_key: tree_key.clone(),
    };
    expect_tree_manifest(txn.get_for_update(key).await?)
}

/// Reads one Tree Manifest from the transaction snapshot.
#[cfg(any(test, feature = "test-support"))]
pub async fn read_tree_manifest<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    tree_key: &TreeKey,
) -> Result<Option<TreeManifest>> {
    let index = txn.require_manifest()?.logical_index_id();
    read_tree_manifest_with(txn, index, tree_key).await
}

/// Lazily creates the tree for one Tree Key, reserving a `TreeId` inline from
/// `KeyAllocator` when the index declares Tree Key fields (or using
/// `TreeId(1)` on zero-Tree-Key indexes).
#[cfg(any(test, feature = "test-support"))]
pub async fn create_tree<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    center: &[f32],
) -> Result<TreeCreation> {
    let manifest = txn.require_manifest()?;
    let index = manifest.logical_index_id();
    if let Some(existing) = read_tree_manifest_for_update(txn, index, tree_key).await? {
        return Ok(TreeCreation::AlreadyExists(existing));
    }
    let tree_id = if manifest.is_zero_tree_key() {
        TreeId::INITIAL
    } else {
        reserve_keys(txn, 1).await?.next_tree_id()
    };
    create_tree_with_id(txn, tree_key, center, tree_id).await
}

/// Lazily creates the tree for one Tree Key under a never-reused `tree_id`
/// (`TreeId(1)` on zero-Tree-Key indexes).
///
/// The commit atomically installs `TreeManifest(tree_key) = (tree_id, INITIAL_ROOT)`,
/// `TreeReverse(tree_id) = tree_key`, the root Header (level 1, zero entries,
/// epoch zero, `parent_hint = None`, `Ready`), its `LeafCounter`, and its
/// immutable `LeafCenter` quantized from `center`. When another transaction
/// already created the tree this call returns [`TreeCreation::AlreadyExists`]
/// without writing anything.
pub(crate) async fn create_tree_with_id<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    center: &[f32],
    tree_id: TreeId,
) -> Result<TreeCreation> {
    let manifest = txn.require_manifest()?;
    if center.len() != manifest.config().dimension() {
        return Err(Error::invalid_argument());
    }
    if !manifest.allows_tree_id(tree_id) {
        return Err(Error::invalid_argument());
    }
    let center = LeafCenter::quantize(center)?;
    let index = manifest.logical_index_id();
    let root = PartitionKey::INITIAL_ROOT;
    if let Some(existing) = read_tree_manifest_for_update(txn, index, tree_key).await? {
        return Ok(TreeCreation::AlreadyExists(existing));
    }
    let manifest_key = LogicalKey::TreeManifest {
        index,
        tree_key: tree_key.clone(),
    };

    let mut mutations = txn.mutations();
    mutations.put(
        manifest_key,
        PersistentValue::TreeManifest(TreeManifest::new(tree_id, root)),
    )?;
    mutations.put(
        LogicalKey::TreeReverse { index, tree_id },
        PersistentValue::TreeReverse(TreeReverse::new(tree_key.clone())),
    )?;
    topology::stage_created_header(
        &mut mutations,
        index,
        tree_id,
        root,
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready)?,
    )?;
    mutations.put(
        LogicalKey::LeafCenter {
            index,
            tree_id,
            partition: root,
        },
        PersistentValue::LeafCenter(LeafCenterValue::new(center)),
    )?;
    txn.apply(mutations).await?;
    Ok(TreeCreation::Created(tree_id))
}

/// Reserves exactly the next `count` index-local IDs (`TreeId` /
/// `PartitionKey`) from the index-wide `KeyAllocator` (`0x07`).
///
/// The update-protected high-water mark read serializes reservations across
/// the Logical Index: the returned range starts strictly after the previously
/// persisted high-water mark (at least `2`, above `TreeId::INITIAL` and
/// `PartitionKey::INITIAL_ROOT`), so ranges are disjoint and never reused. A
/// missing `KeyAllocator` fails closed with [`ErrorKind::Corruption`] rather
/// than resetting the counter over live IDs; a range that would pass
/// `u64::MAX` fails with [`ErrorKind::IdExhausted`] without advancing it.
pub async fn reserve_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    count: u32,
) -> Result<KeyReservation> {
    if count == 0 {
        return Err(Error::invalid_argument());
    }
    let key = LogicalKey::KeyAllocator(txn.require_manifest()?.logical_index_id());
    let high_water = expect_key_allocator(txn.get_for_update(key.clone()).await?)?
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?
        .high_water();
    let last_raw = high_water
        .checked_add(u64::from(count))
        .ok_or_else(|| Error::new(ErrorKind::IdExhausted))?;
    let next = NonZeroU64::new(high_water + 1).ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let last = NonZeroU64::new(last_raw).ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let allocator = KeyAllocator::new(last_raw).map_err(|_| Error::new(ErrorKind::Corruption))?;
    txn.put(key, PersistentValue::KeyAllocator(allocator))
        .await?;
    Ok(KeyReservation { next, last })
}
