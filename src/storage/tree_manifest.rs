//! Atomic Tree Manifest creation and index-wide Partition Key allocation.
//!
//! Creation installs one Tree Manifest pointing to the initial level-1 leaf
//! root (`PartitionKey::INITIAL_ROOT`) and its searchable empty root in the
//! same transaction. Update-protected reservations advance the index-wide
//! `PartitionKeyAllocator` high-water mark; allocated Partition Keys are never
//! shared or reused.

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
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
    LeafCenterValue, PartitionHeader, PartitionKeyAllocator, PartitionTransition, PersistentValue,
    TreeManifest, expect_partition_key_allocator, expect_tree_manifest,
};

/// The outcome of lazily creating one Tree Key's tree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TreeCreation {
    /// This transaction installed the Tree Manifest and initial leaf root.
    Created,
    /// Another committed transaction already created the tree.
    AlreadyExists,
}

/// One transactionally reserved range of never-reused Partition Keys.
///
/// The reservation is the inclusive range `[next, last]`. A later reservation
/// starts after `last`, so ranges from concurrent or sequential reservations
/// are disjoint and monotonic; unused keys remain valid gaps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PartitionKeyReservation {
    next: PartitionKey,
    last: PartitionKey,
}

impl PartitionKeyReservation {
    /// Returns the first reserved Partition Key.
    #[must_use]
    pub const fn next(self) -> PartitionKey {
        self.next
    }

    /// Returns the last reserved Partition Key, inclusive.
    #[must_use]
    pub const fn last(self) -> PartitionKey {
        self.last
    }

    /// Returns the number of reserved Partition Keys.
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

/// Reads the authoritative root Partition Key for `tree_key`, failing closed
/// with `Corruption` if its Tree Manifest is absent.
pub(crate) async fn read_root<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
) -> Result<PartitionKey> {
    read_tree_manifest_with(reader, index, tree_key)
        .await?
        .map(TreeManifest::root)
        .ok_or_else(|| Error::new(ErrorKind::Corruption))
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

/// Lazily creates the tree for one Tree Key.
///
/// The commit installs the Tree Manifest pointing to `PartitionKey::INITIAL_ROOT`,
/// the root Header (level 1, zero entries, epoch zero, `parent_hint = None`,
/// `Ready`), and the root leaf's immutable `LeafCenter` quantized from `center`
/// (a preprocessed rotated vector, typically the first vector routed into the
/// new tree). When another transaction already created the tree this call
/// returns [`TreeCreation::AlreadyExists`] without changing any committed value.
pub async fn create_tree<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    center: &[f32],
) -> Result<TreeCreation> {
    let manifest = txn.require_manifest()?;
    if center.len() != manifest.config().dimension() {
        return Err(Error::invalid_argument());
    }
    let center = LeafCenter::quantize(center)?;
    let index = manifest.logical_index_id();
    let root = PartitionKey::INITIAL_ROOT;
    let manifest_key = LogicalKey::TreeManifest {
        index,
        tree_key: tree_key.clone(),
    };
    if expect_tree_manifest(txn.get_for_update(manifest_key.clone()).await?)?.is_some() {
        return Ok(TreeCreation::AlreadyExists);
    }

    let mut mutations = txn.mutations();
    mutations.put(
        manifest_key,
        PersistentValue::TreeManifest(TreeManifest::new(root)),
    )?;
    topology::stage_created_header(
        &mut mutations,
        index,
        tree_key,
        root,
        PartitionHeader::new(1, 0, 0, None, PartitionTransition::Ready)?,
    )?;
    mutations.put(
        LogicalKey::LeafCenter {
            index,
            tree_key: tree_key.clone(),
            partition: root,
        },
        PersistentValue::LeafCenter(LeafCenterValue::new(center)),
    )?;
    txn.apply(mutations).await?;
    Ok(TreeCreation::Created)
}

/// Reserves the next `count` Partition Keys from the index-wide
/// `PartitionKeyAllocator`.
///
/// The update-protected high-water mark read serializes reservations across
/// the Logical Index: the returned range starts strictly after the previously
/// persisted high-water mark (at least `2`, above `PartitionKey::INITIAL_ROOT`),
/// so ranges are stable, monotonic, disjoint, and never reused. Near exhaustion
/// the final nonzero suffix may be shorter than `count`; once no legal key
/// remains the reservation fails with [`ErrorKind::IdExhausted`].
pub async fn reserve_partition_keys<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    count: u32,
) -> Result<PartitionKeyReservation> {
    if count == 0 {
        return Err(Error::invalid_argument());
    }
    let key = LogicalKey::PartitionKeyAllocator(txn.require_manifest()?.logical_index_id());
    let high_water = match expect_partition_key_allocator(txn.get_for_update(key.clone()).await?)? {
        Some(allocator) => allocator.high_water().get(),
        // Standalone test fixtures that create trees directly without going
        // through `create_index` start at `INITIAL_ROOT` (`1`).
        None => PartitionKey::INITIAL_ROOT.get(),
    };
    if high_water == u64::MAX {
        return Err(Error::new(ErrorKind::IdExhausted));
    }
    let next = high_water + 1;
    let last = partition_key(high_water.saturating_add(u64::from(count)))?;
    txn.put(
        key,
        PersistentValue::PartitionKeyAllocator(PartitionKeyAllocator::new(last)),
    )
    .await?;
    Ok(PartitionKeyReservation {
        next: partition_key(next)?,
        last,
    })
}

/// Constructs a Partition Key from checked caller-validated arithmetic.
///
/// The reservation arithmetic above guarantees `1..=u64::MAX`; a violation is
/// an internal error, reported fail-closed.
fn partition_key(value: u64) -> Result<PartitionKey> {
    PartitionKey::new(value).map_err(|_| Error::new(ErrorKind::Corruption))
}
