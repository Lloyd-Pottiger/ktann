//! Shared builders for index/tree fixtures and typed transactions in tests.

use bytes::Bytes;
use ktann::api::{
    DataType, FieldId, FieldSchema, IndexConfig, IndexName, LogicalIndexId, Metric, PartitionKey,
    TreeId, Value,
};
use ktann::storage::backend::{Backend, WriteTxn};
use ktann::storage::keys::{self, TreeKey, VerifyKey};
use ktann::storage::values::{
    IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry, KeyAllocator, LeafCounter,
    StoredHeader,
};
use ktann::storage::{ReadLogicalTxn, WriteLogicalTxn, topology, tree_manifest};

use super::MemoryBackend;

pub use ktann::storage::topology::header_entries;

/// One owned raw leaf drain move for fixtures that stage relocation by hand;
/// [`Self::entry`] lends it as the borrowed form relocation consumes.
pub struct LeafMove {
    pub record_id: Bytes,
    pub raw_leaf_entry: Bytes,
    pub target: PartitionKey,
    pub routing: Box<[f32]>,
}

impl LeafMove {
    /// Borrows this move as a relocation entry.
    pub fn entry(&self) -> topology::RawLeafDrainEntry<'_> {
        topology::RawLeafDrainEntry {
            record_id: self.record_id.clone(),
            raw_leaf_entry: self.raw_leaf_entry.clone(),
            target: self.target,
            routing: &self.routing,
        }
    }
}

/// Adds a `LeafCounter` for every leaf `Header` in `entries` that lacks one,
/// counting the fixture's own Leaf Entries for that partition (epoch 0).
///
/// Hand-built topologies seed leaf structure through `StoredHeader`; this
/// keeps their exact count consistent with the entries they also seed.
pub fn complete_leaf_counters(entries: &mut Vec<(Bytes, Bytes)>) {
    use std::collections::BTreeMap;
    let mut leaves = BTreeMap::new();
    let mut counters = std::collections::BTreeSet::new();
    let mut counts: BTreeMap<_, u64> = BTreeMap::new();
    for (key, value) in entries.iter() {
        let Ok(decoded_key) = keys::decode_for_verify(&[], key) else {
            continue;
        };
        match decoded_key {
            VerifyKey::Header {
                index,
                tree_id,
                partition,
            } if matches!(StoredHeader::decode(value), Ok(StoredHeader::Leaf(_))) => {
                leaves.insert((index, tree_id, partition), ());
            }
            VerifyKey::LeafCounter {
                index,
                tree_id,
                partition,
            } => {
                counters.insert((index, tree_id, partition));
            }
            VerifyKey::LeafEntry {
                index,
                tree_id,
                partition,
                ..
            } => {
                *counts.entry((index, tree_id, partition)).or_default() += 1;
            }
            _ => {}
        }
    }
    for (leaf, ()) in leaves {
        if counters.contains(&leaf) {
            continue;
        }
        let count = counts.get(&leaf).copied().unwrap_or(0);
        let (index, tree_id, partition) = leaf;
        entries.push((
            Bytes::from(keys::leaf_counter_key(index, tree_id, partition)),
            Bytes::from(LeafCounter::new(count, 0).encode()),
        ));
    }
}

/// Puts one fixture entry; putting an internal `Header` also deletes the
/// partition's `LeafCounter`, so a fixture can deepen a leaf into an internal
/// partition.
pub async fn put_seed<T: WriteTxn>(txn: &mut WriteLogicalTxn<'_, T>, key: Bytes, value: Bytes) {
    if let Ok(VerifyKey::Header {
        index,
        tree_id,
        partition,
    }) = keys::decode_for_verify(&[], &key)
        && matches!(StoredHeader::decode(&value), Ok(StoredHeader::Internal(_)))
    {
        let [_, counter_key] = topology::header_keys(index, tree_id, partition);
        txn.delete_bytes(counter_key)
            .await
            .expect("delete leaf counter");
    }
    txn.put_bytes(key, value).await.expect("put fixture entry");
}

/// A nonzero Logical Index ID for fixtures.
pub fn id(value: u64) -> LogicalIndexId {
    LogicalIndexId::new(value).expect("test Logical Index ID is nonzero")
}

/// A nonzero Partition Key for fixtures.
pub fn pk(value: u64) -> PartitionKey {
    PartitionKey::new(value).expect("test Partition Key is nonzero")
}

/// A nonzero Tree ID for fixtures.
pub fn tid(value: u64) -> TreeId {
    TreeId::new(value).expect("test Tree ID is nonzero")
}

/// Reads a committed tree's numeric `TreeId` from its `TreeManifest`, if it
/// exists.
pub async fn try_tree_id_of<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> Option<TreeId> {
    let mut txn = read_txn(backend, manifest).await;
    tree_manifest::read_tree_manifest(&mut txn, key)
        .await
        .expect("read tree manifest")
        .map(|tm| tm.tree_id())
}

/// Reads a committed tree's numeric `TreeId` from its `TreeManifest`.
pub async fn tree_id_of<B: Backend>(
    backend: &B,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> TreeId {
    try_tree_id_of(backend, manifest, key)
        .await
        .expect("tree manifest must exist")
}

/// A one-dimensional L2 index with one I64 field that is also the Tree Key.
///
/// Rotation is the identity at dimension 1, so routing distances are plain
/// squared differences and trained centroids are plain arithmetic means;
/// fixtures need no numeric setup.
pub fn manifest() -> IndexManifest {
    let config = IndexConfig::new(1, Metric::L2)
        .expect("valid config")
        .with_fields(vec![FieldSchema::new("a", DataType::I64).expect("field")])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields");
    IndexManifest::new(IndexLifecycle::Active, id(7), config, [7; 32]).expect("valid manifest")
}

/// The canonical Tree Key of one I64 field value.
pub fn tree_key(value: i64) -> TreeKey {
    TreeKey::encode(&[DataType::I64], &[Value::I64(value)]).expect("canonical key")
}

/// Writes one raw key/value pair in its own commit, bypassing every codec so
/// a test can plant malformed or stray bytes.
pub async fn raw_put(backend: &MemoryBackend, key: Vec<u8>, value: Bytes) {
    let mut txn = backend.begin_write().await.expect("begin write");
    txn.put(Bytes::from(key), value).await.expect("raw put");
    txn.commit().await.expect("commit raw put");
}

/// Begins a typed write transaction bound to `manifest`.
pub async fn write_txn<'b, 'm, B: Backend>(
    backend: &'b B,
    manifest: &'m IndexManifest,
) -> WriteLogicalTxn<'m, B::WriteTxn<'b>> {
    let raw = backend.begin_write().await.expect("begin write");
    WriteLogicalTxn::for_index(
        raw,
        manifest,
        backend.hard_limits(),
        backend.admission_budget(),
    )
}

/// Begins a typed read transaction bound to `manifest`.
pub async fn read_txn<'b, 'm, B: Backend>(
    backend: &'b B,
    manifest: &'m IndexManifest,
) -> ReadLogicalTxn<'m, B::ReadTxn<'b>> {
    let raw = backend.begin_read().await.expect("begin read");
    ReadLogicalTxn::for_index(raw, manifest)
}

/// Seeds `KeyAllocator(1)` for standalone whitebox fixtures that bypass
/// `Runtime::create_index`.
pub async fn seed_key_allocator(backend: &MemoryBackend, manifest: &IndexManifest) {
    let mut txn = write_txn(backend, manifest).await;
    let key = Bytes::from(keys::key_allocator_key(manifest.logical_index_id()));
    if txn
        .get_raw(key.clone())
        .await
        .expect("read allocator")
        .is_none()
    {
        txn.put_bytes(
            key,
            Bytes::from(KeyAllocator::new(1).expect("initial allocator").encode()),
        )
        .await
        .expect("put allocator");
        txn.commit().await.expect("commit allocator");
    } else {
        txn.rollback().await;
    }
}

/// Installs the tree's Tree Manifest, Tree Reverse, and initial leaf root so
/// fixtures can grow the root shape from a committed empty root, returning the
/// allocated `TreeId`.
pub async fn create_committed_tree(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    key: &TreeKey,
) -> TreeId {
    seed_key_allocator(backend, manifest).await;
    let mut txn = write_txn(backend, manifest).await;
    let creation =
        tree_manifest::create_tree(&mut txn, key, &vec![0.0; manifest.config().dimension()])
            .await
            .expect("create tree");
    txn.commit().await.expect("commit tree");
    match creation {
        tree_manifest::TreeCreation::Created(tree_id) => tree_id,
        tree_manifest::TreeCreation::AlreadyExists(tm) => tm.tree_id(),
        other => panic!("unexpected TreeCreation {other:?}"),
    }
}

/// Seeds the Index ID allocator, Index Name directory, Manifest, and initial
/// `KeyAllocator` rows of one named index holding `config`, committing each in
/// its own transaction.
pub async fn seed_named_index(
    backend: &MemoryBackend,
    name: &IndexName,
    logical_index_id: LogicalIndexId,
    lifecycle: IndexLifecycle,
    config: IndexConfig,
) -> IndexManifest {
    let manifest =
        IndexManifest::new(lifecycle, logical_index_id, config, [3; 32]).expect("valid manifest");
    for (key, value) in [
        (
            Bytes::from(keys::index_id_allocator_key()),
            Bytes::from(IndexIdAllocator::new(logical_index_id.get()).encode()),
        ),
        (
            Bytes::from(keys::name_directory_key(name)),
            Bytes::from(IndexNameEntry::new(logical_index_id).encode()),
        ),
        (
            Bytes::from(keys::manifest_key(logical_index_id)),
            Bytes::from(manifest.encode().expect("encode manifest")),
        ),
        (
            Bytes::from(keys::key_allocator_key(logical_index_id)),
            Bytes::from(KeyAllocator::new(1).expect("initial allocator").encode()),
        ),
    ] {
        let raw = backend.begin_write().await.expect("begin write");
        let limits = backend.hard_limits();
        let budget = backend.admission_budget();
        let mut txn = WriteLogicalTxn::bootstrap(raw, limits, budget);
        txn.put_bytes(key, value)
            .await
            .expect("put lifecycle value");
        txn.commit().await.expect("commit lifecycle value");
    }
    manifest
}
