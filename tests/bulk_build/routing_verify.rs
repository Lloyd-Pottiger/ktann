//! Offline graph-index integrity verification, independent of candidate traversal and cache.

use std::sync::{Arc, Mutex};

use bytes::Bytes;
use ktann::api::{Metric, PartitionKey, RuntimeConfig, VerifyIssueKind, VerifyOptions};
use ktann::runtime::Runtime;
use ktann::storage::ReadLogicalTxn;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::{self, LogicalKey, TreeKey};
use ktann::storage::values::{
    ChildEntry, GRAPH_MIN_NODES, GraphChunk, PartitionCentroid, PersistentValue, StoredHeader,
    ValueCodec,
};
use ktann_memory::MemoryBackend;

use crate::routing::{HNSW, SnapshotCut, build_graph_bearing, request};

async fn replace(memory: &MemoryBackend, key: Bytes, value: Option<Bytes>) {
    let mut txn = memory.begin_write().await.unwrap();
    match value {
        Some(value) => txn.put(key, value).await.unwrap(),
        None => txn.delete(key).await.unwrap(),
    }
    txn.commit().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_graph_partition_is_audited_even_after_warming_search() {
    let memory = MemoryBackend::new();
    // 9,600 records with leaf max=2 (~6,400 leaves) and internal (64, 2,048) yields >= 3
    // level-2 internal parents (all >= GRAPH_MIN_NODES, each with a persisted graph)
    // under a level-3 root (< GRAPH_MIN_NODES, which MUST have no persisted graph).
    let runtime = build_graph_bearing(memory.clone(), Metric::L2, 9_600, 64, 2_048).await;
    let index = runtime.open_index("routing").await.unwrap();
    index.search(request(HNSW, 128, false)).await.unwrap();
    let mut txn = ReadLogicalTxn::bootstrap(memory.begin_read().await.unwrap());
    let Some(PersistentValue::IndexManifest(manifest)) = txn
        .get(LogicalKey::Manifest(index.logical_index_id()))
        .await
        .unwrap()
    else {
        panic!()
    };
    let codec = ValueCodec::for_index(&manifest);
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let mut raw = memory.begin_read().await.unwrap();
    let page = raw
        .scan(
            &keys::index_range(index.logical_index_id()),
            ScanLimits {
                item_limit: 100_000,
                byte_limit: 16 << 20,
            },
        )
        .await
        .unwrap();
    assert!(page.next_start().is_none());
    let mut descriptors = Vec::new();
    let mut chunks = Vec::new();
    let mut centroids = Vec::new();
    let mut children = Vec::new();
    let mut actual_parent = std::collections::BTreeMap::new();
    let mut header_parent_hints = std::collections::BTreeMap::new();
    let mut leaf = None;
    let mut small_internal = None;
    for item in page.items() {
        let key = keys::decode_key(&[], item.key()).unwrap();
        match key {
            LogicalKey::GraphDescriptor { partition, .. } => {
                descriptors.push((partition, item.clone()));
            }
            LogicalKey::GraphChunk { partition, .. } => chunks.push((partition, item.clone())),
            LogicalKey::ChildEntry {
                partition, child, ..
            } => {
                assert!(
                    actual_parent.insert(child, partition).is_none(),
                    "each non-root partition must have a unique parent ChildEntry"
                );
                children.push((partition, item.clone()));
            }
            LogicalKey::Centroid { partition, .. } => centroids.push((partition, item.clone())),
            LogicalKey::Header { partition, .. } => {
                if let PersistentValue::PartitionHeader(h) =
                    codec.decode(&key, item.value().clone()).unwrap()
                {
                    header_parent_hints.insert(partition, h.parent_hint());
                    match h {
                        StoredHeader::Leaf(_) => leaf = Some(partition),
                        StoredHeader::Internal(h) if h.entry_count() < GRAPH_MIN_NODES => {
                            small_internal = Some(partition);
                        }
                        StoredHeader::Internal(_) => {}
                    }
                }
            }
            _ => {}
        }
    }
    drop(raw);
    assert!(
        descriptors.len() > 2,
        "exercise more than two graph parents"
    );
    assert!(
        centroids.is_empty(),
        "Bulk Build must never persist steady-state LogicalKey::Centroid keys"
    );
    // Verify exact advisory `parent_hint` across all 3 levels (covering the 3-level `lpar` path).
    let root = PartitionKey::new(1).unwrap();
    assert_eq!(
        header_parent_hints.get(&root),
        Some(&None),
        "root must have parent_hint == None"
    );
    assert_eq!(
        header_parent_hints.len(),
        actual_parent.len() + 1,
        "every non-root partition header must correspond to one incoming ChildEntry"
    );
    for (partition, hint) in &header_parent_hints {
        if *partition != root {
            assert_eq!(
                *hint,
                actual_parent.get(partition).copied(),
                "3-level Bulk Build partition {partition:?} parent_hint must match actual ChildEntry parent"
            );
        }
    }
    let small_internal =
        small_internal.expect("fixture must include a below-threshold internal partition");
    assert!(
        !descriptors.iter().any(|(p, _)| *p == small_internal),
        "below-threshold internal partition must not have a persisted GraphDescriptor"
    );
    // Delete every graph in turn, including parents a narrow search can omit.
    // A warm routing cache must not hide any missing persistent descriptor.
    for (partition, item) in &descriptors {
        replace(&memory, item.key().clone(), None).await;
        let report = index.verify(VerifyOptions::default()).await.unwrap();
        assert!(report.complete);
        assert!(
            report
                .issues
                .iter()
                .any(|issue| issue.kind == VerifyIssueKind::Reachability
                    && issue.partition_key == *partition),
            "{report:?}"
        );
        replace(&memory, item.key().clone(), Some(item.value().clone())).await;
    }
    // Missing and extra chunks, wrong-parent envelopes, stray graphs on leaves/small internals,
    // and corrupt topology.
    let (_, chunk) = &chunks[0];
    let (_, descriptor) = &descriptors[0];
    let mut corrupt = chunk.value().to_vec();
    *corrupt.last_mut().unwrap() ^= 1;
    let extra = Bytes::from(keys::graph_chunk_key(
        index.logical_index_id(),
        &tree,
        descriptors[0].0,
        99,
    ));
    let leaf_graph = Bytes::from(keys::graph_descriptor_key(
        index.logical_index_id(),
        &tree,
        leaf.unwrap(),
    ));
    let small_internal_graph = Bytes::from(keys::graph_descriptor_key(
        index.logical_index_id(),
        &tree,
        small_internal,
    ));
    let small_internal_chunk = Bytes::from(keys::graph_chunk_key(
        index.logical_index_id(),
        &tree,
        small_internal,
        0,
    ));
    let orphan_graph = Bytes::from(keys::graph_descriptor_key(
        index.logical_index_id(),
        &tree,
        PartitionKey::new(1_000_000).unwrap(),
    ));
    let stray_chunk_val = Bytes::from(
        codec
            .encode(&PersistentValue::GraphChunk(
                GraphChunk::new(Bytes::from_static(b"x")).unwrap(),
            ))
            .unwrap(),
    );
    let cases = [
        (chunk.key().clone(), None),
        (chunk.key().clone(), Some(Bytes::from(corrupt))),
        (
            descriptor.key().clone(),
            Some(descriptors[1].1.value().clone()),
        ),
        (extra, Some(stray_chunk_val.clone())),
        (leaf_graph, Some(descriptor.value().clone())),
        (small_internal_graph, Some(descriptor.value().clone())),
        (small_internal_chunk, Some(stray_chunk_val)),
        (orphan_graph, Some(descriptor.value().clone())),
    ];
    for (key, value) in cases {
        let original = memory
            .begin_read()
            .await
            .unwrap()
            .get(key.clone())
            .await
            .unwrap();
        replace(&memory, key.clone(), value).await;
        let report = index.verify(VerifyOptions::default()).await.unwrap();
        assert!(report.complete && !report.issues.is_empty(), "{report:?}");
        replace(&memory, key, original).await;
    }
    let (_, child) = children
        .iter()
        .find(|(parent, _)| descriptors.iter().any(|(p, _)| p == parent))
        .expect("child entry under a graph-bearing parent");
    let changed = codec
        .encode(&PersistentValue::ChildEntry(ChildEntry::new(vec![
            900.0;
            3
        ])))
        .unwrap();
    // Modifying a ChildEntry centroid breaks the parent Header's homomorphic
    // `child_digest` while keeping the graph's offline `base_keys` binding intact.
    replace(&memory, child.key().clone(), Some(Bytes::from(changed))).await;
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete
            && report
                .issues
                .iter()
                .any(|i| i.kind == VerifyIssueKind::Membership)
    );
    replace(&memory, child.key().clone(), Some(child.value().clone())).await;
    // Injecting a stray LogicalKey::Centroid on a Ready partition must be caught
    // as Reachability because Centroid keys exist only while ReceivingSplit.
    let stray_centroid_key = Bytes::from(keys::centroid_key(
        index.logical_index_id(),
        &tree,
        leaf.unwrap(),
    ));
    let stray_centroid = codec
        .encode(&PersistentValue::PartitionCentroid(
            PartitionCentroid::new(&[900.0; 3]).unwrap(),
        ))
        .unwrap();
    replace(
        &memory,
        stray_centroid_key.clone(),
        Some(Bytes::from(stray_centroid)),
    )
    .await;
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete
            && report
                .issues
                .iter()
                .any(|i| i.kind == VerifyIssueKind::Reachability)
    );
    replace(&memory, stray_centroid_key, None).await;
    // A structurally valid, binding-valid, checksum-valid graph with unreachable
    // layer-0 nodes (whose full reachability DFS is deferred on cold search under
    // ADR 0019) must still be caught by `Index::verify`.
    let (disconnected_parent, orig_desc_item) = &descriptors[0];
    let orig_desc_bytes = orig_desc_item.value();
    assert_eq!(orig_desc_bytes.len(), 1 + 4 + 8 + 16 + 16);
    let nodes = u32::from_be_bytes(orig_desc_bytes[1..5].try_into().unwrap());
    let parent_chunks: Vec<_> = chunks
        .iter()
        .filter(|(p, _)| p == disconnected_parent)
        .collect();
    assert_eq!(parent_chunks.len(), 1);
    let m = manifest.config().local_graph().unwrap().m() as u8;
    let n = nodes as usize;
    let orig_chunk_key = keys::decode_key(&[], parent_chunks[0].1.key()).unwrap();
    let PersistentValue::GraphChunk(orig_chunk) = codec
        .decode(&orig_chunk_key, parent_chunks[0].1.value().clone())
        .unwrap()
    else {
        panic!("expected graph chunk");
    };
    let orig_base_keys = &orig_chunk.bytes()[16..16 + n * 8];
    let mut disconnected_bytes = Vec::with_capacity(16 + n * 10);
    disconnected_bytes.extend_from_slice(&(nodes as u16).to_le_bytes());
    disconnected_bytes.push(m);
    disconnected_bytes.push(0); // max_level
    disconnected_bytes.extend_from_slice(&0_u16.to_le_bytes()); // entry
    disconnected_bytes.extend_from_slice(&0_u16.to_le_bytes()); // reserved
    disconnected_bytes.extend_from_slice(&0_u32.to_le_bytes()); // total_l0_edges
    disconnected_bytes.extend_from_slice(&0_u32.to_le_bytes()); // total_upper_edges
    disconnected_bytes.extend_from_slice(orig_base_keys);
    disconnected_bytes.resize(16 + n * 10, 0); // all levels 0, all layer-0 degrees 0
    let mut payload_hash = xxhash_rust::xxh3::Xxh3::with_seed(0x4b54_414e_4e01_6703);
    payload_hash.update(&disconnected_bytes);
    // Patch only `bytes` (5..13) and `checksum` (29..45), preserving `nodes`
    // and `binding` intact.
    let mut encoded_disc_desc = orig_desc_bytes.to_vec();
    encoded_disc_desc[5..13].copy_from_slice(&(disconnected_bytes.len() as u64).to_be_bytes());
    encoded_disc_desc[29..45].copy_from_slice(&payload_hash.digest128().to_le_bytes());
    let orig_desc_key = keys::decode_key(&[], orig_desc_item.key()).unwrap();
    codec
        .decode(&orig_desc_key, Bytes::from(encoded_disc_desc.clone()))
        .expect("patched descriptor must decode cleanly");
    let encoded_disc_chunk = codec
        .encode(&PersistentValue::GraphChunk(
            GraphChunk::new(Bytes::from(disconnected_bytes)).unwrap(),
        ))
        .unwrap();
    replace(
        &memory,
        orig_desc_item.key().clone(),
        Some(Bytes::from(encoded_disc_desc)),
    )
    .await;
    replace(
        &memory,
        parent_chunks[0].1.key().clone(),
        Some(Bytes::from(encoded_disc_chunk)),
    )
    .await;
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete
            && report.issues.iter().any(|i| {
                i.kind == VerifyIssueKind::InvalidEncoding
                    && i.partition_key == *disconnected_parent
            }),
        "Index::verify must audit deferred layer-0 reachability DFS: {report:?}"
    );
    replace(
        &memory,
        orig_desc_item.key().clone(),
        Some(orig_desc_item.value().clone()),
    )
    .await;
    replace(
        &memory,
        parent_chunks[0].1.key().clone(),
        Some(parent_chunks[0].1.value().clone()),
    )
    .await;
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(report.complete && report.issues.is_empty(), "{report:?}");
    // A partial graph or tree must never be finalized into invented issues.
    for bytes in [1, 16 * 1024, 128 * 1024] {
        let bounded = index
            .verify(
                VerifyOptions::default()
                    .with_memory_limit_bytes(bytes)
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(bounded.issues.is_empty(), "{bounded:?}");
        if bytes == 1 {
            assert!(!bounded.complete);
        }
    }
    let bounded = index
        .verify(
            VerifyOptions::default()
                .with_object_limit(report.objects.total - 1)
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(!bounded.complete && bounded.issues.is_empty());
    for (_, item) in descriptors.iter().take(2) {
        replace(&memory, item.key().clone(), None).await;
    }
    let bounded = index
        .verify(VerifyOptions::default().with_issue_limit(1).unwrap())
        .await
        .unwrap();
    assert!(!bounded.complete && bounded.issues.len() == 1);
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn graph_verify_is_snapshot_bound_and_read_only() {
    let memory = MemoryBackend::new();
    let builder = build_graph_bearing(memory.clone(), Metric::L2, 2_560, 64, 2_048).await;
    let delete = Arc::new(Mutex::new(None));
    let runtime = Runtime::new(
        SnapshotCut {
            memory: memory.clone(),
            delete: delete.clone(),
        },
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap();
    let index = runtime.open_index("routing").await.unwrap();
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let key = Bytes::from(keys::graph_chunk_key(
        index.logical_index_id(),
        &tree,
        PartitionKey::new(1).unwrap(),
        0,
    ));
    *delete.lock().unwrap() = Some(key.clone());
    let old = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(old.complete && old.issues.is_empty(), "{old:?}");
    let current = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(current.complete && !current.issues.is_empty());
    assert_eq!(
        memory.begin_read().await.unwrap().get(key).await.unwrap(),
        None
    );
    runtime.shutdown().await.unwrap();
    builder.shutdown().await.unwrap();
}
