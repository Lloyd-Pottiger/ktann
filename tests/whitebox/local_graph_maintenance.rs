//! Decoupled async Local HNSW maintenance, `ChildDelta` catch-up, graph builds
//! for promoted split targets, livelock-free `graph_epoch` publication, and
//! cache-warmth determinism tests.

use bytes::Bytes;
use ktann::api::{
    CompareOp, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, LocalGraphConfig, Metric,
    PartitionKey, Predicate, Record, RoutingMode, RuntimeConfig, SearchOptions, SearchRequest,
    Value, VerifyOptions,
};
use ktann::maintenance::{fixup, split};
use ktann::runtime::{GraphMaintenance, RetryPolicy, Runtime};
use ktann::storage::backend::{Backend as _, ReadOps as _, ScanLimits, WriteTxn as _};
use ktann::storage::keys::{
    LogicalKey, TreeKey, child_delta_key, child_entry_key, decode_key, header_key, index_range,
};
use ktann::storage::values::{
    CHILD_DELTA_WINDOW, GRAPH_MIN_NODES, IndexManifest, PartitionHeader, PartitionState,
    PartitionTransition, PersistentValue, StoredHeader, ValueCodec, graph_drift_soft,
};

use crate::support::builders::pk;
use crate::support::topology_probe::{header_of, root_of, scan_child_entries, state_of};
use crate::support::{CommitFault, CommitOutcome, MemoryBackend, read_manifest};

fn aborted_commits(backend: &MemoryBackend) -> usize {
    backend
        .history()
        .into_iter()
        .filter(|entry| entry.outcome == CommitOutcome::Aborted)
        .count()
}

async fn advance(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree: &TreeKey,
    partition: PartitionKey,
    executor: &GraphMaintenance,
) {
    fixup::advance_partition(
        backend,
        manifest,
        tree,
        partition,
        &RetryPolicy::for_fixup(&RuntimeConfig::default()),
        Some(executor),
    )
    .await
    .expect("advance partition");
}

async fn complete_split(
    backend: &MemoryBackend,
    manifest: &IndexManifest,
    tree: &TreeKey,
    partition: PartitionKey,
    executor: &GraphMaintenance,
) {
    for _ in 0..8_192 {
        advance(backend, manifest, tree, partition, executor).await;
        if header_of(backend, manifest, tree, partition)
            .await
            .is_none()
        {
            return;
        }
    }
    panic!("split did not complete for {partition:?}");
}

async fn count_graph_keys(
    backend: &MemoryBackend,
    index_id: ktann::api::LogicalIndexId,
    target: PartitionKey,
) -> (usize, usize) {
    let mut raw = backend.begin_read().await.unwrap();
    let page = raw
        .scan(
            &index_range(index_id),
            ScanLimits {
                item_limit: 200_000,
                byte_limit: 32 << 20,
            },
        )
        .await
        .unwrap();
    let mut descriptors = 0_usize;
    let mut chunks = 0_usize;
    for item in page.items() {
        match decode_key(&[], item.key()).unwrap() {
            LogicalKey::GraphDescriptor { partition, .. } if partition == target => {
                descriptors += 1;
            }
            LogicalKey::GraphChunk { partition, .. } if partition == target => {
                chunks += 1;
            }
            _ => {}
        }
    }
    (descriptors, chunks)
}

async fn list_child_delta_epochs(
    backend: &MemoryBackend,
    index_id: ktann::api::LogicalIndexId,
    target: PartitionKey,
) -> Vec<u64> {
    let mut raw = backend.begin_read().await.unwrap();
    let page = raw
        .scan(
            &index_range(index_id),
            ScanLimits {
                item_limit: 200_000,
                byte_limit: 32 << 20,
            },
        )
        .await
        .unwrap();
    let mut epochs = Vec::new();
    for item in page.items() {
        if let LogicalKey::ChildDelta {
            partition, epoch, ..
        } = decode_key(&[], item.key()).unwrap()
            && partition == target
        {
            epochs.push(epoch);
        }
    }
    epochs
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn receiving_split_internal_parent_accepts_child_split_without_blocking() {
    let backend = MemoryBackend::default();
    let runtime_config = RuntimeConfig::default().with_maintenance(0, 1).unwrap();
    let runtime = Runtime::new(backend.clone(), runtime_config.clone()).unwrap();
    let index = runtime
        .create_index(
            "nested-graph-split",
            IndexConfig::new(1, Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(1, 4)
                .unwrap()
                .with_internal_partition_entries(1, 4)
                .unwrap()
                .with_local_graph(LocalGraphConfig::new(2, 4, [13; 32]).unwrap()),
        )
        .await
        .unwrap();
    for id in 0_u64..48 {
        index
            .upsert(
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vec![id as f32],
                    vec![],
                )
                .unwrap(),
            )
            .await
            .unwrap();
    }
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let executor =
        GraphMaintenance::new(&runtime_config, tokio_util::sync::CancellationToken::new());
    complete_split(&backend, &manifest, &tree, pk(1), &executor).await;
    let root = root_of(&backend, &manifest, &tree).await;

    for _ in 0..3 {
        let mut leaves = Vec::new();
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
            let header = header_of(&backend, &manifest, &tree, child).await.unwrap();
            leaves.push((header.entry_count(), child));
        }
        let (_, leaf) = leaves.into_iter().max().unwrap();
        complete_split(&backend, &manifest, &tree, leaf, &executor).await;
    }

    // Atomically expose + drain one batch directly (without finalizing) so
    // `root` stays `DrainingSplit` (under the new level-3 root) and both
    // targets are `ReceivingSplit` holding leaves.
    advance(&backend, &manifest, &tree, root, &executor).await;
    let retry = RetryPolicy::for_fixup(&runtime_config);
    assert!(matches!(
        split::drain_batch(&backend, &manifest, &tree, root, &retry)
            .await
            .unwrap(),
        split::DrainStep::Drained { moved, .. } if moved > 0
    ));
    let PartitionTransition::DrainingSplit { left, right } =
        state_of(&backend, &manifest, &tree, root).await.unwrap()
    else {
        panic!("internal root must be draining");
    };
    let mut nested = None;
    for parent in [left, right] {
        let header = header_of(&backend, &manifest, &tree, parent).await.unwrap();
        assert_eq!(header.state(), PartitionState::ReceivingSplit);
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, parent).await {
            if header_of(&backend, &manifest, &tree, child)
                .await
                .unwrap()
                .entry_count()
                > 4
            {
                nested = Some((parent, child));
                break;
            }
        }
    }
    let (parent, child) = nested.expect("receiving parent with overfull child");

    // With decoupled graphs and unified topology, child split completes directly
    // into its `ReceivingSplit` parent without waiting on parent completion.
    complete_split(&backend, &manifest, &tree, child, &executor).await;
    assert!(header_of(&backend, &manifest, &tree, child).await.is_none());
    assert_eq!(
        header_of(&backend, &manifest, &tree, parent)
            .await
            .unwrap()
            .state(),
        PartitionState::ReceivingSplit
    );

    complete_split(&backend, &manifest, &tree, root, &executor).await;
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    assert_eq!(report.objects.vector_records, 48);
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sibling_and_distinct_parent_splits_and_missing_edge_corruption() {
    let backend = MemoryBackend::default();
    let config = RuntimeConfig::default().with_maintenance(2, 32).unwrap();
    let runtime =
        Runtime::new(backend.clone(), crate::support::manual_maintenance_config()).unwrap();
    let index = runtime
        .create_index(
            "distinct-parent-graph-splits",
            IndexConfig::new(1, Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(1, 4)
                .unwrap()
                .with_internal_partition_entries(1, 4)
                .unwrap()
                .with_local_graph(LocalGraphConfig::new(2, 4, [23; 32]).unwrap()),
        )
        .await
        .unwrap();
    for id in 0_u64..64 {
        index
            .upsert(
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vec![id as f32],
                    vec![],
                )
                .unwrap(),
            )
            .await
            .unwrap();
    }
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let executor = GraphMaintenance::new(&config, tokio_util::sync::CancellationToken::new());

    // Build a 3-level tree with two Ready level-2 internal parents.
    complete_split(&backend, &manifest, &tree, pk(1), &executor).await;
    let root_l2 = root_of(&backend, &manifest, &tree).await;
    for _ in 0..3 {
        let mut leaves = Vec::new();
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root_l2).await {
            let header = header_of(&backend, &manifest, &tree, child).await.unwrap();
            leaves.push((header.entry_count(), child));
        }
        let (_, leaf) = leaves.into_iter().max().unwrap();
        complete_split(&backend, &manifest, &tree, leaf, &executor).await;
    }
    complete_split(&backend, &manifest, &tree, root_l2, &executor).await;
    let root_l3 = root_of(&backend, &manifest, &tree).await;
    let parents: Vec<_> = scan_child_entries(&backend, &manifest, &tree, root_l3)
        .await
        .into_iter()
        .map(|(child, _)| child)
        .collect();
    assert_eq!(parents.len(), 2);
    let (parent_a, parent_b) = (parents[0], parents[1]);

    let pick_overfull_child = |parent| {
        let backend = &backend;
        let manifest = &manifest;
        let tree = &tree;
        async move {
            for (child, _) in scan_child_entries(backend, manifest, tree, parent).await {
                if header_of(backend, manifest, tree, child)
                    .await
                    .unwrap()
                    .entry_count()
                    > 4
                {
                    return child;
                }
            }
            panic!("expected an overfull leaf under {parent:?}");
        }
    };
    let leaf_a = pick_overfull_child(parent_a).await;
    let leaf_b = pick_overfull_child(parent_b).await;

    // Pre-cancelled advance stops before scanning the Ready source Leaf for training.
    let cancellation = tokio_util::sync::CancellationToken::new();
    cancellation.cancel();
    let cancelled = GraphMaintenance::new(&config, cancellation);
    let scans = backend.operation_counts().scan;
    let err = fixup::advance_partition(
        &backend,
        &manifest,
        &tree,
        leaf_a,
        &RetryPolicy::for_fixup(&config),
        Some(&cancelled),
    )
    .await
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Cancelled);
    assert_eq!(backend.operation_counts().scan, scans);

    // A missing incoming edge on `leaf_a` fails closed as Corruption during exposure.
    let edge_a = Bytes::from(child_entry_key(
        manifest.logical_index_id(),
        &tree,
        parent_a,
        leaf_a,
    ));
    let mut raw = backend.begin_write().await.unwrap();
    let saved_edge_a = raw.get(edge_a.clone()).await.unwrap().unwrap();
    raw.delete(edge_a.clone()).await.unwrap();
    raw.commit().await.unwrap();
    let err = fixup::advance_partition(
        &backend,
        &manifest,
        &tree,
        leaf_a,
        &RetryPolicy::for_fixup(&config),
        Some(&executor),
    )
    .await
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Corruption);
    let mut raw = backend.begin_write().await.unwrap();
    raw.put(edge_a, saved_edge_a).await.unwrap();
    raw.commit().await.unwrap();

    // Expose both targets sequentially (standalone advance without RuntimeInner
    // reserves keys from TreeManifest), then drain and finalize concurrently
    // under distinct parents with zero cross-parent write retries.
    advance(&backend, &manifest, &tree, leaf_a, &executor).await;
    advance(&backend, &manifest, &tree, leaf_b, &executor).await;

    // Distinct parent completions incur zero cross-parent write retries.
    let retries_before = aborted_commits(&backend);
    tokio::join!(
        complete_split(&backend, &manifest, &tree, leaf_a, &executor),
        complete_split(&backend, &manifest, &tree, leaf_b, &executor),
    );
    assert_eq!(aborted_commits(&backend) - retries_before, 0);

    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    assert_eq!(report.objects.vector_records, 64);
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn online_maintenance_creates_and_drops_graph_async_across_min_nodes_threshold() {
    let backend = MemoryBackend::default();
    let runtime_config = RuntimeConfig::default().with_maintenance(0, 1).unwrap();
    let runtime = Runtime::new(backend.clone(), runtime_config.clone()).unwrap();
    let index = runtime
        .create_index(
            "threshold-crossing-online",
            IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(1, 2)
                .unwrap()
                .with_internal_partition_entries(1, 2 * GRAPH_MIN_NODES)
                .unwrap()
                .with_local_graph(LocalGraphConfig::new(4, 32, [31; 32]).unwrap()),
        )
        .await
        .unwrap();
    let total_records = u64::from(2 * GRAPH_MIN_NODES) + 8;
    for id in 0..total_records {
        index
            .upsert(
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vec![id as f32, ((id * 7) % 13) as f32],
                    vec![],
                )
                .unwrap(),
            )
            .await
            .unwrap();
    }
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let executor =
        GraphMaintenance::new(&runtime_config, tokio_util::sync::CancellationToken::new());

    // Split root leaf -> level 2 (2 children), then split leaves until
    // `GRAPH_MIN_NODES - 1` children.
    complete_split(&backend, &manifest, &tree, pk(1), &executor).await;
    let root = root_of(&backend, &manifest, &tree).await;
    while header_of(&backend, &manifest, &tree, root)
        .await
        .unwrap()
        .entry_count()
        < GRAPH_MIN_NODES - 1
    {
        let mut leaves = Vec::new();
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
            let hdr = header_of(&backend, &manifest, &tree, child).await.unwrap();
            leaves.push((hdr.entry_count(), child));
        }
        let (_, leaf) = leaves.into_iter().max().unwrap();
        complete_split(&backend, &manifest, &tree, leaf, &executor).await;
    }
    assert_eq!(
        count_graph_keys(&backend, index.logical_index_id(), root).await,
        (0, 0),
        "fewer than GRAPH_MIN_NODES children must have zero persisted graph keys"
    );

    // Crossing to GRAPH_MIN_NODES does NOT synchronously build root's graph; root stays
    // `graph_epoch == 0` until async graph maintenance builds it.
    let mut leaves = Vec::new();
    for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
        let hdr = header_of(&backend, &manifest, &tree, child).await.unwrap();
        leaves.push((hdr.entry_count(), child));
    }
    let (_, leaf_to_split) = leaves.into_iter().max().unwrap();
    complete_split(&backend, &manifest, &tree, leaf_to_split, &executor).await;
    let root_before_build = header_of(&backend, &manifest, &tree, root).await.unwrap();
    assert_eq!(root_before_build.entry_count(), GRAPH_MIN_NODES);
    assert_eq!(
        root_before_build.graph_epoch(),
        0,
        "leaf split must never synchronously build parent graph"
    );
    assert_eq!(
        count_graph_keys(&backend, index.logical_index_id(), root).await,
        (0, 0)
    );
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(report.complete && report.issues.is_empty(), "{report:?}");

    // Now async graph maintenance builds the graph without bumping cache_epoch.
    advance(&backend, &manifest, &tree, root, &executor).await;
    assert_eq!(
        header_of(&backend, &manifest, &tree, root)
            .await
            .unwrap()
            .graph_epoch(),
        root_before_build.cache_epoch()
    );
    let root_after_build = header_of(&backend, &manifest, &tree, root).await.unwrap();
    assert_eq!(
        root_after_build.cache_epoch(),
        root_before_build.cache_epoch(),
        "async graph publish must not bump cache_epoch"
    );
    assert_eq!(
        root_after_build.graph_epoch(),
        root_before_build.cache_epoch()
    );
    let (descs, chunks) = count_graph_keys(&backend, index.logical_index_id(), root).await;
    assert_eq!(descs, 1);
    assert!(chunks >= 1);
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(report.complete && report.issues.is_empty(), "{report:?}");

    // Empty one leaf and merge it away, crossing below GRAPH_MIN_NODES.
    // Merge does not synchronously drop the graph; asynchronous graph maintenance drops it.
    let target_leaf = scan_child_entries(&backend, &manifest, &tree, root)
        .await
        .first()
        .unwrap()
        .0;
    let mut raw = backend.begin_read().await.unwrap();
    let page = raw
        .scan(
            &index_range(index.logical_index_id()),
            ScanLimits {
                item_limit: 200_000,
                byte_limit: 16 << 20,
            },
        )
        .await
        .unwrap();
    let mut doomed_ids = Vec::new();
    for item in page.items() {
        if let LogicalKey::LeafEntry { partition, id, .. } = decode_key(&[], item.key()).unwrap()
            && partition == target_leaf
        {
            doomed_ids.push(id);
        }
    }
    drop(raw);
    for doomed in doomed_ids {
        assert!(index.delete(doomed).await.unwrap());
    }
    complete_split(&backend, &manifest, &tree, target_leaf, &executor).await;
    let root_shrunk = header_of(&backend, &manifest, &tree, root).await.unwrap();
    assert_eq!(root_shrunk.entry_count(), GRAPH_MIN_NODES - 1);
    assert!(
        root_shrunk.graph_epoch() > 0,
        "merge must leave stale graph until async drop"
    );

    // Search works cleanly even with stale graph + tombstoned child before drop.
    for mode in [RoutingMode::Exact, RoutingMode::PartitionLocalHnsw] {
        let mut options = SearchOptions::default()
            .with_routing_mode(mode)
            .with_leaf_beam_size(8)
            .unwrap();
        if mode == RoutingMode::PartitionLocalHnsw {
            options = options.with_ef_search(32).unwrap();
        }
        let out = index
            .search(
                SearchRequest::new(vec![0.0, 0.0], 4)
                    .unwrap()
                    .with_options(options),
            )
            .await
            .unwrap();
        assert_eq!(out.hits.len(), 4);
    }

    // Async drop clears GraphDescriptor + GraphChunks without bumping cache_epoch.
    advance(&backend, &manifest, &tree, root, &executor).await;
    let root_dropped = header_of(&backend, &manifest, &tree, root).await.unwrap();
    assert_eq!(root_dropped.cache_epoch(), root_shrunk.cache_epoch());
    assert_eq!(root_dropped.graph_epoch(), 0);
    assert_eq!(root_dropped.graph_edits(), 0);
    assert_eq!(
        count_graph_keys(&backend, index.logical_index_id(), root).await,
        (0, 0),
        "async drop must delete GraphDescriptor and all GraphChunks"
    );
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(report.complete && report.issues.is_empty(), "{report:?}");
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn split_targets_promote_without_graphs_then_build_and_livelock_free_graph_commit() {
    use ktann::storage::keys::maintenance_hint_key;

    let backend = MemoryBackend::default();
    let runtime_config = RuntimeConfig::default().with_maintenance(0, 1).unwrap();
    let runtime = Runtime::new(backend.clone(), runtime_config.clone()).unwrap();
    let index = runtime
        .create_index(
            "pre-ready-and-livelock",
            IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(1, 2)
                .unwrap()
                .with_internal_partition_entries(64, 2 * GRAPH_MIN_NODES + 12)
                .unwrap()
                .with_local_graph(LocalGraphConfig::new(4, 32, [41; 32]).unwrap()),
        )
        .await
        .unwrap();

    // Seed enough records that splitting leaves produces `max_internal + 1` leaves,
    // ensuring both split targets of level-2 root pk(1) get `>= GRAPH_MIN_NODES` children.
    let total_records = u64::from(4 * GRAPH_MIN_NODES) + 30;
    for id in 0..total_records {
        index
            .upsert(
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vec![id as f32, ((id * 13) % 19) as f32],
                    vec![],
                )
                .unwrap(),
            )
            .await
            .unwrap();
    }
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let executor =
        GraphMaintenance::new(&runtime_config, tokio_util::sync::CancellationToken::new());
    let retry = RetryPolicy::for_fixup(&runtime_config);

    // Split root leaf -> level 2, then grow level-2 root past `max_internal`.
    complete_split(&backend, &manifest, &tree, pk(1), &executor).await;
    let root_l2 = root_of(&backend, &manifest, &tree).await;
    while header_of(&backend, &manifest, &tree, root_l2)
        .await
        .unwrap()
        .entry_count()
        < 2 * GRAPH_MIN_NODES + 64
    {
        let mut leaves = Vec::new();
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root_l2).await {
            let hdr = header_of(&backend, &manifest, &tree, child).await.unwrap();
            leaves.push((hdr.entry_count(), child));
        }
        let (_, leaf) = leaves.into_iter().max().unwrap();
        complete_split(&backend, &manifest, &tree, leaf, &executor).await;
    }

    // Atomically expose + drain level-2 root via low-level
    // `split::drain_batch` until `source.entry_count == 0`, stopping before
    // finalization.
    advance(&backend, &manifest, &tree, root_l2, &executor).await;
    let root_l3 = root_of(&backend, &manifest, &tree).await;
    assert_ne!(root_l3, root_l2);
    let PartitionTransition::DrainingSplit { left, right } =
        state_of(&backend, &manifest, &tree, root_l2).await.unwrap()
    else {
        panic!("former root must be DrainingSplit");
    };
    while header_of(&backend, &manifest, &tree, root_l2)
        .await
        .unwrap()
        .entry_count()
        > 0
    {
        split::drain_batch(&backend, &manifest, &tree, root_l2, &retry)
            .await
            .unwrap();
    }
    let left_hdr = header_of(&backend, &manifest, &tree, left).await.unwrap();
    let right_hdr = header_of(&backend, &manifest, &tree, right).await.unwrap();
    assert_eq!(left_hdr.state(), PartitionState::ReceivingSplit);
    assert_eq!(right_hdr.state(), PartitionState::ReceivingSplit);
    assert!(left_hdr.entry_count() >= GRAPH_MIN_NODES);
    assert!(right_hdr.entry_count() >= GRAPH_MIN_NODES);
    assert_eq!(left_hdr.graph_epoch(), 0);
    assert_eq!(right_hdr.graph_epoch(), 0);

    // Finalization never waits on graph builds: both eligible targets become
    // `Ready` at `graph_epoch == 0` with their MaintenanceHint marked in the
    // same commit, and route exactly until their own builds commit.
    advance(&backend, &manifest, &tree, root_l2, &executor).await;
    assert!(
        header_of(&backend, &manifest, &tree, root_l2)
            .await
            .is_none()
    );
    let root_promoted = header_of(&backend, &manifest, &tree, root_l3)
        .await
        .unwrap();
    assert_eq!(root_promoted.level(), 3);
    assert_eq!(root_promoted.state(), PartitionState::Ready);
    for target in [left, right] {
        let h = header_of(&backend, &manifest, &tree, target).await.unwrap();
        assert_eq!(h.state(), PartitionState::Ready);
        assert_eq!(h.graph_epoch(), 0);
        assert_eq!(
            count_graph_keys(&backend, index.logical_index_id(), target).await,
            (0, 0)
        );
        let hint = Bytes::from(maintenance_hint_key(
            index.logical_index_id(),
            &tree,
            target,
        ));
        let mut raw = backend.begin_read().await.unwrap();
        assert!(
            raw.get(hint).await.unwrap().is_some(),
            "promoting graph-eligible target {target:?} must mark its MaintenanceHint"
        );
    }

    // Each target then builds like any `Ready` partition; an aborted first
    // commit retries with the prebuilt records under `RetryPolicy`.
    let aborted = aborted_commits(&backend);
    backend.push_fault(CommitFault::Abort).unwrap();
    for target in [left, right] {
        advance(&backend, &manifest, &tree, target, &executor).await;
        let h = header_of(&backend, &manifest, &tree, target).await.unwrap();
        assert!(
            h.graph_epoch() > 0 && h.graph_epoch() == h.cache_epoch(),
            "target {target:?} must publish its graph after promotion"
        );
        let (d, c) = count_graph_keys(&backend, index.logical_index_id(), target).await;
        assert_eq!(d, 1);
        assert!(c >= 1);
    }
    assert_eq!(aborted_commits(&backend), aborted + 1);

    // Livelock-free monotonic `graph_epoch < build_epoch` commit under
    // `RetryableAbort`: insert clustered records near `[0.0, 0.0]` and split
    // overfull leaves under `[left, right]` until one promoted target crosses
    // soft drift (`graph_drift_soft` edits; each leaf split adds 3 child_edits).
    let before_headers = [
        (
            left,
            header_of(&backend, &manifest, &tree, left).await.unwrap(),
        ),
        (
            right,
            header_of(&backend, &manifest, &tree, right).await.unwrap(),
        ),
    ];
    let mut next_id = 10_000_u64;
    let mut split_i = 0_u64;
    let (target_parent, before_left) = loop {
        let mut ready_target = None;
        for &(cand, before_hdr) in &before_headers {
            let cur = header_of(&backend, &manifest, &tree, cand).await.unwrap();
            if cur.child_edits().saturating_sub(cur.graph_edits())
                >= graph_drift_soft(cur.entry_count())
            {
                ready_target = Some((cand, before_hdr));
                break;
            }
        }
        if let Some(found) = ready_target {
            break found;
        }
        assert!(split_i < 128, "neither promoted target crossed soft drift");
        for j in 0..3_u64 {
            let rid = Bytes::copy_from_slice(&next_id.to_be_bytes());
            next_id += 1;
            index
                .upsert(
                    Record::new(
                        rid,
                        vec![(split_i as f32) * 0.0001 + (j as f32) * 0.00001, 0.0],
                        vec![],
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
        }
        for parent in [left, right] {
            for (child, _) in scan_child_entries(&backend, &manifest, &tree, parent).await {
                if header_of(&backend, &manifest, &tree, child)
                    .await
                    .is_some_and(|h| h.entry_count() > 2)
                {
                    complete_split(&backend, &manifest, &tree, child, &executor).await;
                }
            }
        }
        split_i += 1;
    };
    let drifted_left = header_of(&backend, &manifest, &tree, target_parent)
        .await
        .unwrap();
    assert!(drifted_left.cache_epoch() > before_left.cache_epoch());
    assert_eq!(drifted_left.graph_epoch(), before_left.graph_epoch());

    // Arm a `CommitFault::Abort` on the graph commit txn and advance graph
    // maintenance: the retry reuses `GraphRecords` in RAM and publishes
    // `graph_epoch == drifted_left.cache_epoch()` without bumping `cache_epoch`.
    backend.push_fault(CommitFault::Abort).unwrap();
    advance(&backend, &manifest, &tree, target_parent, &executor).await;
    assert_eq!(
        header_of(&backend, &manifest, &tree, target_parent)
            .await
            .unwrap()
            .graph_epoch(),
        drifted_left.cache_epoch()
    );
    let after_left = header_of(&backend, &manifest, &tree, target_parent)
        .await
        .unwrap();
    assert_eq!(after_left.cache_epoch(), drifted_left.cache_epoch());
    assert_eq!(after_left.graph_epoch(), drifted_left.cache_epoch());
    assert_eq!(after_left.graph_edits(), drifted_left.child_edits());

    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn child_delta_rolling_window_eviction_corruption_and_graph_epoch_upgrade() {
    let backend = MemoryBackend::default();
    let runtime_config = RuntimeConfig::default().with_maintenance(0, 1).unwrap();
    let warm_runtime = Runtime::new(
        backend.clone(),
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .unwrap()
            .with_partition_cache_bytes(64 << 20)
            .unwrap(),
    )
    .unwrap();
    let index = warm_runtime
        .create_index(
            "child-delta-window-and-upgrade",
            IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(1, 2)
                .unwrap()
                .with_internal_partition_entries(1, 8 * GRAPH_MIN_NODES)
                .unwrap()
                .with_local_graph(LocalGraphConfig::new(4, 32, [53; 32]).unwrap()),
        )
        .await
        .unwrap();

    // Seed enough records to grow root pk(1) past GRAPH_MIN_NODES children and build its graph.
    let mut next_id = 0_u64;
    for _ in 0..2 * GRAPH_MIN_NODES + 12 {
        index
            .upsert(
                Record::new(
                    Bytes::copy_from_slice(&next_id.to_be_bytes()),
                    vec![next_id as f32, ((next_id * 5) % 11) as f32],
                    vec![],
                )
                .unwrap(),
            )
            .await
            .unwrap();
        next_id += 1;
    }
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let executor =
        GraphMaintenance::new(&runtime_config, tokio_util::sync::CancellationToken::new());

    complete_split(&backend, &manifest, &tree, pk(1), &executor).await;
    let root = root_of(&backend, &manifest, &tree).await;
    let initial_internal_epoch = header_of(&backend, &manifest, &tree, root)
        .await
        .unwrap()
        .cache_epoch();
    while header_of(&backend, &manifest, &tree, root)
        .await
        .unwrap()
        .entry_count()
        < GRAPH_MIN_NODES
    {
        let mut leaves = Vec::new();
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
            let hdr = header_of(&backend, &manifest, &tree, child).await.unwrap();
            leaves.push((hdr.entry_count(), child));
        }
        let (_, leaf) = leaves.into_iter().max().unwrap();
        complete_split(&backend, &manifest, &tree, leaf, &executor).await;
    }
    advance(&backend, &manifest, &tree, root, &executor).await;

    // Warm the reader's cache at the current (cache_epoch, graph_epoch).
    let hnsw_opts = SearchOptions::default()
        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
        .with_ef_search(32)
        .unwrap()
        .with_leaf_beam_size(8)
        .unwrap();
    let _ = index
        .search(
            SearchRequest::new(vec![10.0, 2.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();

    // 1. Perform 10 leaf splits (adding + deleting children, creating 20 ChildDeltas),
    //    then search through warm handle -> must catch up via ChildDelta with zero
    //    GraphDescriptor reads and zero full ChildEntry scans.
    let split_one_leaf = |base_id: u64| {
        let index = index.clone();
        let backend = backend.clone();
        let manifest = manifest.clone();
        let tree = tree.clone();
        let executor = &executor;
        async move {
            for k in 0..3_u64 {
                let id = base_id + k;
                index
                    .upsert(
                        Record::new(
                            Bytes::copy_from_slice(&id.to_be_bytes()),
                            vec![id as f32 * 0.5, k as f32 * 0.01],
                            vec![],
                        )
                        .unwrap(),
                    )
                    .await
                    .unwrap();
            }
            for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
                if header_of(&backend, &manifest, &tree, child)
                    .await
                    .is_some_and(|h| h.entry_count() > 2)
                {
                    complete_split(&backend, &manifest, &tree, child, executor).await;
                    break;
                }
            }
        }
    };

    for _ in 0..10 {
        split_one_leaf(next_id).await;
        next_id += 3;
    }
    backend.reset_operation_counts();
    let warm_res = index
        .search(
            SearchRequest::new(vec![10.0, 2.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();
    let warm_counts = backend.operation_counts();
    assert_eq!(warm_res.hits.len(), 5);
    // Warm ChildDelta catch-up fetches zero `GraphDescriptor` via `get` and
    // skips the pipelined `ChildEntry` + `GraphChunk` `batch_scan` completely,
    // using only the single `ChildDelta` range `scan` + `batch_get` for net-added
    // ChildEntries (plus any uncached new leaf).
    assert_eq!(
        warm_counts.get, 0,
        "warm catch-up must skip GraphDescriptor get: {warm_counts:?}"
    );
    assert_eq!(
        warm_counts.batch_scan, 0,
        "warm catch-up must skip pipelined ChildEntry + GraphChunk batch_scan: {warm_counts:?}"
    );
    assert_eq!(
        warm_counts.batch_scan_ranges, 0,
        "warm catch-up must have zero batch_scan_ranges: {warm_counts:?}"
    );
    assert!(
        warm_counts.scan >= 1,
        "warm catch-up must scan the ChildDelta window: {warm_counts:?}"
    );

    // Compare against a cold runtime on the exact same snapshot to prove the
    // cold path pipelines `ChildEntry` + `GraphChunk` scans while producing
    // bit-identical hits.
    let cold_runtime = Runtime::new(
        backend.clone(),
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .unwrap()
            .with_partition_cache_bytes(0)
            .unwrap(),
    )
    .unwrap();
    let cold_index = cold_runtime
        .open_index("child-delta-window-and-upgrade")
        .await
        .unwrap();
    backend.reset_operation_counts();
    let cold_res = cold_index
        .search(
            SearchRequest::new(vec![10.0, 2.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();
    let cold_counts = backend.operation_counts();
    assert!(
        cold_counts.batch_scan_ranges > warm_counts.batch_scan_ranges,
        "cold load must scan ChildEntries + GraphChunks whereas warm catch-up skips them: warm={warm_counts:?} cold={cold_counts:?}"
    );
    let warm_hits: Vec<_> = warm_res
        .hits
        .iter()
        .map(|h| (h.id().clone(), h.distance().to_bits()))
        .collect();
    let cold_hits: Vec<_> = cold_res
        .hits
        .iter()
        .map(|h| (h.id().clone(), h.distance().to_bits()))
        .collect();
    assert_eq!(warm_hits, cold_hits);
    cold_runtime.shutdown().await.unwrap();

    // 2. Drive enough internal membership commits to cross `CHILD_DELTA_WINDOW = 256`
    //    past `initial_internal_epoch` so old `ChildDelta` keys are evicted atomically.
    while header_of(&backend, &manifest, &tree, root)
        .await
        .unwrap()
        .cache_epoch()
        <= initial_internal_epoch + CHILD_DELTA_WINDOW + 10
    {
        split_one_leaf(next_id).await;
        next_id += 3;
    }
    let root_high = header_of(&backend, &manifest, &tree, root).await.unwrap();
    let delta_epochs = list_child_delta_epochs(&backend, index.logical_index_id(), root).await;
    assert_eq!(
        delta_epochs.len(),
        CHILD_DELTA_WINDOW as usize,
        "rolling window must retain exactly CHILD_DELTA_WINDOW entries"
    );
    assert_eq!(
        *delta_epochs.first().unwrap(),
        root_high.cache_epoch() - CHILD_DELTA_WINDOW + 1
    );
    assert_eq!(*delta_epochs.last().unwrap(), root_high.cache_epoch());
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );

    // 3. Warm `graph_epoch` upgrade via ChildDelta: warm reader at epoch E, then
    //    do 1 leaf split (epoch E+2) + async graph rebuild (`graph_epoch = E+2`),
    //    then warm search upgrades graph without scanning all ChildEntries.
    let _ = index
        .search(
            SearchRequest::new(vec![10.0, 2.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();
    // Split leaves until the root's edit drift makes it graph-actionable, then rebuild.
    let upgraded_hdr_before = loop {
        split_one_leaf(next_id).await;
        next_id += 3;
        let hdr = header_of(&backend, &manifest, &tree, root).await.unwrap();
        if hdr.child_edits().saturating_sub(hdr.graph_edits())
            >= graph_drift_soft(hdr.entry_count())
        {
            break hdr;
        }
    };
    advance(&backend, &manifest, &tree, root, &executor).await;
    assert_eq!(
        header_of(&backend, &manifest, &tree, root)
            .await
            .unwrap()
            .graph_epoch(),
        upgraded_hdr_before.cache_epoch()
    );
    let after_upgrade = index
        .search(
            SearchRequest::new(vec![10.0, 2.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();
    assert_eq!(after_upgrade.hits.len(), 5);

    // 4. Corruption checks (fail-closed):
    //    (a) Deleting one `ChildDelta` in the catch-up range causes `Corruption`
    //        on warm catch-up and is caught by `Index::verify`.
    split_one_leaf(next_id).await;
    let latest_hdr = header_of(&backend, &manifest, &tree, root).await.unwrap();
    let missing_delta_key = Bytes::from(child_delta_key(
        index.logical_index_id(),
        &tree,
        root,
        latest_hdr.cache_epoch(),
    ));
    let mut raw = backend.begin_write().await.unwrap();
    let saved_delta = raw.get(missing_delta_key.clone()).await.unwrap().unwrap();
    raw.delete(missing_delta_key.clone()).await.unwrap();
    raw.commit().await.unwrap();

    let err = index
        .search(
            SearchRequest::new(vec![10.0, 2.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap_err();
    assert_eq!(
        err.kind(),
        ErrorKind::Corruption,
        "missing ChildDelta in catch-up window must fail closed"
    );
    let bad_report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        !bad_report.issues.is_empty(),
        "verify must flag missing ChildDelta"
    );

    // Restore delta, then corrupt `Header.child_digest` -> fails closed on BOTH
    // cold search and warm catch-up and `Index::verify`.
    let mut raw = backend.begin_write().await.unwrap();
    raw.put(missing_delta_key, saved_delta).await.unwrap();
    raw.commit().await.unwrap();

    let root_hkey = Bytes::from(header_key(index.logical_index_id(), &tree, root));
    let mut raw = backend.begin_write().await.unwrap();
    let saved_hdr_bytes = raw.get(root_hkey.clone()).await.unwrap().unwrap();
    let codec = ValueCodec::for_index(&manifest);
    let mut bad_digest = latest_hdr.child_digest();
    bad_digest[0] ^= 0xFF;
    let corrupted_hdr = PartitionHeader::new_internal(
        latest_hdr.level(),
        latest_hdr.entry_count(),
        latest_hdr.cache_epoch(),
        latest_hdr.parent_hint(),
        latest_hdr.transition(),
        latest_hdr.child_edits(),
        latest_hdr.graph_epoch(),
        latest_hdr.graph_edits(),
        bad_digest,
    )
    .unwrap();
    raw.put(
        root_hkey.clone(),
        Bytes::from(
            codec
                .encode(&PersistentValue::PartitionHeader(StoredHeader::from(
                    corrupted_hdr,
                )))
                .unwrap(),
        ),
    )
    .await
    .unwrap();
    raw.commit().await.unwrap();

    // Warm handle fails closed on child_digest mismatch.
    let err_warm = index
        .search(
            SearchRequest::new(vec![10.0, 2.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap_err();
    assert_eq!(err_warm.kind(), ErrorKind::Corruption);

    // Cold handle also fails closed on child_digest mismatch.
    let cold_runtime = Runtime::new(
        backend.clone(),
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .unwrap()
            .with_partition_cache_bytes(0)
            .unwrap(),
    )
    .unwrap();
    let cold_index = cold_runtime
        .open_index("child-delta-window-and-upgrade")
        .await
        .unwrap();
    let err_cold = cold_index
        .search(
            SearchRequest::new(vec![10.0, 2.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap_err();
    assert_eq!(err_cold.kind(), ErrorKind::Corruption);

    let bad_digest_report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        !bad_digest_report.issues.is_empty(),
        "verify must flag corrupted child_digest"
    );

    // Restore header and verify clean.
    let mut raw = backend.begin_write().await.unwrap();
    raw.put(root_hkey, saved_hdr_bytes).await.unwrap();
    raw.commit().await.unwrap();
    let clean = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        clean.complete && clean.issues.is_empty(),
        "{:?}",
        clean.issues
    );

    cold_runtime.shutdown().await.unwrap();
    warm_runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn warm_catchup_and_cold_load_are_bit_identical_across_bridging_delta_hard_and_filtered_fallback()
 {
    let backend = MemoryBackend::default();
    let runtime_config = RuntimeConfig::default().with_maintenance(0, 1).unwrap();
    let warm_runtime = Runtime::new(
        backend.clone(),
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .unwrap()
            .with_partition_cache_bytes(64 << 20)
            .unwrap(),
    )
    .unwrap();
    let config = IndexConfig::new(2, Metric::L2)
        .unwrap()
        .with_fields(vec![FieldSchema::new("tag", DataType::I64).unwrap()])
        .unwrap()
        .with_leaf_partition_entries(1, 2)
        .unwrap()
        .with_internal_partition_entries(1, 8 * GRAPH_MIN_NODES)
        .unwrap()
        .with_local_graph(LocalGraphConfig::new(4, 32, [71; 32]).unwrap());
    let warm_index = warm_runtime
        .create_index("cache-warmth-determinism", config)
        .await
        .unwrap();

    // Seed records (tag=1 every tenth, else tag=2) so root grows to >= GRAPH_MIN_NODES leaves.
    let mut next_id = 0_u64;
    for _ in 0..2 * GRAPH_MIN_NODES + 12 {
        let tag = if next_id.is_multiple_of(10) { 1 } else { 2 };
        warm_index
            .upsert(
                Record::new(
                    Bytes::copy_from_slice(&next_id.to_be_bytes()),
                    vec![next_id as f32, ((next_id * 17) % 23) as f32],
                    vec![Value::I64(tag)],
                )
                .unwrap(),
            )
            .await
            .unwrap();
        next_id += 1;
    }
    let manifest = read_manifest(&backend, warm_index.logical_index_id()).await;
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let executor =
        GraphMaintenance::new(&runtime_config, tokio_util::sync::CancellationToken::new());

    complete_split(&backend, &manifest, &tree, pk(1), &executor).await;
    let root = root_of(&backend, &manifest, &tree).await;
    while header_of(&backend, &manifest, &tree, root)
        .await
        .unwrap()
        .entry_count()
        < GRAPH_MIN_NODES + 8
    {
        let mut leaves = Vec::new();
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
            let hdr = header_of(&backend, &manifest, &tree, child).await.unwrap();
            leaves.push((hdr.entry_count(), child));
        }
        let (_, leaf) = leaves.into_iter().max().unwrap();
        complete_split(&backend, &manifest, &tree, leaf, &executor).await;
    }
    advance(&backend, &manifest, &tree, root, &executor).await;

    // Prime warm_runtime's PartitionCache with the base graph.
    let base_opts = SearchOptions::default()
        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
        .with_ef_search(24)
        .unwrap()
        .with_leaf_beam_size(8)
        .unwrap();
    let _ = warm_index
        .search(
            SearchRequest::new(vec![50.0, 5.0], 8)
                .unwrap()
                .with_options(base_opts),
        )
        .await
        .unwrap();

    // Mutate children of root WITHOUT rebuilding the graph:
    //   - Delete records from several leaves (including deleting leaves via merge)
    //     to create tombstones inside `graph.base_keys`.
    //   - Split other leaves to create new added children.
    let base_children = scan_child_entries(&backend, &manifest, &tree, root).await;
    // Empty and merge 8 base leaves across the key range so multiple graph nodes
    // (including likely entry/hub nodes) become tombstoned.
    let mut raw = backend.begin_read().await.unwrap();
    let page = raw
        .scan(
            &index_range(warm_index.logical_index_id()),
            ScanLimits {
                item_limit: 200_000,
                byte_limit: 32 << 20,
            },
        )
        .await
        .unwrap();
    let victim_leaves: Vec<PartitionKey> = base_children
        .iter()
        .step_by(9)
        .take(8)
        .map(|(child, _)| *child)
        .collect();
    let mut doomed_ids = Vec::new();
    for item in page.items() {
        if let LogicalKey::LeafEntry { partition, id, .. } = decode_key(&[], item.key()).unwrap()
            && victim_leaves.contains(&partition)
        {
            doomed_ids.push(id);
        }
    }
    drop(raw);
    for id in doomed_ids {
        assert!(warm_index.delete(id).await.unwrap());
    }
    for &leaf in &victim_leaves {
        complete_split(&backend, &manifest, &tree, leaf, &executor).await;
    }
    // Insert & split 10 leaves to add new children alongside the tombstones.
    for _ in 0..10 {
        for k in 0..3_u64 {
            let id = next_id;
            next_id += 1;
            warm_index
                .upsert(
                    Record::new(
                        Bytes::copy_from_slice(&id.to_be_bytes()),
                        vec![25.0 + (id as f32) * 0.25, k as f32],
                        vec![Value::I64(1)],
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
        }
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
            if header_of(&backend, &manifest, &tree, child)
                .await
                .is_some_and(|h| h.entry_count() > 2)
            {
                complete_split(&backend, &manifest, &tree, child, &executor).await;
            }
        }
    }

    // Open a completely COLD Runtime sharing the same backend (cache = 0).
    let cold_runtime = Runtime::new(
        backend.clone(),
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .unwrap()
            .with_partition_cache_bytes(0)
            .unwrap(),
    )
    .unwrap();
    let cold_index = cold_runtime
        .open_index("cache-warmth-determinism")
        .await
        .unwrap();

    let assert_bit_identical = |q: [f32; 2], pred: Option<Predicate>, beam: u32, ef: usize| {
        let warm_index = warm_index.clone();
        let cold_index = cold_index.clone();
        async move {
            let opts = SearchOptions::default()
                .with_routing_mode(RoutingMode::PartitionLocalHnsw)
                .with_leaf_beam_size(beam)
                .unwrap()
                .with_ef_search(ef)
                .unwrap();
            let make_req = || {
                let mut req = SearchRequest::new(q, 10).unwrap().with_options(opts);
                if let Some(p) = pred.clone() {
                    req = req.with_predicate(p);
                }
                req
            };
            let warm_out = warm_index.search(make_req()).await.unwrap();
            let cold_out = cold_index.search(make_req()).await.unwrap();
            assert_eq!(warm_out.hits.len(), cold_out.hits.len());
            for (w, c) in warm_out.hits.iter().zip(&cold_out.hits) {
                assert_eq!(w.id(), c.id(), "hit IDs must match bit-for-bit");
                assert_eq!(
                    w.distance().to_bits(),
                    c.distance().to_bits(),
                    "hit distances must match bit-for-bit"
                );
            }
            assert_eq!(warm_out.exhausted, cold_out.exhausted);
            assert_eq!(warm_out.usage, cold_out.usage);
        }
    };

    // 1. Unfiltered queries (1-hop tombstone bridging + added overlay):
    for q in [[0.0, 0.0], [50.0, 10.0], [120.0, 3.0], [70.0, 15.0]] {
        assert_bit_identical(q, None, 8, 24).await;
    }

    // 2. Selective filtered query triggering `HnswFallbackParent` expansion:
    let sparse_filter = Predicate::Compare {
        field: FieldId(0),
        op: CompareOp::Eq,
        value: Value::I64(1),
    };
    for q in [[5.0, 1.0], [80.0, 7.0]] {
        assert_bit_identical(q, Some(sparse_filter.clone()), 16, 16).await;
    }

    // 3. Push root past Δ_hard = max(256, n_base/8) = 256 without rebuilding graph
    //    (each leaf split produces 2 added + 1 removed; ~130 splits adds > 260 live additions).
    while header_of(&backend, &manifest, &tree, root)
        .await
        .unwrap()
        .entry_count()
        < GRAPH_MIN_NODES + 8 + 268
    {
        for _ in 0..3_u64 {
            let id = next_id;
            next_id += 1;
            warm_index
                .upsert(
                    Record::new(
                        Bytes::copy_from_slice(&id.to_be_bytes()),
                        vec![(id as f32) * 0.7, ((id * 3) % 17) as f32],
                        vec![Value::I64(if id.is_multiple_of(7) { 1 } else { 2 })],
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
        }
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
            if header_of(&backend, &manifest, &tree, child)
                .await
                .is_some_and(|h| h.entry_count() > 2)
            {
                complete_split(&backend, &manifest, &tree, child, &executor).await;
            }
        }
    }
    // Both warm and cold must take Exact fallback under Δ_hard and return bit-identical results.
    for q in [[10.0, 2.0], [150.0, 8.0]] {
        assert_bit_identical(q, None, 8, 24).await;
        assert_bit_identical(q, Some(sparse_filter.clone()), 12, 16).await;
    }

    cold_runtime.shutdown().await.unwrap();
    warm_runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn atomic_leaf_split_updates_local_graph_parent_with_single_delta_and_triggers_drift_rebuild()
{
    use ktann::storage::keys::maintenance_hint_key;

    let backend = MemoryBackend::default();
    let runtime_config = RuntimeConfig::default()
        .with_maintenance(0, 1)
        .unwrap()
        .with_partition_cache_bytes(64 << 20)
        .unwrap();
    let runtime = Runtime::new(backend.clone(), runtime_config.clone()).unwrap();
    let index = runtime
        .create_index(
            "atomic-leaf-graph-compat",
            IndexConfig::new(2, Metric::L2)
                .unwrap()
                .with_leaf_partition_entries(1, 2)
                .unwrap()
                .with_internal_partition_entries(1, 8 * GRAPH_MIN_NODES)
                .unwrap()
                .with_local_graph(LocalGraphConfig::new(4, 32, [61; 32]).unwrap()),
        )
        .await
        .unwrap();

    let mut next_id = 0_u64;
    for _ in 0..2 * GRAPH_MIN_NODES + 12 {
        index
            .upsert(
                Record::new(
                    Bytes::copy_from_slice(&next_id.to_be_bytes()),
                    vec![next_id as f32, ((next_id * 7) % 13) as f32],
                    vec![],
                )
                .unwrap(),
            )
            .await
            .unwrap();
        next_id += 1;
    }
    let manifest = read_manifest(&backend, index.logical_index_id()).await;
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let executor =
        GraphMaintenance::new(&runtime_config, tokio_util::sync::CancellationToken::new());
    let retry = RetryPolicy::for_fixup(&runtime_config);

    // Grow root to GRAPH_MIN_NODES and build its initial Local HNSW graph.
    complete_split(&backend, &manifest, &tree, pk(1), &executor).await;
    let root = root_of(&backend, &manifest, &tree).await;
    while header_of(&backend, &manifest, &tree, root)
        .await
        .unwrap()
        .entry_count()
        < GRAPH_MIN_NODES
    {
        let mut leaves = Vec::new();
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
            let hdr = header_of(&backend, &manifest, &tree, child).await.unwrap();
            leaves.push((hdr.entry_count(), child));
        }
        let (_, leaf) = leaves.into_iter().max().unwrap();
        complete_split(&backend, &manifest, &tree, leaf, &executor).await;
    }
    advance(&backend, &manifest, &tree, root, &executor).await;

    // Warm the PartitionCache at the freshly built graph epoch.
    let hnsw_opts = SearchOptions::default()
        .with_routing_mode(RoutingMode::PartitionLocalHnsw)
        .with_ef_search(32)
        .unwrap()
        .with_leaf_beam_size(8)
        .unwrap();
    let _ = index
        .search(
            SearchRequest::new(vec![15.0, 3.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();

    // Overfill one leaf under root and split it atomically in 1 step / 1 write txn.
    for k in 0..3_u64 {
        let id = next_id;
        next_id += 1;
        index
            .upsert(
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vec![15.0 + k as f32 * 0.01, 3.0],
                    vec![],
                )
                .unwrap(),
            )
            .await
            .unwrap();
    }
    let mut target_leaf = None;
    for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
        if header_of(&backend, &manifest, &tree, child)
            .await
            .is_some_and(|h| h.entry_count() > 2)
        {
            target_leaf = Some(child);
            break;
        }
    }
    let target_leaf = target_leaf.expect("overfull leaf under root");

    let parent_before = header_of(&backend, &manifest, &tree, root).await.unwrap();
    backend.reset_operation_counts();
    let step = split::advance(&backend, &manifest, &tree, target_leaf, &retry)
        .await
        .unwrap();
    let split_counts = backend.operation_counts();
    // The standalone key reservation write, then the single atomic split.
    assert_eq!(split_counts.begin_write, 2);
    let split::Advance::Completed {
        left,
        right,
        parent: Some(parent_pk),
    } = step
    else {
        panic!("expected 1-txn atomic leaf split, got {step:?}");
    };
    assert_eq!(parent_pk, root);

    let parent_after = header_of(&backend, &manifest, &tree, root).await.unwrap();
    assert_eq!(parent_after.cache_epoch(), parent_before.cache_epoch() + 1);
    assert_eq!(parent_after.child_edits(), parent_before.child_edits() + 3);
    assert_eq!(parent_after.graph_epoch(), parent_before.graph_epoch());

    // Verify the single +2/-1 ChildDelta at parent_after.cache_epoch().
    let mut raw = backend.begin_read().await.unwrap();
    let delta_bytes = raw
        .get(Bytes::from(child_delta_key(
            index.logical_index_id(),
            &tree,
            root,
            parent_after.cache_epoch(),
        )))
        .await
        .unwrap()
        .expect("single +2/-1 ChildDelta persisted");
    drop(raw);
    let codec = ValueCodec::for_index(&manifest);
    let PersistentValue::ChildDelta(delta) = codec
        .decode(
            &LogicalKey::ChildDelta {
                index: index.logical_index_id(),
                tree_key: tree.clone(),
                partition: root,
                epoch: parent_after.cache_epoch(),
            },
            delta_bytes,
        )
        .unwrap()
    else {
        panic!("expected ChildDelta");
    };
    let mut expected_added = vec![left, right];
    expected_added.sort_unstable();
    assert_eq!(delta.added(), expected_added.as_slice());
    assert_eq!(delta.removed(), &[target_leaf]);

    // Warm PartitionCache catches up across the single +2/-1 ChildDelta with
    // zero GraphDescriptor reads and zero full ChildEntry scans.
    backend.reset_operation_counts();
    let warm_res = index
        .search(
            SearchRequest::new(vec![15.0, 3.0], 5)
                .unwrap()
                .with_options(hnsw_opts),
        )
        .await
        .unwrap();
    let warm_counts = backend.operation_counts();
    assert_eq!(warm_res.hits.len(), 5);
    assert_eq!(warm_counts.get, 0);
    assert_eq!(warm_counts.batch_scan, 0);
    assert!(warm_counts.scan >= 1);

    // Keep splitting leaves atomically until parent crosses graph_drift_soft,
    // persisting MaintenanceHint(root) and triggering async graph rebuild.
    let hint_key = Bytes::from(maintenance_hint_key(index.logical_index_id(), &tree, root));
    let mut splits = 0_usize;
    loop {
        let cur = header_of(&backend, &manifest, &tree, root).await.unwrap();
        if cur.child_edits().saturating_sub(cur.graph_edits())
            >= graph_drift_soft(cur.entry_count())
        {
            break;
        }
        assert!(splits < 64, "parent never crossed soft drift");
        for k in 0..3_u64 {
            let id = next_id;
            next_id += 1;
            index
                .upsert(
                    Record::new(
                        Bytes::copy_from_slice(&id.to_be_bytes()),
                        vec![20.0 + (splits as f32) * 0.25 + (k as f32) * 0.01, 4.0],
                        vec![],
                    )
                    .unwrap(),
                )
                .await
                .unwrap();
        }
        for (child, _) in scan_child_entries(&backend, &manifest, &tree, root).await {
            if header_of(&backend, &manifest, &tree, child)
                .await
                .is_some_and(|h| h.entry_count() > 2)
            {
                let res = split::advance(&backend, &manifest, &tree, child, &retry)
                    .await
                    .unwrap();
                assert!(matches!(res, split::Advance::Completed { .. }));
                splits += 1;
                break;
            }
        }
    }
    let drifted = header_of(&backend, &manifest, &tree, root).await.unwrap();
    let mut raw = backend.begin_read().await.unwrap();
    assert!(
        raw.get(hint_key.clone()).await.unwrap().is_some(),
        "crossing soft drift during atomic leaf split must persist MaintenanceHint(parent)"
    );
    drop(raw);

    advance(&backend, &manifest, &tree, root, &executor).await;
    assert_eq!(
        header_of(&backend, &manifest, &tree, root)
            .await
            .unwrap()
            .graph_epoch(),
        drifted.cache_epoch()
    );
    let mut raw = backend.begin_read().await.unwrap();
    assert!(
        raw.get(hint_key).await.unwrap().is_none(),
        "async graph rebuild must clear parent MaintenanceHint"
    );
    drop(raw);

    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    runtime.shutdown().await.unwrap();
}
