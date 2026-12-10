//! End-to-end `Metric::InnerProduct` Option A+ (Metric-Separated MIPS) tests:
//! multi-shell Bulk Build + Stage 3 flat balanced Lloyd and continuous 10x-norm
//! online inserts with partition-local HNSW graph updates.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkWorkerOptions, IndexConfig, LocalGraphConfig, LogicalIndexId, Metric,
    Mutation, PartitionKey, Record, RoutingMode, RuntimeConfig, SearchOptions, SearchRequest,
};
use ktann::bulk::InputSnapshot;
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, ScanLimits};
use ktann::storage::keys::LogicalKey;
use ktann::storage::values::{ChildEntry, PartitionHeader, PartitionState, PersistentValue};
use ktann::storage::{LogicalRange, ReadLogicalTxn};
use ktann_memory::MemoryBackend;

use crate::common::{assert_verified, runtime};

fn next_unit(rng: &mut u64, dim: usize) -> Vec<f64> {
    let mut raw = Vec::with_capacity(dim);
    let mut norm_sq = 0.0_f64;
    for _ in 0..dim {
        let mut s = 0.0_f64;
        for _ in 0..4 {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            s += (*rng >> 40) as f64 / (1_u64 << 24) as f64 - 0.5;
        }
        raw.push(s);
        norm_sq += s * s;
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-12);
    raw.into_iter().map(|v| v * inv).collect()
}

fn jittered_shell_vector(rng: &mut u64, direction: &[f64], radius: f64, sigma: f64) -> Vec<f32> {
    let dim = direction.len();
    let jitter = next_unit(rng, dim);
    (0..dim)
        .map(|i| (direction[i] * radius + jitter[i] * radius * sigma) as f32)
        .collect()
}

fn neg_dot(a: &[f32], b: &[f32]) -> f64 {
    -a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>()
}

fn vec_norm(v: &[f32]) -> f64 {
    v.iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt()
}

fn exact_mips_top_k(dataset: &[(u64, Vec<f32>)], query: &[f32], k: usize) -> Vec<u64> {
    let mut scored: Vec<(f64, u64)> = dataset
        .iter()
        .map(|(id, v)| (neg_dot(query, v), *id))
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    scored.into_iter().take(k).map(|(_, id)| id).collect()
}

struct PersistedTreeState {
    headers: BTreeMap<PartitionKey, PartitionHeader>,
    child_entries: BTreeMap<PartitionKey, Vec<ChildEntry>>,
    leaf_members: BTreeMap<PartitionKey, Vec<u64>>,
}

async fn scan_tree_state(memory: &MemoryBackend, index_id: LogicalIndexId) -> PersistedTreeState {
    let mut boot = ReadLogicalTxn::bootstrap(memory.begin_read().await.unwrap());
    let Some(PersistentValue::IndexManifest(manifest)) =
        boot.get(LogicalKey::Manifest(index_id)).await.unwrap()
    else {
        panic!("expected index manifest");
    };
    let mut txn = ReadLogicalTxn::for_index(memory.begin_read().await.unwrap(), &manifest);
    let range = LogicalRange::index(&manifest);
    let mut cursor = None;
    let mut stored_headers = BTreeMap::new();
    let mut counters = BTreeMap::new();
    let mut child_entries: BTreeMap<PartitionKey, Vec<_>> = BTreeMap::new();
    let mut leaf_members: BTreeMap<PartitionKey, Vec<u64>> = BTreeMap::new();
    loop {
        let page = txn
            .scan(
                &range,
                cursor.as_ref(),
                ScanLimits {
                    item_limit: 4096,
                    byte_limit: 4 << 20,
                },
            )
            .await
            .unwrap();
        for item in page.items() {
            match (item.key(), item.value()) {
                (LogicalKey::Header { partition, .. }, PersistentValue::PartitionHeader(h)) => {
                    stored_headers.insert(*partition, *h);
                }
                (LogicalKey::LeafCounter { partition, .. }, PersistentValue::LeafCounter(c)) => {
                    counters.insert(*partition, *c);
                }
                (LogicalKey::ChildEntry { partition, .. }, PersistentValue::ChildEntry(c)) => {
                    child_entries.entry(*partition).or_default().push(c.clone());
                }
                (LogicalKey::LeafEntry { partition, id, .. }, PersistentValue::LeafEntry(_)) => {
                    let numeric_id = u64::from_be_bytes(id.as_ref().try_into().unwrap());
                    leaf_members.entry(*partition).or_default().push(numeric_id);
                }
                _ => {}
            }
        }
        cursor = page.into_next_cursor();
        if cursor.is_none() {
            break;
        }
    }
    let headers = stored_headers
        .into_iter()
        .map(|(partition, header)| {
            let view = header
                .with_counter(counters.get(&partition).copied())
                .expect("complete partition view");
            (partition, view)
        })
        .collect();
    PersistedTreeState {
        headers,
        child_entries,
        leaf_members,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn varying_norm_inner_product_bulk_build_separates_shells_and_preserves_mips_recall() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt = runtime(memory.clone());

    let dim = 8_usize;
    let shells = [0.5_f64, 2.0, 6.0, 18.0];
    let dir_count = 16_usize;
    let per_cluster = 32_usize;
    let mut rng = 0x243f_6a88_85a3_08d3_u64;
    let directions: Vec<Vec<f64>> = (0..dir_count).map(|_| next_unit(&mut rng, dim)).collect();

    let mut dataset = Vec::with_capacity(dir_count * shells.len() * per_cluster);
    let mut shell_of = BTreeMap::<u64, usize>::new();
    let mut next_id = 0_u64;
    for direction in &directions {
        for (shell_idx, &radius) in shells.iter().enumerate() {
            for _ in 0..per_cluster {
                let v = jittered_shell_vector(&mut rng, direction, radius, 0.04);
                shell_of.insert(next_id, shell_idx);
                dataset.push((next_id, v));
                next_id += 1;
            }
        }
    }

    let cfg = IndexConfig::new(dim, Metric::InnerProduct)
        .unwrap()
        .with_leaf_partition_entries(8, 32)
        .unwrap()
        .with_internal_partition_entries(8, 256)
        .unwrap()
        .with_local_graph(LocalGraphConfig::new(12, 128, [17; 32]).unwrap());

    let input = InputSnapshot::create(
        &dir.path().join("input"),
        cfg,
        16 << 20,
        dataset.iter().map(|(id, v)| {
            Ok(Record::new(Bytes::copy_from_slice(&id.to_be_bytes()), v.clone(), vec![]).unwrap())
        }),
    )
    .unwrap();

    let job = rt
        .start_bulk_build(
            "ip_shells",
            &input,
            BulkBuildOptions::new()
                .with_sample_items(512)
                .unwrap()
                .with_refinement_rounds(4)
                .unwrap(),
        )
        .await
        .unwrap();
    let index = job
        .complete(BulkWorkerOptions::new().with_parallelism(2).unwrap())
        .await
        .unwrap();

    assert_verified(&index, Some(dataset.len() as u64)).await;

    // Inspect persisted leaves: zero empty clusters and clean norm-shell separation.
    let state = scan_tree_state(&memory, index.logical_index_id()).await;
    let leaf_headers: Vec<_> = state
        .headers
        .iter()
        .filter(|(_, h)| h.level() == 1)
        .collect();
    assert!(
        leaf_headers.len() >= 64,
        "expected >= 64 leaves for 2048 vectors at max_leaf=32, got {}",
        leaf_headers.len()
    );
    let mut pure_members = 0_usize;
    let mut total_members = 0_usize;
    for &(pk, header) in &leaf_headers {
        assert!(
            header.entry_count() >= 8,
            "leaf {pk:?} must be non-empty and >= min_leaf, got {}",
            header.entry_count()
        );
        let members = &state.leaf_members[pk];
        assert_eq!(members.len(), header.entry_count() as usize);
        let mut counts = [0_usize; 4];
        for id in members {
            counts[shell_of[id]] += 1;
        }
        pure_members += counts.into_iter().max().unwrap_or(0);
        total_members += members.len();
    }
    let shell_purity = pure_members as f64 / total_members as f64;
    assert!(
        shell_purity >= 0.90,
        "Euclidean L2 clustering + Stage 3 flat Lloyd must cleanly separate IP norm shells, got purity={shell_purity:.4}"
    );

    // Query MIPS recall@10 with bounded non-exhaustive leaf beam (16 out of >= 64 leaves).
    let k = 10_usize;
    let queries: Vec<Vec<f32>> = directions
        .iter()
        .map(|d| d.iter().map(|&x| x as f32).collect())
        .chain((0..16).map(|_| {
            next_unit(&mut rng, dim)
                .into_iter()
                .map(|x| x as f32)
                .collect()
        }))
        .collect();
    for mode in [RoutingMode::Exact, RoutingMode::PartitionLocalHnsw] {
        let mut matched = 0_usize;
        for q in &queries {
            let truth = exact_mips_top_k(&dataset, q, k);
            let outcome = index
                .search(
                    SearchRequest::new(q.clone(), k).unwrap().with_options(
                        SearchOptions::default()
                            .with_routing_mode(mode)
                            .with_leaf_beam_size(16)
                            .unwrap(),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(outcome.hits.len(), k);
            for hit in &outcome.hits {
                let id = u64::from_be_bytes(hit.id().as_ref().try_into().unwrap());
                matched += usize::from(truth.contains(&id));
            }
        }
        let recall = matched as f64 / (queries.len() * k) as f64;
        assert!(
            recall > 0.95,
            "varying-norm IP Bulk Build recall@{k} under {mode:?} must exceed 95%, got {recall:.4}"
        );
    }

    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn continuous_online_inserts_at_10x_max_norm_after_bulk_build_maintain_mips_recall() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt = Runtime::new(
        memory.clone(),
        RuntimeConfig::default().with_maintenance(2, 256).unwrap(),
    )
    .unwrap();

    let dim = 8_usize;
    let init_shells = [0.5_f64, 1.5, 4.0];
    let dir_count = 16_usize;
    let init_per_cluster = 12_usize;
    let mut rng = 0x1319_8a2e_0370_7344_u64;
    let directions: Vec<Vec<f64>> = (0..dir_count).map(|_| next_unit(&mut rng, dim)).collect();

    let mut dataset = Vec::new();
    let mut next_id = 0_u64;
    for direction in &directions {
        for &radius in &init_shells {
            for _ in 0..init_per_cluster {
                let v = jittered_shell_vector(&mut rng, direction, radius, 0.04);
                dataset.push((next_id, v));
                next_id += 1;
            }
        }
    }

    let cfg = IndexConfig::new(dim, Metric::InnerProduct)
        .unwrap()
        .with_leaf_partition_entries(4, 16)
        .unwrap()
        .with_internal_partition_entries(8, 256)
        .unwrap()
        .with_local_graph(LocalGraphConfig::new(12, 128, [23; 32]).unwrap());

    let input = InputSnapshot::create(
        &dir.path().join("input"),
        cfg,
        16 << 20,
        dataset.iter().map(|(id, v)| {
            Ok(Record::new(Bytes::copy_from_slice(&id.to_be_bytes()), v.clone(), vec![]).unwrap())
        }),
    )
    .unwrap();

    let job = rt
        .start_bulk_build(
            "ip_online_10x",
            &input,
            BulkBuildOptions::new()
                .with_sample_items(256)
                .unwrap()
                .with_refinement_rounds(4)
                .unwrap(),
        )
        .await
        .unwrap();
    let index = job
        .complete(BulkWorkerOptions::new().with_parallelism(2).unwrap())
        .await
        .unwrap();

    // Continuously insert 10x initial max norm (radius = 40.0 vs initial max 4.0)
    // across half the directions, triggering online leaf splits and internal graph
    // updates where parent M_p grows 10x.
    let high_norm_dirs = &directions[..8];
    let mut batch = Vec::new();
    for direction in high_norm_dirs {
        for _ in 0..32 {
            let v = jittered_shell_vector(&mut rng, direction, 40.0, 0.04);
            let rec = Record::new(
                Bytes::copy_from_slice(&next_id.to_be_bytes()),
                v.clone(),
                vec![],
            )
            .unwrap();
            dataset.push((next_id, v));
            next_id += 1;
            batch.push(Mutation::Insert(rec));
            if batch.len() == 16 {
                index
                    .batch_mutate(std::mem::take(&mut batch))
                    .await
                    .unwrap();
            }
        }
    }
    if !batch.is_empty() {
        index.batch_mutate(batch).await.unwrap();
    }

    // Wait for background split maintenance and atomic local-HNSW updates to settle.
    let deadline = Instant::now() + Duration::from_secs(30);
    let state = loop {
        let state = scan_tree_state(&memory, index.logical_index_id()).await;
        let settled = !state.headers.is_empty()
            && state.headers.values().all(|h| {
                let max_cap = if h.level() == 1 { 16 } else { 256 };
                h.state() == PartitionState::Ready && h.entry_count() <= max_cap
            });
        if settled {
            break state;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for 10x-norm online splits to settle"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    };

    // Confirm an internal graph partition now holds both original-norm (<= 5) and
    // 10x-norm (>= 30) child centroids, proving M_p-growth graph rebuild ran.
    let mixed_parent = state.child_entries.values().any(|entries| {
        let has_original = entries.iter().any(|c| vec_norm(&c.centroid()) <= 5.0);
        let has_ten_x = entries.iter().any(|c| vec_norm(&c.centroid()) >= 30.0);
        has_original && has_ten_x
    });
    assert!(
        mixed_parent,
        "expected an internal partition with both original-norm and 10x-norm children after splits"
    );

    assert_verified(&index, Some(dataset.len() as u64)).await;

    // Evaluate MIPS recall@10 with bounded non-exhaustive beam (16 out of >= 60 leaves)
    // across queries pointing toward both 10x-norm clusters and original-norm directions.
    let k = 10_usize;
    let queries: Vec<Vec<f32>> = directions
        .iter()
        .map(|d| d.iter().map(|&x| x as f32).collect())
        .chain((0..16).map(|_| {
            next_unit(&mut rng, dim)
                .into_iter()
                .map(|x| x as f32)
                .collect()
        }))
        .collect();
    for mode in [RoutingMode::Exact, RoutingMode::PartitionLocalHnsw] {
        let mut matched = 0_usize;
        for q in &queries {
            let truth = exact_mips_top_k(&dataset, q, k);
            let outcome = index
                .search(
                    SearchRequest::new(q.clone(), k).unwrap().with_options(
                        SearchOptions::default()
                            .with_routing_mode(mode)
                            .with_leaf_beam_size(16)
                            .unwrap(),
                    ),
                )
                .await
                .unwrap();
            assert_eq!(outcome.hits.len(), k);
            for hit in &outcome.hits {
                assert!(hit.distance().is_finite());
                let id = u64::from_be_bytes(hit.id().as_ref().try_into().unwrap());
                matched += usize::from(truth.contains(&id));
            }
        }
        let recall = matched as f64 / (queries.len() * k) as f64;
        assert!(
            recall > 0.95,
            "post-10x-insert IP recall@{k} under {mode:?} must exceed 95%, got {recall:.4}"
        );
    }

    rt.shutdown().await.unwrap();
}
