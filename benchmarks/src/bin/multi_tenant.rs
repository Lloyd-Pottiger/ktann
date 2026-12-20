//! Multi-tenant filtered search experiment over a Tree-Key-partitioned forest.
//!
//! Assigns each base vector a skewed `tenant` Tree Key (tenant `t` of `TENANTS`
//! holds about `sqrt((t + 1) / TENANTS) - sqrt(t / TENANTS)` of the corpus) and
//! a uniform `u` residual field in `0..100`, Bulk Builds one Logical Index, and
//! measures recall, visited partitions, budget exhaustion, and concurrent
//! latency/QPS for `tenant IN (T evenly spaced tenants) [AND u < pct]` across a
//! leaf-beam sweep against brute-force ground truth over the eligible records.
//!
//! Usage:
//! ```text
//! ktann-multi-tenant DATASET DB_DIR OUTPUT_JSON
//! ```
//! Environment (defaults): `TENANTS` (100), `QUERIES` (200), `K` (100),
//! `TREE_COUNTS` (`1,10,50`), `RESIDUAL_PCTS` (`100,10`; 100 = no residual),
//! `BEAMS` (`16,32,64,128,192`), `CONCURRENCY` (8), `MEASURED_OPS` (2000),
//! `INTERNAL` (`MIN:MAX`, default config), `WORKER_THREADS` (8),
//! `BULK_MEMORY_BYTES` (4 GiB).
//! An existing `DB_DIR` is reopened instead of rebuilt so base and candidate
//! binaries can be compared on one index.

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkWorkerOptions, CompareOp, DataType, FieldId, FieldSchema, Index,
    IndexConfig, Metric, Predicate, Record, RuntimeConfig, SearchOptions, SearchRequest, Value,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;
use ktann_benchmarks::{exact_distance, load_large};
use ktann_rocksdb::{BackendNamespace, RocksDbBackend};
use rocksdb::Options;
use serde_json::{Value as Json, json};
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const INDEX_NAME: &str = "multi-tenant";

fn env_or<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_list(name: &str, default: &str) -> Vec<u32> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_owned())
        .split(',')
        .map(|v| v.trim().parse().expect("comma-separated integers"))
        .collect()
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic skewed tenant and uniform residual bucket for row `i`.
fn fields_for(i: usize, tenants: u64) -> (i64, i64) {
    let unit = (splitmix64(i as u64) >> 11) as f64 / (1_u64 << 53) as f64;
    let tenant = ((unit * unit) * tenants as f64) as u64;
    let bucket = splitmix64(i as u64 ^ 0xA5A5_5A5A) % 100;
    (tenant.min(tenants - 1) as i64, bucket as i64)
}

/// Brute-force top-`k` Record IDs among eligible rows for every query.
fn ground_truth(
    metric: Metric,
    base: &[Arc<[f32]>],
    ids: &[Bytes],
    eligible: &[bool],
    queries: &[Arc<[f32]>],
    k: usize,
) -> Vec<HashSet<Bytes>> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = queries.len().div_ceil(threads);
    std::thread::scope(|scope| {
        let handles: Vec<_> = queries
            .chunks(chunk)
            .map(|qs| {
                scope.spawn(move || {
                    qs.iter()
                        .map(|q| {
                            let mut all: Vec<(f64, usize)> = base
                                .iter()
                                .enumerate()
                                .filter(|(i, _)| eligible[*i])
                                .map(|(i, v)| (exact_distance(metric, q, v), i))
                                .collect();
                            let k = k.min(all.len());
                            if k > 0 {
                                all.select_nth_unstable_by(k - 1, |a, b| {
                                    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                                });
                            }
                            all.truncate(k);
                            all.into_iter().map(|(_, i)| ids[i].clone()).collect()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("ground truth thread"))
            .collect()
    })
}

fn predicate(tenants: &[i64], residual_pct: u32) -> Predicate {
    let tenant = Predicate::In {
        field: FieldId(0),
        values: tenants.iter().map(|&t| Value::I64(t)).collect(),
    };
    if residual_pct >= 100 {
        tenant
    } else {
        Predicate::And(vec![
            tenant,
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Lt,
                value: Value::I64(i64::from(residual_pct)),
            },
        ])
    }
}

fn percentile(sorted: &[f64], pct: usize) -> f64 {
    sorted[(sorted.len() - 1) * pct / 100]
}

#[expect(
    clippy::too_many_arguments,
    reason = "one-off experiment driver binding workload inputs"
)]
async fn measure<B: Backend>(
    index: &Index<B>,
    queries: &[Arc<[f32]>],
    truth: &[HashSet<Bytes>],
    pred: &Predicate,
    k: usize,
    beam: u32,
    concurrency: usize,
    measured_ops: usize,
) -> Json {
    let options = SearchOptions::default()
        .with_leaf_beam_size(beam)
        .expect("valid beam");
    let request = |q: &Arc<[f32]>| {
        SearchRequest::new(q.as_ref(), k)
            .expect("valid request")
            .with_predicate(pred.clone())
            .with_options(options)
    };
    // Untimed sequential pass: recall and logical work (deterministic per query).
    let mut recall = 0.0;
    let mut visited = 0_u64;
    let mut leaf_entries = 0_u64;
    let mut reranked = 0_u64;
    let mut exhausted = 0_usize;
    let mut counted = 0_usize;
    for (q, expected) in queries.iter().zip(truth) {
        let outcome = index.search(request(q)).await.expect("search");
        visited += u64::from(outcome.usage.visited_partitions);
        leaf_entries += outcome.usage.visited_leaf_entries;
        reranked += u64::from(outcome.usage.exact_rerank_candidates);
        exhausted += usize::from(outcome.exhausted.visited_partitions);
        if !expected.is_empty() {
            counted += 1;
            recall += outcome
                .hits
                .iter()
                .filter(|h| expected.contains(h.id()))
                .count() as f64
                / expected.len() as f64;
        }
    }
    let n = queries.len() as f64;
    // Timed concurrent region over a warm cache.
    let next = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let mut tasks = Vec::new();
    for _ in 0..concurrency {
        let index = index.clone();
        let next = next.clone();
        let queries = queries.to_vec();
        let pred = pred.clone();
        tasks.push(tokio::spawn(async move {
            let mut lat = Vec::new();
            loop {
                let op = next.fetch_add(1, Ordering::Relaxed);
                if op >= measured_ops {
                    break;
                }
                let q = &queries[op % queries.len()];
                let req = SearchRequest::new(q.as_ref(), k)
                    .expect("valid request")
                    .with_predicate(pred.clone())
                    .with_options(options);
                let t = Instant::now();
                index.search(req).await.expect("search");
                lat.push(t.elapsed().as_secs_f64() * 1e3);
            }
            lat
        }));
    }
    let mut latencies = Vec::new();
    for task in tasks {
        latencies.extend(task.await.expect("client task"));
    }
    let elapsed = started.elapsed().as_secs_f64();
    latencies.sort_by(f64::total_cmp);
    json!({
        "beam": beam,
        "recall": recall / counted.max(1) as f64,
        "visited_partitions_mean": visited as f64 / n,
        "visited_leaf_entries_mean": leaf_entries as f64 / n,
        "rerank_candidates_mean": reranked as f64 / n,
        "partition_budget_exhausted_fraction": exhausted as f64 / n,
        "qps": measured_ops as f64 / elapsed,
        "p50_ms": percentile(&latencies, 50),
        "p99_ms": percentile(&latencies, 99),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(env_or("WORKER_THREADS", 8))
        .enable_all()
        .build()?
        .block_on(run())
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: ktann-multi-tenant DATASET DB_DIR OUTPUT_JSON".into());
    }
    let tenants: u64 = env_or("TENANTS", 100);
    let query_count: usize = env_or("QUERIES", 200);
    let k: usize = env_or("K", 100);
    let concurrency: usize = env_or("CONCURRENCY", 8);
    let measured_ops: usize = env_or("MEASURED_OPS", 2000);
    let tree_counts = env_list("TREE_COUNTS", "1,10,50");
    let residual_pcts = env_list("RESIDUAL_PCTS", "100,10");
    let beams = env_list("BEAMS", "16,32,64,128,192");

    if tenants == 0 {
        return Err("TENANTS must be greater than 0".into());
    }
    if query_count == 0 {
        return Err("QUERIES must be greater than 0".into());
    }
    if concurrency == 0 {
        return Err("CONCURRENCY must be greater than 0".into());
    }
    if measured_ops == 0 {
        return Err("MEASURED_OPS must be greater than 0".into());
    }
    if tree_counts.is_empty() || tree_counts.contains(&0) {
        return Err("TREE_COUNTS entries must be greater than 0".into());
    }

    let data = load_large(&args[0])?;
    let metric = if args[0] == "cohere-1m" {
        Metric::Cosine
    } else {
        Metric::L2
    };
    let queries = data.queries[..query_count.min(data.queries.len())].to_vec();
    let rows: Vec<(i64, i64)> = (0..data.base.len())
        .map(|i| fields_for(i, tenants))
        .collect();

    let db_dir = Path::new(&args[1]);
    let reuse = db_dir.exists();
    let mut db_options = Options::default();
    db_options.create_if_missing(true);
    let database = ktann_rocksdb::open_database(&db_options, db_dir)?;
    let backend = RocksDbBackend::new(database, BackendNamespace::new("multi-tenant")?);
    let runtime = Runtime::new(backend, RuntimeConfig::default())?;
    let build_started = Instant::now();
    let index = if reuse {
        runtime.open_index(INDEX_NAME).await?
    } else {
        let mut config = IndexConfig::new(data.base[0].len(), metric)?
            .with_fields(vec![
                FieldSchema::new("tenant", DataType::I64)?,
                FieldSchema::new("u", DataType::I64)?,
            ])?
            .with_tree_key_fields(vec![FieldId(0)])?;
        if let Ok(bounds) = std::env::var("INTERNAL") {
            let (lo, hi) = bounds.split_once(':').ok_or("INTERNAL must be MIN:MAX")?;
            config = config.with_internal_partition_entries(lo.parse()?, hi.parse()?)?;
        }
        let job = runtime.start_bulk_build(INDEX_NAME, config).await?;
        let ids = Arc::new(data.ids.clone());
        let base = Arc::new(data.base.clone());
        let fields = Arc::new(rows.clone());
        let source = move || {
            let (ids, base, fields) = (ids.clone(), base.clone(), fields.clone());
            (0..ids.len()).map(move |i| {
                let (tenant, u) = fields[i];
                Record::new(
                    ids[i].clone(),
                    base[i].clone(),
                    vec![Value::I64(tenant), Value::I64(u)],
                )
            })
        };
        let canonical_db_dir = std::fs::canonicalize(db_dir)?;
        let workspace_dir = match canonical_db_dir.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => tempfile::Builder::new()
                .prefix("ktann-multi-tenant-bulk-")
                .tempdir_in(parent)?,
            _ => tempfile::Builder::new()
                .prefix("ktann-multi-tenant-bulk-")
                .tempdir()?,
        };
        let workspace = std::path::absolute(workspace_dir.path())?;
        let parallelism = std::thread::available_parallelism().map_or(4, |n| n.get());
        let index = job
            .complete(
                source,
                BulkBuildOptions::new(),
                BulkWorkerOptions::new()
                    .with_workspace(workspace)?
                    .with_parallelism(parallelism)?
                    .with_memory_bytes(env_or("BULK_MEMORY_BYTES", 4_usize << 30))?,
            )
            .await?;
        workspace_dir.close()?;
        index
    };
    let build_seconds = build_started.elapsed().as_secs_f64();
    let verify = index
        .verify(
            ktann::api::VerifyOptions::default()
                .with_object_limit(u64::MAX)?
                .with_memory_limit_bytes(1 << 30)?,
        )
        .await?;
    eprintln!(
        "index ready (reused={reuse}, {build_seconds:.1}s): verify_complete={} trees={} partitions={} max_level={:?}",
        verify.complete,
        verify.topology.trees,
        verify.topology.partitions,
        verify.topology.max_level
    );

    let mut report = vec![json!({
        "dataset": args[0], "tenants": tenants, "queries": queries.len(), "k": k,
        "concurrency": concurrency, "measured_ops": measured_ops, "reused_index": reuse,
        "build_seconds": build_seconds, "verify_complete": verify.complete,
        "trees": verify.topology.trees, "partitions": verify.topology.partitions,
        "max_level": verify.topology.max_level,
        "partitions_by_level": verify.topology.partitions_by_level,
    })];
    for &tree_count in &tree_counts {
        let chosen: Vec<i64> = (0..u64::from(tree_count))
            .map(|i| (i * tenants / u64::from(tree_count)) as i64)
            .collect();
        for &pct in &residual_pcts {
            let eligible: Vec<bool> = rows
                .iter()
                .map(|&(t, u)| chosen.contains(&t) && (pct >= 100 || u < i64::from(pct)))
                .collect();
            let eligible_rows = eligible.iter().filter(|&&e| e).count();
            let truth = ground_truth(metric, &data.base, &data.ids, &eligible, &queries, k);
            let pred = predicate(&chosen, pct);
            for &beam in &beams {
                // Warm the Partition Cache for this workload before measuring.
                for q in &queries {
                    let req = SearchRequest::new(q.as_ref(), k)?
                        .with_predicate(pred.clone())
                        .with_options(SearchOptions::default().with_leaf_beam_size(beam)?);
                    index.search(req).await?;
                }
                let mut row = measure(
                    &index,
                    &queries,
                    &truth,
                    &pred,
                    k,
                    beam,
                    concurrency,
                    measured_ops,
                )
                .await;
                row["trees"] = json!(tree_count);
                row["residual_pct"] = json!(pct);
                row["eligible_rows"] = json!(eligible_rows);
                eprintln!("{row}");
                report.push(row);
                std::fs::write(&args[2], serde_json::to_vec_pretty(&report)?)?;
            }
        }
    }
    runtime.shutdown().await?;
    Ok(())
}
