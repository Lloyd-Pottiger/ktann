use super::super::numeric::VectorKernel;
use super::*;
use crate::api::{DataType, Metric, Value};
use crate::storage::values::ChildEntry;
use sha2::{Digest, Sha256};

/// Holds owned SoA test projections beside CSR topology for score and encoded
/// round-trip comparisons. Production only exposes encoded builds
/// and complete snapshot-bound bodies.
#[derive(Debug)]
pub(crate) struct TestGraph {
    body: InternalBody,
    kernel: MetricKernel,
    graph: Graph,
    identity: [u8; 16],
    peak_bytes: usize,
}

impl TestGraph {
    pub(crate) fn build(
        body: InternalBody,
        kernel: impl Into<MetricKernel>,
        parameters: Parameters,
        tree: &TreeKey,
        parent: PartitionKey,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let kernel = kernel.into();
        let (graph, identity, peak_bytes) = build_graph(
            &body,
            kernel,
            parameters,
            tree,
            parent,
            working_bytes,
            check,
        )?;
        Ok(Self {
            body,
            kernel,
            graph,
            identity,
            peak_bytes,
        })
    }

    pub(crate) fn search(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        working_bytes: usize,
        scratch: &mut Workspace,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<Candidate>, Stats)> {
        search_graph(
            &self.body,
            self.kernel,
            &self.graph,
            query,
            beam,
            ef,
            working_bytes,
            scratch,
            check,
        )
    }

    fn exact(
        &self,
        query: &[f32],
        beam: usize,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<Candidate>> {
        exact_search(&self.body, self.kernel, query, beam, working_bytes, check)
    }
}

use std::cell::Cell;

const MEMORY: usize = 128 * 1024 * 1024;

/// Measures production routing on fixed graphs; construction and result digests
/// stay outside query timing. Fresh scratch matches the production read path.
#[test]
#[ignore = "release-only routing performance diagnostic"]
fn local_routing_performance() {
    use std::hint::black_box;
    use std::time::Instant;

    for (n, dimension) in [(512, 128), (4096, 128), (4096, 768), (16384, 128)] {
        let mut seed = 19_u64;
        let mut vector = || {
            (0..dimension)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed >> 40) as f32 / (1_u32 << 24) as f32
                })
                .collect::<Vec<_>>()
        };
        let rows = children((0..n).map(|_| vector()).collect());
        let queries: Vec<_> = (0..64).map(|_| vector()).collect();
        let kernel = VectorKernel::new(dimension, Metric::L2, [0; 32]).unwrap();
        let parameters = params();
        let started = Instant::now();
        let graph = build(&kernel, &rows, parameters);
        let build_us = started.elapsed().as_micros();
        let run = |query: &[f32]| {
            let mut scratch = Workspace::new(n, parameters.m).unwrap();
            graph
                .search(query, 16, 64, MEMORY, &mut scratch, &|| Ok(()))
                .unwrap()
        };
        let mut digest = Sha256::new();
        for query in &queries {
            let (hits, stats) = run(query);
            digest.update((stats.distances as u64).to_le_bytes());
            digest.update((stats.visits as u64).to_le_bytes());
            for hit in hits {
                digest.update(hit.node.to_le_bytes());
                digest.update(hit.distance.to_bits().to_le_bytes());
            }
        }
        let scratch = Workspace::new(n, parameters.m).unwrap();
        println!(
            "n={n} d={dimension} build_us={build_us} workspace_bytes={} digest={:02x?}",
            scratch.allocated_bytes(),
            digest.finalize()
        );
        drop(scratch);
        for round in 0..5 {
            let started = Instant::now();
            for query in &queries {
                black_box(run(black_box(query)));
            }
            println!(
                "n={n} d={dimension} round={round} ns_per_query={}",
                started.elapsed().as_nanos() / queries.len() as u128
            );
        }
    }
}

fn key(value: u64) -> PartitionKey {
    PartitionKey::new(value).unwrap()
}

fn tree() -> TreeKey {
    TreeKey::encode(&[], &[]).unwrap()
}

fn params() -> Parameters {
    Parameters {
        m: 12,
        ef_construction: 128,
        seed: [7; 32],
    }
}

fn children(rows: Vec<Vec<f32>>) -> Vec<ChildEntry> {
    rows.into_iter()
        .enumerate()
        .map(|(i, row)| ChildEntry::new(key(i as u64 * 3 + 10), row))
        .collect()
}

fn body_from_entries(kernel: &VectorKernel, children: &[ChildEntry]) -> InternalBody {
    InternalBody::try_from_child_entries(children, kernel.dimension(), &|| Ok(())).unwrap()
}

fn build(kernel: &VectorKernel, children: &[ChildEntry], parameters: Parameters) -> TestGraph {
    let body = body_from_entries(kernel, children);
    TestGraph::build(
        body,
        kernel,
        parameters,
        &tree(),
        key(1),
        MEMORY,
        &|| Ok(()),
    )
    .unwrap()
}

// Independent scalar oracle: no graph distance callback or production selector.
fn oracle(metric: Metric, rows: &[ChildEntry], query: &[f32], beam: usize) -> Vec<Candidate> {
    let mut hits: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(node, child)| {
            let distance = match metric {
                Metric::L2 => query
                    .iter()
                    .zip(child.centroid())
                    .map(|(&a, &b)| {
                        let delta = a as f64 - b as f64;
                        delta * delta
                    })
                    .sum(),
                Metric::Cosine | Metric::InnerProduct => -query
                    .iter()
                    .zip(child.centroid())
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>(),
            };
            Candidate {
                node: node as u32,
                distance,
            }
        })
        .collect();
    hits.sort_by(|a, b| {
        a.distance
            .partial_cmp(&b.distance)
            .unwrap()
            .then(a.node.cmp(&b.node))
    });
    hits.truncate(beam);
    hits
}

// Fixed integer generator keeps fixture vectors independent from graph RNG.
fn fixture(count: usize, dimension: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            (0..dimension)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    ((state >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
                })
                .collect()
        })
        .collect()
}

/// Validate built topology through the same encoding boundary used by serving.
fn validated_encoding(graph: &TestGraph, m: usize) -> Vec<u8> {
    let bytes = graph.graph.encode(&|| Ok(())).unwrap();
    Graph::decode_verified(&bytes, graph.body.len(), m, &|| Ok(())).unwrap();
    bytes
}

#[test]
fn rejects_invalid_inputs_and_admits_checked_resource_bounds() {
    let kernel = VectorKernel::new(2, Metric::L2, [0; 32]).unwrap();
    let mk = kernel.metric_kernel();
    for rows in [
        children(vec![vec![0.0]]),
        children(vec![vec![f32::NAN, 0.0]]),
        children(vec![vec![f32::INFINITY, 0.0]]),
        vec![
            ChildEntry::new(key(3), [0.0, 0.0]),
            ChildEntry::new(key(3), [1.0, 1.0]),
        ],
        vec![
            ChildEntry::new(key(5), [0.0, 0.0]),
            ChildEntry::new(key(3), [1.0, 1.0]),
        ],
    ] {
        assert_eq!(
            InternalBody::try_from_child_entries(&rows, 2, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    // Empty (`n == 0`) graphs fail closed as InvalidArgument in engine APIs
    // and Corruption in codec validation/decoding.
    let empty_body = InternalBody::try_from_child_entries(&[], 2, &|| Ok(())).unwrap();
    assert_eq!(
        build_graph(&empty_body, mk, params(), &tree(), key(1), MEMORY, &|| Ok(
            ()
        ))
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        Workspace::new(0, 8).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        graph::workspace_bound(0).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        graph::build_bound(0, 4).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        codec::encoded_bound(0, 4).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        codec::csr_resident_bound(0, 4).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        GraphMemoryModel::new(0, 2, 4).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );

    let rows = children(vec![vec![0.0; 2]; 2]);
    let body = body_from_entries(&kernel, &rows);
    for capacity in [0, 1, graph::MAX_ENGINE_NODES + 1] {
        assert_eq!(
            validate_body(mk, &body, capacity, true, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
    validate_body(mk, &body, 2, true, &|| Ok(())).unwrap();
    for (m, ef) in [(0, 10), (1, 10), (10, 9), (usize::MAX, usize::MAX)] {
        let invalid = Parameters {
            m,
            ef_construction: ef,
            ..params()
        };
        assert_eq!(
            TestGraph::build(body.clone(), mk, invalid, &tree(), key(1), MEMORY, &|| Ok(
                ()
            ))
            .unwrap_err()
            .kind(),
            ErrorKind::InvalidArgument
        );
    }
    let model = GraphMemoryModel::new(2, 2, params().m).unwrap();
    let projections = model.projections_bytes().unwrap();
    let bound = model.build_or_update(projections, Metric::L2).unwrap();
    assert_eq!(
        TestGraph::build(
            body.clone(),
            mk,
            params(),
            &tree(),
            key(1),
            bound - 1,
            &|| panic!("must reject before graph work")
        )
        .unwrap_err()
        .kind(),
        ErrorKind::LimitExceeded
    );
    let graph = TestGraph::build(body.clone(), mk, params(), &tree(), key(1), bound, &|| {
        Ok(())
    })
    .unwrap();
    assert!(graph.peak_bytes <= bound - projections);
    let mut scratch = Workspace::new(2, 8).unwrap();
    for (query, beam, ef) in [
        (&[0.0][..], 1, 8),
        (&[f32::NAN, 0.0][..], 1, 8),
        (&[0.0, 0.0][..], 0, 8),
        (&[0.0, 0.0][..], 1, 0),
    ] {
        assert_eq!(
            graph
                .search(query, beam, ef, MEMORY, &mut scratch, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
    // Graph queries retain one result buffer; workspace scratch is already included.
    let query = [0.0; 2];
    let query_budget = projections
        + size_of_val(&query)
        + graph.graph.resident_bytes()
        + scratch.allocated_bytes()
        + size_of::<Candidate>()
        + 1024;
    assert_eq!(
        graph
            .search(&query, 1, 8, query_budget, &mut scratch, &|| Ok(()))
            .unwrap()
            .0,
        oracle(Metric::L2, &rows, &query, 1)
    );
    assert_eq!(
        graph
            .search(&query, 1, 8, query_budget - 1, &mut scratch, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        exact_search(&body, mk, &[0.0; 2], 1, 1, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert!(graph::build_bound(usize::MAX, 2).is_err());
    assert!(graph::build_bound(graph::MAX_ENGINE_NODES + 1, 2).is_err());
}

#[test]
fn singleton_small_and_exhaustive_queries_match_independent_oracle() {
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let kernel = VectorKernel::new(2, metric, [0; 32]).unwrap();
        for n in 1..=8 {
            let rows = children(fixture(n, 2, 3));
            let graph = build(&kernel, &rows, params());
            validated_encoding(&graph, params().m);
            let mut scratch = Workspace::new(n, params().m).unwrap();
            let query = [0.2, -0.7];
            let expected = oracle(metric, &rows, &query, n);
            let (hits, stats) = graph
                .search(
                    &query,
                    usize::MAX,
                    usize::MAX,
                    MEMORY,
                    &mut scratch,
                    &|| Ok(()),
                )
                .unwrap();
            let exact = graph.exact(&query, usize::MAX, MEMORY, &|| Ok(())).unwrap();
            assert_eq!(hits, exact);
            assert_eq!(
                stats.distances, n,
                "exhaustive scan must score each child exactly once"
            );
            assert_eq!(
                hits.iter().map(|h| h.node).collect::<Vec<_>>(),
                expected.iter().map(|h| h.node).collect::<Vec<_>>()
            );
            for (hit, oracle_hit) in hits.iter().zip(&expected) {
                let scale = oracle_hit.distance.abs().max(1.0);
                assert!(
                    (hit.distance - oracle_hit.distance).abs()
                        <= 8.0 * f64::from(f32::EPSILON) * scale
                );
                assert_eq!(
                    hit.distance.to_bits(),
                    kernel
                        .metric_kernel()
                        .routing_distance_validated(&query, rows[hit.node as usize].centroid())
                        .to_bits()
                );
                assert_eq!(
                    graph.body.keys()[hit.node as usize],
                    rows[hit.node as usize].child()
                );
            }
        }
    }
}

#[test]
fn numeric_range_zero_centroids_and_distance_ties_keep_kernel_semantics() {
    let rows = children(vec![
        vec![1e20, 1e20],
        vec![2e20, 2e20],
        vec![0.0, -0.0],
        vec![1e-8, 0.0],
    ]);
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let kernel = VectorKernel::new(2, metric, [11; 32]).unwrap();
        let graph = build(&kernel, &rows, params());
        let mut scratch = Workspace::new(rows.len(), params().m).unwrap();
        for query in [[1e20, -1e20], [1.0, 0.0], [-0.0, 0.0]] {
            let (hits, _) = graph
                .search(&query, rows.len(), 1, MEMORY, &mut scratch, &|| Ok(()))
                .unwrap();
            let exact = graph.exact(&query, rows.len(), MEMORY, &|| Ok(())).unwrap();
            assert_eq!(hits, exact);
            assert!(
                hits.windows(2)
                    .all(|pair| Ranked(pair[0]) < Ranked(pair[1]))
            );
            // Overflowing 1e20 rows fall back to exact f64 and must match the f64 oracle bit-for-bit.
            let f64_oracle = oracle(metric, &rows, &query, rows.len());
            for hit in &hits {
                assert!(hit.distance.is_finite());
                assert_eq!(
                    hit.distance.to_bits(),
                    kernel
                        .metric_kernel()
                        .routing_distance_validated(&query, rows[hit.node as usize].centroid())
                        .to_bits()
                );
                let oracle_hit = f64_oracle.iter().find(|h| h.node == hit.node).unwrap();
                let scale = oracle_hit.distance.abs().max(1.0);
                assert!(
                    (hit.distance - oracle_hit.distance).abs()
                        <= 8.0 * f64::from(f32::EPSILON) * scale
                );
                if hit.node < 2 && query[0] != 0.0 {
                    // For [1e20, 1e20] and [2e20, 2e20] under L2 (or query=[1e20,-1e20]),
                    // f32 overflows and falls back to exact f64.
                    if metric == Metric::L2 || query[0].abs() >= 1e20 {
                        assert_eq!(hit.distance.to_bits(), oracle_hit.distance.to_bits());
                    }
                }
            }
        }
    }
}

#[test]
fn duplicate_centroids_fill_full_parent_beam_with_bounded_connected_graph() {
    let rows = children(vec![vec![0.0; 2]; 256]);
    let kernel = VectorKernel::new(2, Metric::L2, [0; 32]).unwrap();
    let parameters = Parameters {
        m: 4,
        ef_construction: 32,
        ..params()
    };
    let graph = build(&kernel, &rows, parameters);
    validated_encoding(&graph, parameters.m);
    let ws_bound = graph::workspace_bound(rows.len()).unwrap();
    let mut scratch = Workspace::new(rows.len(), 32).unwrap();
    for beam in [1, 8, 64, 255, 256] {
        let (hits, _) = graph
            .search(&[0.0; 2], beam, 32, MEMORY, &mut scratch, &|| Ok(()))
            .unwrap();
        assert_eq!(hits.len(), beam);
        assert!(hits.windows(2).all(|pair| pair[0].node < pair[1].node));
        assert!(scratch.allocated_bytes() <= ws_bound);
        let again = graph
            .search(&[0.0; 2], beam, 32, MEMORY, &mut scratch, &|| Ok(()))
            .unwrap()
            .0;
        assert_eq!(hits, again);
    }
}

#[test]
fn seeded_builds_and_partition_identity_are_reproducible() {
    let rows = children(fixture(512, 4, 937));
    let kernel = VectorKernel::new(4, Metric::InnerProduct, [0; 32]).unwrap();
    let first = build(&kernel, &rows, params());
    let encoded = validated_encoding(&first, params().m);
    let fingerprint = format!(
        "local-hnsw-encoding:{:02x?}",
        Sha256::digest(&encoded).as_slice()
    );
    if std::env::var_os("KTANN_HNSW_ENCODING_CHILD").is_some() {
        println!("{fingerprint}");
        return;
    }
    for _ in 0..2 {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "search::local_hnsw::tests::seeded_builds_and_partition_identity_are_reproducible",
                "--nocapture",
            ])
            .env("KTANN_HNSW_ENCODING_CHILD", "1")
            .output()
            .unwrap();
        assert!(
            child.status.success(),
            "{}",
            String::from_utf8_lossy(&child.stderr)
        );
        assert!(
            String::from_utf8_lossy(&child.stdout)
                .lines()
                .any(|line| line == fingerprint)
        );
    }
    let second = build(&kernel, &rows, params());
    assert_eq!(encoded, validated_encoding(&second, params().m));
    let third = build(
        &kernel,
        &rows,
        Parameters {
            seed: [8; 32],
            ..params()
        },
    );
    assert_ne!(encoded, validated_encoding(&third, params().m));
    let other_tree = TreeKey::encode(&[DataType::I64], &[Value::I64(3)]).unwrap();
    assert_ne!(
        partition_seed([7; 32], &tree(), key(1)),
        partition_seed([7; 32], &other_tree, key(1))
    );
    assert_ne!(
        partition_seed([7; 32], &tree(), key(1)),
        partition_seed([7; 32], &tree(), key(2))
    );
}

#[test]
fn independent_queries_have_good_coverage_for_all_metrics_and_seeds() {
    // The independent scalar oracle can round differently. Coverage compares
    // identities; native scores below must still match the routing kernel bits.
    let nodes = |hits: &[Candidate]| hits.iter().map(|hit| hit.node).collect::<Vec<_>>();
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let kernel = VectorKernel::new(12, metric, [3; 32]).unwrap();
        let rows = children(
            fixture(512, 12, 413)
                .into_iter()
                .map(|row| {
                    let routing = kernel.preprocess(&row).unwrap();
                    kernel.normalize_centroid(&routing).unwrap().into_vec()
                })
                .collect(),
        );
        let queries = fixture(16, 12, 887);
        for seed in [[7; 32], [19; 32]] {
            let graph = build(&kernel, &rows, Parameters { seed, ..params() });
            validated_encoding(&graph, params().m);
            let ws_bound = graph::workspace_bound(rows.len()).unwrap();
            let mut scratch = Workspace::new(rows.len(), 96).unwrap();
            let query = kernel.preprocess(&queries[0]).unwrap();
            assert_eq!(
                nodes(
                    &graph
                        .search(&query, 7, usize::MAX, MEMORY, &mut scratch, &|| Ok(()))
                        .unwrap()
                        .0
                ),
                nodes(&oracle(metric, &rows, &query, 7)),
                "clipped full exploration must recover the exact local top-k"
            );
            let bytes = scratch.allocated_bytes();
            let mut correct = 0;
            let mut distances = 0;
            for query in &queries {
                let query = kernel.preprocess(query).unwrap();
                let truth = oracle(metric, &rows, &query, 16);
                assert_eq!(
                    nodes(&graph.exact(&query, 16, MEMORY, &|| Ok(())).unwrap()),
                    nodes(&truth)
                );
                let (hits, stats) = graph
                    .search(&query, 16, 96, MEMORY, &mut scratch, &|| Ok(()))
                    .unwrap();
                assert_eq!(hits.len(), 16);
                assert!(
                    hits.windows(2)
                        .all(|pair| Ranked(pair[0]) < Ranked(pair[1]))
                );
                for hit in &hits {
                    assert_eq!(
                        hit.distance.to_bits(),
                        kernel
                            .metric_kernel()
                            .routing_distance_validated(&query, rows[hit.node as usize].centroid())
                            .to_bits()
                    );
                    correct += usize::from(truth.iter().any(|expected| hit.node == expected.node));
                }
                distances += stats.distances;
                assert!(stats.visits <= rows.len() * (graph::MAX_LEVEL_CAP as usize + 1));
                assert!(
                    scratch.allocated_bytes() <= ws_bound,
                    "workspace stayed within bound ({} <= {ws_bound})",
                    scratch.allocated_bytes()
                );
            }
            let coverage = correct as f64 / (queries.len() * 16) as f64;
            eprintln!(
                "{metric:?} seed={} coverage={coverage:.4} mean_distances={:.1} build_peak={} graph={} scratch={bytes}",
                seed[0],
                distances as f64 / queries.len() as f64,
                graph.peak_bytes,
                graph.graph.resident_bytes()
            );
            assert!(
                coverage >= 0.90,
                "fixture quality regression: {metric:?}: {coverage}"
            );
        }
    }
}

#[test]
fn cancellation_unwinds_build_and_query_and_scratch_can_be_reused() {
    let rows = children(fixture(256, 8, 781));
    let kernel = VectorKernel::new(8, Metric::L2, [0; 32]).unwrap();
    let body = body_from_entries(&kernel, &rows);
    let mk = kernel.metric_kernel();
    let calls = Cell::new(0);
    let stop = || {
        calls.set(calls.get() + 1);
        if calls.get() > 30 {
            Err(Error::new(ErrorKind::DeadlineExceeded))
        } else {
            Ok(())
        }
    };
    assert_eq!(
        TestGraph::build(body.clone(), mk, params(), &tree(), key(1), MEMORY, &stop)
            .unwrap_err()
            .kind(),
        ErrorKind::DeadlineExceeded
    );
    let graph = build(&kernel, &rows, params());
    let mut scratch = Workspace::new(256, params().m).unwrap();
    let query = [0.3; 8];
    let calls = Cell::new(0);
    let stop = || {
        calls.set(calls.get() + 1);
        if calls.get() > 3 {
            Err(Error::new(ErrorKind::Cancelled))
        } else {
            Ok(())
        }
    };
    for (beam, ef) in [(16, 256), (256, 1)] {
        calls.set(0);
        assert_eq!(
            graph
                .search(&query, beam, ef, MEMORY, &mut scratch, &stop)
                .unwrap_err()
                .kind(),
            ErrorKind::Cancelled
        );
        let hits = graph
            .search(&query, beam, ef, MEMORY, &mut scratch, &|| Ok(()))
            .unwrap()
            .0;
        assert_eq!(
            hits,
            exact_search(&body, mk, &query, beam, MEMORY, &|| Ok(())).unwrap()
        );
        assert_eq!(
            hits.iter().map(|h| h.node).collect::<Vec<_>>(),
            oracle(Metric::L2, &rows, &query, beam)
                .iter()
                .map(|h| h.node)
                .collect::<Vec<_>>()
        );
    }
    // Scoring 256 inputs needs five checks; the eighth interrupts output extraction.
    calls.set(0);
    let stop_output = || {
        calls.set(calls.get() + 1);
        if calls.get() > 7 {
            Err(Error::new(ErrorKind::Cancelled))
        } else {
            Ok(())
        }
    };
    assert_eq!(
        exact_search(&body, mk, &query, 256, MEMORY, &stop_output)
            .unwrap_err()
            .kind(),
        ErrorKind::Cancelled
    );
}

#[test]
fn immutable_graph_supports_parallel_queries_with_separate_scratch() {
    let rows = children(fixture(128, 4, 947));
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let graph = build(&kernel, &rows, params());
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let mut scratch = Workspace::new(128, params().m).unwrap();
                    graph
                        .search(&[0.1; 4], 32, 64, MEMORY, &mut scratch, &|| Ok(()))
                        .unwrap()
                        .0
                })
            })
            .collect();
        let outputs: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        assert!(outputs.windows(2).all(|pair| pair[0] == pair[1]));
    });
}

#[path = "persistence_tests.rs"]
mod persistence_tests;

#[test]
fn dispersion_changes_query_navigation_but_not_write_routing() {
    use crate::storage::values::PartitionCentroid;
    let rows = vec![
        ChildEntry::from_centroid(
            key(2),
            PartitionCentroid::with_dispersion(vec![1.0, 0.0], 1.0).unwrap(),
        ),
        ChildEntry::new(key(3), vec![0.95, 0.3122499]),
    ];
    for metric in [Metric::Cosine, Metric::L2, Metric::InnerProduct] {
        let kernel = VectorKernel::new(2, metric, [0; 32]).unwrap();
        let graph = build(&kernel, &rows, params());
        let mut scratch = Workspace::new(rows.len(), params().m).unwrap();
        let query = [1.0, 0.0];
        let (hits, _) = graph
            .search(&query, 1, 2, MEMORY, &mut scratch, &|| Ok(()))
            .unwrap();
        let exact = graph.exact(&query, 1, MEMORY, &|| Ok(())).unwrap();
        assert_eq!(hits, exact);
        assert_eq!(hits[0].node, u32::from(metric == Metric::Cosine));
        let (writes, _) = search_graph_scoring(
            &graph.body,
            graph.kernel,
            &graph.graph,
            &query,
            1,
            2,
            MEMORY,
            &mut scratch,
            &|| Ok(()),
            SearchMode::Write,
        )
        .unwrap();
        assert_eq!(writes[0].node, 0);
        assert_eq!(
            writes[0].distance.to_bits(),
            kernel
                .placement_distance_validated(&query, rows[0].centroid())
                .to_bits()
        );
    }
}

/// Parses base-layer adjacency lists from a validated compact little-endian CSR stream.
/// Returns `(min_degree, mean_degree, successor_cycle_edges)` across all `n` nodes.
fn base_layer_topology_stats(encoded: &[u8], n: usize, m: usize) -> (usize, f64, usize) {
    assert_eq!(
        usize::from(u16::from_le_bytes(encoded[0..2].try_into().unwrap())),
        n
    );
    assert_eq!(usize::from(encoded[2]), m);
    let mut pos = codec::COMPACT_HEADER_BYTES;
    let levels = &encoded[pos..pos + n];
    pos += n;
    let mut min_degree = usize::MAX;
    let mut total_degree = 0_usize;
    let mut successor_edges = 0_usize;
    for (node, &level) in levels.iter().enumerate() {
        for layer in 0..=level {
            let degree = usize::from(encoded[pos]);
            pos += 1;
            let expected_successor = (node + 1) % n;
            let mut has_successor = false;
            for _ in 0..degree {
                let target = usize::from(u16::from_le_bytes(
                    encoded[pos..pos + 2].try_into().unwrap(),
                ));
                pos += 2;
                if layer == 0 && target == expected_successor {
                    has_successor = true;
                }
            }
            if layer == 0 {
                min_degree = min_degree.min(degree);
                total_degree += degree;
                successor_edges += usize::from(has_successor);
            }
        }
    }
    assert_eq!(pos, encoded.len());
    (min_degree, total_degree as f64 / n as f64, successor_edges)
}

/// Deterministic pseudo-unit vector in `R^dim` scaled to `radius`.
fn shell_vector(seed: &mut u64, dim: usize, radius: f32) -> Vec<f32> {
    let mut raw = Vec::with_capacity(dim);
    let mut norm_sq = 0.0_f64;
    for _ in 0..dim {
        // Sum 4 uniform draws for an approximately isotropic Gaussian direction.
        let mut s = 0.0_f64;
        for _ in 0..4 {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            s += (*seed >> 40) as f64 / (1_u64 << 24) as f64 - 0.5;
        }
        raw.push(s);
        norm_sq += s * s;
    }
    let scale = f64::from(radius) / norm_sq.sqrt().max(1e-12);
    raw.into_iter().map(|v| (v * scale) as f32).collect()
}

#[test]
fn multi_shell_inner_product_hnsw_avoids_repair_collapse_and_preserves_query_and_write_recall() {
    let n = 1536_usize;
    let dim = 16_usize;
    let shells = [0.25_f32, 0.75, 1.5, 3.0, 6.0, 12.0];
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let kernel = VectorKernel::new(dim, Metric::InnerProduct, [5; 32]).unwrap();
    let rows = children(
        (0..n)
            .map(|i| {
                let radius = shells[i % shells.len()];
                let raw = shell_vector(&mut rng, dim, radius);
                kernel.preprocess(&raw).unwrap().into_vec()
            })
            .collect(),
    );
    let parameters = Parameters {
        m: 16,
        ef_construction: 128,
        seed: [11; 32],
    };
    let graph = build(&kernel, &rows, parameters);
    let encoded = validated_encoding(&graph, parameters.m);
    let (min_degree, mean_degree, successor_edges) =
        base_layer_topology_stats(&encoded, n, parameters.m);
    // `repair()` unconditionally injects `(i + 1) % n` on all `n` nodes when triggered.
    assert!(
        successor_edges < n / 10,
        "repair() directed-cycle collapse must not trigger: successor_edges={successor_edges}/{n}"
    );
    assert!(
        min_degree >= 1,
        "expected connected non-degenerate base-layer degrees, got min_degree={min_degree}"
    );
    assert!(
        mean_degree >= 9.0,
        "expected healthy mean base-layer degree across 6 norm shells, got {mean_degree:.2}"
    );

    let mut scratch = Workspace::new(n, parameters.m).unwrap();

    // 1. MIPS query routing: > 95% HNSW-vs-Exact recall across diverse query directions.
    let query_count = 32_usize;
    let beam = 16_usize;
    let mut query_hits = 0_usize;
    for q_idx in 0..query_count {
        let raw_q = shell_vector(&mut rng, dim, 1.0 + (q_idx % 5) as f32);
        let query = kernel.preprocess(&raw_q).unwrap();
        let exact = graph.exact(&query, beam, MEMORY, &|| Ok(())).unwrap();
        let (hits, _) = graph
            .search(&query, beam, 96, MEMORY, &mut scratch, &|| Ok(()))
            .unwrap();
        assert_eq!(hits.len(), beam);
        for hit in &hits {
            assert_eq!(
                hit.distance.to_bits(),
                kernel
                    .metric_kernel()
                    .routing_distance_validated(&query, rows[hit.node as usize].centroid())
                    .to_bits()
            );
            query_hits += usize::from(exact.iter().any(|e| e.node == hit.node));
        }
    }
    let mips_recall = query_hits as f64 / (query_count * beam) as f64;
    eprintln!(
        "multi-shell IP HNSW (n={n}, d={dim}): min_deg={min_degree}, mean_deg={mean_degree:.2}, successor={successor_edges}/{n}, mips_recall@{beam}={mips_recall:.4}"
    );
    assert!(
        mips_recall > 0.95,
        "multi-shell IP HNSW MIPS recall must exceed 95%, got {mips_recall:.4}"
    );

    // 2. Foreground write routing (`SearchMode::Write`) on the same >= 1024-node AL2 graph:
    // test write targets from every norm shell plus 10x max norm out-of-ball writes.
    let write_radii = [0.25_f32, 0.75, 1.5, 3.0, 6.0, 12.0, 120.0];
    let write_beam = 8_usize;
    let write_ef = 64_usize;
    let per_radius = 16_usize;
    let mut total_write_top1 = 0_usize;
    let mut total_write_topk = 0_usize;
    for &radius in &write_radii {
        let mut shell_top1 = 0_usize;
        let mut shell_topk = 0_usize;
        for _ in 0..per_radius {
            let raw_w = shell_vector(&mut rng, dim, radius);
            let write_vec = kernel.preprocess(&raw_w).unwrap();
            let mut exact_l2: Vec<(f64, u32)> = rows
                .iter()
                .enumerate()
                .map(|(idx, child)| {
                    (
                        kernel.placement_distance_validated(&write_vec, child.centroid()),
                        idx as u32,
                    )
                })
                .collect();
            exact_l2.sort_by(|a, b| compare_finite(a.0, b.0).then(a.1.cmp(&b.1)));
            exact_l2.truncate(write_beam);

            let (hits, _) = search_graph_scoring(
                &graph.body,
                graph.kernel,
                &graph.graph,
                &write_vec,
                write_beam,
                write_ef,
                MEMORY,
                &mut scratch,
                &|| Ok(()),
                SearchMode::Write,
            )
            .unwrap();
            assert_eq!(hits.len(), write_beam);
            for hit in &hits {
                assert_eq!(
                    hit.distance.to_bits(),
                    kernel
                        .placement_distance_validated(
                            &write_vec,
                            rows[hit.node as usize].centroid(),
                        )
                        .to_bits()
                );
            }
            if hits[0].node == exact_l2[0].1 {
                shell_top1 += 1;
            }
            for hit in &hits {
                shell_topk += usize::from(exact_l2.iter().any(|&(_, idx)| idx == hit.node));
            }
        }
        total_write_top1 += shell_top1;
        total_write_topk += shell_topk;
    }
    let overall_top1 = total_write_top1 as f64 / (write_radii.len() * per_radius) as f64;
    let overall_topk =
        total_write_topk as f64 / (write_radii.len() * per_radius * write_beam) as f64;
    assert!(
        overall_top1 >= 0.95,
        "write-routing L2 top-1 recall on multi-shell IP HNSW too low: {overall_top1:.4}"
    );
    assert!(
        overall_topk >= 0.90,
        "write-routing L2 recall@{write_beam} on multi-shell IP HNSW too low: {overall_topk:.4}"
    );
}

#[test]
fn graph_memory_model_separates_warm_and_cold_budgets_without_double_counting() {
    let n = 1024;
    let d = 128;
    let m = 16;
    let encoded_bytes = codec::encoded_bound(n, m).unwrap();
    let tree_bytes = 32;
    let model = GraphMemoryModel::new(n, d, m).unwrap();
    let projections = model.projections_bytes().unwrap();
    let cold = model.cold_restore(encoded_bytes, tree_bytes).unwrap();
    let resident_body = projections + codec::csr_resident_bound(n, m).unwrap();
    let warm = model.warm_search(resident_body, tree_bytes).unwrap();
    let preflight = model.cold_preflight(tree_bytes).unwrap();
    let validate_only = model.validate_only(projections, encoded_bytes).unwrap();
    let build_l2 = model.build_or_update(projections, Metric::L2).unwrap();
    let build_ip = model
        .build_or_update(projections, Metric::InnerProduct)
        .unwrap();

    // Warm query admission never charges cold decode buffers or encoded chunk payloads.
    assert!(warm <= cold, "warm ({warm}) must not exceed cold ({cold})");
    assert!(cold >= preflight);
    assert!(validate_only < build_l2);
    assert!(build_ip > build_l2);

    // Out-of-range node counts fail closed with InvalidArgument, and overflowing
    // projection sizes fail closed with LimitExceeded.
    assert_eq!(
        GraphMemoryModel::new(graph::MAX_ENGINE_NODES + 1, d, m)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        GraphMemoryModel::new(usize::MAX, d, m).unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        GraphMemoryModel::new(n, usize::MAX / 2, m)
            .unwrap()
            .projections_bytes()
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
}

#[test]
fn compact_codec_rejects_malformed_noncanonical_and_disconnected_streams() {
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let rows = children(fixture(64, 4, 71));
    let p = Parameters {
        m: 8,
        ef_construction: 32,
        seed: [5; 32],
    };
    let built = build(&kernel, &rows, p);
    let encoded = built.graph.encode(&|| Ok(())).unwrap();
    assert_eq!(encoded.len(), built.graph.encoded_len());
    codec::validate_encoded(&encoded, rows.len(), p.m, &|| Ok(())).unwrap();
    let decoded = Graph::decode_verified(&encoded, rows.len(), p.m, &|| Ok(())).unwrap();
    assert_eq!(decoded.encode(&|| Ok(())).unwrap(), encoded);
    let fast_decoded = Graph::decode_for_search(&encoded, rows.len(), p.m, &|| Ok(())).unwrap();
    assert_eq!(fast_decoded.encode(&|| Ok(())).unwrap(), encoded);

    let assert_corrupt = |bytes: &[u8], expected_n: usize, expected_m: usize, label: &str| {
        assert_eq!(
            codec::validate_encoded(bytes, expected_n, expected_m, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption,
            "validate_encoded must reject {label}"
        );
        assert_eq!(
            Graph::decode_verified(bytes, expected_n, expected_m, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption,
            "decode_verified must reject {label}"
        );
        assert_eq!(
            Graph::decode_for_search(bytes, expected_n, expected_m, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption,
            "decode_for_search must reject {label}"
        );
    };

    let write_header = |buf: &mut Vec<u8>,
                        nodes: u16,
                        m: u8,
                        max_level: u8,
                        entry: u16,
                        l0_edges: u32,
                        upper_edges: u32| {
        buf.extend_from_slice(&nodes.to_le_bytes());
        buf.push(m);
        buf.push(max_level);
        buf.extend_from_slice(&entry.to_le_bytes());
        buf.extend_from_slice(&0_u16.to_le_bytes());
        buf.extend_from_slice(&l0_edges.to_le_bytes());
        buf.extend_from_slice(&upper_edges.to_le_bytes());
    };

    // Former n == 0 empty-graph wire sentinel (`max_level == u8::MAX`) is rejected fail-closed.
    let mut empty_sentinel = Vec::new();
    write_header(&mut empty_sentinel, 0, p.m as u8, u8::MAX, 0, 0, 0);
    assert_corrupt(&empty_sentinel, 0, p.m, "empty-graph n==0 sentinel");
    assert_corrupt(
        &empty_sentinel,
        rows.len(),
        p.m,
        "empty-graph sentinel with non-zero expected_n",
    );

    // Truncation, trailing garbage, and header mismatches.
    assert_corrupt(&encoded[..12], rows.len(), p.m, "short header");
    assert_corrupt(
        &encoded[..encoded.len() - 1],
        rows.len(),
        p.m,
        "truncated body",
    );
    let mut trailing = encoded.clone();
    trailing.push(0);
    assert_corrupt(&trailing, rows.len(), p.m, "trailing byte");
    assert_corrupt(&encoded, rows.len() - 1, p.m, "node count mismatch");
    assert_corrupt(&encoded, rows.len(), p.m - 1, "m mismatch");

    for reserved_offset in [6, 7] {
        let mut bad_reserved = encoded.clone();
        bad_reserved[reserved_offset] = 1;
        assert_corrupt(&bad_reserved, rows.len(), p.m, "non-zero reserved byte");
    }

    let mut bad_max_level = encoded.clone();
    bad_max_level[3] = (graph::max_level_for_m(p.m) + 1) as u8;
    assert_corrupt(&bad_max_level, rows.len(), p.m, "max_level above cap");

    let mut bad_entry = encoded.clone();
    bad_entry[4..6].copy_from_slice(&(rows.len() as u16).to_le_bytes());
    assert_corrupt(&bad_entry, rows.len(), p.m, "out-of-bounds entry");

    // Header edge count tampering (including u32::MAX and length-preserving l0/upper shifts)
    // must fail closed as Corruption before allocating CSR slices.
    let orig_l0 = u32::from_le_bytes(encoded[8..12].try_into().unwrap());
    let orig_upper = u32::from_le_bytes(encoded[12..16].try_into().unwrap());
    for (label, l0, upper) in [
        ("l0_edges + 1", orig_l0 + 1, orig_upper),
        ("l0_edges - 1", orig_l0.saturating_sub(1), orig_upper),
        ("l0_edges u32::MAX", u32::MAX, orig_upper),
        ("upper_edges + 1", orig_l0, orig_upper + 1),
        ("upper_edges u32::MAX", orig_l0, u32::MAX),
        (
            "shifted l0/upper keeping byte length",
            orig_l0 - 1,
            orig_upper + 1,
        ),
    ] {
        let mut bad_counts = encoded.clone();
        bad_counts[8..12].copy_from_slice(&l0.to_le_bytes());
        bad_counts[12..16].copy_from_slice(&upper.to_le_bytes());
        assert_corrupt(&bad_counts, rows.len(), p.m, label);
    }

    // Node level > max_level.
    let mut bad_level = encoded.clone();
    let max_level = encoded[3];
    bad_level[codec::COMPACT_HEADER_BYTES] = max_level.saturating_add(1);
    assert_corrupt(&bad_level, rows.len(), p.m, "node level above max_level");

    // Layer-0 adjacency mutations on node 0 (first list right after header + levels).
    let l0_start = codec::COMPACT_HEADER_BYTES + rows.len();
    let deg0 = usize::from(encoded[l0_start]);
    assert!(deg0 >= 2, "node 0 must have >= 2 layer-0 neighbors");

    // Degree exceeding 2 * m.
    let mut over_deg = encoded.clone();
    over_deg[l0_start] = (2 * p.m + 1) as u8;
    assert_corrupt(&over_deg, rows.len(), p.m, "layer-0 degree > 2*m");

    // Self-loop on node 0.
    let mut self_loop = encoded.clone();
    self_loop[l0_start + 1..l0_start + 3].copy_from_slice(&0_u16.to_le_bytes());
    assert_corrupt(&self_loop, rows.len(), p.m, "self-loop");

    // Out-of-bounds neighbor on node 0.
    let mut oob = encoded.clone();
    let last_edge = l0_start + 1 + (deg0 - 1) * 2;
    oob[last_edge..last_edge + 2].copy_from_slice(&(rows.len() as u16).to_le_bytes());
    assert_corrupt(&oob, rows.len(), p.m, "out-of-bounds neighbor");

    // Unsorted neighbor pair on node 0.
    let mut unsorted = encoded.clone();
    let a = [unsorted[l0_start + 1], unsorted[l0_start + 2]];
    let b = [unsorted[l0_start + 3], unsorted[l0_start + 4]];
    unsorted[l0_start + 1..l0_start + 3].copy_from_slice(&b);
    unsorted[l0_start + 3..l0_start + 5].copy_from_slice(&a);
    assert_corrupt(&unsorted, rows.len(), p.m, "unsorted neighbors");

    // Duplicate neighbor on node 0.
    let mut duplicate = encoded.clone();
    duplicate[l0_start + 3..l0_start + 5].copy_from_slice(&a);
    assert_corrupt(&duplicate, rows.len(), p.m, "duplicate neighbor");

    // Synthetically valid but disconnected 3-node graph (node 2 unreachable from entry 0):
    // full validation / decode_verified / is_fully_reachable reject it, while cold
    // decode_for_search defers full DFS to `Index::verify` (ADR 0019) and fails
    // closed during search if fewer than `beam` nodes are reachable.
    let mut disconnected = Vec::new();
    write_header(&mut disconnected, 3, 2, 0, 0, 0, 0);
    disconnected.extend_from_slice(&[0, 0, 0]); // levels
    disconnected.extend_from_slice(&[0, 0, 0]); // l0 deg=0 for all 3 nodes
    assert_eq!(
        codec::validate_encoded(&disconnected, 3, 2, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption,
        "validate_encoded must reject disconnected base layer"
    );
    assert_eq!(
        Graph::decode_verified(&disconnected, 3, 2, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption,
        "decode_verified must reject disconnected base layer"
    );
    let fast_disconnected = Graph::decode_for_search(&disconnected, 3, 2, &|| Ok(())).unwrap();
    assert!(!fast_disconnected.is_fully_reachable(&|| Ok(())).unwrap());
    let small_rows = children(fixture(3, 4, 19));
    let small_body = body_from_entries(&kernel, &small_rows);
    let mut small_ws = Workspace::new(3, 2).unwrap();
    assert_eq!(
        search_graph(
            &small_body,
            kernel.metric_kernel(),
            &fast_disconnected,
            &[0.1; 4],
            2,
            2,
            MEMORY,
            &mut small_ws,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption,
        "search must fail closed when disconnected graph yields fewer than beam nodes"
    );

    // Non-zero upper edge count when max_level == 0.
    let mut upper_on_flat = Vec::new();
    write_header(&mut upper_on_flat, 2, 2, 0, 0, 1, 1);
    upper_on_flat.extend_from_slice(&[0, 0, 1, 1, 0, 1, 0, 0]);
    assert_corrupt(&upper_on_flat, 2, 2, "non-zero upper_edges on max_level=0");

    // Upper-layer edge pointing to a node whose level is below that layer.
    let mut bad_upper = Vec::new();
    write_header(&mut bad_upper, 2, 2, 1, 0, 2, 1);
    bad_upper.extend_from_slice(&[1, 0]); // node 0 at level 1, node 1 at level 0
    // Node 0: l0 = [1], l1 = [1] (illegal because node 1 has level 0 < 1).
    bad_upper.push(1);
    bad_upper.extend_from_slice(&1_u16.to_le_bytes());
    bad_upper.push(1);
    bad_upper.extend_from_slice(&1_u16.to_le_bytes());
    // Node 1: l0 = [0].
    bad_upper.push(1);
    bad_upper.extend_from_slice(&0_u16.to_le_bytes());
    assert_corrupt(&bad_upper, 2, 2, "upper edge targeting lower-level node");

    // Observed max node level strictly below header `max_level`.
    let mut observed_below_max = Vec::new();
    write_header(&mut observed_below_max, 2, 2, 1, 0, 2, 0);
    observed_below_max.extend_from_slice(&[0, 0]); // observed max = 0 < 1
    observed_below_max.push(1);
    observed_below_max.extend_from_slice(&1_u16.to_le_bytes());
    observed_below_max.push(1);
    observed_below_max.extend_from_slice(&0_u16.to_le_bytes());
    assert_corrupt(&observed_below_max, 2, 2, "observed_max < max_level");

    // Entry node level strictly below header `max_level` (while another node reaches `max_level`).
    let mut entry_below_max = Vec::new();
    write_header(&mut entry_below_max, 2, 2, 1, 1, 2, 0);
    entry_below_max.extend_from_slice(&[1, 0]); // node 0 reaches max_level, entry 1 does not
    entry_below_max.push(1); // node 0 l0 = [1]
    entry_below_max.extend_from_slice(&1_u16.to_le_bytes());
    entry_below_max.push(0); // node 0 l1 = []
    entry_below_max.push(1); // node 1 l0 = [0]
    entry_below_max.extend_from_slice(&0_u16.to_le_bytes());
    assert_corrupt(&entry_below_max, 2, 2, "levels[entry] < max_level");

    // Upper-layer degree exceeding `m` (m = 2, layer-1 degree = 3).
    let mut over_upper_deg = Vec::new();
    write_header(&mut over_upper_deg, 4, 2, 1, 0, 6, 6);
    over_upper_deg.extend_from_slice(&[1, 1, 1, 1]);
    // Node 0: l0 = [1, 2, 3], l1 = [1, 2, 3] (degree 3 > m = 2).
    over_upper_deg.push(3);
    for target in [1_u16, 2, 3] {
        over_upper_deg.extend_from_slice(&target.to_le_bytes());
    }
    over_upper_deg.push(3);
    for target in [1_u16, 2, 3] {
        over_upper_deg.extend_from_slice(&target.to_le_bytes());
    }
    for _ in 1_u16..4 {
        over_upper_deg.push(1);
        over_upper_deg.extend_from_slice(&0_u16.to_le_bytes());
        over_upper_deg.push(1);
        over_upper_deg.extend_from_slice(&0_u16.to_le_bytes());
    }
    assert_corrupt(&over_upper_deg, 4, 2, "upper-layer degree > m");
}

#[test]
fn csr_graph_borrowed_retain_entry_delete_and_ef_workspace_preserve_invariants() {
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let mk = kernel.metric_kernel();
    let rows = children(fixture(256, 4, 97));
    let p = Parameters {
        m: 8,
        ef_construction: 40,
        seed: [11; 32],
    };
    let built = build(&kernel, &rows, p);
    let original_encoded = built.graph.encode(&|| Ok(())).unwrap();

    // Deleting the entry point via borrowed `retain(&self)` promotes a valid
    // surviving node, leaves the source graph intact, and keeps full reachability.
    let entry = usize::from(built.graph.entry());
    let kept: Vec<ChildEntry> = rows
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx != entry)
        .map(|(_, row)| row.clone())
        .collect();
    let kept_body = body_from_entries(&kernel, &kept);
    let kept_map: Vec<u32> = (0..rows.len())
        .filter(|&idx| idx != entry)
        .map(|idx| idx as u32)
        .collect();
    let geometry = BuildGeometry::prepare(mk, &kept_body, &|| Ok(())).unwrap();
    let dist = BuildDistance {
        body: &kept_body,
        kernel: mk,
        geometry: &geometry,
    };
    let retain_exact = graph::build_bound(built.graph.node_count(), p.m).unwrap();
    let (retained, retain_peak) = built
        .graph
        .retain(&kept_map, p.ef_construction, &dist, &|| Ok(()))
        .unwrap();
    assert!(
        retain_peak <= retain_exact,
        "retain peak ({retain_peak}) must not exceed admitted build_bound ({retain_exact})"
    );
    assert_eq!(
        built.graph.encode(&|| Ok(())).unwrap(),
        original_encoded,
        "borrowed retain must leave source graph untouched"
    );
    let encoded = retained.encode(&|| Ok(())).unwrap();
    codec::validate_encoded(&encoded, kept.len(), p.m, &|| Ok(())).unwrap();
    assert_eq!(
        built
            .graph
            .retain(&kept_map, p.ef_construction, &dist, &|| Err(Error::new(
                ErrorKind::Cancelled
            )),)
            .unwrap_err()
            .kind(),
        ErrorKind::Cancelled
    );
    let mut ws = Workspace::new(rows.len(), 16).unwrap();
    assert!(
        ws.allocated_bytes() < graph::workspace_bound(rows.len()).unwrap(),
        "Workspace::new must allocate ef-sized queues rather than n-sized buffers"
    );
    let query = [0.25_f32, -0.5, 0.75, 0.1];
    // Mismatched graph/body node count fails closed before indexing into centroids.
    assert_eq!(
        search_graph(
            &built.body,
            mk,
            &retained,
            &query,
            8,
            32,
            MEMORY,
            &mut ws,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidArgument
    );
    let exact = exact_search(&kept_body, mk, &query, 8, MEMORY, &|| Ok(())).unwrap();
    let (hits, _) = search_graph(
        &kept_body,
        mk,
        &retained,
        &query,
        8,
        kept.len(),
        MEMORY,
        &mut ws,
        &|| Ok(()),
    )
    .unwrap();
    assert_eq!(hits, exact);
}
