use std::cmp::Ordering;
use std::sync::Arc;

use super::super::numeric::{VectorKernel, compare_finite};
use super::super::rabitq::CentroidQuery;
use super::body::InternalGraphBody;
use super::*;
use crate::api::{DataType, Metric, Value};
use crate::storage::values::{ChildEntry, PartitionHeader, PartitionTransition};
use sha2::{Digest, Sha256};

/// Holds owned SoA test projections beside CSR topology for score and encoded
/// round-trip comparisons, routing queries through the production
/// [`InternalGraphBody`] search entry point.
#[derive(Debug)]
pub(crate) struct TestGraph {
    body: InternalBody,
    kernel: MetricKernel,
    graph: Arc<Graph>,
    routed: InternalGraphBody,
    peak_bytes: usize,
}

impl TestGraph {
    pub(crate) fn build(
        body: InternalBody,
        kernel: MetricKernel,
        parameters: Parameters,
        tree: &TreeKey,
        parent: PartitionKey,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let (graph, peak_bytes) = build_graph(
            &body,
            kernel,
            parameters,
            tree,
            parent,
            working_bytes,
            check,
        )?;
        Ok(Self::new(body, kernel, graph, peak_bytes))
    }

    fn new(body: InternalBody, kernel: MetricKernel, graph: Graph, peak_bytes: usize) -> Self {
        let n = body.len() as u32;
        let header = PartitionHeader::new_internal(
            2,
            n,
            1,
            None,
            PartitionTransition::Ready,
            u64::from(n),
            1,
            u64::from(n),
            body.child_digest(),
        )
        .unwrap();
        let graph = Arc::new(graph);
        let routed = InternalGraphBody::prepared_from_body(
            Arc::new(body.clone()),
            kernel,
            Arc::clone(&graph),
            header,
        )
        .unwrap();
        Self {
            body,
            kernel,
            graph,
            routed,
            peak_bytes,
        }
    }

    pub(crate) fn search(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        scratch: &mut Workspace,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<Candidate>, Stats)> {
        self.search_mode(query, beam, ef, SearchMode::Query, scratch, check)
    }

    /// Runs production [`InternalGraphBody::search_into`] and maps keys back
    /// to sorted node ordinals.
    fn search_mode(
        &self,
        query: &[f32],
        beam: usize,
        ef: usize,
        mode: SearchMode,
        scratch: &mut Workspace,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<Candidate>, Stats)> {
        let mut out = Vec::new();
        let query = CentroidQuery::new(query)?;
        let stats =
            self.routed
                .search_into(&query, beam, ef, mode, Some(scratch), &mut out, check)?;
        let mut hits: Vec<Candidate> = out
            .into_iter()
            .map(|(key, distance)| Candidate {
                node: self.body.keys().binary_search(&key).unwrap() as u32,
                distance,
            })
            .collect();
        hits.sort_unstable_by(|a, b| {
            compare_finite(a.distance, b.distance).then_with(|| a.node.cmp(&b.node))
        });
        Ok((hits, stats))
    }

    fn exact(&self, query: &[f32], beam: usize) -> Vec<Candidate> {
        exact_search(&self.body, self.kernel, query, beam)
    }
}

/// One canonical child ordinal and its retained finite routing distance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Candidate {
    /// Ordinal in the canonical Child Entry sequence.
    pub(crate) node: u32,
    /// Unmodified finite routing distance; smaller is nearer.
    pub(crate) distance: f64,
}

/// Exact local top-k baseline over an [`InternalBody`], independent of graph
/// construction and of the production SoA scorer.
pub(crate) fn exact_search(
    body: &InternalBody,
    kernel: MetricKernel,
    query: &[f32],
    beam: usize,
) -> Vec<Candidate> {
    let has_dispersion = kernel.metric() == Metric::Cosine && body.has_dispersions();
    let query = CentroidQuery::new(query).unwrap();
    let mut hits: Vec<Candidate> = (0..body.len())
        .map(|index| {
            let raw = kernel.routing_distance_code(&query, body.centroid(index));
            let distance = if has_dispersion {
                kernel.leaf_routing_score(raw, body.dispersion(index))
            } else {
                raw
            };
            Candidate {
                node: index as u32,
                distance,
            }
        })
        .collect();
    hits.sort_unstable_by(|a, b| {
        compare_finite(a.distance, b.distance).then_with(|| a.node.cmp(&b.node))
    });
    hits.truncate(beam);
    hits
}

use std::cell::Cell;

const MEMORY: usize = 128 * 1024 * 1024;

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

fn children(rows: Vec<Vec<f32>>) -> Vec<(PartitionKey, ChildEntry)> {
    rows.into_iter()
        .enumerate()
        .map(|(i, row)| (key(i as u64 * 3 + 10), ChildEntry::new(row)))
        .collect()
}

fn body_from_entries(
    kernel: &VectorKernel,
    children: &[(PartitionKey, ChildEntry)],
) -> InternalBody {
    InternalBody::try_from_child_entries(children, kernel.dimension(), &|| Ok(())).unwrap()
}

fn build(
    kernel: &VectorKernel,
    children: &[(PartitionKey, ChildEntry)],
    parameters: Parameters,
) -> TestGraph {
    let body = body_from_entries(kernel, children);
    TestGraph::build(
        body,
        kernel.metric_kernel(),
        parameters,
        &tree(),
        key(1),
        MEMORY,
        &|| Ok(()),
    )
    .unwrap()
}

// Independent scalar oracle: no graph distance callback or production selector.
// It mirrors the routing contract, scoring the `i8`-quantized query against
// each persisted centroid code with plain `f64` sums.
fn oracle(
    metric: Metric,
    rows: &[(PartitionKey, ChildEntry)],
    query: &[f32],
    beam: usize,
) -> Vec<Candidate> {
    let quantized = crate::search::rabitq::CentroidCode::quantize(query).unwrap();
    let query_scale = f64::from(quantized.code_ref().scale);
    let query_norm_sq: f64 = query.iter().map(|&q| f64::from(q) * f64::from(q)).sum();
    let mut hits: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(node, (_, child))| {
            let code = child.model().code().code_ref();
            let scale = f64::from(code.scale);
            let dot: f64 = quantized
                .code_ref()
                .codes
                .iter()
                .zip(code.codes)
                .map(|(&a, &c)| query_scale * f64::from(a) * scale * f64::from(c))
                .sum();
            let distance = match metric {
                Metric::L2 => (query_norm_sq - 2.0 * dot + code.norm_sq()).max(0.0),
                Metric::Cosine | Metric::InnerProduct => -dot,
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
    codec::validate_encoded(&bytes, graph.body.len(), m, &|| Ok(())).unwrap();
    bytes
}

#[test]
fn rejects_invalid_inputs_and_admits_checked_resource_bounds() {
    let kernel = VectorKernel::new(2, Metric::L2, [0; 32]).unwrap();
    let mk = kernel.metric_kernel();
    for rows in [
        // Centroid codes are finite by construction; only shape and key
        // order remain invalid inputs.
        children(vec![vec![0.0]]),
        vec![
            (key(3), ChildEntry::new([0.0, 0.0])),
            (key(3), ChildEntry::new([1.0, 1.0])),
        ],
        vec![
            (key(5), ChildEntry::new([0.0, 0.0])),
            (key(3), ChildEntry::new([1.0, 1.0])),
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
        (&[0.0, 0.0][..], 0, 8),
        (&[0.0, 0.0][..], 1, 0),
    ] {
        assert_eq!(
            graph
                .search(query, beam, ef, &mut scratch, &|| Ok(()))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }
    let query = [0.0; 2];
    assert_eq!(
        graph
            .search(&query, 1, 8, &mut scratch, &|| Ok(()))
            .unwrap()
            .0,
        oracle(Metric::L2, &rows, &query, 1)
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
                .search(&query, usize::MAX, usize::MAX, &mut scratch, &|| Ok(()))
                .unwrap();
            let exact = graph.exact(&query, usize::MAX);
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
                        .routing_distance_code(
                            &CentroidQuery::new(&query).unwrap(),
                            rows[hit.node as usize].1.model().code().code_ref()
                        )
                        .to_bits()
                );
                assert_eq!(
                    graph.body.keys()[hit.node as usize],
                    rows[hit.node as usize].0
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
                .search(&query, rows.len(), 1, &mut scratch, &|| Ok(()))
                .unwrap();
            let exact = graph.exact(&query, rows.len());
            assert_eq!(hits, exact);
            assert!(hits.windows(2).all(|pair| {
                compare_finite(pair[0].distance, pair[1].distance)
                    .then(pair[0].node.cmp(&pair[1].node))
                    == Ordering::Less
            }));
            // Huge (1e20) and tiny rows stay finite and match the f64 oracle.
            let f64_oracle = oracle(metric, &rows, &query, rows.len());
            for hit in &hits {
                assert!(hit.distance.is_finite());
                assert_eq!(
                    hit.distance.to_bits(),
                    kernel
                        .metric_kernel()
                        .routing_distance_code(
                            &CentroidQuery::new(&query).unwrap(),
                            rows[hit.node as usize].1.model().code().code_ref()
                        )
                        .to_bits()
                );
                let oracle_hit = f64_oracle.iter().find(|h| h.node == hit.node).unwrap();
                let scale = oracle_hit.distance.abs().max(1.0);
                assert!(
                    (hit.distance - oracle_hit.distance).abs()
                        <= 8.0 * f64::from(f32::EPSILON) * scale
                );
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
            .search(&[0.0; 2], beam, 32, &mut scratch, &|| Ok(()))
            .unwrap();
        assert_eq!(hits.len(), beam);
        assert!(hits.windows(2).all(|pair| pair[0].node < pair[1].node));
        assert!(scratch.allocated_bytes() <= ws_bound);
        let again = graph
            .search(&[0.0; 2], beam, 32, &mut scratch, &|| Ok(()))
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
                    let mut routing = kernel.preprocess(&row).unwrap().into_vec();
                    kernel.normalize_centroid_in_place(&mut routing).unwrap();
                    routing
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
                        .search(&query, 7, usize::MAX, &mut scratch, &|| Ok(()))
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
                assert_eq!(nodes(&graph.exact(&query, 16)), nodes(&truth));
                let (hits, stats) = graph
                    .search(&query, 16, 96, &mut scratch, &|| Ok(()))
                    .unwrap();
                assert_eq!(hits.len(), 16);
                assert!(hits.windows(2).all(|pair| {
                    compare_finite(pair[0].distance, pair[1].distance)
                        .then(pair[0].node.cmp(&pair[1].node))
                        == Ordering::Less
                }));
                for hit in &hits {
                    assert_eq!(
                        hit.distance.to_bits(),
                        kernel
                            .metric_kernel()
                            .routing_distance_code(
                                &CentroidQuery::new(&query).unwrap(),
                                rows[hit.node as usize].1.model().code().code_ref()
                            )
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
                .search(&query, beam, ef, &mut scratch, &stop)
                .unwrap_err()
                .kind(),
            ErrorKind::Cancelled
        );
        let hits = graph
            .search(&query, beam, ef, &mut scratch, &|| Ok(()))
            .unwrap()
            .0;
        assert_eq!(hits, exact_search(&body, mk, &query, beam));
        assert_eq!(
            hits.iter().map(|h| h.node).collect::<Vec<_>>(),
            oracle(Metric::L2, &rows, &query, beam)
                .iter()
                .map(|h| h.node)
                .collect::<Vec<_>>()
        );
    }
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
                        .search(&[0.1; 4], 32, 64, &mut scratch, &|| Ok(()))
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
        (
            key(2),
            ChildEntry::from_centroid(
                PartitionCentroid::with_dispersion(&[1.0, 0.0], 1.0).unwrap(),
            ),
        ),
        (key(3), ChildEntry::new(vec![0.95, 0.3122499])),
    ];
    for metric in [Metric::Cosine, Metric::L2, Metric::InnerProduct] {
        let kernel = VectorKernel::new(2, metric, [0; 32]).unwrap();
        let graph = build(&kernel, &rows, params());
        let mut scratch = Workspace::new(rows.len(), params().m).unwrap();
        let query = [1.0, 0.0];
        let (hits, _) = graph
            .search(&query, 1, 2, &mut scratch, &|| Ok(()))
            .unwrap();
        let exact = graph.exact(&query, 1);
        assert_eq!(hits, exact);
        assert_eq!(hits[0].node, u32::from(metric == Metric::Cosine));
        let (writes, _) = graph
            .search_mode(&query, 1, 2, SearchMode::Write, &mut scratch, &|| Ok(()))
            .unwrap();
        assert_eq!(writes[0].node, 0);
        assert_eq!(
            writes[0].distance.to_bits(),
            kernel
                .placement_distance_code(
                    &CentroidQuery::new(&query).unwrap(),
                    rows[0].1.model().code().code_ref()
                )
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
    let mut pos = codec::COMPACT_HEADER_BYTES + n * 8;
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
        let exact = graph.exact(&query, beam);
        let (hits, _) = graph
            .search(&query, beam, 96, &mut scratch, &|| Ok(()))
            .unwrap();
        assert_eq!(hits.len(), beam);
        for hit in &hits {
            assert_eq!(
                hit.distance.to_bits(),
                kernel
                    .metric_kernel()
                    .routing_distance_code(
                        &CentroidQuery::new(&query).unwrap(),
                        rows[hit.node as usize].1.model().code().code_ref()
                    )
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
                .map(|(idx, (_, child))| {
                    (
                        kernel.placement_distance_code(
                            &CentroidQuery::new(&write_vec).unwrap(),
                            child.model().code().code_ref(),
                        ),
                        idx as u32,
                    )
                })
                .collect();
            exact_l2.sort_by(|a, b| compare_finite(a.0, b.0).then(a.1.cmp(&b.1)));
            exact_l2.truncate(write_beam);

            let (hits, _) = graph
                .search_mode(
                    &write_vec,
                    write_beam,
                    write_ef,
                    SearchMode::Write,
                    &mut scratch,
                    &|| Ok(()),
                )
                .unwrap();
            assert_eq!(hits.len(), write_beam);
            for hit in &hits {
                assert_eq!(
                    hit.distance.to_bits(),
                    kernel
                        .placement_distance_code(
                            &CentroidQuery::new(&write_vec).unwrap(),
                            rows[hit.node as usize].1.model().code().code_ref()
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
    let cold = model
        .cold_restore_for_live(n, encoded_bytes, tree_bytes)
        .unwrap();
    let resident_body = projections + codec::csr_resident_bound(n, m).unwrap();
    let warm = model.warm_search(resident_body, tree_bytes).unwrap();
    let preflight = projections + tree_bytes;
    let validate_only = model.validate_only(projections, encoded_bytes).unwrap();
    let build_l2 = model.build_or_update(projections, Metric::L2).unwrap();
    let build_ip = model
        .build_or_update(projections, Metric::InnerProduct)
        .unwrap();

    // Warm query admission never charges cold decode buffers or encoded chunk payloads.
    assert!(cold.restore_phase <= cold.peak);
    let cold = cold.peak;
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

    // Embedded base_keys mutations: zero key and non-ascending keys fail closed.
    let mut zero_base_key = encoded.clone();
    zero_base_key[codec::COMPACT_HEADER_BYTES..codec::COMPACT_HEADER_BYTES + 8]
        .copy_from_slice(&0_u64.to_le_bytes());
    assert_corrupt(&zero_base_key, rows.len(), p.m, "zero base_key");
    let mut unsorted_base_key = encoded.clone();
    let k0 = &encoded[codec::COMPACT_HEADER_BYTES..codec::COMPACT_HEADER_BYTES + 8];
    let k1 = &encoded[codec::COMPACT_HEADER_BYTES + 8..codec::COMPACT_HEADER_BYTES + 16];
    unsorted_base_key[codec::COMPACT_HEADER_BYTES..codec::COMPACT_HEADER_BYTES + 8]
        .copy_from_slice(k1);
    unsorted_base_key[codec::COMPACT_HEADER_BYTES + 8..codec::COMPACT_HEADER_BYTES + 16]
        .copy_from_slice(k0);
    assert_corrupt(&unsorted_base_key, rows.len(), p.m, "unsorted base_keys");

    // Node level > max_level (levels follow header + n * 8 base_keys).
    let levels_start = codec::COMPACT_HEADER_BYTES + rows.len() * 8;
    let mut bad_level = encoded.clone();
    let max_level = encoded[3];
    bad_level[levels_start] = max_level.saturating_add(1);
    assert_corrupt(&bad_level, rows.len(), p.m, "node level above max_level");

    // Layer-0 adjacency mutations on node 0 (first list right after header + base_keys + levels).
    let l0_start = levels_start + rows.len();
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
    // full validation rejects it, while cold
    // decode_for_search defers full DFS to `Index::verify` (ADR 0019) and fails
    // closed during search if fewer than `beam` nodes are reachable.
    let mut disconnected = Vec::new();
    write_header(&mut disconnected, 3, 2, 0, 0, 0, 0);
    for pk in [10_u64, 20, 30] {
        disconnected.extend_from_slice(&pk.to_le_bytes());
    }
    disconnected.extend_from_slice(&[0, 0, 0]); // levels
    disconnected.extend_from_slice(&[0, 0, 0]); // l0 deg=0 for all 3 nodes
    assert_eq!(
        codec::validate_encoded(&disconnected, 3, 2, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption,
        "validate_encoded must reject disconnected base layer"
    );
    let fast_disconnected = Graph::decode_for_search(&disconnected, 3, 2, &|| Ok(())).unwrap();
    let small_rows: Vec<_> = [10, 20, 30]
        .into_iter()
        .zip(fixture(3, 4, 19))
        .map(|(child, row)| (key(child), ChildEntry::new(row)))
        .collect();
    let small = TestGraph::new(
        body_from_entries(&kernel, &small_rows),
        kernel.metric_kernel(),
        fast_disconnected,
        0,
    );
    let mut small_ws = Workspace::new(3, 2).unwrap();
    assert_eq!(
        small
            .search(&[0.1; 4], 2, 2, &mut small_ws, &|| Ok(()))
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
    let decoded_keys = codec::validate_encoded(&original_encoded, rows.len(), p.m, &|| Ok(()))
        .expect("encoded graph validates");
    assert_eq!(decoded_keys.as_ref(), built.body.keys());

    // Tombstoning the entry point and several neighbors exercises deterministic
    // ascending-CSR BFS entry promotion and 1-hop tombstone bridging while NEVER
    // calling the distance evaluator on tombstoned nodes.
    let entry = usize::from(built.graph.entry());
    let mut live_flags = vec![true; rows.len()];
    live_flags[entry] = false;
    for idx in (0..rows.len()).step_by(5) {
        live_flags[idx] = false;
    }

    struct FlagLive<'a>(&'a [bool]);
    impl graph::LiveSet for FlagLive<'_> {
        const HAS_TOMBSTONES: bool = true;

        fn is_live(&self, node: u16) -> bool {
            self.0[usize::from(node)]
        }
    }

    struct GuardedDist<'a> {
        body: &'a InternalBody,
        kernel: MetricKernel,
        query: &'a CentroidQuery,
        live: &'a [bool],
    }

    impl graph::DistanceEval for GuardedDist<'_> {
        fn distance(&self, _a: u32, b: u32) -> f64 {
            let node = b as usize;
            assert!(
                self.live[node],
                "tombstoned base node {node} must NEVER be scored"
            );
            self.kernel
                .routing_distance_code(self.query, self.body.centroid(node))
        }
    }

    let live_count = live_flags.iter().filter(|&&f| f).count();
    let mut ws = Workspace::new(rows.len(), 16).unwrap();
    assert!(
        ws.allocated_bytes() < graph::workspace_bound(rows.len()).unwrap(),
        "Workspace::new must allocate ef-sized queues rather than n-sized buffers"
    );
    let query = CentroidQuery::new(&[0.25_f32, -0.5, 0.75, 0.1]).unwrap();
    let dist = GuardedDist {
        body: &built.body,
        kernel: mk,
        query: &query,
        live: &live_flags,
    };
    let mut hits = Vec::new();
    let stats = built
        .graph
        .search_into_live(
            32,
            8,
            live_count,
            &FlagLive(&live_flags),
            &dist,
            &|| Ok(()),
            &mut ws,
            &mut hits,
            |node, distance| (node, distance),
        )
        .unwrap();
    assert_eq!(hits.len(), 8);
    assert!(stats.distances > 0);
    for &(node, _) in &hits {
        assert!(live_flags[node as usize]);
    }
    // Determinism across repeated runs on the same workspace.
    let mut hits_repeat = Vec::new();
    built
        .graph
        .search_into_live(
            32,
            8,
            live_count,
            &FlagLive(&live_flags),
            &dist,
            &|| Ok(()),
            &mut ws,
            &mut hits_repeat,
            |node, distance| (node, distance),
        )
        .unwrap();
    assert_eq!(hits, hits_repeat);
}

#[test]
fn max_dimension_default_internal_partition_fits_default_working_bytes() {
    use crate::api::{IndexConfig, LocalGraphConfig, RuntimeConfig};

    let config = IndexConfig::new(16_384, Metric::Cosine).expect("max dimension config");
    let max_internal = config.max_internal_partition_entries() as usize;
    let m = LocalGraphConfig::default().m() as usize;
    let working_limit = RuntimeConfig::default().routing_working_bytes();

    let model = GraphMemoryModel::new(max_internal, config.dimension(), m).expect("valid model");
    let encoded_bound = codec::encoded_bound(max_internal, m).expect("encoded bound");
    let cold = model
        .cold_restore_for_live(max_internal, encoded_bound, 0)
        .expect("cold restore bytes");
    assert!(
        cold.peak <= working_limit,
        "D=16,384 max_internal={max_internal} cold restore peak {} must fit in default routing_working_bytes {}",
        cold.peak,
        working_limit
    );
    let projections = model.projections_bytes().expect("projections");
    let warm = model
        .warm_search(projections, 0)
        .expect("warm search bytes");
    assert!(
        warm <= working_limit,
        "D=16,384 max_internal={max_internal} warm search {} must fit in default routing_working_bytes {}",
        warm,
        working_limit
    );
}
