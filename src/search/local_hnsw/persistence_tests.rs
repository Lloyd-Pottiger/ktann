use std::sync::Arc;

use super::*;
use crate::api::LogicalIndexId;
use crate::search::local_hnsw::body::InternalGraphBody;
use crate::search::local_hnsw::persistence::{
    ChunkAssembler, GraphRecords, GraphShapeBound, GraphSource, VerifiedGraphPayload,
    base_keys_digest, descriptor_binding, persist_graph, restore_graph_from_bytes,
    validate_encoded_payload,
};
use crate::search::rabitq::CentroidQuery;
use crate::storage::keys::LogicalKey;
use crate::storage::values::GraphDescriptor;
use crate::storage::values::{
    GRAPH_CHUNK_BYTES, GraphChunk, MAX_GRAPH_VALUE_BYTES, PartitionHeader, PartitionTransition,
    PersistentValue, StoredHeader, ValueCodec,
};
use bytes::Bytes;

/// Smallest node count that may persist a graph.
const MIN_NODES: usize = crate::storage::values::GRAPH_MIN_NODES as usize;

impl TestGraph {
    fn persist(
        &self,
        index: LogicalIndexId,
        tree: &TreeKey,
        header: PartitionHeader,
        parameters: Parameters,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<GraphRecords> {
        let source = GraphSource {
            index,
            tree,
            parent: key(1),
            header,
            parameters,
        };
        persist_graph(
            &self.body,
            self.kernel,
            &self.graph,
            source,
            header.graph_epoch().max(header.cache_epoch()),
            working_bytes,
            check,
        )
    }

    fn restore(
        body: InternalBody,
        kernel: MetricKernel,
        source: GraphSource<'_>,
        descriptor: &GraphDescriptor,
        chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let verified = assemble(source, descriptor, chunks)?;
        let base_keys = validate_encoded_payload(source, kernel, &verified, working_bytes, check)?;
        let graph = restore_graph_from_bytes(source, kernel, &verified, check)?;
        assert_eq!(graph.base_keys(), base_keys.as_ref());
        Ok(Self::new(body, kernel, graph, 0))
    }
}

/// Validates `descriptor` against `source` and its Header-derived shape bound,
/// as a cold load does, and assembles `chunks` into a checksum-verified payload.
fn assemble(
    source: GraphSource<'_>,
    descriptor: &GraphDescriptor,
    chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
) -> Result<VerifiedGraphPayload> {
    let bound = GraphShapeBound::for_header(source.header, source.parameters.m)?;
    let mut assembler = ChunkAssembler::bounded(source, bound, descriptor.clone())?;
    for (ordinal, chunk) in chunks {
        assembler.push_bytes(ordinal, chunk.bytes())?;
    }
    assembler.finish()
}

fn index() -> LogicalIndexId {
    LogicalIndexId::new(7).unwrap()
}

fn header_for(body: &InternalBody, epoch: u64, transition: PartitionTransition) -> PartitionHeader {
    let n = body.len() as u32;
    PartitionHeader::new_internal(
        2,
        n,
        epoch,
        None,
        transition,
        u64::from(n),
        epoch,
        u64::from(n),
        body.child_digest(),
    )
    .unwrap()
}

fn header(n: usize) -> PartitionHeader {
    PartitionHeader::new_internal(
        2,
        n as u32,
        42,
        None,
        PartitionTransition::Ready,
        n as u64,
        42,
        n as u64,
        [0; 16],
    )
    .unwrap()
}

fn parameters() -> Parameters {
    Parameters {
        m: 8,
        ef_construction: 40,
        seed: [7; 32],
    }
}

fn source(tree: &TreeKey, hdr: PartitionHeader) -> GraphSource<'_> {
    GraphSource {
        index: index(),
        tree,
        parent: key(1),
        header: hdr,
        parameters: parameters(),
    }
}

fn records(graph: &TestGraph) -> GraphRecords {
    let hdr = header_for(&graph.body, 42, PartitionTransition::Ready);
    graph
        .persist(index(), &tree(), hdr, parameters(), MEMORY, &|| Ok(()))
        .unwrap()
}

#[test]
fn topology_states_preserve_offline_graph_binding() {
    let kernel = VectorKernel::new(3, Metric::L2, [0; 32]).unwrap();
    let rows = children(fixture(MIN_NODES + 4, 3, 33));
    let graph = build(&kernel, &rows, parameters());
    let encoded = records(&graph);
    let tree = tree();
    for transition in [
        PartitionTransition::Ready,
        PartitionTransition::ReceivingSplit { source: key(99) },
        PartitionTransition::DrainingSplit {
            left: key(100),
            right: key(101),
        },
        PartitionTransition::Merging,
    ] {
        // State changes and post-build membership drift do not break offline binding.
        let hdr = PartitionHeader::new_internal(
            2,
            (rows.len() - 5) as u32,
            50,
            None,
            transition,
            rows.len() as u64 + 5,
            42,
            rows.len() as u64,
            graph.body.child_digest(),
        )
        .unwrap();
        let src = source(&tree, hdr);
        TestGraph::restore(
            graph.body.clone(),
            graph.kernel,
            src,
            &encoded.descriptor,
            encoded.chunks(),
            MEMORY,
            &|| Ok(()),
        )
        .unwrap();
    }

    // Five removals since the build bound the base graph at exactly its node
    // count above; a Header whose edits cannot account for a base node fails
    // closed before cold-load memory admitted from it could be exceeded.
    let short = PartitionHeader::new_internal(
        2,
        (rows.len() - 5) as u32,
        50,
        None,
        PartitionTransition::Ready,
        rows.len() as u64 + 4,
        42,
        rows.len() as u64,
        graph.body.child_digest(),
    )
    .unwrap();
    assert_eq!(
        GraphShapeBound::for_header(short, parameters().m)
            .unwrap()
            .nodes,
        rows.len() - 1
    );
    assert_eq!(
        assemble(source(&tree, short), &encoded.descriptor, encoded.chunks())
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption
    );
}

#[test]
fn snapshot_roundtrip_preserves_topology_scores_and_queries() {
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        for n in [MIN_NODES, MIN_NODES + 1, 2 * MIN_NODES + 1] {
            let kernel = VectorKernel::new(4, metric, [0; 32]).unwrap();
            let rows = children(fixture(n, 4, 33));
            let graph = build(&kernel, &rows, parameters());
            let encoded = records(&graph);
            let hdr = header_for(&graph.body, 42, PartitionTransition::Ready);
            let restored = TestGraph::restore(
                graph.body.clone(),
                graph.kernel,
                source(&tree(), hdr),
                &encoded.descriptor,
                encoded.chunks(),
                MEMORY,
                &|| Ok(()),
            )
            .unwrap();
            assert_eq!(
                restored.graph.encode(&|| Ok(())).unwrap(),
                graph.graph.encode(&|| Ok(())).unwrap()
            );
            let rebuilt = build(&kernel, &rows, parameters());
            assert_eq!(
                records(&rebuilt).chunks().collect::<Vec<_>>(),
                encoded.chunks().collect::<Vec<_>>()
            );
            let mut scratch = Workspace::new(n, 8).unwrap();
            for query in fixture(5, 4, 17) {
                for beam in [1, 7, n] {
                    let before = graph
                        .search(&query, beam, 40, &mut scratch, &|| Ok(()))
                        .unwrap()
                        .0;
                    let after = restored
                        .search(&query, beam, 40, &mut scratch, &|| Ok(()))
                        .unwrap()
                        .0;
                    assert_eq!(before, after);
                }
            }
        }
    }
}

#[test]
fn source_binding_covers_identity_header_configuration_and_base_keys() {
    let kernel = VectorKernel::new(3, Metric::L2, [0; 32]).unwrap();
    let rows = children(fixture(MIN_NODES, 3, 33));
    let graph = build(&kernel, &rows, parameters());
    let encoded = records(&graph);
    let tree = tree();
    let hdr = header_for(&graph.body, 42, PartitionTransition::Ready);
    let expected = source(&tree, hdr);
    let other_tree = TreeKey::encode(&[DataType::I64], &[Value::I64(1)]).unwrap();
    let mut cases = vec![
        GraphSource {
            tree: &other_tree,
            ..expected
        },
        GraphSource {
            index: LogicalIndexId::new(8).unwrap(),
            ..expected
        },
        GraphSource {
            parent: key(2),
            ..expected
        },
    ];
    for h in [
        // Wrong graph_epoch (43 != the epoch bound into the descriptor, 42)
        header_for(&graph.body, 43, PartitionTransition::Ready),
        // Leaf level (level == 1)
        PartitionHeader::new(1, MIN_NODES as u32, 42, None, PartitionTransition::Ready).unwrap(),
        // graph_epoch == 0
        PartitionHeader::new_internal(
            2,
            MIN_NODES as u32,
            42,
            None,
            PartitionTransition::Ready,
            MIN_NODES as u64,
            0,
            0,
            graph.body.child_digest(),
        )
        .unwrap(),
    ] {
        cases.push(GraphSource {
            header: h,
            ..expected
        });
    }
    for p in [
        Parameters {
            m: 9,
            ..parameters()
        },
        Parameters {
            ef_construction: 41,
            ..parameters()
        },
        Parameters {
            seed: [8; 32],
            ..parameters()
        },
    ] {
        cases.push(GraphSource {
            parameters: p,
            ..expected
        });
    }
    for src in cases {
        assert_eq!(
            TestGraph::restore(
                graph.body.clone(),
                graph.kernel,
                src,
                &encoded.descriptor,
                encoded.chunks(),
                MEMORY,
                &|| Ok(())
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
    }
    let other = VectorKernel::new(3, Metric::InnerProduct, [0; 32]).unwrap();
    assert_eq!(
        TestGraph::restore(
            graph.body.clone(),
            other.metric_kernel(),
            expected,
            &encoded.descriptor,
            encoded.chunks(),
            MEMORY,
            &|| Ok(())
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption
    );
}

#[test]
fn numbered_chunks_are_bounded_complete_and_integrity_checked() {
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let rows = children(fixture(6000, 4, 33));
    let graph = build(&kernel, &rows, parameters());
    let encoded = records(&graph);
    let hdr = header_for(&graph.body, 42, PartitionTransition::Ready);
    let chunks: Vec<_> = encoded.chunks().collect();
    assert!(chunks.len() > 1);
    let codec = ValueCodec::bootstrap();
    for (ordinal, chunk) in &chunks {
        let value = PersistentValue::GraphChunk(chunk.clone());
        let bytes = codec.encode(&value).unwrap();
        assert!(bytes.len() <= MAX_GRAPH_VALUE_BYTES);
        let key = LogicalKey::GraphChunk {
            index: index(),
            tree_key: tree(),
            partition: key(1),
            chunk: *ordinal,
        };
        assert_eq!(codec.decode(&key, Bytes::from(bytes)).unwrap(), value);
    }
    assert_eq!(chunks[0].1.bytes().len(), GRAPH_CHUNK_BYTES);
    let mut bad = Vec::new();
    bad.push(chunks[..chunks.len() - 1].to_vec());
    let mut extra = chunks.clone();
    extra.push(chunks[0].clone());
    bad.push(extra);
    let mut order = chunks.clone();
    order.swap(0, 1);
    bad.push(order);
    let mut duplicate = chunks.clone();
    duplicate[1].0 = 0;
    bad.push(duplicate);
    let mut short = chunks.clone();
    short[0].1 = GraphChunk::new(short[0].1.bytes().slice(1..)).unwrap();
    bad.push(short);
    let mut corrupt = chunks.clone();
    let mut bytes = corrupt[0].1.bytes().to_vec();
    bytes[0] ^= 1;
    corrupt[0].1 = GraphChunk::new(bytes.into()).unwrap();
    bad.push(corrupt);
    for chunks in bad {
        assert_eq!(
            TestGraph::restore(
                graph.body.clone(),
                graph.kernel,
                source(&tree(), hdr),
                &encoded.descriptor,
                chunks,
                MEMORY,
                &|| Ok(())
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
    }
    let restored = TestGraph::restore(
        graph.body.clone(),
        graph.kernel,
        source(&tree(), hdr),
        &encoded.descriptor,
        chunks.clone(),
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    assert_eq!(records(&restored).descriptor, encoded.descriptor);

    assert_eq!(
        graph
            .persist(index(), &tree(), hdr, parameters(), 0, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        TestGraph::restore(
            graph.body.clone(),
            graph.kernel,
            source(&tree(), hdr),
            &encoded.descriptor,
            encoded.chunks(),
            0,
            &|| Ok(())
        )
        .unwrap_err()
        .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        TestGraph::restore(
            graph.body.clone(),
            graph.kernel,
            source(&tree(), hdr),
            &encoded.descriptor,
            encoded.chunks(),
            MEMORY,
            &|| Err(Error::new(ErrorKind::Cancelled))
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Cancelled
    );
}

#[tokio::test]
async fn typed_snapshot_scan_restores_a_usable_body() {
    use crate::api::IndexConfig;
    use crate::storage::backend::ScanLimits;
    use crate::storage::keys;
    use crate::storage::test_support::MockReadTxn;
    use crate::storage::values::{IndexLifecycle, IndexManifest};
    use crate::storage::{LogicalRange, ReadLogicalTxn};
    let rows = children(fixture(2048, 4, 33));
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let graph = build(&kernel, &rows, parameters());
    let encoded = records(&graph);
    let hdr = header_for(&graph.body, 42, PartitionTransition::Ready);
    let manifest = IndexManifest::new(
        IndexLifecycle::Active,
        index(),
        IndexConfig::new(4, Metric::L2)
            .unwrap()
            .with_internal_partition_entries(128, 4096)
            .unwrap(),
        [0; 32],
    )
    .unwrap();
    let codec = ValueCodec::for_index(&manifest);
    let mut data = Vec::new();
    let descriptor_key = LogicalKey::GraphDescriptor {
        index: index(),
        tree_key: tree(),
        partition: key(1),
    };
    let header_key = LogicalKey::Header {
        index: index(),
        tree_key: tree(),
        partition: key(1),
    };
    let mut push = |key: LogicalKey, value: PersistentValue| {
        data.push((
            keys::encode_key(&key).unwrap(),
            codec.encode_for_key(&key, &value).unwrap(),
        ));
    };
    push(
        header_key.clone(),
        PersistentValue::PartitionHeader(StoredHeader::from(hdr)),
    );
    push(
        descriptor_key.clone(),
        PersistentValue::GraphDescriptor(encoded.descriptor.clone()),
    );
    for (ordinal, chunk) in encoded.chunks() {
        push(
            LogicalKey::GraphChunk {
                index: index(),
                tree_key: tree(),
                partition: key(1),
                chunk: ordinal,
            },
            PersistentValue::GraphChunk(chunk),
        );
    }
    for (child, entry) in &rows {
        push(
            LogicalKey::ChildEntry {
                index: index(),
                tree_key: tree(),
                partition: key(1),
                child: *child,
            },
            PersistentValue::ChildEntry(entry.clone()),
        );
    }
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
    let PersistentValue::GraphDescriptor(descriptor) =
        txn.get(descriptor_key).await.unwrap().unwrap()
    else {
        panic!()
    };
    let PersistentValue::PartitionHeader(StoredHeader::Internal(read_hdr)) =
        txn.get(header_key).await.unwrap().unwrap()
    else {
        panic!()
    };
    let mut children = Vec::new();
    let mut chunks = Vec::new();
    for range in [
        LogicalRange::child_entries(&manifest, &tree(), key(1)).unwrap(),
        LogicalRange::graph_records(&manifest, &tree(), key(1)).unwrap(),
    ] {
        let mut cursor = None;
        loop {
            let page = txn
                .scan(
                    &range,
                    cursor.as_ref(),
                    ScanLimits {
                        item_limit: 17,
                        byte_limit: 128 * 1024,
                    },
                )
                .await
                .unwrap();
            for item in page.items() {
                match (item.key(), item.value()) {
                    (LogicalKey::ChildEntry { child, .. }, PersistentValue::ChildEntry(entry)) => {
                        children.push((*child, entry.clone()))
                    }
                    (LogicalKey::GraphChunk { chunk, .. }, PersistentValue::GraphChunk(value)) => {
                        chunks.push((*chunk, value.clone()))
                    }
                    (
                        LogicalKey::GraphDescriptor { .. },
                        PersistentValue::GraphDescriptor(value),
                    ) => assert_eq!(value, &descriptor),
                    _ => panic!("unexpected graph body family"),
                }
            }
            cursor = page.into_next_cursor();
            if cursor.is_none() {
                break;
            }
        }
    }
    let body = body_from_entries(&kernel, &children);
    let restored = TestGraph::restore(
        body,
        kernel.metric_kernel(),
        source(&tree(), read_hdr),
        &descriptor,
        chunks,
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    let mut scratch = Workspace::new(rows.len(), 8).unwrap();
    assert_eq!(
        graph
            .search(&[0.; 4], 19, 40, &mut scratch, &|| Ok(()))
            .unwrap()
            .0,
        restored
            .search(&[0.; 4], 19, 40, &mut scratch, &|| Ok(()))
            .unwrap()
            .0
    );
}

#[test]
fn offline_descriptor_binding_has_golden_bytes_and_is_independent_of_centroids() {
    use xxhash_rust::xxh3::xxh3_128_with_seed;

    let kernel = VectorKernel::new(3, Metric::L2, [0; 32]).unwrap();
    let tree_key = tree();
    let bkeys = [key(10), key(20), key(30)];
    let mut bk_buf = Vec::new();
    bk_buf.extend_from_slice(b"ktann/local-hnsw/base-keys/v1\0");
    bk_buf.extend_from_slice(&(bkeys.len() as u64).to_be_bytes());
    for &k in &bkeys {
        bk_buf.extend_from_slice(&k.get().to_be_bytes());
    }
    let expected_bk_digest = xxh3_128_with_seed(&bk_buf, 0x4b54_414e_4e01_6701).to_le_bytes();
    assert_eq!(
        base_keys_digest(&bkeys, &|| Ok(())).unwrap(),
        expected_bk_digest
    );

    let hdr = header(64);
    let src = source(&tree_key, hdr);
    let mut bind_buf = Vec::new();
    bind_buf.extend_from_slice(b"ktann/local-hnsw/binding/v1\0");
    bind_buf.extend_from_slice(&index().get().to_be_bytes());
    bind_buf.extend_from_slice(&(tree_key.as_bytes().len() as u64).to_be_bytes());
    bind_buf.extend_from_slice(tree_key.as_bytes());
    bind_buf.extend_from_slice(&key(1).get().to_be_bytes());
    bind_buf.extend_from_slice(&(parameters().m as u64).to_be_bytes());
    bind_buf.extend_from_slice(&(parameters().ef_construction as u64).to_be_bytes());
    bind_buf.extend_from_slice(&parameters().seed);
    bind_buf.push(0); // Metric::L2
    bind_buf.extend_from_slice(&3_u64.to_be_bytes());
    bind_buf.extend_from_slice(&42_u64.to_be_bytes());
    bind_buf.extend_from_slice(&expected_bk_digest);
    let expected_binding = xxh3_128_with_seed(&bind_buf, 0x4b54_414e_4e01_6702).to_le_bytes();

    assert_eq!(
        descriptor_binding(src, kernel.metric_kernel(), 42, expected_bk_digest),
        expected_binding
    );
}

#[test]
fn below_graph_min_nodes_is_rejected_by_persistence_and_validation() {
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let count = MIN_NODES - 1;
    let rows = children(fixture(count, 4, 33));
    let graph = build(&kernel, &rows, parameters());
    let hdr = header_for(&graph.body, 42, PartitionTransition::Ready);
    assert_eq!(
        graph
            .persist(index(), &tree(), hdr, parameters(), MEMORY, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        super::super::persistence::build_records(
            &graph.body,
            graph.kernel,
            source(&tree(), hdr),
            MEMORY,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidArgument
    );
}

#[test]
fn extreme_inner_product_coordinates_never_overflow_build_geometry() {
    let extreme_kernel = VectorKernel::new(4, Metric::InnerProduct, [0; 32]).unwrap();
    let extreme_rows = children(vec![
        vec![f32::MAX, 0.0, 0.0, 0.0],
        vec![0.0, f32::MAX, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0],
    ]);
    let extreme_graph = build(&extreme_kernel, &extreme_rows, parameters());
    validated_encoding(&extreme_graph, parameters().m);
}

#[test]
fn pure_rust_validate_encoded_checks_integrity_without_native_restore_budget() {
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let rows = children(fixture(2 * MIN_NODES, 4, 33));
    let graph = build(&kernel, &rows, parameters());
    let encoded = records(&graph);
    let tree = tree();
    let hdr = header_for(&graph.body, 42, PartitionTransition::Ready);
    let src = source(&tree, hdr);
    let length = usize::try_from(encoded.descriptor.bytes).unwrap();

    let model = super::super::GraphMemoryModel::new(rows.len(), 4, parameters().m).unwrap();
    let validate_exact = model.validate_only(0, length).unwrap();
    let restore_exact = model.restore_bytes(0, length).unwrap();
    assert!(validate_exact < restore_exact);

    let verified = assemble(src, &encoded.descriptor, encoded.chunks()).unwrap();

    let base_keys =
        validate_encoded_payload(src, graph.kernel, &verified, validate_exact, &|| Ok(())).unwrap();
    assert_eq!(base_keys.as_ref(), graph.body.keys());
    assert_eq!(
        validate_encoded_payload(src, graph.kernel, &verified, validate_exact - 1, &|| Ok(()),)
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );

    let mut bad_desc = encoded.descriptor.clone();
    bad_desc.binding[0] ^= 1;
    let bad_binding = assemble(src, &bad_desc, encoded.chunks()).unwrap();
    assert_eq!(
        validate_encoded_payload(src, graph.kernel, &bad_binding, MEMORY, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption
    );
    let mut bad_chunks: Vec<_> = encoded.chunks().collect();
    let mut bytes = bad_chunks[0].1.bytes().to_vec();
    bytes[0] ^= 1;
    bad_chunks[0].1 = GraphChunk::new(bytes.into()).unwrap();
    assert_eq!(
        assemble(src, &encoded.descriptor, bad_chunks)
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        validate_encoded_payload(src, graph.kernel, &verified, MEMORY, &|| Err(Error::new(
            ErrorKind::Cancelled
        )),)
        .unwrap_err()
        .kind(),
        ErrorKind::Cancelled
    );
}

#[test]
fn warm_overlay_and_cold_restore_are_bit_identical_under_tombstone_bridging_and_hard_drift() {
    let dim = 4;
    let kernel = VectorKernel::new(dim, Metric::L2, [0; 32]).unwrap();
    let mk = kernel.metric_kernel();
    let base_rows = children(fixture(MIN_NODES + 32, dim, 51));
    let base_body = Arc::new(body_from_entries(&kernel, &base_rows));
    let tree = tree();
    let base_hdr = header_for(&base_body, 10, PartitionTransition::Ready);
    let base_src = source(&tree, base_hdr);
    let built =
        super::super::persistence::build_records(&base_body, mk, base_src, MEMORY, &|| Ok(()))
            .unwrap();
    let warm_base = InternalGraphBody::prepared_from_body(
        Arc::clone(&base_body),
        mk,
        Arc::clone(&built.graph),
        base_hdr,
    )
    .unwrap();

    // Assemble encoded bytes for cold restore path.
    let verified = assemble(base_src, &built.records.descriptor, built.records.chunks()).unwrap();

    // Case 1: Moderate drift below Δ_hard, INCLUDING tombstoned entry_point,
    // additional deletions, AND newly added children.
    let entry_idx = usize::from(built.graph.entry());
    let mut removed = vec![base_rows[entry_idx].0];
    for i in (0..base_rows.len()).step_by(11) {
        if i != entry_idx {
            removed.push(base_rows[i].0);
        }
    }
    removed.sort_unstable();
    let added: Vec<(PartitionKey, ChildEntry)> = (0..12_u64)
        .map(|i| {
            (
                key(10_000 + i * 7),
                ChildEntry::new(vec![(i as f32) * 0.3, -0.4, 0.25, (i as f32) * -0.1]),
            )
        })
        .collect();
    let added_body = body_from_entries(&kernel, &added);

    let mut live_rows: Vec<(PartitionKey, ChildEntry)> = base_rows
        .iter()
        .filter(|(c, _)| removed.binary_search(c).is_err())
        .cloned()
        .collect();
    live_rows.extend(added.clone());
    live_rows.sort_by_key(|(c, _)| *c);
    let live_body = Arc::new(body_from_entries(&kernel, &live_rows));

    let drifted_hdr = PartitionHeader::new_internal(
        2,
        live_rows.len() as u32,
        15,
        None,
        PartitionTransition::Ready,
        base_rows.len() as u64 + removed.len() as u64 + added.len() as u64,
        10,
        base_rows.len() as u64,
        live_body.child_digest(),
    )
    .unwrap();

    let warm_drifted = warm_base
        .apply_delta(&removed, &added_body, drifted_hdr)
        .unwrap();
    assert!(
        std::ptr::eq(warm_drifted.graph(), warm_base.graph()),
        "same graph_epoch catch-up must share Arc<Graph> zero-copy"
    );
    assert!(!warm_drifted.is_delta_hard_exact());

    let cold_drifted = InternalGraphBody::restore_from_bytes(
        Arc::clone(&live_body),
        mk,
        source(&tree, drifted_hdr),
        &verified,
        &|| Ok(()),
    )
    .unwrap();
    assert!(!cold_drifted.is_delta_hard_exact());

    let mut warm_ws = Workspace::new(base_rows.len(), 32).unwrap();
    let mut cold_ws = Workspace::new(base_rows.len(), 32).unwrap();
    for query in fixture(12, dim, 999) {
        for beam in [1, 8, 24] {
            let mut warm_out = Vec::new();
            let mut cold_out = Vec::new();
            let warm_stats = warm_drifted
                .search_into(
                    &CentroidQuery::new(&query).unwrap(),
                    beam,
                    32,
                    SearchMode::Query,
                    Some(&mut warm_ws),
                    &mut warm_out,
                    &|| Ok(()),
                )
                .unwrap();
            let cold_stats = cold_drifted
                .search_into(
                    &CentroidQuery::new(&query).unwrap(),
                    beam,
                    32,
                    SearchMode::Query,
                    Some(&mut cold_ws),
                    &mut cold_out,
                    &|| Ok(()),
                )
                .unwrap();
            assert_eq!(
                warm_out, cold_out,
                "warm vs cold search output must be bit-identical"
            );
            assert_eq!(
                warm_stats, cold_stats,
                "warm vs cold stats must match identically"
            );
            for &(pk, _) in &warm_out {
                assert!(
                    removed.binary_search(&pk).is_err(),
                    "tombstoned key {pk:?} must never be returned"
                );
            }
        }
    }

    // Case 2: Drift crossing Δ_hard = max(256, n_base / 8) -> both warm and cold
    // take Exact fallback and produce bit-identical exact top-beam results.
    let hard_added: Vec<(PartitionKey, ChildEntry)> = (0..260_u64)
        .map(|i| {
            (
                key(20_000 + i),
                ChildEntry::new(vec![(i as f32) * 0.05, 0.1, -0.2, 0.3]),
            )
        })
        .collect();
    let hard_added_body = body_from_entries(&kernel, &hard_added);
    let mut hard_live_rows = base_rows.clone();
    hard_live_rows.extend(hard_added);
    hard_live_rows.sort_by_key(|(c, _)| *c);
    let hard_live_body = Arc::new(body_from_entries(&kernel, &hard_live_rows));
    let hard_hdr = PartitionHeader::new_internal(
        2,
        hard_live_rows.len() as u32,
        20,
        None,
        PartitionTransition::Ready,
        base_rows.len() as u64 + 260,
        10,
        base_rows.len() as u64,
        hard_live_body.child_digest(),
    )
    .unwrap();
    let warm_hard = warm_base
        .apply_delta(&[], &hard_added_body, hard_hdr)
        .unwrap();
    let cold_hard = InternalGraphBody::restore_from_bytes(
        Arc::clone(&hard_live_body),
        mk,
        source(&tree, hard_hdr),
        &verified,
        &|| Ok(()),
    )
    .unwrap();
    assert!(warm_hard.is_delta_hard_exact());
    assert!(cold_hard.is_delta_hard_exact());
    for query in fixture(6, dim, 777) {
        let mut warm_out = Vec::new();
        let mut cold_out = Vec::new();
        warm_hard
            .search_into(
                &CentroidQuery::new(&query).unwrap(),
                10,
                32,
                SearchMode::Query,
                Some(&mut warm_ws),
                &mut warm_out,
                &|| Ok(()),
            )
            .unwrap();
        cold_hard
            .search_into(
                &CentroidQuery::new(&query).unwrap(),
                10,
                32,
                SearchMode::Query,
                Some(&mut cold_ws),
                &mut cold_out,
                &|| Ok(()),
            )
            .unwrap();
        assert_eq!(warm_out, cold_out);
        let exact: Vec<(PartitionKey, f64)> = exact_search(&hard_live_body, mk, &query, 10)
            .into_iter()
            .map(|c| (hard_live_body.keys()[c.node as usize], c.distance))
            .collect();
        assert_eq!(warm_out, exact);
    }
}

#[test]
fn drifted_graph_beam_exceeding_base_nodes_with_zero_deletions_is_bit_identical() {
    let dim = 4;
    let mk = MetricKernel::new(dim, Metric::L2).unwrap();
    let kernel = VectorKernel::new(dim, Metric::L2, [19; 32]).unwrap();
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let base_rows = children(fixture(MIN_NODES, dim, 404));
    let base_body = Arc::new(body_from_entries(&kernel, &base_rows));
    let base_hdr = PartitionHeader::new_internal(
        2,
        base_rows.len() as u32,
        10,
        None,
        PartitionTransition::Ready,
        base_rows.len() as u64,
        10,
        base_rows.len() as u64,
        base_body.child_digest(),
    )
    .unwrap();
    let built = super::super::persistence::build_records(
        &base_body,
        mk,
        source(&tree, base_hdr),
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    let verified = assemble(
        source(&tree, base_hdr),
        &built.records.descriptor,
        built.records.chunks(),
    )
    .unwrap();
    let warm_base = InternalGraphBody::prepared_from_body(
        Arc::clone(&base_body),
        mk,
        Arc::clone(&built.graph),
        base_hdr,
    )
    .unwrap();

    // n_base = MIN_NODES, deleted_base = 0, added_live = 100 < Δ_hard = 256.
    // Querying with beam = n_base + 16 (> n_base, < live_n) must succeed on both
    // warm (AllLive identity base + overlay) and cold (AllLive mapped base) paths
    // with bit-identical results.
    let added: Vec<(PartitionKey, ChildEntry)> = (0..100_u64)
        .map(|i| {
            (
                key(5_000 + i),
                ChildEntry::new(vec![(i as f32) * 0.1, -0.2, 0.3, -0.4]),
            )
        })
        .collect();
    let added_body = body_from_entries(&kernel, &added);
    let mut live_rows = base_rows;
    live_rows.extend(added);
    live_rows.sort_by_key(|(c, _)| *c);
    let live_body = Arc::new(body_from_entries(&kernel, &live_rows));
    let drifted_hdr = PartitionHeader::new_internal(
        2,
        live_rows.len() as u32,
        11,
        None,
        PartitionTransition::Ready,
        live_rows.len() as u64,
        10,
        MIN_NODES as u64,
        live_body.child_digest(),
    )
    .unwrap();

    let warm = warm_base
        .apply_delta(&[], &added_body, drifted_hdr)
        .unwrap();
    let cold = InternalGraphBody::restore_from_bytes(
        Arc::clone(&live_body),
        mk,
        source(&tree, drifted_hdr),
        &verified,
        &|| Ok(()),
    )
    .unwrap();
    assert!(!warm.is_delta_hard_exact());
    assert!(!cold.is_delta_hard_exact());

    // Cold-restore memory model must account for `(live_children - n_base)` added
    // candidate slots symmetrically with warm search admission.
    let model = GraphMemoryModel::new(MIN_NODES, dim, parameters().m).unwrap();
    let base_cold_bytes = model
        .cold_restore_for_live(MIN_NODES, built.records.descriptor.bytes as usize, 0)
        .unwrap()
        .peak;
    let drifted_cold_bytes = model
        .cold_restore_for_live(live_rows.len(), built.records.descriptor.bytes as usize, 0)
        .unwrap()
        .peak;
    let expected_extra = 100 * std::mem::size_of::<(PartitionKey, f64)>();
    assert!(
        drifted_cold_bytes >= base_cold_bytes + expected_extra,
        "cold_restore_for_live must include added candidate slots: drifted={drifted_cold_bytes} base={base_cold_bytes}"
    );

    let mut warm_ws = Workspace::new(MIN_NODES, 64).unwrap();
    let mut cold_ws = Workspace::new(MIN_NODES, 64).unwrap();
    for query in fixture(6, dim, 909) {
        let mut warm_out = Vec::new();
        let mut cold_out = Vec::new();
        let warm_stats = warm
            .search_into(
                &CentroidQuery::new(&query).unwrap(),
                MIN_NODES + 16,
                64,
                SearchMode::Query,
                Some(&mut warm_ws),
                &mut warm_out,
                &|| Ok(()),
            )
            .unwrap();
        let cold_stats = cold
            .search_into(
                &CentroidQuery::new(&query).unwrap(),
                MIN_NODES + 16,
                64,
                SearchMode::Query,
                Some(&mut cold_ws),
                &mut cold_out,
                &|| Ok(()),
            )
            .unwrap();
        assert_eq!(warm_out.len(), MIN_NODES + 16);
        assert_eq!(warm_out, cold_out);
        assert_eq!(warm_stats, cold_stats);

        let mut warm_write = Vec::new();
        let mut cold_write = Vec::new();
        warm.search_into(
            &CentroidQuery::new(&query).unwrap(),
            MIN_NODES + 16,
            64,
            SearchMode::Write,
            Some(&mut warm_ws),
            &mut warm_write,
            &|| Ok(()),
        )
        .unwrap();
        cold.search_into(
            &CentroidQuery::new(&query).unwrap(),
            MIN_NODES + 16,
            64,
            SearchMode::Write,
            Some(&mut cold_ws),
            &mut cold_write,
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(warm_write.len(), MIN_NODES + 16);
        assert_eq!(warm_write, cold_write);
    }
}
