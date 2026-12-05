use super::*;
use crate::api::LogicalIndexId;
use crate::search::local_hnsw::persistence::{GraphRecords, GraphSource};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{
    GRAPH_CHUNK_BYTES, GraphChunk, MAX_GRAPH_VALUE_BYTES, PartitionHeader, PartitionState,
    PersistentValue, ValueCodec,
};
use bytes::Bytes;

impl TestGraph {
    fn persist(
        &self,
        index: LogicalIndexId,
        header: PartitionHeader,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<GraphRecords> {
        super::super::persistence::persist_graph(
            &self.body,
            self.kernel,
            &self.graph,
            self.identity,
            index,
            header,
            working_bytes,
            check,
        )
    }

    fn restore(
        body: InternalBody,
        kernel: impl Into<MetricKernel>,
        source: GraphSource<'_>,
        descriptor: &crate::storage::values::GraphDescriptor,
        chunks: impl IntoIterator<Item = (u32, GraphChunk)>,
        working_bytes: usize,
        check: &dyn Fn() -> Result<()>,
    ) -> Result<Self> {
        let kernel = kernel.into();
        let (graph, identity) = super::super::persistence::restore_graph(
            &body,
            kernel,
            source,
            descriptor,
            chunks,
            working_bytes,
            check,
        )?;
        Ok(Self {
            body,
            kernel,
            graph,
            identity,
            peak_bytes: 0,
        })
    }
}

fn index() -> LogicalIndexId {
    LogicalIndexId::new(7).unwrap()
}

fn header(n: usize) -> PartitionHeader {
    PartitionHeader::new(2, n as u32, 42, PartitionState::Ready).unwrap()
}

fn parameters() -> Parameters {
    Parameters {
        m: 8,
        ef_construction: 40,
        seed: [7; 32],
    }
}

fn source(tree: &TreeKey, n: usize) -> GraphSource<'_> {
    GraphSource {
        index: index(),
        tree,
        parent: key(1),
        header: header(n),
        parameters: parameters(),
    }
}

fn records(graph: &TestGraph) -> GraphRecords {
    graph
        .persist(index(), header(graph.body.len()), MEMORY, &|| Ok(()))
        .unwrap()
}

#[test]
fn topology_states_preserve_graph_binding_and_batched_body_epochs() {
    let kernel = VectorKernel::new(3, Metric::L2, [0; 32]).unwrap();
    let rows = children(fixture(68, 3, 33));
    let graph = build(&kernel, &rows, parameters());
    let encoded = records(&graph);
    let tree = tree();
    for state in [
        PartitionState::Ready,
        PartitionState::Splitting,
        PartitionState::ReceivingSplit,
        PartitionState::DrainingSplit,
        PartitionState::Merging,
    ] {
        let source = GraphSource {
            header: PartitionHeader::new(2, rows.len() as u32, 42, state).unwrap(),
            ..source(&tree, rows.len())
        };
        // State changes neither replace the graph nor change its body identity.
        TestGraph::restore(
            graph.body.clone(),
            graph.kernel,
            source,
            &encoded.descriptor,
            encoded.chunks(),
            MEMORY,
            &|| Ok(()),
        )
        .unwrap();
        let next = &rows[2..];
        let next_body = body_from_entries(&kernel, next);
        for epoch in [41, 42, 44] {
            let header = PartitionHeader::new(2, next.len() as u32, epoch, state).unwrap();
            let updated = super::super::persistence::update_records(
                &graph.body,
                &next_body,
                graph.kernel,
                source,
                &encoded.descriptor,
                encoded.chunks(),
                header,
                MEMORY,
                &|| Ok(()),
            );
            if epoch <= 42 {
                assert_eq!(updated.unwrap_err().kind(), ErrorKind::InvalidArgument);
            } else {
                let updated = updated.unwrap().records;
                TestGraph::restore(
                    next_body.clone(),
                    graph.kernel,
                    GraphSource { header, ..source },
                    &updated.descriptor,
                    updated.chunks(),
                    MEMORY,
                    &|| Ok(()),
                )
                .unwrap();
            }
        }
    }
}

#[test]
fn ordinary_updates_preserve_metric_scores_canonical_children_and_source_integrity() {
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        let kernel = VectorKernel::new(8, metric, [0; 32]).unwrap();
        for duplicate in [false, true] {
            let rows = children(if duplicate {
                vec![vec![0.0; 8]; 84]
            } else {
                fixture(84, 8, 91)
            });
            let graph = build(&kernel, &rows, parameters());
            let encoded = records(&graph);
            for operation in 0..3 {
                let mut next = rows.clone();
                match operation {
                    0 => next.insert(1, ChildEntry::new(key(11), vec![0.0; 8])),
                    1 => {
                        next.remove(1);
                    }
                    _ => {
                        next.drain(4..20);
                    }
                }
                let next_body = body_from_entries(&kernel, &next);
                let next_header =
                    PartitionHeader::new(2, next.len() as u32, 43, PartitionState::Ready).unwrap();
                let updated = super::super::persistence::update_records(
                    &graph.body,
                    &next_body,
                    graph.kernel,
                    source(&tree(), rows.len()),
                    &encoded.descriptor,
                    encoded.chunks(),
                    next_header,
                    MEMORY,
                    &|| Ok(()),
                )
                .unwrap()
                .records;
                let restored = TestGraph::restore(
                    next_body.clone(),
                    graph.kernel,
                    GraphSource {
                        header: next_header,
                        ..source(&tree(), next.len())
                    },
                    &updated.descriptor,
                    updated.chunks(),
                    MEMORY,
                    &|| Ok(()),
                )
                .unwrap();
                let mut scratch = Workspace::new(next.len(), parameters().m).unwrap();
                for query in fixture(3, 8, 301) {
                    let expected =
                        exact_search(&next_body, graph.kernel, &query, 8, MEMORY, &|| Ok(()))
                            .unwrap();
                    let (actual, _) = restored
                        .search(&query, 8, next.len(), MEMORY, &mut scratch, &|| Ok(()))
                        .unwrap();
                    assert_eq!(
                        actual, expected,
                        "{metric:?} operation {operation}, duplicate={duplicate}"
                    );
                }
                assert_eq!(
                    super::super::persistence::update_records(
                        &graph.body,
                        &next_body,
                        graph.kernel,
                        source(&tree(), rows.len()),
                        &encoded.descriptor,
                        encoded.chunks(),
                        next_header,
                        0,
                        &|| Ok(())
                    )
                    .unwrap_err()
                    .kind(),
                    ErrorKind::LimitExceeded
                );
                let mut corrupted = encoded.descriptor.clone();
                corrupted.checksum[0] ^= 1;
                assert_eq!(
                    super::super::persistence::update_records(
                        &graph.body,
                        &next_body,
                        graph.kernel,
                        source(&tree(), rows.len()),
                        &corrupted,
                        encoded.chunks(),
                        next_header,
                        MEMORY,
                        &|| Ok(())
                    )
                    .unwrap_err()
                    .kind(),
                    ErrorKind::Corruption
                );
            }
        }
    }
}

#[test]
fn snapshot_roundtrip_preserves_topology_scores_and_queries() {
    for metric in [Metric::L2, Metric::Cosine, Metric::InnerProduct] {
        for n in [64, 65, 257] {
            let kernel = VectorKernel::new(4, metric, [0; 32]).unwrap();
            let rows = children(fixture(n, 4, 33));
            let graph = build(&kernel, &rows, parameters());
            let encoded = records(&graph);
            let restored = TestGraph::restore(
                graph.body.clone(),
                graph.kernel,
                source(&tree(), n),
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
                        .search(&query, beam, 40, MEMORY, &mut scratch, &|| Ok(()))
                        .unwrap()
                        .0;
                    let after = restored
                        .search(&query, beam, 40, MEMORY, &mut scratch, &|| Ok(()))
                        .unwrap()
                        .0;
                    assert_eq!(before, after);
                }
            }
        }
    }
}

#[test]
fn source_binding_covers_identity_header_configuration_and_centroids() {
    let kernel = VectorKernel::new(3, Metric::L2, [0; 32]).unwrap();
    let rows = children(fixture(64, 3, 33));
    let graph = build(&kernel, &rows, parameters());
    let encoded = records(&graph);
    let tree = tree();
    let expected = source(&tree, rows.len());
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
        PartitionHeader::new(3, 64, 42, PartitionState::Ready).unwrap(),
        PartitionHeader::new(2, 64, 43, PartitionState::Ready).unwrap(),
        header(63),
        header(65),
        PartitionHeader::new(1, 64, 42, PartitionState::Ready).unwrap(),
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
    for source in cases {
        assert_eq!(
            TestGraph::restore(
                graph.body.clone(),
                graph.kernel,
                source,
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
    for replacement in [
        ChildEntry::new(key(9), rows[0].centroid().to_vec()),
        ChildEntry::new(rows[0].child(), vec![2.0; 3]),
    ] {
        let mut changed = rows.clone();
        changed[0] = replacement;
        let changed_body = body_from_entries(&kernel, &changed);
        assert_eq!(
            TestGraph::restore(
                changed_body,
                graph.kernel,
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
    let other = VectorKernel::new(3, Metric::InnerProduct, [0; 32]).unwrap();
    assert_eq!(
        TestGraph::restore(
            graph.body.clone(),
            &other,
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
    let chunks: Vec<_> = encoded.chunks().collect();
    assert!(chunks.len() > 1);
    // Value codecs and logical-key identity validation are on the real storage path.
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
                source(&tree(), rows.len()),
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
        source(&tree(), rows.len()),
        &encoded.descriptor,
        chunks,
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    assert_eq!(records(&restored).descriptor, encoded.descriptor);
    assert_eq!(
        graph
            .persist(index(), header(rows.len()), 0, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        TestGraph::restore(
            graph.body.clone(),
            graph.kernel,
            source(&tree(), rows.len()),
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
            source(&tree(), rows.len()),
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
        PersistentValue::PartitionHeader(header(rows.len())),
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
    for child in &rows {
        push(
            LogicalKey::ChildEntry {
                index: index(),
                tree_key: tree(),
                partition: key(1),
                child: child.child(),
            },
            PersistentValue::ChildEntry(child.clone()),
        );
    }
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
    let PersistentValue::GraphDescriptor(descriptor) =
        txn.get(descriptor_key).await.unwrap().unwrap()
    else {
        panic!()
    };
    let PersistentValue::PartitionHeader(header) = txn.get(header_key).await.unwrap().unwrap()
    else {
        panic!()
    };
    let mut children = Vec::new();
    let mut chunks = Vec::new();
    for range in [
        LogicalRange::child_entries(&manifest, &tree(), key(1)).unwrap(),
        LogicalRange::graph_chunks(&manifest, &tree(), key(1)).unwrap(),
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
                    (_, PersistentValue::ChildEntry(child)) => children.push(child.clone()),
                    (LogicalKey::GraphChunk { chunk, .. }, PersistentValue::GraphChunk(value)) => {
                        chunks.push((*chunk, value.clone()))
                    }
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
        &kernel,
        GraphSource {
            header,
            ..source(&tree(), rows.len())
        },
        &descriptor,
        chunks,
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    let mut scratch = Workspace::new(rows.len(), 8).unwrap();
    assert_eq!(
        graph
            .search(&[0.; 4], 19, 40, MEMORY, &mut scratch, &|| Ok(()))
            .unwrap()
            .0,
        restored
            .search(&[0.; 4], 19, 40, MEMORY, &mut scratch, &|| Ok(()))
            .unwrap()
            .0
    );
}

#[test]
fn snapshot_binding_has_golden_bytes_and_canonical_zero() {
    use xxhash_rust::xxh3::xxh3_128_with_seed;

    let kernel = VectorKernel::new(3, Metric::L2, [0; 32]).unwrap();
    let tree_key = tree();
    let mut source_buf = Vec::new();
    source_buf.extend_from_slice(b"ktann/local-hnsw/source/v1\0");
    source_buf.extend_from_slice(&(tree_key.as_bytes().len() as u64).to_be_bytes());
    source_buf.extend_from_slice(tree_key.as_bytes());
    source_buf.extend_from_slice(&key(1).get().to_be_bytes());
    source_buf.extend_from_slice(&(parameters().m as u64).to_be_bytes());
    source_buf.extend_from_slice(&(parameters().ef_construction as u64).to_be_bytes());
    source_buf.extend_from_slice(&parameters().seed);
    source_buf.push(0); // Metric::L2
    source_buf.extend_from_slice(&3_u64.to_be_bytes());
    source_buf.extend_from_slice(&1_u64.to_be_bytes());
    source_buf.extend_from_slice(&key(10).get().to_be_bytes());
    for coord in [1.0_f32, 0.0_f32, -2.0_f32] {
        source_buf.extend_from_slice(&coord.to_bits().to_le_bytes());
    }
    let expected_identity = xxh3_128_with_seed(&source_buf, 0x4b54_414e_4e01_6701).to_le_bytes();

    let hdr = header(64);
    let mut binding_buf = Vec::new();
    binding_buf.extend_from_slice(b"ktann/local-hnsw/snapshot/v1\0");
    binding_buf.extend_from_slice(&expected_identity);
    binding_buf.extend_from_slice(&index().get().to_be_bytes());
    binding_buf.extend_from_slice(&hdr.level().to_be_bytes());
    binding_buf.extend_from_slice(&hdr.entry_count().to_be_bytes());
    binding_buf.extend_from_slice(&hdr.cache_epoch().to_be_bytes());
    let expected_binding = xxh3_128_with_seed(&binding_buf, 0x4b54_414e_4e01_6702).to_le_bytes();

    for zero in [0.0, -0.0] {
        let rows = children(vec![vec![1.0, zero, -2.0]]);
        let body = body_from_entries(&kernel, &rows);
        let id = super::super::persistence::identity(
            &body,
            kernel.metric_kernel(),
            parameters(),
            &tree_key,
            key(1),
            &|| Ok(()),
        )
        .unwrap();
        assert_eq!(id, expected_identity);
        assert_eq!(
            super::super::persistence::binding(id, index(), hdr),
            expected_binding
        );
    }
}

#[test]
fn source_identity_has_golden_bytes_across_coordinate_blocks() {
    use xxhash_rust::xxh3::xxh3_128_with_seed;

    let tree_key = tree();
    for dimension in [257_usize, 768_usize] {
        let kernel = VectorKernel::new(dimension, Metric::L2, [0; 32]).unwrap();
        let mut expected_buf = Vec::new();
        expected_buf.extend_from_slice(b"ktann/local-hnsw/source/v1\0");
        expected_buf.extend_from_slice(&(tree_key.as_bytes().len() as u64).to_be_bytes());
        expected_buf.extend_from_slice(tree_key.as_bytes());
        expected_buf.extend_from_slice(&key(1).get().to_be_bytes());
        expected_buf.extend_from_slice(&(parameters().m as u64).to_be_bytes());
        expected_buf.extend_from_slice(&(parameters().ef_construction as u64).to_be_bytes());
        expected_buf.extend_from_slice(&parameters().seed);
        expected_buf.push(0); // Metric::L2
        expected_buf.extend_from_slice(&(dimension as u64).to_be_bytes());
        expected_buf.extend_from_slice(&2_u64.to_be_bytes());
        for row in 0..2 {
            expected_buf.extend_from_slice(&key(row as u64 * 3 + 10).get().to_be_bytes());
            for i in 0..dimension {
                let value = ((row * dimension + i) % 17) as f32 - 8.0;
                let bits = if value == 0.0 { 0_u32 } else { value.to_bits() };
                expected_buf.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let expected = xxh3_128_with_seed(&expected_buf, 0x4b54_414e_4e01_6701).to_le_bytes();

        for zero in [0.0, -0.0] {
            let rows = children(
                (0..2)
                    .map(|row| {
                        (0..dimension)
                            .map(|i| {
                                let value = ((row * dimension + i) % 17) as f32 - 8.0;
                                if value == 0.0 { zero } else { value }
                            })
                            .collect()
                    })
                    .collect(),
            );
            let body = body_from_entries(&kernel, &rows);
            assert_eq!(
                super::super::persistence::identity(
                    &body,
                    kernel.metric_kernel(),
                    parameters(),
                    &tree_key,
                    key(1),
                    &|| Ok(())
                )
                .unwrap(),
                expected
            );
        }
    }
}

#[test]
fn below_graph_min_nodes_is_rejected_by_persistence_and_validation() {
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let count = crate::storage::values::GRAPH_MIN_NODES as usize - 1;
    let rows = children(fixture(count, 4, 33));
    let graph = build(&kernel, &rows, parameters());
    assert_eq!(
        graph
            .persist(index(), header(count), MEMORY, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        super::super::persistence::build_records(
            &graph.body,
            graph.kernel,
            source(&tree(), count),
            MEMORY,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidArgument
    );
}

#[test]
fn inner_product_updates_handle_in_ball_insert_norm_growth_rebuild_and_max_norm_delete() {
    let dim = 8_usize;
    let shells = [0.5_f32, 1.0, 2.0, 4.0];
    let mut rng = 0x517c_c1b7_2722_0a95_u64;
    let kernel = VectorKernel::new(dim, Metric::InnerProduct, [9; 32]).unwrap();
    let initial_n = 128_usize;
    let mut rows: Vec<ChildEntry> = (0..initial_n)
        .map(|i| {
            let v = shell_vector(&mut rng, dim, shells[i % shells.len()]);
            ChildEntry::new(
                key((i as u64 + 1) * 10),
                kernel.preprocess(&v).unwrap().into_vec(),
            )
        })
        .collect();
    let params = Parameters {
        m: 12,
        ef_construction: 128,
        seed: [7; 32],
    };
    let tree = tree();
    let make_source = |n: usize, epoch: u64| GraphSource {
        index: index(),
        tree: &tree,
        parent: key(1),
        header: PartitionHeader::new(2, n as u32, epoch, PartitionState::Ready).unwrap(),
        parameters: params,
    };

    let base = build(&kernel, &rows, params);
    let base_records = base
        .persist(index(), make_source(rows.len(), 10).header, MEMORY, &|| {
            Ok(())
        })
        .unwrap();

    // 1. Insert within existing M_p (norm 2.0 <= 4.0): incremental path succeeds and keeps recall.
    let mut in_ball = rows.clone();
    let in_ball_vec = kernel
        .preprocess(&shell_vector(&mut rng, dim, 2.0))
        .unwrap()
        .into_vec();
    in_ball.push(ChildEntry::new(key(2000), in_ball_vec));
    let in_ball_body = body_from_entries(&kernel, &in_ball);
    let in_ball_header =
        PartitionHeader::new(2, in_ball.len() as u32, 11, PartitionState::Ready).unwrap();
    let in_ball_updated = super::super::persistence::update_records(
        &base.body,
        &in_ball_body,
        base.kernel,
        make_source(rows.len(), 10),
        &base_records.descriptor,
        base_records.chunks(),
        in_ball_header,
        MEMORY,
        &|| Ok(()),
    )
    .unwrap()
    .records;
    let in_ball_restored = TestGraph::restore(
        in_ball_body.clone(),
        base.kernel,
        make_source(in_ball.len(), 11),
        &in_ball_updated.descriptor,
        in_ball_updated.chunks(),
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    let mut scratch = Workspace::new(in_ball.len() + 8, params.m).unwrap();
    for _ in 0..8 {
        let q = kernel
            .preprocess(&shell_vector(&mut rng, dim, 1.0))
            .unwrap();
        let exact = exact_search(&in_ball_body, base.kernel, &q, 8, MEMORY, &|| Ok(())).unwrap();
        let (actual, _) = in_ball_restored
            .search(&q, 8, in_ball.len(), MEMORY, &mut scratch, &|| Ok(()))
            .unwrap();
        assert_eq!(actual, exact);
    }

    // 2. Insert at 10x initial M_p (norm 40.0 > 4.0): must fall back to full single-parent
    // `build_graph`, matching a fresh build bit-for-bit and achieving > 95% MIPS recall.
    let mut grown = rows.clone();
    for extra in 0..8_u64 {
        let v = kernel
            .preprocess(&shell_vector(&mut rng, dim, 40.0))
            .unwrap()
            .into_vec();
        grown.push(ChildEntry::new(key(3000 + extra), v));
    }
    let grown_body = body_from_entries(&kernel, &grown);
    let grown_header =
        PartitionHeader::new(2, grown.len() as u32, 12, PartitionState::Ready).unwrap();
    let grown_updated = super::super::persistence::update_records(
        &base.body,
        &grown_body,
        base.kernel,
        make_source(rows.len(), 10),
        &base_records.descriptor,
        base_records.chunks(),
        grown_header,
        MEMORY,
        &|| Ok(()),
    )
    .unwrap()
    .records;
    let fresh_grown = build(&kernel, &grown, params);
    let fresh_records = fresh_grown
        .persist(index(), grown_header, MEMORY, &|| Ok(()))
        .unwrap();
    assert_eq!(
        grown_updated.descriptor, fresh_records.descriptor,
        "M_p growth must fall back cleanly to build_graph"
    );
    assert_eq!(
        grown_updated.chunks().collect::<Vec<_>>(),
        fresh_records.chunks().collect::<Vec<_>>()
    );
    let grown_restored = TestGraph::restore(
        grown_body.clone(),
        base.kernel,
        make_source(grown.len(), 12),
        &grown_updated.descriptor,
        grown_updated.chunks(),
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    let mut hits_ok = 0_usize;
    let queries = 24_usize;
    for _ in 0..queries {
        let q = kernel
            .preprocess(&shell_vector(&mut rng, dim, 1.0))
            .unwrap();
        let exact = exact_search(&grown_body, base.kernel, &q, 8, MEMORY, &|| Ok(())).unwrap();
        let (actual, _) = grown_restored
            .search(&q, 8, 64, MEMORY, &mut scratch, &|| Ok(()))
            .unwrap();
        for hit in &actual {
            hits_ok += usize::from(exact.iter().any(|e| e.node == hit.node));
        }
    }
    let recall = hits_ok as f64 / (queries * 8) as f64;
    assert!(
        recall > 0.95,
        "rebuilt M_p-grown IP graph must maintain >95% MIPS recall, got {recall:.4}"
    );

    // 3. Delete all 10x-norm children via `retain`: succeeds and stays exact at full ef.
    rows.pop();
    let shrunk_body = body_from_entries(&kernel, &rows);
    let shrunk_header =
        PartitionHeader::new(2, rows.len() as u32, 13, PartitionState::Ready).unwrap();
    let shrunk_updated = super::super::persistence::update_records(
        &grown_body,
        &shrunk_body,
        base.kernel,
        make_source(grown.len(), 12),
        &grown_updated.descriptor,
        grown_updated.chunks(),
        shrunk_header,
        MEMORY,
        &|| Ok(()),
    )
    .unwrap()
    .records;
    let shrunk_restored = TestGraph::restore(
        shrunk_body.clone(),
        base.kernel,
        make_source(rows.len(), 13),
        &shrunk_updated.descriptor,
        shrunk_updated.chunks(),
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    let q = kernel
        .preprocess(&shell_vector(&mut rng, dim, 1.0))
        .unwrap();
    assert_eq!(
        shrunk_restored
            .search(&q, 8, rows.len(), MEMORY, &mut scratch, &|| Ok(()))
            .unwrap()
            .0,
        exact_search(&shrunk_body, base.kernel, &q, 8, MEMORY, &|| Ok(())).unwrap()
    );

    // 4. Extreme finite coordinates (`f32::MAX`) never overflow `BuildGeometry` in `f64`.
    let extreme_kernel = VectorKernel::new(4, Metric::InnerProduct, [0; 32]).unwrap();
    let extreme_rows = children(vec![
        vec![f32::MAX, 0.0, 0.0, 0.0],
        vec![0.0, f32::MAX, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0],
    ]);
    let extreme_graph = build(&extreme_kernel, &extreme_rows, params);
    validated_encoding(&extreme_graph, params.m);
}

#[test]
fn pure_rust_validate_encoded_checks_integrity_without_native_restore_budget() {
    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let rows = children(fixture(256, 4, 33));
    let graph = build(&kernel, &rows, parameters());
    let encoded = records(&graph);
    let tree = tree();
    let src = source(&tree, rows.len());
    let length = usize::try_from(encoded.descriptor.bytes).unwrap();

    // Exact pure-Rust validation budget excludes CSR decode allocation.
    let model = super::super::GraphMemoryModel::new(rows.len(), 4, parameters().m).unwrap();
    let projections = model.projections_bytes().unwrap();
    let validate_exact = model.validate_only(projections, length).unwrap();
    let restore_exact = model.restore_bytes(projections, length).unwrap();
    assert!(validate_exact < restore_exact);

    // Pure-Rust validation succeeds where native restore hits LimitExceeded.
    let id = super::super::persistence::validate_encoded(
        &graph.body,
        graph.kernel,
        src,
        &encoded.descriptor,
        encoded.chunks(),
        validate_exact,
        &|| Ok(()),
    )
    .unwrap();
    assert_eq!(id, graph.identity);
    assert_eq!(
        TestGraph::restore(
            graph.body.clone(),
            graph.kernel,
            src,
            &encoded.descriptor,
            encoded.chunks(),
            validate_exact,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        super::super::persistence::validate_encoded(
            &graph.body,
            graph.kernel,
            src,
            &encoded.descriptor,
            encoded.chunks(),
            validate_exact - 1,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::LimitExceeded
    );

    // Corruption and cancellation fail closed identically to restore_graph.
    let mut bad_desc = encoded.descriptor.clone();
    bad_desc.binding[0] ^= 1;
    assert_eq!(
        super::super::persistence::validate_encoded(
            &graph.body,
            graph.kernel,
            src,
            &bad_desc,
            encoded.chunks(),
            MEMORY,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption
    );
    let mut bad_chunks: Vec<_> = encoded.chunks().collect();
    let mut bytes = bad_chunks[0].1.bytes().to_vec();
    bytes[0] ^= 1;
    bad_chunks[0].1 = GraphChunk::new(bytes.into()).unwrap();
    assert_eq!(
        super::super::persistence::validate_encoded(
            &graph.body,
            graph.kernel,
            src,
            &encoded.descriptor,
            bad_chunks,
            MEMORY,
            &|| Ok(()),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        super::super::persistence::validate_encoded(
            &graph.body,
            graph.kernel,
            src,
            &encoded.descriptor,
            encoded.chunks(),
            MEMORY,
            &|| Err(Error::new(ErrorKind::Cancelled)),
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Cancelled
    );
}

#[test]
fn cached_zero_delta_epoch_update_reuses_arc_graph_without_rebuilding() {
    use std::sync::Arc;

    let kernel = VectorKernel::new(4, Metric::InnerProduct, [0; 32]).unwrap();
    let rows = children(fixture(96, 4, 51));
    let body = Arc::new(body_from_entries(&kernel, &rows));
    let mk = kernel.metric_kernel();
    let tree = tree();
    let src = source(&tree, rows.len());
    let built =
        super::super::persistence::build_records(&body, mk, src, MEMORY, &|| Ok(())).unwrap();
    let cached = super::super::body::InternalGraphBody::prepared_from_body(
        Arc::clone(&body),
        mk,
        Arc::clone(&built.graph),
        built.identity,
        built.records.descriptor.clone(),
        src.header.level(),
    );

    let next_header =
        PartitionHeader::new(2, rows.len() as u32, 99, PartitionState::Ready).unwrap();
    let updated = super::super::persistence::update_cached_records(
        &body,
        &body,
        mk,
        src,
        &built.records.descriptor,
        &cached,
        next_header,
        MEMORY,
        &|| Ok(()),
    )
    .unwrap();
    assert!(
        Arc::ptr_eq(&updated.graph, cached.graph_arc()),
        "0-delta cached epoch bump must reuse Arc<Graph> directly"
    );
    assert_eq!(updated.identity, built.identity);
    assert_eq!(updated.records.descriptor.epoch, 99);
    assert_eq!(
        updated.records.chunks().collect::<Vec<_>>(),
        built.records.chunks().collect::<Vec<_>>()
    );
}

#[test]
fn chunk_assembler_fuses_checksum_and_restores_verified_payload_fail_closed() {
    use std::sync::Arc;

    use super::super::body::InternalGraphBody;
    use super::super::persistence::{ChunkAssembler, restore_graph_from_bytes};

    let kernel = VectorKernel::new(4, Metric::L2, [0; 32]).unwrap();
    let mk = kernel.metric_kernel();
    let rows = children(fixture(6000, 4, 33));
    let body = Arc::new(body_from_entries(&kernel, &rows));
    let tree = tree();
    let src = source(&tree, rows.len());
    let built =
        super::super::persistence::build_records(&body, mk, src, MEMORY, &|| Ok(())).unwrap();
    let desc = &built.records.descriptor;
    let length = usize::try_from(desc.bytes).unwrap();
    let chunks: Vec<_> = built.records.chunks().collect();
    assert!(chunks.len() > 1);

    let mut assembler = ChunkAssembler::new(desc, length).unwrap();
    for (ordinal, chunk) in &chunks {
        assembler.push(*ordinal, chunk).unwrap();
    }
    let verified = assembler.finish().unwrap();

    // Fused verified-payload restore matches raw-slice restore bit-for-bit.
    let from_verified = InternalGraphBody::restore_from_bytes(
        Arc::clone(&body),
        mk,
        src,
        desc.clone(),
        &verified,
        &|| Ok(()),
    )
    .unwrap();
    let from_slice = InternalGraphBody::restore_from_bytes(
        Arc::clone(&body),
        mk,
        src,
        desc.clone(),
        verified.as_bytes(),
        &|| Ok(()),
    )
    .unwrap();
    assert_eq!(
        from_verified.graph().encode(&|| Ok(())).unwrap(),
        from_slice.graph().encode(&|| Ok(())).unwrap()
    );

    // Mismatched descriptor checksum fails closed even with a VerifiedGraphPayload.
    let mut other_desc = desc.clone();
    other_desc.checksum[0] ^= 1;
    assert_eq!(
        restore_graph_from_bytes(src, rows.len(), &other_desc, &verified, &|| Ok(()))
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption
    );

    // Streaming ChunkAssembler rejects wrong ordinal, short chunk, missing chunk, extra chunk, and bit flip.
    let mut bad_ord = ChunkAssembler::new(desc, length).unwrap();
    assert_eq!(
        bad_ord.push(1, &chunks[0].1).unwrap_err().kind(),
        ErrorKind::Corruption
    );

    let mut missing = ChunkAssembler::new(desc, length).unwrap();
    missing.push(0, &chunks[0].1).unwrap();
    assert_eq!(missing.finish().unwrap_err().kind(), ErrorKind::Corruption);

    let mut extra = ChunkAssembler::new(desc, length).unwrap();
    for (ordinal, chunk) in &chunks {
        extra.push(*ordinal, chunk).unwrap();
    }
    assert_eq!(
        extra
            .push(chunks.len() as u32, &chunks[0].1)
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption
    );

    let mut flipped = ChunkAssembler::new(desc, length).unwrap();
    let mut corrupt_bytes = chunks[0].1.bytes().to_vec();
    corrupt_bytes[0] ^= 1;
    flipped
        .push(0, &GraphChunk::new(corrupt_bytes.into()).unwrap())
        .unwrap();
    for (ordinal, chunk) in &chunks[1..] {
        flipped.push(*ordinal, chunk).unwrap();
    }
    assert_eq!(flipped.finish().unwrap_err().kind(), ErrorKind::Corruption);
}
