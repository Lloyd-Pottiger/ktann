//! Admission and native commit for the single-partition async graph publication
//! envelope (worst-case compact CSR with embedded `base_keys` + tail chunk deletes).
use bytes::Bytes;
use foundationdb::Database;
use ktann::storage::backend::{Backend, Mutation, ReadOps, WriteTxn};
use ktann::storage::values::{GRAPH_CHUNK_BYTES, MAX_GRAPH_NODES, MAX_GRAPH_VALUE_BYTES};
use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};
mod support;

/// Worst-case compact CSR byte bound at `M = 16, max_level = 3`:
/// `16 + n * (8 base_key + 1 level + 4 degree + 2 * (32 + 3 * 16)) = 16 + 173 * n`.
const fn max_graph_payload_bytes(nodes: usize) -> usize {
    16 + nodes * 173
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires a local FoundationDB 7.3 client and cluster"]
async fn largest_atomic_graph_shapes_fit_adapter_and_native_limits() {
    let _network = support::boot_foundationdb();
    let cluster_file = std::env::var("FDB_CLUSTER_FILE").ok();
    let backend = FoundationDbBackend::new(
        Database::new(cluster_file.as_deref()).unwrap(),
        BackendNamespace::new("ktann-atomic-graph-size").unwrap(),
    );
    support::clear_test_keys(&backend).await;
    let key_bytes = backend.hard_limits().max_key_bytes;
    let key = |ordinal: usize| {
        let mut key = vec![b'g'; key_bytes];
        key[..8].copy_from_slice(&(ordinal as u64).to_be_bytes());
        Bytes::from(key)
    };
    for nodes in [8192_usize, MAX_GRAPH_NODES as usize] {
        for tail_count in [0, 3] {
            let mut seed = backend.begin_write().await.unwrap();
            for ordinal in 100..100 + tail_count {
                seed.put(key(ordinal), Bytes::from_static(b"old tail"))
                    .await
                    .unwrap();
            }
            seed.commit().await.unwrap();
            let mut mutations = Vec::new();
            let mut ordinal = 0;
            let mut remaining = max_graph_payload_bytes(nodes);
            while remaining > 0 {
                let payload = remaining.min(GRAPH_CHUNK_BYTES);
                mutations.push(Mutation::Put {
                    key: key(ordinal),
                    value: Bytes::from(vec![
                        0;
                        payload + MAX_GRAPH_VALUE_BYTES - GRAPH_CHUNK_BYTES
                    ]),
                });
                ordinal += 1;
                remaining -= payload;
            }
            // Single-partition metadata writes (Header + GraphDescriptor + MaintenanceHint).
            for meta in 0..3 {
                mutations.push(Mutation::Put {
                    key: Bytes::from(format!("authority/{meta}")),
                    value: Bytes::from(vec![0; 128]),
                });
            }
            for ordinal in 100..100 + tail_count {
                mutations.push(Mutation::Delete { key: key(ordinal) });
            }
            let started = std::time::Instant::now();
            let mut txn = backend.begin_write().await.unwrap();
            txn.batch_mutate(mutations).await.unwrap();
            txn.commit().await.unwrap();
            let mut snapshot = backend.begin_read().await.unwrap();
            assert!(snapshot.get(key(0)).await.unwrap().is_some());
            for ordinal in 100..100 + tail_count {
                assert!(snapshot.get(key(ordinal)).await.unwrap().is_none());
            }
            println!(
                "nodes={nodes} tail_deletes={tail_count} elapsed={:?}",
                started.elapsed()
            );
            support::clear_test_keys(&backend).await;
        }
    }
}
