//! Paged discovery, incoming-edge resolution, and conflict-read coverage.
use super::*;
use crate::api::{IndexConfig, LogicalIndexId, Metric};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{
    AdmissionBudget, CommitStart, HardLimits, InsertOutcome, Mutation, ReadOps, ScanPage,
};
use crate::storage::keys;
use crate::storage::test_support::{MockReadTxn, pk};
use crate::storage::values::{IndexLifecycle, PersistentValue, ValueCodec};
use bytes::Bytes;
use std::sync::{Arc, Mutex};

struct ProofTxn {
    read: MockReadTxn,
    protected: Arc<Mutex<Vec<Bytes>>>,
}

impl ReadOps for ProofTxn {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.read.get(key).await
    }
    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.read.batch_get(keys).await
    }
    async fn scan(&mut self, range: &keys::KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.read.scan(range, limits).await
    }
    async fn batch_scan(
        &mut self,
        ranges: &[keys::KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        self.read.batch_scan(ranges, limits).await
    }
}

impl WriteTxn for ProofTxn {
    async fn get_for_update(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.protected.lock().unwrap().push(key.clone());
        self.read.get(key).await
    }
    async fn batch_get_for_update(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.protected.lock().unwrap().extend(keys.iter().cloned());
        self.read.batch_get(keys).await
    }
    async fn put(&mut self, _: Bytes, _: Bytes) -> Result<()> {
        unreachable!("proof only reads")
    }
    async fn insert(&mut self, _: Bytes, _: Bytes) -> Result<InsertOutcome> {
        unreachable!("proof only reads")
    }
    async fn delete(&mut self, _: Bytes) -> Result<()> {
        unreachable!("proof only reads")
    }
    async fn batch_mutate(&mut self, _: Vec<Mutation>) -> Result<()> {
        unreachable!("proof only reads")
    }
    async fn clear_range(&mut self, _: &keys::KeyRange) -> Result<()> {
        unreachable!("proof only reads")
    }
    async fn commit_with(self, _: CommitStart) -> Result<()> {
        unreachable!("proof only reads")
    }
    async fn rollback(self) {}
}

fn fixture() -> (IndexManifest, TreeKey, Vec<(LogicalKey, PersistentValue)>) {
    let manifest = IndexManifest::new(
        IndexLifecycle::Active,
        LogicalIndexId::new(1).unwrap(),
        IndexConfig::new(2, Metric::L2).unwrap(),
        [0; 32],
    )
    .unwrap();
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let index = manifest.logical_index_id();
    let mut rows = vec![(
        LogicalKey::Manifest(index),
        PersistentValue::IndexManifest(Box::new(manifest.clone())),
    )];
    for (key, level, count) in [(1, 3, 2), (2, 2, 1), (3, 2, 1)] {
        rows.push((
            LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(key),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(level, count, 7, PartitionState::Ready).unwrap(),
            ),
        ));
    }
    for (parent, child) in [(1, 2), (1, 3), (2, 4), (3, 5)] {
        rows.push((
            LogicalKey::ChildEntry {
                index,
                tree_key: tree.clone(),
                partition: pk(parent),
                child: pk(child),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(child), vec![1.0, 0.0])),
        ));
    }
    (manifest, tree, rows)
}

fn raw(manifest: &IndexManifest, rows: &[(LogicalKey, PersistentValue)]) -> MockReadTxn {
    let codec = ValueCodec::for_index(manifest);
    MockReadTxn::new(rows.iter().map(|(key, value)| {
        (
            keys::encode_key(key).unwrap(),
            codec.encode_for_key(key, value).unwrap(),
        )
    }))
}

#[tokio::test]
async fn begin_merge_peer_check_short_circuits_on_own_parent_and_falls_back_when_needed() {
    let (manifest, tree, mut rows) = fixture();
    let index = manifest.logical_index_id();
    // Add leaf children under pk(2): pk(4) (source, Ready) and pk(6) (Ready sibling),
    // and under pk(3): pk(5) (Ready) and pk(7) (Ready).
    rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_key: tree.clone(),
            partition: pk(2),
            child: pk(6),
        },
        PersistentValue::ChildEntry(ChildEntry::new(pk(6), vec![0.0, 1.0])),
    ));
    rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_key: tree.clone(),
            partition: pk(3),
            child: pk(7),
        },
        PersistentValue::ChildEntry(ChildEntry::new(pk(7), vec![0.5, 0.5])),
    ));
    for (leaf, state) in [
        (4, PartitionState::Ready),
        (5, PartitionState::Ready),
        (6, PartitionState::Ready),
        (7, PartitionState::Ready),
    ] {
        rows.push((
            LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(leaf),
            },
            PersistentValue::PartitionHeader(PartitionHeader::new(1, 1, 1, state).unwrap()),
        ));
    }

    let make_write = |changed: &[(LogicalKey, PersistentValue)]| {
        let protected = Arc::new(Mutex::new(Vec::new()));
        let write = WriteLogicalTxn::for_index(
            ProofTxn {
                read: raw(&manifest, changed).with_key_recording(),
                protected: protected.clone(),
            },
            &manifest,
            HardLimits {
                max_key_bytes: 10_000,
                max_value_bytes: 1 << 20,
            },
            AdmissionBudget {
                max_mutations: 1_000,
                max_mutation_bytes: 1 << 20,
                mutation_key_overhead_bytes: 0,
            },
        );
        (write, protected)
    };

    // Fast path: pk(4)'s own parent pk(2) has Ready sibling pk(6) -> returns
    // true without ever scanning sibling parent pk(3)'s ChildEntries!
    let (mut write, protected) = make_write(&rows);
    assert!(
        lock_incoming_edge_and_has_ready_peer(&mut write, &tree, pk(4), 1)
            .await
            .unwrap()
    );
    let locked = protected.lock().unwrap().clone();
    assert!(locked.contains(&Bytes::from(keys::child_entry_key(
        index,
        &tree,
        pk(2),
        pk(4),
    ))));
    let sibling_parent_prefix = keys::child_entry_range(index, &tree, pk(3))
        .start()
        .to_vec();
    let read_mock = write.into_raw().read;
    assert_eq!(read_mock.scan_count_with_prefix(&sibling_parent_prefix), 0);

    // Fallback path: mark pk(6) Merging so pk(2) has 0 Ready siblings -> falls
    // back to pk(3) and finds Ready peer pk(5).
    let mut fallback_rows = rows.clone();
    let (_, value) = fallback_rows
        .iter_mut()
        .find(|(key, _)| matches!(key, LogicalKey::Header { partition, .. } if *partition == pk(6)))
        .unwrap();
    *value = PersistentValue::PartitionHeader(
        PartitionHeader::new(1, 1, 1, PartitionState::Merging).unwrap(),
    );
    let (mut write, _) = make_write(&fallback_rows);
    assert!(
        lock_incoming_edge_and_has_ready_peer(&mut write, &tree, pk(4), 1)
            .await
            .unwrap()
    );
    let read_mock = write.into_raw().read;
    assert_eq!(read_mock.scan_count_with_prefix(&sibling_parent_prefix), 1);

    // Exhausted path: mark all peers (pk(5), pk(6), pk(7)) non-Ready -> false.
    let mut no_ready_rows = fallback_rows;
    for peer in [pk(5), pk(7)] {
        let (_, value) = no_ready_rows
            .iter_mut()
            .find(
                |(key, _)| matches!(key, LogicalKey::Header { partition, .. } if *partition == peer),
            )
            .unwrap();
        *value = PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 1, 1, PartitionState::Merging).unwrap(),
        );
    }
    let (mut write, _) = make_write(&no_ready_rows);
    assert!(
        !lock_incoming_edge_and_has_ready_peer(&mut write, &tree, pk(4), 1)
            .await
            .unwrap()
    );
}

#[tokio::test]
async fn discovery_visits_every_edge_once_across_uneven_pages_and_waves() {
    use std::collections::BTreeMap;

    let (manifest, tree_key, _) = fixture();
    let mut items = Vec::new();
    let mut expected = BTreeMap::new();
    // Empty, short, exact-page and multiple-page bodies span two waves.
    let sizes = [0, 1, 128, 129, 257, 2, 0, 130, 3, 258];
    let bodies: Vec<_> = (1..=sizes.len() as u64).map(pk).collect();
    let mut next_child = 100_u64;
    for (&body, size) in bodies.iter().zip(sizes) {
        for _ in 0..size {
            let child = pk(next_child);
            next_child += 1;
            let centroid = vec![child.get() as f32; manifest.config().dimension()];
            items.push((
                keys::child_entry_key(manifest.logical_index_id(), &tree_key, body, child),
                ValueCodec::for_index(&manifest)
                    .encode(&PersistentValue::ChildEntry(ChildEntry::new(
                        child, centroid,
                    )))
                    .expect("encode child"),
            ));
            expected.insert(child, 0_usize);
        }
    }
    let mut read = ReadLogicalTxn::for_index(MockReadTxn::new(items), &manifest);
    let mut found = Vec::new();
    super::scan_child_keys_raw(&mut read, &manifest, &tree_key, &bodies, &mut found)
        .await
        .expect("raw child key discovery");
    for child in found {
        *expected.get_mut(&child).expect("known child") += 1;
    }
    assert!(expected.values().all(|&visits| visits == 1));
    let raw = read.into_raw();
    assert!(
        raw.batch_scan_sizes
            .iter()
            .all(|&size| size <= super::DISCOVERY_BODY_BATCH)
    );
    assert!(raw.batch_scan_sizes.iter().any(|&size| size > 1));
}

#[tokio::test]
async fn find_first_ready_peer_short_circuits_filters_ceiling_and_reports_none() {
    let (manifest, tree, _) = fixture();
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(&manifest);
    let rows = vec![
        (
            LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(1),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(3, 2, 1, PartitionState::Ready).unwrap(),
            ),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_key: tree.clone(),
                partition: pk(1),
                child: pk(2),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![0.0, 0.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_key: tree.clone(),
                partition: pk(1),
                child: pk(3),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(3), vec![10.0, 0.0])),
        ),
        (
            LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(2),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(2, 2, 1, PartitionState::Ready).unwrap(),
            ),
        ),
        (
            LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(3),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(2, 1, 1, PartitionState::Ready).unwrap(),
            ),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_key: tree.clone(),
                partition: pk(2),
                child: pk(4),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(4), vec![0.0, 0.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_key: tree.clone(),
                partition: pk(2),
                child: pk(6),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(6), vec![1.0, 2.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_key: tree.clone(),
                partition: pk(3),
                child: pk(5),
            },
            PersistentValue::ChildEntry(ChildEntry::new(pk(5), vec![9.0, 4.0])),
        ),
        (
            LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(4),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 1, 1, PartitionState::Merging).unwrap(),
            ),
        ),
        (
            LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(6),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 10, 1, PartitionState::Ready).unwrap(),
            ),
        ),
        (
            LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(5),
            },
            PersistentValue::PartitionHeader(
                PartitionHeader::new(1, 3, 1, PartitionState::Ready).unwrap(),
            ),
        ),
    ];

    let make_read = |entries: &[(LogicalKey, PersistentValue)]| {
        let items: Vec<(Vec<u8>, Vec<u8>)> = entries
            .iter()
            .map(|(k, v)| (keys::encode_key(k).unwrap(), codec.encode(v).unwrap()))
            .collect();
        ReadLogicalTxn::for_index(MockReadTxn::new(items), &manifest)
    };
    let parent3_prefix = keys::child_entry_range(index, &tree, pk(3))
        .start()
        .to_vec();

    // Without ceiling, short-circuits on pk(6) under pk(2) without scanning pk(3).
    let mut read = make_read(&rows);
    let peer = super::find_first_ready_peer(&mut read, &manifest, &tree, 1, pk(4), None)
        .await
        .unwrap()
        .expect("peer found");
    assert_eq!(peer.partition(), pk(6));
    assert_eq!(peer.parent(), pk(2));
    assert_eq!(peer.centroid(), &[1.0, 2.0]);
    assert_eq!(read.into_raw().scan_count_with_prefix(&parent3_prefix), 0);

    // With ceiling 8, skips pk(6) (count 10) and finds pk(5) (count 3) under pk(3).
    let mut read = make_read(&rows);
    let peer = super::find_first_ready_peer(&mut read, &manifest, &tree, 1, pk(4), Some(8))
        .await
        .unwrap()
        .expect("under-ceiling peer found");
    assert_eq!(peer.partition(), pk(5));
    assert_eq!(peer.parent(), pk(3));
    assert_eq!(peer.centroid(), &[9.0, 4.0]);

    // With ceiling 3, no legal Ready peer exists -> None.
    let mut read = make_read(&rows);
    assert!(
        super::find_first_ready_peer(&mut read, &manifest, &tree, 1, pk(4), Some(3))
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn discovery_fails_closed_on_invalid_root_state_and_malformed_child_entry_bytes() {
    let (manifest, tree, base_rows) = fixture();
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(&manifest);
    let root_header_key = LogicalKey::Header {
        index,
        tree_key: tree.clone(),
        partition: pk(1),
    };
    let root_state_key = LogicalKey::State {
        index,
        tree_key: tree.clone(),
        partition: pk(1),
    };

    // Helper: set root Header state and optional root State transition, then
    // assert `find_incoming_edge` fails closed with `Corruption`.
    let assert_root_corrupt =
        |header_state: PartitionState,
         state_val: Option<PartitionTransition>,
         extra_headers: Vec<(PartitionKey, PartitionHeader)>| {
            let mut rows = base_rows.clone();
            rows.retain(|(k, _)| *k != root_header_key && *k != root_state_key);
            rows.push((
                root_header_key.clone(),
                PersistentValue::PartitionHeader(
                    PartitionHeader::new(3, 2, 7, header_state).unwrap(),
                ),
            ));
            if let Some(transition) = state_val {
                rows.push((
                    root_state_key.clone(),
                    PersistentValue::PartitionState(transition),
                ));
            }
            for (part, hdr) in extra_headers {
                rows.push((
                    LogicalKey::Header {
                        index,
                        tree_key: tree.clone(),
                        partition: part,
                    },
                    PersistentValue::PartitionHeader(hdr),
                ));
            }
            let manifest = manifest.clone();
            let tree = tree.clone();
            async move {
                let mut read = ReadLogicalTxn::for_index(raw(&manifest, &rows), &manifest);
                assert_eq!(
                    level_bodies(&mut read, &manifest, &tree, 2)
                        .await
                        .unwrap_err()
                        .kind(),
                    crate::api::ErrorKind::Corruption,
                );
            }
        };

    // 1. Non-Ready root Header missing its State record -> Corruption.
    assert_root_corrupt(PartitionState::DrainingSplit, None, vec![]).await;

    // 2. Non-Ready root Header whose State disagrees -> Corruption.
    assert_root_corrupt(
        PartitionState::DrainingSplit,
        Some(PartitionTransition::Splitting {
            left: pk(10),
            right: pk(11),
            started_at_unix_millis: 1,
        }),
        vec![],
    )
    .await;

    // 3. Illegal root state (`ReceivingSplit` or `Merging`) -> Corruption.
    assert_root_corrupt(
        PartitionState::Merging,
        Some(PartitionTransition::Merging {
            started_at_unix_millis: 1,
        }),
        vec![],
    )
    .await;

    // 4. DrainingSplit root with missing target Header -> Corruption.
    assert_root_corrupt(
        PartitionState::DrainingSplit,
        Some(PartitionTransition::DrainingSplit {
            left: pk(10),
            right: pk(11),
            started_at_unix_millis: 1,
        }),
        vec![(
            pk(10),
            PartitionHeader::new(3, 0, 1, PartitionState::ReceivingSplit).unwrap(),
        )],
    )
    .await;

    // 5. DrainingSplit root with wrong-level target Header -> Corruption.
    assert_root_corrupt(
        PartitionState::DrainingSplit,
        Some(PartitionTransition::DrainingSplit {
            left: pk(10),
            right: pk(11),
            started_at_unix_millis: 1,
        }),
        vec![
            (
                pk(10),
                PartitionHeader::new(3, 0, 1, PartitionState::ReceivingSplit).unwrap(),
            ),
            (
                pk(11),
                PartitionHeader::new(2, 0, 1, PartitionState::ReceivingSplit).unwrap(),
            ),
        ],
    )
    .await;

    // 6. Truncated or trailing-byte ChildEntry bytes during raw scan -> Corruption.
    let child_key = LogicalKey::ChildEntry {
        index,
        tree_key: tree.clone(),
        partition: pk(1),
        child: pk(2),
    };
    let encoded_child_key = keys::encode_key(&child_key).unwrap();
    let valid_child_val = codec
        .encode_for_key(
            &child_key,
            &PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![1.0, 0.0])),
        )
        .unwrap();
    let mut truncated = valid_child_val.clone();
    truncated.pop();
    let mut trailing = valid_child_val.clone();
    trailing.push(0);

    for bad_value in [truncated, trailing] {
        let mut raw_rows: Vec<(Vec<u8>, Vec<u8>)> = base_rows
            .iter()
            .map(|(k, v)| {
                (
                    keys::encode_key(k).unwrap(),
                    codec.encode_for_key(k, v).unwrap(),
                )
            })
            .collect();
        for (k, v) in &mut raw_rows {
            if *k == encoded_child_key {
                *v = bad_value.clone();
            }
        }
        let mut read = ReadLogicalTxn::for_index(MockReadTxn::new(raw_rows), &manifest);
        assert_eq!(
            level_bodies(&mut read, &manifest, &tree, 2)
                .await
                .unwrap_err()
                .kind(),
            crate::api::ErrorKind::Corruption,
        );
    }
}
