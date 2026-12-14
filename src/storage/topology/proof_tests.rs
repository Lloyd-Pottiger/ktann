//! Paged discovery, incoming-edge resolution, and conflict-read coverage.
use super::*;
use crate::api::{IndexConfig, LogicalIndexId, Metric, TreeId};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{AdmissionBudget, HardLimits};
use crate::storage::keys::{self, TreeKey};
use crate::storage::test_support::{MockReadTxn, RecordingWriteTxn, pk};
use crate::storage::topology::header_entries;
use crate::storage::values::{
    IndexLifecycle, PersistentValue, StoredHeader, TreeManifest, TreeReverse, ValueCodec,
};
use bytes::Bytes;

/// Opens a recording write transaction over `read` with key recording on.
fn proof_write(
    manifest: &IndexManifest,
    read: MockReadTxn,
) -> WriteLogicalTxn<'_, RecordingWriteTxn> {
    WriteLogicalTxn::for_index(
        RecordingWriteTxn::new(read.with_key_recording()),
        manifest,
        HardLimits {
            max_key_bytes: 10_000,
            max_value_bytes: 1 << 20,
        },
        AdmissionBudget {
            max_mutations: 1_000,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        },
    )
}

fn fixture() -> (
    IndexManifest,
    TreeKey,
    TreeId,
    Vec<(LogicalKey, PersistentValue)>,
) {
    let manifest = IndexManifest::new(
        IndexLifecycle::Active,
        LogicalIndexId::new(1).unwrap(),
        IndexConfig::new(2, Metric::L2).unwrap(),
        [0; 32],
    )
    .unwrap();
    let tree = TreeKey::encode(&[], &[]).unwrap();
    let tree_id = TreeId::INITIAL;
    let index = manifest.logical_index_id();
    let mut rows = vec![
        (
            LogicalKey::Manifest(index),
            PersistentValue::IndexManifest(Box::new(manifest.clone())),
        ),
        (
            LogicalKey::TreeManifest {
                index,
                tree_key: tree.clone(),
            },
            PersistentValue::TreeManifest(TreeManifest::new(tree_id, pk(1))),
        ),
        (
            LogicalKey::TreeReverse { index, tree_id },
            PersistentValue::TreeReverse(TreeReverse::new(tree.clone())),
        ),
    ];
    for (key, level, count, parent_hint) in [
        (1, 3, 2, None),
        (2, 2, 1, Some(pk(1))),
        (3, 2, 1, Some(pk(1))),
    ] {
        rows.push((
            LogicalKey::Header {
                index,
                tree_id,
                partition: pk(key),
            },
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(level, count, 7, parent_hint, PartitionTransition::Ready)
                    .unwrap(),
            )),
        ));
    }
    for (parent, child) in [(1, 2), (1, 3), (2, 4), (3, 5)] {
        rows.push((
            LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: pk(parent),
                child: pk(child),
            },
            PersistentValue::ChildEntry(ChildEntry::new(vec![1.0, 0.0])),
        ));
    }
    (manifest, tree, tree_id, rows)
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
    let (manifest, _, tree_id, mut rows) = fixture();
    let index = manifest.logical_index_id();
    // Add leaf children under pk(2): pk(4) (source, Ready) and pk(6) (Ready sibling),
    // and under pk(3): pk(5) (Ready) and pk(7) (Ready).
    rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: pk(2),
            child: pk(6),
        },
        PersistentValue::ChildEntry(ChildEntry::new(vec![0.0, 1.0])),
    ));
    rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: pk(3),
            child: pk(7),
        },
        PersistentValue::ChildEntry(ChildEntry::new(vec![0.5, 0.5])),
    ));
    for (leaf, parent_hint, transition) in [
        (4, pk(2), PartitionTransition::Ready),
        (5, pk(3), PartitionTransition::Ready),
        (6, pk(2), PartitionTransition::Ready),
        (7, pk(3), PartitionTransition::Ready),
    ] {
        rows.extend(header_entries(
            index,
            tree_id,
            pk(leaf),
            PartitionHeader::new(1, 1, 1, Some(parent_hint), transition).unwrap(),
        ));
    }

    let make_write =
        |changed: &[(LogicalKey, PersistentValue)]| proof_write(&manifest, raw(&manifest, changed));

    let leaf4_header =
        PartitionHeader::new(1, 1, 1, Some(pk(2)), PartitionTransition::Ready).unwrap();

    // Fast path: pk(4)'s advisory parent_hint (pk(2)) hits in O(1) and has Ready
    // sibling pk(6) -> returns and protects it without scanning root or sibling
    // parent pk(3).
    let mut write = make_write(&rows);
    assert_eq!(
        lock_incoming_edge_and_ready_witness(&mut write, tree_id, pk(4), leaf4_header, &[])
            .await
            .unwrap()
            .1,
        Some(pk(6))
    );
    let raw_write = write.into_raw();
    let locked = raw_write.protected;
    assert!(locked.contains(&Bytes::from(keys::child_entry_key(
        index,
        tree_id,
        pk(2),
        pk(4),
    ))));
    let witness_header = LogicalKey::Header {
        index,
        tree_id,
        partition: pk(6),
    };
    assert!(locked.contains(&Bytes::from(keys::encode_key(&witness_header).unwrap())));
    let root_prefix = keys::child_entry_range(index, tree_id, pk(1))
        .start()
        .to_vec();
    let sibling_parent_prefix = keys::child_entry_range(index, tree_id, pk(3))
        .start()
        .to_vec();
    let read_mock = raw_write.read;
    assert_eq!(read_mock.scan_count_with_prefix(&root_prefix), 0);
    assert_eq!(read_mock.scan_count_with_prefix(&sibling_parent_prefix), 0);

    // Fallback path: mark pk(6) Merging so pk(2) has 0 Ready siblings -> falls
    // back to pk(3) and finds Ready peer pk(5).
    let mut fallback_rows = rows.clone();
    let (_, value) = fallback_rows
        .iter_mut()
        .find(|(key, _)| matches!(key, LogicalKey::Header { partition, .. } if *partition == pk(6)))
        .unwrap();
    *value = PersistentValue::PartitionHeader(StoredHeader::from(
        PartitionHeader::new(1, 1, 1, Some(pk(2)), PartitionTransition::Merging).unwrap(),
    ));
    let mut write = make_write(&fallback_rows);
    assert_eq!(
        lock_incoming_edge_and_ready_witness(&mut write, tree_id, pk(4), leaf4_header, &[])
            .await
            .unwrap()
            .1,
        Some(pk(5))
    );
    let read_mock = write.into_raw().read;
    assert_eq!(read_mock.scan_count_with_prefix(&sibling_parent_prefix), 1);

    // Exhausted path: mark all peers (pk(5), pk(6), pk(7)) non-Ready -> None.
    let mut no_ready_rows = fallback_rows;
    for (peer, parent_hint) in [(pk(5), pk(3)), (pk(7), pk(3))] {
        let (_, value) = no_ready_rows
            .iter_mut()
            .find(
                |(key, _)| matches!(key, LogicalKey::Header { partition, .. } if *partition == peer),
            )
            .unwrap();
        *value = PersistentValue::PartitionHeader(StoredHeader::from(
            PartitionHeader::new(1, 1, 1, Some(parent_hint), PartitionTransition::Merging).unwrap(),
        ));
    }
    let mut write = make_write(&no_ready_rows);
    assert_eq!(
        lock_incoming_edge_and_ready_witness(&mut write, tree_id, pk(4), leaf4_header, &[])
            .await
            .unwrap()
            .1,
        None
    );
}

#[tokio::test]
async fn resolve_and_lock_parent_fast_paths_fresh_hint_and_falls_back_on_stale_hint() {
    let (manifest, _, tree_id, rows) = fixture();
    let make_write = || proof_write(&manifest, raw(&manifest, &rows));

    // Fresh hint: pk(4) points directly to pk(2) -> O(1) batch_get_for_update and no scans.
    let fresh_header =
        PartitionHeader::new(1, 1, 1, Some(pk(2)), PartitionTransition::Ready).unwrap();
    let mut write = make_write();
    let (parent, parent_hdr, _) =
        resolve_and_lock_parent(&mut write, tree_id, pk(4), fresh_header, &[])
            .await
            .unwrap();
    assert_eq!(parent, pk(2));
    assert_eq!(parent_hdr.level(), 2);
    let raw_write = write.into_raw();
    assert_eq!(raw_write.protected.len(), 2);
    assert_eq!(raw_write.read.scans, 0);

    // Stale hint pointing to retired/absent parent pk(99) -> falls back to root walk and finds pk(2).
    let retired_hint =
        PartitionHeader::new(1, 1, 1, Some(pk(99)), PartitionTransition::Ready).unwrap();
    let mut write = make_write();
    let (parent, parent_hdr, _) =
        resolve_and_lock_parent(&mut write, tree_id, pk(4), retired_hint, &[])
            .await
            .unwrap();
    assert_eq!(parent, pk(2));
    assert_eq!(parent_hdr.level(), 2);
    assert!(write.into_raw().read.scans > 0);

    // Stale hint pointing to promoted root pk(1) (level 3 != 2, ChildEntry moved out) -> falls back cleanly.
    let promoted_root_hint =
        PartitionHeader::new(1, 1, 1, Some(pk(1)), PartitionTransition::Ready).unwrap();
    let mut write = make_write();
    let (parent, parent_hdr, _) =
        resolve_and_lock_parent(&mut write, tree_id, pk(4), promoted_root_hint, &[])
            .await
            .unwrap();
    assert_eq!(parent, pk(2));
    assert_eq!(parent_hdr.level(), 2);
}

#[tokio::test]
async fn stale_hint_resolves_through_candidates_in_one_batch_without_a_level_walk() {
    let (manifest, _, tree_id, rows) = fixture();
    let stale = PartitionHeader::new(1, 1, 1, Some(pk(99)), PartitionTransition::Ready).unwrap();

    // The stale hint and both candidates are probed together; the second
    // candidate holds the edge, so no scan runs.
    let mut write = proof_write(&manifest, raw(&manifest, &rows));
    let (parent, parent_header, _) =
        resolve_and_lock_parent(&mut write, tree_id, pk(4), stale, &[pk(3), pk(2), pk(99)])
            .await
            .unwrap();
    assert_eq!(parent, pk(2));
    assert_eq!(parent_header.level(), 2);
    let raw_write = write.into_raw();
    assert_eq!(raw_write.read.scans, 0);
    assert_eq!(raw_write.read.batch_sizes, [2 * 3]);
    assert_eq!(raw_write.protected.len(), 2);

    // Candidates that all miss fall back to the exact level walk.
    let mut write = proof_write(&manifest, raw(&manifest, &rows));
    let (parent, _, _) = resolve_and_lock_parent(&mut write, tree_id, pk(4), stale, &[pk(3)])
        .await
        .unwrap();
    assert_eq!(parent, pk(2));
    assert!(write.into_raw().read.scans > 0);

    // No live edge anywhere is Corruption.
    let mut write = proof_write(&manifest, raw(&manifest, &rows));
    let error = resolve_and_lock_parent(&mut write, tree_id, pk(77), stale, &[pk(3)])
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn level_walk_fallback_probes_parents_in_large_batches_and_stops_at_the_first_edge() {
    let (manifest, tree, tree_id, _) = fixture();
    let index = manifest.logical_index_id();
    const PARENTS: u64 = 1_100;
    let parent = |i: u64| pk(1_000 + i);
    let rows_with_edge_under = |owner: u64| {
        let mut rows = vec![
            (
                LogicalKey::TreeManifest {
                    index,
                    tree_key: tree.clone(),
                },
                PersistentValue::TreeManifest(TreeManifest::new(tree_id, pk(1))),
            ),
            (
                LogicalKey::Header {
                    index,
                    tree_id,
                    partition: pk(1),
                },
                PersistentValue::PartitionHeader(StoredHeader::from(
                    PartitionHeader::new(3, PARENTS as u32, 1, None, PartitionTransition::Ready)
                        .unwrap(),
                )),
            ),
            (
                LogicalKey::ChildEntry {
                    index,
                    tree_id,
                    partition: parent(owner),
                    child: pk(5),
                },
                PersistentValue::ChildEntry(ChildEntry::new(vec![0.0, 0.0])),
            ),
        ];
        for i in 0..PARENTS {
            rows.push((
                LogicalKey::ChildEntry {
                    index,
                    tree_id,
                    partition: pk(1),
                    child: parent(i),
                },
                PersistentValue::ChildEntry(ChildEntry::new(vec![i as f32, 0.0])),
            ));
            rows.push((
                LogicalKey::Header {
                    index,
                    tree_id,
                    partition: parent(i),
                },
                PersistentValue::PartitionHeader(StoredHeader::from(
                    PartitionHeader::new(2, 1, 1, Some(pk(1)), PartitionTransition::Ready).unwrap(),
                )),
            ));
        }
        rows
    };
    let stale = PartitionHeader::new(1, 1, 1, Some(pk(99)), PartitionTransition::Ready).unwrap();
    let full_probe = 2 * super::PARENT_PROBE_BATCH;
    for (owner, probe_batches) in [(5, 1), (PARENTS - 1, 3)] {
        let rows = rows_with_edge_under(owner);
        let mut write = proof_write(&manifest, raw(&manifest, &rows));
        let (found, _, _) = resolve_and_lock_parent(&mut write, tree_id, pk(5), stale, &[])
            .await
            .unwrap();
        assert_eq!(found, parent(owner));
        let read = write.into_raw().read;
        let probes: Vec<usize> = read
            .batch_sizes
            .iter()
            .copied()
            .filter(|&size| size > 2)
            .collect();
        assert_eq!(probes.len(), probe_batches, "owner {owner}: {probes:?}");
        assert!(probes.iter().all(|&size| size <= full_probe));
        assert_eq!(probes[0], full_probe);
    }
}

#[tokio::test]
async fn discovery_visits_every_edge_once_across_uneven_pages_and_waves() {
    use std::collections::BTreeMap;

    let (manifest, _, tree_id, _) = fixture();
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
                keys::child_entry_key(manifest.logical_index_id(), tree_id, body, child),
                ValueCodec::for_index(&manifest)
                    .encode(&PersistentValue::ChildEntry(ChildEntry::new(centroid)))
                    .expect("encode child"),
            ));
            expected.insert(child, 0_usize);
        }
    }
    let mut read = ReadLogicalTxn::for_index(MockReadTxn::new(items), &manifest);
    let mut found = Vec::new();
    super::scan_child_keys_raw(&mut read, &manifest, tree_id, &bodies, &mut found)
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
async fn find_first_ready_peer_short_circuits_on_the_owning_parent() {
    let (manifest, tree, tree_id, _) = fixture();
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(&manifest);
    let mut rows = vec![
        (
            LogicalKey::TreeManifest {
                index,
                tree_key: tree.clone(),
            },
            PersistentValue::TreeManifest(TreeManifest::new(tree_id, pk(1))),
        ),
        (
            LogicalKey::TreeReverse { index, tree_id },
            PersistentValue::TreeReverse(TreeReverse::new(tree)),
        ),
        (
            LogicalKey::Header {
                index,
                tree_id,
                partition: pk(1),
            },
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(3, 2, 1, None, PartitionTransition::Ready).unwrap(),
            )),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: pk(1),
                child: pk(2),
            },
            PersistentValue::ChildEntry(ChildEntry::new(vec![0.0, 0.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: pk(1),
                child: pk(3),
            },
            PersistentValue::ChildEntry(ChildEntry::new(vec![10.0, 0.0])),
        ),
        (
            LogicalKey::Header {
                index,
                tree_id,
                partition: pk(2),
            },
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(2, 2, 1, Some(pk(1)), PartitionTransition::Ready).unwrap(),
            )),
        ),
        (
            LogicalKey::Header {
                index,
                tree_id,
                partition: pk(3),
            },
            PersistentValue::PartitionHeader(StoredHeader::from(
                PartitionHeader::new(2, 1, 1, Some(pk(1)), PartitionTransition::Ready).unwrap(),
            )),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: pk(2),
                child: pk(4),
            },
            PersistentValue::ChildEntry(ChildEntry::new(vec![0.0, 0.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: pk(2),
                child: pk(6),
            },
            PersistentValue::ChildEntry(ChildEntry::new(vec![1.0, 2.0])),
        ),
        (
            LogicalKey::ChildEntry {
                index,
                tree_id,
                partition: pk(3),
                child: pk(5),
            },
            PersistentValue::ChildEntry(ChildEntry::new(vec![9.0, 4.0])),
        ),
    ];
    for (leaf, header) in [
        (
            pk(4),
            PartitionHeader::new(1, 1, 1, Some(pk(2)), PartitionTransition::Merging).unwrap(),
        ),
        (
            pk(6),
            PartitionHeader::new(1, 10, 1, Some(pk(2)), PartitionTransition::Ready).unwrap(),
        ),
        (
            pk(5),
            PartitionHeader::new(1, 3, 1, Some(pk(3)), PartitionTransition::Ready).unwrap(),
        ),
    ] {
        rows.extend(header_entries(index, tree_id, leaf, header));
    }

    let make_read = |entries: &[(LogicalKey, PersistentValue)]| {
        let items: Vec<(Vec<u8>, Vec<u8>)> = entries
            .iter()
            .map(|(k, v)| (keys::encode_key(k).unwrap(), codec.encode(v).unwrap()))
            .collect();
        ReadLogicalTxn::for_index(MockReadTxn::new(items), &manifest)
    };
    let parent3_prefix = keys::child_entry_range(index, tree_id, pk(3))
        .start()
        .to_vec();

    // Short-circuits on pk(6) under pk(2) without scanning pk(3).
    let mut read = make_read(&rows);
    let peer =
        super::find_first_ready_peer(&mut read, &manifest, tree_id, 1, pk(4), TargetUse::Merge)
            .await
            .unwrap()
            .expect("peer found");
    assert_eq!(peer.partition(), pk(6));
    assert_eq!(
        peer.centroid(),
        &PartitionCentroid::new(&[1.0, 2.0]).unwrap()
    );
    assert_eq!(read.into_raw().scan_count_with_prefix(&parent3_prefix), 0);
}

#[tokio::test]
async fn discovery_fails_closed_on_invalid_root_state_and_malformed_child_entry_bytes() {
    let (manifest, _, tree_id, base_rows) = fixture();
    let index = manifest.logical_index_id();
    let codec = ValueCodec::for_index(&manifest);
    let root_header_key = LogicalKey::Header {
        index,
        tree_id,
        partition: pk(1),
    };

    let assert_root_corrupt =
        |transition: PartitionTransition, extra_headers: Vec<(PartitionKey, PartitionHeader)>| {
            let mut rows = base_rows.clone();
            rows.retain(|(k, _)| *k != root_header_key);
            rows.push((
                root_header_key.clone(),
                PersistentValue::PartitionHeader(StoredHeader::from(
                    PartitionHeader::new(3, 2, 7, None, transition).unwrap(),
                )),
            ));
            for (part, hdr) in extra_headers {
                rows.extend(header_entries(index, tree_id, part, hdr));
            }
            let manifest = manifest.clone();
            async move {
                let codec = ValueCodec::for_index(&manifest);
                // Encode raw bytes directly so intentionally corrupt root states
                // bypass write-time `encode_for_key` validation and reach read decode.
                let mock = MockReadTxn::new(rows.iter().map(|(key, value)| {
                    (keys::encode_key(key).unwrap(), codec.encode(value).unwrap())
                }));
                let mut read = ReadLogicalTxn::for_index(mock, &manifest);
                assert_eq!(
                    level_bodies(&mut read, &manifest, tree_id, 2)
                        .await
                        .unwrap_err()
                        .kind(),
                    crate::api::ErrorKind::Corruption,
                );
            }
        };

    // 1. Illegal root state (`ReceivingSplit` or `Merging`) -> Corruption.
    assert_root_corrupt(PartitionTransition::Merging, vec![]).await;
    assert_root_corrupt(
        PartitionTransition::ReceivingSplit { source: pk(2) },
        vec![],
    )
    .await;

    // 2. DrainingSplit root with missing target Header -> Corruption.
    assert_root_corrupt(
        PartitionTransition::DrainingSplit {
            left: pk(10),
            right: pk(11),
        },
        vec![(
            pk(10),
            PartitionHeader::new(
                3,
                0,
                1,
                Some(pk(1)),
                PartitionTransition::ReceivingSplit { source: pk(1) },
            )
            .unwrap(),
        )],
    )
    .await;

    // 3. DrainingSplit root with wrong-level target Header -> Corruption.
    assert_root_corrupt(
        PartitionTransition::DrainingSplit {
            left: pk(10),
            right: pk(11),
        },
        vec![
            (
                pk(10),
                PartitionHeader::new(
                    3,
                    0,
                    1,
                    Some(pk(1)),
                    PartitionTransition::ReceivingSplit { source: pk(1) },
                )
                .unwrap(),
            ),
            (
                pk(11),
                PartitionHeader::new(
                    2,
                    0,
                    1,
                    Some(pk(1)),
                    PartitionTransition::ReceivingSplit { source: pk(1) },
                )
                .unwrap(),
            ),
        ],
    )
    .await;

    // 4. Truncated or trailing-byte ChildEntry bytes during raw scan -> Corruption.
    let child_key = LogicalKey::ChildEntry {
        index,
        tree_id,
        partition: pk(1),
        child: pk(2),
    };
    let encoded_child_key = keys::encode_key(&child_key).unwrap();
    let valid_child_val = codec
        .encode_for_key(
            &child_key,
            &PersistentValue::ChildEntry(ChildEntry::new(vec![1.0, 0.0])),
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
            level_bodies(&mut read, &manifest, tree_id, 2)
                .await
                .unwrap_err()
                .kind(),
            crate::api::ErrorKind::Corruption,
        );
    }
}

#[tokio::test]
async fn read_split_target_centroids_fast_paths_fresh_hint_and_falls_back_across_split_parents() {
    let (manifest, _, tree_id, mut rows) = fixture();
    let index = manifest.logical_index_id();
    let left_c = PartitionCentroid::new(&[2.0, 3.0]).unwrap();
    let right_c = PartitionCentroid::new(&[8.0, 9.0]).unwrap();

    // Case 1: Fresh `parent_hint = pk(2)` holds both target ChildEntries -> O(1) point reads, 0 scans.
    let mut fresh_rows = rows.clone();
    fresh_rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: pk(2),
            child: pk(10),
        },
        PersistentValue::ChildEntry(ChildEntry::from_centroid(left_c.clone())),
    ));
    fresh_rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: pk(2),
            child: pk(11),
        },
        PersistentValue::ChildEntry(ChildEntry::from_centroid(right_c.clone())),
    ));
    let source_fresh = PartitionHeader::new(
        1,
        1,
        1,
        Some(pk(2)),
        PartitionTransition::DrainingSplit {
            left: pk(10),
            right: pk(11),
        },
    )
    .unwrap();
    let mut read = ReadLogicalTxn::for_index(raw(&manifest, &fresh_rows), &manifest);
    let centroids =
        read_split_target_centroids(&mut read, &manifest, tree_id, source_fresh, pk(10), pk(11))
            .await
            .expect("fresh parent_hint resolves both centroids");
    assert_eq!(centroids, [left_c.clone(), right_c.clone()]);
    assert_eq!(
        read.into_raw().scans,
        0,
        "fresh hint must perform zero scans"
    );

    // Case 2: Stale `parent_hint = pk(99)` while concurrent parent split/merge
    // placed `left` under `pk(2)` and `right` under `pk(3)` -> root-down fallback
    // locates both centroids across distinct parents.
    rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: pk(2),
            child: pk(10),
        },
        PersistentValue::ChildEntry(ChildEntry::from_centroid(left_c.clone())),
    ));
    rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: pk(3),
            child: pk(11),
        },
        PersistentValue::ChildEntry(ChildEntry::from_centroid(right_c.clone())),
    ));
    let source_stale = PartitionHeader::new(
        1,
        1,
        1,
        Some(pk(99)),
        PartitionTransition::DrainingSplit {
            left: pk(10),
            right: pk(11),
        },
    )
    .unwrap();
    let mut read = ReadLogicalTxn::for_index(raw(&manifest, &rows), &manifest);
    let centroids =
        read_split_target_centroids(&mut read, &manifest, tree_id, source_stale, pk(10), pk(11))
            .await
            .expect("stale parent_hint falls back across parents");
    assert_eq!(centroids, [left_c, right_c]);
    assert!(
        read.into_raw().scans > 0,
        "stale hint must use root-down fallback"
    );
}

/// Reads `partition`'s persisted structural `Header` from a recording write.
fn persisted_header(
    manifest: &IndexManifest,
    raw_write: &RecordingWriteTxn,
    tree_id: TreeId,
    partition: PartitionKey,
) -> StoredHeader {
    let key = LogicalKey::Header {
        index: manifest.logical_index_id(),
        tree_id,
        partition,
    };
    let bytes = raw_write
        .value(&keys::encode_key(&key).unwrap())
        .expect("Header persisted");
    expect_stored_header(Some(
        ValueCodec::for_index(manifest).decode(&key, bytes).unwrap(),
    ))
    .unwrap()
    .expect("Header present")
}

#[tokio::test]
async fn split_exposure_and_begin_merge_refresh_a_stale_source_hint() {
    use crate::storage::topology::{
        ExposeOutcome, MergeStart, ReservedSplitKeys, SplitStart, begin_merge, split_or_expose,
    };
    use crate::storage::values::PartitionCentroid;

    let (manifest, _, tree_id, mut rows) = fixture();
    let index = manifest.logical_index_id();
    // pk(4) lives under pk(2) but its hint names a retired parent; pk(6) is a
    // Ready witness sibling for the merge start.
    rows.push((
        LogicalKey::ChildEntry {
            index,
            tree_id,
            partition: pk(2),
            child: pk(6),
        },
        PersistentValue::ChildEntry(ChildEntry::new(vec![0.0, 1.0])),
    ));
    rows.extend(header_entries(
        index,
        tree_id,
        pk(6),
        PartitionHeader::new(1, 100, 1, Some(pk(2)), PartitionTransition::Ready).unwrap(),
    ));
    let with_source = |count| {
        let mut rows = rows.clone();
        rows.extend(header_entries(
            index,
            tree_id,
            pk(4),
            PartitionHeader::new(1, count, 1, Some(pk(99)), PartitionTransition::Ready).unwrap(),
        ));
        rows
    };

    // Split exposure of an over-maximum leaf.
    let over_max = manifest.config().max_leaf_partition_entries() + 1;
    let mut write = proof_write(&manifest, raw(&manifest, &with_source(over_max)));
    let left = PartitionCentroid::new(&[0.0, 0.0]).unwrap();
    let right = PartitionCentroid::new(&[1.0, 0.0]).unwrap();
    let exposed = split_or_expose(
        &mut write,
        tree_id,
        pk(4),
        ReservedSplitKeys::non_root(pk(40), pk(41)),
        [&left, &right],
        None,
        None,
        &[],
    )
    .await
    .unwrap();
    assert!(
        matches!(exposed, SplitStart::Exposure(ExposeOutcome::Exposed { .. })),
        "{exposed:?}"
    );
    let header = persisted_header(&manifest, &write.into_raw(), tree_id, pk(4));
    assert_eq!(header.parent_hint(), Some(pk(2)));
    assert!(matches!(
        header.transition(),
        PartitionTransition::DrainingSplit { .. }
    ));

    // Merge start of an undersized leaf.
    let mut write = proof_write(&manifest, raw(&manifest, &with_source(1)));
    assert_eq!(
        begin_merge(&mut write, tree_id, pk(4)).await.unwrap(),
        MergeStart::Started
    );
    let header = persisted_header(&manifest, &write.into_raw(), tree_id, pk(4));
    assert_eq!(header.parent_hint(), Some(pk(2)));
    assert_eq!(header.transition(), PartitionTransition::Merging);
}
