//! Paged discovery, incoming-edge resolution, and conflict-read coverage.
use super::*;
use crate::api::{IndexConfig, LogicalIndexId, Metric, TreeId};
use crate::storage::keys::{self, TreeKey};
use crate::storage::test_support::{RecordingWriteTxn, TopologyFixture, pk};
use crate::storage::values::{IndexLifecycle, StoredHeader};
use bytes::Bytes;

/// Opens a recording write transaction over `topo` with key recording on.
fn proof_write<'m>(
    manifest: &'m IndexManifest,
    topo: &TopologyFixture<'_>,
) -> WriteLogicalTxn<'m, RecordingWriteTxn> {
    WriteLogicalTxn::for_index(
        RecordingWriteTxn::new(topo.read().with_key_recording()),
        manifest,
        crate::storage::test_support::limits(),
        crate::storage::test_support::budget(),
    )
}

fn manifest() -> IndexManifest {
    IndexManifest::new(
        IndexLifecycle::Active,
        LogicalIndexId::new(1).unwrap(),
        IndexConfig::new(2, Metric::L2).unwrap(),
        [0; 32],
    )
    .unwrap()
}

/// Seeds level-3 root pk(1) over level-2 pk(2) and pk(3), whose Child
/// Entries name pk(4) and pk(5) respectively.
fn fixture(manifest: &IndexManifest) -> TopologyFixture<'_> {
    let mut topo = TopologyFixture::new(manifest, TreeId::INITIAL);
    topo.index_manifest()
        .tree(&TreeKey::encode(&[], &[]).unwrap(), pk(1));
    for (key, level, count, parent_hint) in [
        (1, 3, 2, None),
        (2, 2, 1, Some(pk(1))),
        (3, 2, 1, Some(pk(1))),
    ] {
        topo.header(
            pk(key),
            PartitionHeader::new(level, count, 7, parent_hint, PartitionTransition::Ready).unwrap(),
        );
    }
    for (parent, child) in [(1, 2), (1, 3), (2, 4), (3, 5)] {
        topo.child(pk(parent), pk(child), &ChildEntry::new(vec![1.0, 0.0]));
    }
    topo
}

/// A Ready leaf Header with `count` entries under advisory `parent_hint`.
fn leaf(count: u32, parent_hint: PartitionKey) -> PartitionHeader {
    PartitionHeader::new(1, count, 1, Some(parent_hint), PartitionTransition::Ready).unwrap()
}

#[tokio::test]
async fn ready_witness_check_short_circuits_on_own_parent_and_falls_back_when_needed() {
    let manifest = manifest();
    let index = manifest.logical_index_id();
    let tree_id = TreeId::INITIAL;
    // Add leaf children under pk(2): pk(4) (source, Ready) and pk(6) (Ready sibling),
    // and under pk(3): pk(5) (Ready) and pk(7) (Ready).
    let mut topo = fixture(&manifest);
    topo.child(pk(2), pk(6), &ChildEntry::new(vec![0.0, 1.0]))
        .child(pk(3), pk(7), &ChildEntry::new(vec![0.5, 0.5]));
    for (partition, parent_hint) in [(4, pk(2)), (5, pk(3)), (6, pk(2)), (7, pk(3))] {
        topo.header(pk(partition), leaf(1, parent_hint));
    }
    let leaf4_header = leaf(1, pk(2));

    // Fast path: pk(4)'s advisory parent_hint (pk(2)) hits in O(1) and has Ready
    // sibling pk(6) -> returns and protects it without scanning root or sibling
    // parent pk(3).
    let mut write = proof_write(&manifest, &topo);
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
    assert!(locked.contains(&Bytes::from(keys::header_key(index, tree_id, pk(6)))));
    let root_prefix = keys::child_entry_range(index, tree_id, pk(1))
        .start()
        .to_vec();
    let sibling_parent_prefix = keys::child_entry_range(index, tree_id, pk(3))
        .start()
        .to_vec();
    let read_mock = raw_write.read;
    assert_eq!(read_mock.scan_count_with_prefix(&root_prefix), 0);
    assert_eq!(read_mock.scan_count_with_prefix(&sibling_parent_prefix), 0);

    // Fallback path: mark pk(6) DrainingSplit so pk(2) has 0 Ready siblings -> falls
    // back to pk(3) and finds Ready peer pk(5).
    topo.header(
        pk(6),
        PartitionHeader::new(
            1,
            1,
            1,
            Some(pk(2)),
            PartitionTransition::DrainingSplit {
                left: pk(20),
                right: pk(21),
            },
        )
        .unwrap(),
    );
    let mut write = proof_write(&manifest, &topo);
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
    for peer in [pk(5), pk(7)] {
        topo.header(
            peer,
            PartitionHeader::new(
                1,
                1,
                1,
                Some(pk(3)),
                PartitionTransition::ReceivingSplit { source: pk(6) },
            )
            .unwrap(),
        );
    }
    let mut write = proof_write(&manifest, &topo);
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
    let manifest = manifest();
    let tree_id = TreeId::INITIAL;
    let topo = fixture(&manifest);

    // Fresh hint: pk(4) points directly to pk(2) -> O(1) batch_get_for_update and no scans.
    let mut write = proof_write(&manifest, &topo);
    let (parent, parent_hdr, _) =
        resolve_and_lock_parent(&mut write, tree_id, pk(4), leaf(1, pk(2)), &[])
            .await
            .unwrap();
    assert_eq!(parent, pk(2));
    assert_eq!(parent_hdr.level(), 2);
    let raw_write = write.into_raw();
    assert_eq!(raw_write.protected.len(), 2);
    assert_eq!(raw_write.read.scans, 0);

    // Stale hint pointing to retired/absent parent pk(99) -> falls back to root walk and finds pk(2).
    let mut write = proof_write(&manifest, &topo);
    let (parent, parent_hdr, _) =
        resolve_and_lock_parent(&mut write, tree_id, pk(4), leaf(1, pk(99)), &[])
            .await
            .unwrap();
    assert_eq!(parent, pk(2));
    assert_eq!(parent_hdr.level(), 2);
    assert!(write.into_raw().read.scans > 0);

    // Stale hint pointing to promoted root pk(1) (level 3 != 2, ChildEntry moved out) -> falls back cleanly.
    let mut write = proof_write(&manifest, &topo);
    let (parent, parent_hdr, _) =
        resolve_and_lock_parent(&mut write, tree_id, pk(4), leaf(1, pk(1)), &[])
            .await
            .unwrap();
    assert_eq!(parent, pk(2));
    assert_eq!(parent_hdr.level(), 2);
}

#[tokio::test]
async fn stale_hint_resolves_through_candidates_in_one_batch_without_a_level_walk() {
    let manifest = manifest();
    let tree_id = TreeId::INITIAL;
    let topo = fixture(&manifest);
    let stale = leaf(1, pk(99));

    // The stale hint and both candidates are probed together; the second
    // candidate holds the edge, so no scan runs.
    let mut write = proof_write(&manifest, &topo);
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
    let mut write = proof_write(&manifest, &topo);
    let (parent, _, _) = resolve_and_lock_parent(&mut write, tree_id, pk(4), stale, &[pk(3)])
        .await
        .unwrap();
    assert_eq!(parent, pk(2));
    assert!(write.into_raw().read.scans > 0);

    // No live edge anywhere is Corruption.
    let mut write = proof_write(&manifest, &topo);
    let error = resolve_and_lock_parent(&mut write, tree_id, pk(77), stale, &[pk(3)])
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Corruption);
}

#[tokio::test]
async fn level_walk_fallback_probes_parents_in_large_batches_and_stops_at_the_first_edge() {
    let manifest = manifest();
    let tree_id = TreeId::INITIAL;
    const PARENTS: u64 = 1_100;
    let parent = |i: u64| pk(1_000 + i);
    let topo_with_edge_under = |owner: u64| {
        let mut topo = TopologyFixture::new(&manifest, tree_id);
        topo.tree(&TreeKey::encode(&[], &[]).unwrap(), pk(1))
            .header(
                pk(1),
                PartitionHeader::new(3, PARENTS as u32, 1, None, PartitionTransition::Ready)
                    .unwrap(),
            )
            .child(parent(owner), pk(5), &ChildEntry::new(vec![0.0, 0.0]));
        for i in 0..PARENTS {
            topo.child(pk(1), parent(i), &ChildEntry::new(vec![i as f32, 0.0]))
                .header(
                    parent(i),
                    PartitionHeader::new(2, 1, 1, Some(pk(1)), PartitionTransition::Ready).unwrap(),
                );
        }
        topo
    };
    let stale = leaf(1, pk(99));
    let full_probe = 2 * super::PARENT_PROBE_BATCH;
    for (owner, probe_batches) in [(5, 1), (PARENTS - 1, 3)] {
        let mut write = proof_write(&manifest, &topo_with_edge_under(owner));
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

    let manifest = manifest();
    let tree_id = TreeId::INITIAL;
    let mut topo = TopologyFixture::new(&manifest, tree_id);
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
            topo.child(body, child, &ChildEntry::new(centroid));
            expected.insert(child, 0_usize);
        }
    }
    let mut read = topo.read_txn();
    let mut found = Vec::new();
    super::scan_child_keys_raw(&mut read, &manifest, tree_id, 2, &bodies, &mut found)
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
    let manifest = manifest();
    let index = manifest.logical_index_id();
    let tree_id = TreeId::INITIAL;
    let mut topo = fixture(&manifest);
    topo.header(
        pk(2),
        PartitionHeader::new(2, 2, 1, Some(pk(1)), PartitionTransition::Ready).unwrap(),
    )
    .child(pk(2), pk(6), &ChildEntry::new(vec![1.0, 2.0]));
    for (partition, parent, count) in [(pk(4), pk(2), 1), (pk(6), pk(2), 10), (pk(5), pk(3), 3)] {
        topo.header(partition, leaf(count, parent));
    }

    let parent3_prefix = keys::child_entry_range(index, tree_id, pk(3))
        .start()
        .to_vec();

    // Short-circuits on pk(6) under pk(2) without scanning pk(3).
    let mut read = topo.read_txn();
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
    let manifest = manifest();
    let index = manifest.logical_index_id();
    let tree_id = TreeId::INITIAL;

    // Illegal root states (`ReceivingSplit`, `DrainingSplit`) fail closed as Corruption.
    for transition in [
        PartitionTransition::ReceivingSplit { source: pk(2) },
        PartitionTransition::DrainingSplit {
            left: pk(10),
            right: pk(11),
        },
    ] {
        let mut topo = fixture(&manifest);
        topo.header(
            pk(1),
            PartitionHeader::new(3, 2, 7, None, transition).unwrap(),
        );
        let mut read = topo.read_txn();
        assert_eq!(
            level_bodies(&mut read, &manifest, tree_id, 2)
                .await
                .unwrap_err()
                .kind(),
            crate::api::ErrorKind::Corruption,
        );
    }

    // Truncated or trailing-byte ChildEntry bytes during raw scan -> Corruption.
    let valid_child_val = ChildEntry::new(vec![1.0, 0.0]).encode(&manifest).unwrap();
    let mut truncated = valid_child_val.clone();
    truncated.pop();
    let mut trailing = valid_child_val;
    trailing.push(0);

    for bad_value in [truncated, trailing] {
        let mut topo = fixture(&manifest);
        topo.insert(
            keys::child_entry_key(index, tree_id, pk(1), pk(2)),
            bad_value,
        );
        let mut read = topo.read_txn();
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
    let manifest = manifest();
    let tree_id = TreeId::INITIAL;
    let left_c = PartitionCentroid::new(&[2.0, 3.0]).unwrap();
    let right_c = PartitionCentroid::new(&[8.0, 9.0]).unwrap();
    let left_edge = ChildEntry::from_centroid(left_c.clone());
    let right_edge = ChildEntry::from_centroid(right_c.clone());
    let source = |parent_hint| {
        PartitionHeader::new(
            1,
            1,
            1,
            Some(parent_hint),
            PartitionTransition::DrainingSplit {
                left: pk(10),
                right: pk(11),
            },
        )
        .unwrap()
    };

    // Case 1: Fresh `parent_hint = pk(2)` holds both target ChildEntries -> O(1) point reads, 0 scans.
    let mut fresh = fixture(&manifest);
    fresh
        .child(pk(2), pk(10), &left_edge)
        .child(pk(2), pk(11), &right_edge);
    let mut read = fresh.read_txn();
    let centroids =
        read_split_target_centroids(&mut read, &manifest, tree_id, source(pk(2)), pk(10), pk(11))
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
    let mut stale = fixture(&manifest);
    stale
        .child(pk(2), pk(10), &left_edge)
        .child(pk(3), pk(11), &right_edge);
    let mut read = stale.read_txn();
    let centroids = read_split_target_centroids(
        &mut read,
        &manifest,
        tree_id,
        source(pk(99)),
        pk(10),
        pk(11),
    )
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
    let bytes = raw_write
        .value(&keys::header_key(
            manifest.logical_index_id(),
            tree_id,
            partition,
        ))
        .expect("Header persisted");
    StoredHeader::decode_for_partition(partition, bytes).unwrap()
}

#[tokio::test]
async fn split_exposure_refreshes_a_stale_source_hint() {
    use crate::storage::topology::{ExposeOutcome, ReservedSplitKeys, SplitStart, split_or_expose};
    use crate::storage::values::{LeafCenterValue, PartitionCentroid};

    let manifest = manifest();
    let tree_id = TreeId::INITIAL;
    // pk(4) lives under pk(2) but its hint names a retired parent.
    let over_max = manifest.config().max_leaf_partition_entries() + 1;
    let mut topo = fixture(&manifest);
    topo.child(pk(2), pk(6), &ChildEntry::new(vec![0.0, 1.0]))
        .header(pk(6), leaf(100, pk(2)))
        .header(pk(4), leaf(over_max, pk(99)));

    // Split exposure of an over-maximum leaf.
    let mut write = proof_write(&manifest, &topo);
    let left = PartitionCentroid::new(&[0.0, 0.0]).unwrap();
    let right = PartitionCentroid::new(&[1.0, 0.0]).unwrap();
    let left_lc = LeafCenterValue::quantize(&[0.0, 0.0]).unwrap();
    let right_lc = LeafCenterValue::quantize(&[1.0, 0.0]).unwrap();
    let exposed = split_or_expose(
        &mut write,
        tree_id,
        pk(4),
        ReservedSplitKeys::non_root(pk(40), pk(41)),
        [&left, &right],
        None,
        Some([&left_lc, &right_lc]),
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
}
