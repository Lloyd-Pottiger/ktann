/// Asserts a centroid code dequantizes to `expected` within `f32` rounding.
fn assert_close(code: crate::search::rabitq::CodeRef<'_>, expected: &[f32]) {
    assert_eq!(code.dimension, expected.len());
    for (i, &e) in expected.iter().enumerate() {
        let got = code.component(i);
        assert!(
            (got - f64::from(e)).abs() <= 1e-6 * f64::from(e).abs().max(1.0),
            "{got} != {e}"
        );
    }
}

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use metrics_util::debugging::DebuggingRecorder;

use crate::api::{
    DataType, Error, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
    PartitionKey, Result, TreeId, Value,
};
use crate::observe::test_support::{counter_sum, snapshot_counters};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{ReadOps, ScanLimits, ScanPage};
use crate::storage::digest::MultisetDigest;
use crate::storage::keys::{self, KeyRange};
use crate::storage::test_support::{MockReadTxn, TestRng, id, pk, test_manifest, tid};
use crate::storage::values::{
    ChildDelta, ChildEntry, IndexManifest, LeafCenterValue, LeafEntry, PartitionCentroid,
    PartitionHeader, PartitionTransition, child_entry_digest,
};

use super::super::rabitq::{LeafCenter, ValidatedRaBitQ};
use super::{
    BODY_SCAN_LIMITS, BodyRequest, BodyScan, BodyWave, CachedInternal, CachedRecord,
    CachedRecordInstall, InternalBody, InternalBodyBuilder, LeafBody, LoadedBody,
    MIN_LEG_PAGE_BYTES, NUM_SHARDS, PartitionCache, RecordIdKey, internal_entry_bytes,
    leaf_entry_bytes, load_bodies_lockstep, record_entry_bytes, take_wave_peaks,
};

fn index() -> LogicalIndexId {
    id(7)
}

/// Looks up one leaf body through the production batch path.
fn lookup_leaf(cache: &PartitionCache, partition: u64, epoch: u64) -> Option<Arc<LeafBody>> {
    cache
        .lookup_leaf_batch(1, |_| (index(), tree_id(), pk(partition), epoch))
        .pop()
        .flatten()
}

/// Looks up one internal body through the production batch path.
fn lookup_internal(cache: &PartitionCache, partition: u64, epoch: u64) -> Option<CachedInternal> {
    cache
        .lookup_internal_batch(1, |_| (index(), tree_id(), pk(partition), epoch))
        .pop()
        .flatten()
}

fn manifest() -> IndexManifest {
    test_manifest(
        7,
        IndexConfig::new(1, Metric::L2).expect("valid config"),
        [7; 32],
    )
}

fn tree_id() -> TreeId {
    TreeId::INITIAL
}

fn leaf_entry() -> LeafEntry {
    LeafEntry::new(
        Vec::new(),
        ValidatedRaBitQ::encode_origin(&[1.0])
            .map(ValidatedRaBitQ::into_bytes)
            .expect("valid vector"),
    )
}

fn child_entry() -> ChildEntry {
    ChildEntry::new(vec![1.0])
}

fn test_leaf_body(ids: &[&[u8]]) -> Arc<LeafBody> {
    let entries: Vec<(Bytes, LeafEntry)> = ids
        .iter()
        .map(|id| (Bytes::copy_from_slice(id), leaf_entry()))
        .collect();
    Arc::new(LeafBody::from_test_entries(
        LeafCenter::origin(1).unwrap(),
        &[],
        entries,
    ))
}

fn test_internal_body(children: &[u64]) -> Arc<InternalBody> {
    let entries: Vec<(PartitionKey, ChildEntry)> = children
        .iter()
        .map(|child| (pk(*child), child_entry()))
        .collect();
    Arc::new(InternalBody::try_from_child_entries(&entries, 1, &|| Ok(())).unwrap())
}

fn leaf_ids_of(leaf: &LeafBody) -> Vec<Bytes> {
    (0..leaf.len())
        .map(|row| Bytes::copy_from_slice(leaf.record_id(row)))
        .collect()
}

fn leaf_ids(body: &LoadedBody) -> Vec<Bytes> {
    match body {
        LoadedBody::Leaf(leaf) => leaf_ids_of(leaf),
        LoadedBody::Internal { .. } => panic!("expected a leaf body"),
    }
}

fn record_install(
    tree: TreeId,
    partition: u64,
    id: &[u8],
    epoch: u64,
    vector: &Arc<[u8]>,
) -> CachedRecordInstall {
    CachedRecordInstall {
        index: index(),
        tree_id: tree,
        partition: pk(partition),
        record_id: RecordIdKey::from_slice(id),
        epoch,
        record: CachedRecord::new(Arc::clone(vector), 0.0),
    }
}

fn leaf_scans(manifest: &IndexManifest, counts: &[u32], epoch: u64) -> Vec<BodyScan> {
    let tree = tree_id();
    counts
        .iter()
        .enumerate()
        .map(|(i, &count)| {
            let part = i as u64 + 1;
            let parent_hint = (part != 1).then_some(pk(1));
            let header =
                PartitionHeader::new(1, count, epoch, parent_hint, PartitionTransition::Ready)
                    .expect("header");
            let req = BodyRequest {
                tree_id: tree,
                partition: pk(part),
                header: &header,
            };
            BodyScan::new(manifest, &req, None).expect("scan")
        })
        .collect()
}

#[test]
fn expanded_leaf_body_does_not_retain_the_packed_wire_buffer_and_packs_ids() {
    let packed = ValidatedRaBitQ::encode_origin(&[1.0; 768])
        .map(ValidatedRaBitQ::into_bytes)
        .expect("valid code");
    let mut wire = vec![b'i', b'd'];
    wire.extend_from_slice(&packed);
    let wire = Bytes::from(wire);
    let entry = (wire.slice(..2), LeafEntry::new(Vec::new(), wire.slice(2..)));
    assert!(!wire.is_unique());
    let leaf = LeafBody::from_test_entries(LeafCenter::origin(768).unwrap(), &[], vec![entry]);
    assert!(
        wire.is_unique(),
        "compact LeafBody must not retain the packed wire buffer"
    );
    assert_eq!(leaf.len(), 1);
    assert_eq!(leaf.record_id(0), b"id");
    assert_eq!(leaf.codes().row(0).len(), 12);
    assert_eq!(leaf.columns().len(), 0);
    assert_eq!(leaf.columns().heap_bytes(), 0);
}

#[test]
fn leaf_body_stores_non_tree_key_columns_and_nulls() {
    let config = IndexConfig::new(2, Metric::L2)
        .expect("config")
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::String).expect("tenant"),
            FieldSchema::new("unindexed", DataType::I64)
                .expect("unindexed")
                .nullable(),
            FieldSchema::new("tag", DataType::String)
                .expect("tag")
                .nullable(),
        ])
        .expect("fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("tree keys");
    let m = test_manifest(7, config, [7; 32]);
    assert_eq!(m.leaf_field_schemas().len(), 2);

    let code = ValidatedRaBitQ::encode_origin(&[1.0, 2.0])
        .map(ValidatedRaBitQ::into_bytes)
        .expect("code");
    let e0 = (
        Bytes::from_static(b"r0"),
        LeafEntry::new(
            vec![Value::I64(42), Value::String("alpha".to_owned())],
            code.clone(),
        ),
    );
    let e1 = (
        Bytes::from_static(b"r1"),
        LeafEntry::new(vec![Value::Null, Value::Null], code),
    );

    let leaf = LeafBody::from_test_entries(
        LeafCenter::origin(2).unwrap(),
        m.leaf_field_schemas(),
        vec![e0, e1],
    );
    assert_eq!(leaf.len(), 2);
    assert_eq!(leaf.record_id(0), b"r0");
    assert_eq!(leaf.record_id(1), b"r1");
    assert_eq!(leaf.columns().len(), 2);
    assert!(!leaf.columns().column(0).is_null(0));
    assert!(leaf.columns().column(0).is_null(1));
    assert!(!leaf.columns().column(1).is_null(0));
    assert!(leaf.columns().column(1).is_null(1));
}

#[test]
fn internal_body_omits_dispersions_when_all_zero_and_merges_edits() {
    let zero = InternalBody::try_from_child_entries(
        &[
            (pk(10), child_entry()),
            (pk(20), child_entry()),
            (pk(30), child_entry()),
        ],
        1,
        &|| Ok(()),
    )
    .unwrap();
    assert!(!zero.has_dispersions());
    assert_eq!(zero.dispersion(0), 0.0);
    assert_eq!(
        zero.heap_bytes(),
        size_of::<InternalBody>()
            + 3 * (size_of::<PartitionKey>() + size_of::<f32>() + size_of::<u32>() + 1)
    );

    let shared = Arc::new(zero);
    let body = |entries: &[(u64, f32, f64)]| {
        let child_entries: Vec<_> = entries
            .iter()
            .map(|&(child, x, dispersion)| {
                let centroid =
                    PartitionCentroid::with_dispersion(&[x], dispersion).expect("centroid");
                (pk(child), ChildEntry::from_centroid(centroid))
            })
            .collect();
        InternalBody::try_from_child_entries(&child_entries, 1, &|| Ok(())).expect("body")
    };
    let empty = body(&[]);
    let unchanged = shared
        .apply_delta(&[], &empty, 3, shared.child_digest())
        .expect("unchanged");
    assert!(Arc::ptr_eq(&shared, &unchanged));

    let added = body(&[(25, 2.5, 0.25)]);
    let expected = body(&[(10, 1.0, 0.0), (25, 2.5, 0.25), (30, 1.0, 0.0)]);
    let edited = shared
        .apply_delta(&[pk(20)], &added, 3, expected.child_digest())
        .expect("edited");
    assert_eq!(*edited, expected);
    assert!(edited.has_dispersions());
    assert_eq!(edited.dispersion(0), 0.0);
    assert_eq!(edited.dispersion(1), 0.25);
    assert_eq!(edited.dispersion(2), 0.0);

    // Removing the sole nonzero dispersion collapses dispersions back to empty.
    let remaining = body(&[(10, 1.0, 0.0), (30, 1.0, 0.0)]);
    let collapsed = edited
        .apply_delta(&[pk(25)], &empty, 2, remaining.child_digest())
        .expect("collapsed");
    assert_eq!(*collapsed, remaining);
    assert!(!collapsed.has_dispersions());

    // Absent removals, colliding additions, and digest disagreement fail closed.
    for (removed, added, digest) in [
        (vec![pk(15)], &empty, remaining.child_digest()),
        (vec![], &body(&[(30, 3.0, 0.0)]), remaining.child_digest()),
        (vec![pk(25)], &empty, expected.child_digest()),
    ] {
        let error = edited.apply_delta(&removed, added, 2, digest).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }
}

#[test]
fn single_large_entry_exceeding_per_shard_share_is_cached() {
    // Capacity holds the large entry plus a few small entries, while
    // `large_bytes > capacity / NUM_SHARDS` proves there is no per-shard cap
    // even with N = 16 sharded Internal tier.
    let small = test_leaf_body(&[b"a"]);
    let large_children: Vec<u64> = (1..=512).collect();
    let large = test_internal_body(&large_children);
    let small_bytes = leaf_entry_bytes(&small);
    let large_bytes = internal_entry_bytes(&large);
    let capacity = large_bytes + 4 * small_bytes;
    assert!(large_bytes > capacity / (NUM_SHARDS as u64));

    let cache = PartitionCache::new(capacity);
    for p in 1..=64 {
        cache.install_leaf(index(), tree_id(), pk(p), 1, Arc::clone(&small));
    }
    cache.install_internal(index(), tree_id(), pk(9_999), 1, 2, Arc::clone(&large));

    assert!(lookup_internal(&cache, 9_999, 1).is_some());
    assert!(cache.total_bytes() <= capacity);
    cache.assert_invariants();
}

#[test]
fn batched_lookup_and_install_preserve_order_and_metrics() {
    let cache = PartitionCache::new(1 << 20);
    cache.install_leaf_batch([(index(), tree_id(), pk(1), 5, test_leaf_body(&[b"a"]))]);
    cache.install_internal_batch([(
        index(),
        tree_id(),
        pk(3),
        7,
        2,
        test_internal_body(&[10, 11]),
    )]);

    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let leaf_reqs = [
        (index(), tree_id(), pk(1), 5), // hit
        (index(), tree_id(), pk(1), 6), // stale leaf miss: never returned
        (index(), tree_id(), pk(2), 1), // miss
    ];
    let int_reqs = [
        (index(), tree_id(), pk(3), 7), // internal hit
        (index(), tree_id(), pk(3), 8), // stale internal miss: returned for catch-up
        (index(), tree_id(), pk(3), 6), // historical snapshot: newer entry is a miss
    ];
    let (leaf_res, int_res) = metrics::with_local_recorder(&recorder, || {
        (
            cache.lookup_leaf_batch(leaf_reqs.len(), |i| leaf_reqs[i]),
            cache.lookup_internal_batch(int_reqs.len(), |i| int_reqs[i]),
        )
    });
    assert_eq!(
        leaf_res.iter().map(Option::is_some).collect::<Vec<_>>(),
        [true, false, false]
    );
    assert_eq!(
        int_res
            .iter()
            .map(|c| c.as_ref().map(|v| v.epoch))
            .collect::<Vec<_>>(),
        [Some(7), Some(7), None]
    );
    assert_eq!(cache.len(), 2);
    cache.assert_invariants();

    let counters = snapshot_counters(&snapshotter);
    assert_eq!(counter_sum(&counters, "ktann.cache.lookup", &[]), 6);
    assert_eq!(
        counter_sum(&counters, "ktann.cache.lookup", &[("result", "stale_miss")]),
        2
    );
}

#[test]
fn epoch_validation_kind_isolation_and_zero_capacity() {
    let cache = PartitionCache::new(1 << 20);

    // Equal epoch hits.
    cache.install_leaf(index(), tree_id(), pk(1), 5, test_leaf_body(&[b"a"]));
    let hit = lookup_leaf(&cache, 1, 5).expect("equal epoch hit");
    assert_eq!(leaf_ids_of(&hit), vec![Bytes::from_static(b"a")]);

    cache.install_leaf(index(), tid(42), pk(4), 9, test_leaf_body(&[b"t"]));
    assert!(cache.lookup_leaf_batch(1, |_| (index(), tid(42), pk(4), 9))[0].is_some());
    assert!(cache.lookup_leaf_batch(1, |_| (index(), tid(42), pk(4), 8))[0].is_none());
    assert!(cache.lookup_leaf_batch(1, |_| (index(), tid(42), pk(4), 10))[0].is_none());

    // Newer requested epoch reports stale_miss without evicting historical reader.
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        assert!(lookup_leaf(&cache, 1, 6).is_none());
    });
    assert_eq!(
        counter_sum(
            &snapshot_counters(&snapshotter),
            "ktann.cache.lookup",
            &[("result", "stale_miss")]
        ),
        1
    );
    assert!(lookup_leaf(&cache, 1, 5).is_some());

    // Installing epoch 6 replaces epoch 5; historical lookups miss without
    // evicting epoch 6, and older installs never downgrade epoch 6.
    cache.install_leaf(index(), tree_id(), pk(1), 6, test_leaf_body(&[b"new"]));
    assert!(lookup_leaf(&cache, 1, 5).is_none());
    cache.install_leaf(index(), tree_id(), pk(1), 5, test_leaf_body(&[b"old"]));
    assert_eq!(
        leaf_ids_of(&lookup_leaf(&cache, 1, 6).expect("epoch 6 stays")),
        vec![Bytes::from_static(b"new")]
    );
    // Racing equal-epoch install may replace cleanly.
    cache.install_leaf(index(), tree_id(), pk(1), 6, test_leaf_body(&[b"other"]));
    assert_eq!(
        leaf_ids_of(&lookup_leaf(&cache, 1, 6).expect("equal replace")),
        vec![Bytes::from_static(b"other")]
    );

    // Leaf and Internal entries on the same PartitionKey stay isolated.
    cache.install_internal(index(), tree_id(), pk(1), 6, 2, test_internal_body(&[2, 3]));
    assert!(lookup_leaf(&cache, 1, 6).is_some());
    assert!(lookup_internal(&cache, 1, 6).is_some());
    cache.assert_invariants();

    // Zero capacity disables caching completely.
    let disabled = PartitionCache::new(0);
    disabled.install_leaf(index(), tree_id(), pk(1), 1, test_leaf_body(&[]));
    assert!(lookup_leaf(&disabled, 1, 1).is_none());
    assert_eq!(disabled.len(), 0);
}

#[test]
fn total_bytes_and_intrusive_links_stay_valid_under_churn() {
    let cache = PartitionCache::new(4_096);
    let mut rng = TestRng::new(0x2545_F491);
    for round in 0..200_u64 {
        let partition = u64::from(rng.next_u32() % 64 + 1);
        let epoch = round + 1;
        let id = [(rng.next_u32() % 26) as u8 + b'a'];
        cache.install_leaf(
            index(),
            tree_id(),
            pk(partition),
            epoch,
            test_leaf_body(&[&id]),
        );
        assert!(cache.total_bytes() <= cache.capacity_bytes());
        cache.assert_invariants();
        let query_epoch = u64::from(rng.next_u32()) % (epoch + 1);
        let _ = lookup_leaf(&cache, partition, query_epoch);
    }
}

#[test]
fn concurrent_fills_never_serve_a_stale_epoch() {
    let cache = Arc::new(PartitionCache::new(1 << 16));
    let mut handles = Vec::new();
    for thread in 0..8_u32 {
        let cache = Arc::clone(&cache);
        handles.push(std::thread::spawn(move || {
            let mut state = 0x9E37_79B9_u32.wrapping_mul(thread + 1) | 1;
            for _ in 0..5_000 {
                // xorshift32: deterministic per thread, replayable.
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let partition = u64::from(state % 4 + 1);
                let epoch = u64::from(state % 8 + 1);
                if state.is_multiple_of(2) {
                    if let Some(hit) = lookup_leaf(&cache, partition, epoch) {
                        assert_eq!(hit.record_id(0), &epoch.to_be_bytes());
                    }
                } else {
                    let tag = epoch.to_be_bytes();
                    cache.install_leaf(
                        index(),
                        tree_id(),
                        pk(partition),
                        epoch,
                        test_leaf_body(&[&tag]),
                    );
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("cache thread did not panic");
    }
    cache.assert_invariants();
    for partition in 1..=4_u64 {
        for epoch in 1..=8_u64 {
            if let Some(hit) = lookup_leaf(&cache, partition, epoch) {
                assert_eq!(hit.record_id(0), &epoch.to_be_bytes());
            }
        }
    }
}

/// A cache fixture mock: body loads point-read and scan but never batch.
fn mock_txn(data: BTreeMap<Vec<u8>, Vec<u8>>) -> MockReadTxn {
    MockReadTxn::new(data).with_failing_batch_gets()
}

/// Encoded rows of one partition's complete view (`Header` and, for a
/// leaf, `LeafCounter`).
fn header_items(
    _manifest: &IndexManifest,
    partition: u64,
    level: u32,
    entry_count: u32,
    epoch: u64,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    let parent_hint = (partition != 1).then_some(pk(1));
    let header = PartitionHeader::new(
        level,
        entry_count,
        epoch,
        parent_hint,
        PartitionTransition::Ready,
    )
    .expect("valid header");
    crate::storage::topology::header_entries(index(), tree_id(), pk(partition), header)
        .into_iter()
        .map(|(key, value)| (key.to_vec(), value.to_vec()))
        .collect()
}

/// The origin `LeafCenter` every fixture leaf body starts with.
fn center_item(manifest: &IndexManifest, partition: u64) -> (Vec<u8>, Vec<u8>) {
    let center = LeafCenter::origin(manifest.config().dimension()).expect("origin");
    (
        keys::leaf_center_key(index(), tree_id(), pk(partition)),
        LeafCenterValue::new(center)
            .encode(manifest)
            .expect("encode center"),
    )
}

fn leaf_item(manifest: &IndexManifest, partition: u64, id: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let key = keys::leaf_entry_key(
        index(),
        tree_id(),
        pk(partition),
        &Bytes::copy_from_slice(id),
    )
    .expect("valid leaf entry key");
    (key, leaf_entry().encode(manifest).expect("encode leaf"))
}

fn child_item(manifest: &IndexManifest, partition: u64, child: u64) -> (Vec<u8>, Vec<u8>) {
    let key = keys::child_entry_key(index(), tree_id(), pk(partition), pk(child));
    (key, child_entry().encode(manifest).expect("encode child"))
}

fn leaf_data(manifest: &IndexManifest, ids: &[&[u8]], epoch: u64) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut data = BTreeMap::new();
    data.extend(header_items(manifest, 1, 1, ids.len() as u32, epoch));
    let (key, value) = center_item(manifest, 1);
    data.insert(key, value);
    for id in ids {
        let (key, value) = leaf_item(manifest, 1, id);
        data.insert(key, value);
    }
    data
}

async fn load(
    cache: &PartitionCache,
    manifest: &IndexManifest,
    mock: MockReadTxn,
    partition: u64,
) -> Result<(LoadedBody, MockReadTxn)> {
    let mut txn = ReadLogicalTxn::for_index(mock, manifest);
    let tree = tree_id();
    // Two point reads (the mock fails batch reads so body loading is
    // proven scan-only).
    let [header_key, counter_key] =
        crate::storage::topology::header_keys(manifest.logical_index_id(), tree, pk(partition));
    let header = crate::storage::topology::compose_header(
        pk(partition),
        txn.get_raw(header_key).await?,
        txn.get_raw(counter_key).await?,
    )?
    .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let hit_or_stale = if header.level() == 1 {
        lookup_leaf(cache, partition, header.cache_epoch())
            .map(LoadedBody::Leaf)
            .ok_or(None)
    } else {
        match lookup_internal(cache, partition, header.cache_epoch()) {
            Some(hit) if hit.epoch == header.cache_epoch() => Ok(LoadedBody::Internal {
                level: hit.level,
                body: hit.body,
            }),
            stale => Err(stale),
        }
    };
    let body = match hit_or_stale {
        Ok(hit) => hit,
        Err(stale) => {
            let scan = BodyScan::new(
                manifest,
                &BodyRequest {
                    tree_id: tree,
                    partition: pk(partition),
                    header: &header,
                },
                stale,
            )?;
            load_bodies_lockstep(
                &mut txn,
                manifest,
                vec![scan],
                Some(cache),
                BODY_SCAN_LIMITS,
                &|| Ok(()),
            )
            .await?
            .pop()
            .ok_or_else(|| Error::new(ErrorKind::Backend))?
        }
    };
    Ok((body, txn.into_raw()))
}

/// Small pages that split the 600-entry fixture leaves, so pagination
/// tests stay independent of the production page size.
const PAGED_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 256,
    byte_limit: 1_024 * 1024,
};

/// Cancellation after a decoded page must not publish a partial cache body.
#[tokio::test]
async fn cancellation_between_body_pages_leaves_cache_empty() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let manifest = manifest();
    let cache = PartitionCache::new(1 << 20);
    let data = std::iter::once(center_item(&manifest, 1))
        .chain((0_u32..600).map(|id| leaf_item(&manifest, 1, &id.to_be_bytes())))
        .collect();
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
    let header = PartitionHeader::new(1, 600, 11, None, PartitionTransition::Ready).unwrap();
    let checks = AtomicUsize::new(0);
    let check = || {
        if checks.fetch_add(1, Ordering::Relaxed) >= 1 {
            Err(Error::new(ErrorKind::Cancelled))
        } else {
            Ok(())
        }
    };
    let tree = tree_id();
    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: pk(1),
            header: &header,
        },
        None,
    )
    .expect("scan");
    let error = load_bodies_lockstep(
        &mut txn,
        &manifest,
        vec![scan],
        Some(&cache),
        PAGED_SCAN_LIMITS,
        &check,
    )
    .await
    .err()
    .unwrap();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    assert_eq!(txn.into_raw().scans, 1, "stop before the continuation read");
    assert_eq!(cache.len(), 0);
}

#[tokio::test]
async fn body_load_caches_reloads_on_epoch_bump_and_handles_empty_or_oversized() {
    let manifest = manifest();
    let cache = PartitionCache::new(1 << 20);
    let mock = mock_txn(leaf_data(&manifest, &[b"a", b"b"], 11));

    // Miss scans once and caches; equal-epoch hit skips scan.
    let (first, mock) = load(&cache, &manifest, mock, 1).await.expect("load");
    assert_eq!(mock.gets, 2);
    assert_eq!(mock.scans, 1);
    assert_eq!(
        leaf_ids(&first),
        vec![Bytes::from_static(b"a"), Bytes::from_static(b"b")]
    );
    let (second, mut mock) = load(&cache, &manifest, mock, 1).await.expect("hit");
    assert_eq!(mock.gets, 4);
    assert_eq!(mock.scans, 1);
    let (LoadedBody::Leaf(first_leaf), LoadedBody::Leaf(second_leaf)) = (&first, &second) else {
        panic!("expected leaf bodies");
    };
    assert!(Arc::ptr_eq(first_leaf, second_leaf));

    // Epoch bump forces reload and replaces stale entry.
    mock.data = leaf_data(&manifest, &[b"c"], 12);
    let (reloaded, mock) = load(&cache, &manifest, mock, 1).await.expect("reload");
    assert_eq!(mock.scans, 2);
    assert_eq!(leaf_ids(&reloaded), vec![Bytes::from_static(b"c")]);
    assert!(lookup_leaf(&cache, 1, 11).is_none());
    assert!(lookup_leaf(&cache, 1, 12).is_some());
    assert_eq!(cache.len(), 1);

    // Empty body caches normally.
    let empty_cache = PartitionCache::new(1 << 20);
    let (empty_first, mock) = load(
        &empty_cache,
        &manifest,
        mock_txn(leaf_data(&manifest, &[], 3)),
        1,
    )
    .await
    .expect("empty");
    assert!(leaf_ids(&empty_first).is_empty());
    let (empty_second, mock) = load(&empty_cache, &manifest, mock, 1).await.expect("hit");
    assert_eq!(mock.scans, 1);
    let (LoadedBody::Leaf(empty_a), LoadedBody::Leaf(empty_b)) = (&empty_first, &empty_second)
    else {
        panic!("expected leaf bodies");
    };
    assert!(Arc::ptr_eq(empty_a, empty_b));

    // Oversized body is served without caching and re-scans on the next load.
    let tiny = PartitionCache::new(1);
    let (served, mock) = load(
        &tiny,
        &manifest,
        mock_txn(leaf_data(&manifest, &[b"a"], 11)),
        1,
    )
    .await
    .expect("oversized served");
    assert_eq!(leaf_ids(&served), vec![Bytes::from_static(b"a")]);
    assert_eq!(tiny.len(), 0);
    let (_, mock) = load(&tiny, &manifest, mock, 1).await.expect("re-scan");
    assert_eq!(mock.scans, 2);
}

#[tokio::test]
async fn internal_bodies_decode_soa_child_entries_and_preserve_dispersion() {
    let manifest = manifest();
    let cache = PartitionCache::new(1 << 20);
    let mut data = BTreeMap::new();
    let mut entries = Vec::new();
    for (child, disp) in [(2, 0.0), (3, 0.375)] {
        let entry = ChildEntry::from_centroid(
            PartitionCentroid::with_dispersion(&[child as f32], disp).expect("valid"),
        );
        let k = keys::child_entry_key(index(), tree_id(), pk(1), pk(child));
        let v = entry.encode(&manifest).expect("encode child");
        data.insert(k, v);
        entries.push((pk(child), entry));
    }
    let expected_body = InternalBody::try_from_child_entries(&entries, 1, &|| Ok(())).unwrap();
    let header = PartitionHeader::new_internal(
        2,
        2,
        7,
        None,
        PartitionTransition::Ready,
        expected_body.child_digest(),
    )
    .unwrap();
    data.extend(
        crate::storage::topology::header_entries(index(), tree_id(), pk(1), header)
            .into_iter()
            .map(|(key, value)| (key.to_vec(), value.to_vec())),
    );

    let (body, _) = load(&cache, &manifest, mock_txn(data), 1)
        .await
        .expect("load");
    match &body {
        LoadedBody::Internal { body: entries, .. } => {
            let children: Vec<u64> = entries.keys().iter().map(|key| key.get()).collect();
            assert_eq!(children, vec![2, 3]);
            assert_close(entries.centroid(0), &[2.0]);
            assert_close(entries.centroid(1), &[3.0]);
            assert_eq!(entries.dispersion(0), 0.0);
            assert_eq!(entries.dispersion(1), 0.375);
        }
        LoadedBody::Leaf(_) => {
            panic!("expected an internal body")
        }
    }
}

#[tokio::test]
async fn raw_body_scan_rejects_malformed_keys_and_truncated_values() {
    let manifest = manifest();
    let cache = PartitionCache::new(1 << 20);
    let single_entry_cases = [
        // Leaf: empty terminal Record ID (exact prefix key) fails closed.
        (
            1_u64,
            1_u32,
            keys::leaf_entry_range(index(), tree_id(), pk(1))
                .start()
                .to_vec(),
            leaf_item(&manifest, 1, b"a").1,
        ),
        // Leaf: truncated value fails closed.
        {
            let (k, mut v) = leaf_item(&manifest, 1, b"a");
            v.pop();
            (1, 1, k, v)
        },
        // Internal: child key with trailing byte fails closed.
        {
            let (mut k, v) = child_item(&manifest, 2, 3);
            k.push(0x00);
            (2, 2, k, v)
        },
        // Internal: truncated child value fails closed.
        {
            let (k, mut v) = child_item(&manifest, 2, 3);
            v.pop();
            (2, 2, k, v)
        },
    ];

    for (partition, level, entry_key, entry_val) in single_entry_cases {
        let mut data = BTreeMap::new();
        data.extend(header_items(&manifest, partition, level, 1, 1));
        if level == 1 {
            let (ckey, cval) = center_item(&manifest, partition);
            data.insert(ckey, cval);
        }
        data.insert(entry_key, entry_val);
        let err = load(&cache, &manifest, mock_txn(data), partition)
            .await
            .err()
            .expect("malformed entry must fail closed");
        assert_eq!(err.kind(), ErrorKind::Corruption);
    }
    assert_eq!(cache.len(), 0);
}

#[tokio::test]
async fn corrupt_or_mismatched_body_fails_closed_and_is_never_cached() {
    let manifest = manifest();
    let cache = PartitionCache::new(1 << 20);

    // Missing header fails closed.
    let err = load(&cache, &manifest, mock_txn(BTreeMap::new()), 1)
        .await
        .err()
        .expect("missing header");
    assert_eq!(err.kind(), ErrorKind::Corruption);

    // Divergent Header count fails closed.
    let mut count_mismatch = BTreeMap::new();
    count_mismatch.extend(header_items(&manifest, 1, 1, 2, 11));
    let (ek, ev) = leaf_item(&manifest, 1, b"a");
    let (ck, cv) = center_item(&manifest, 1);
    count_mismatch.insert(ck, cv);
    count_mismatch.insert(ek.clone(), ev.clone());
    let err = load(&cache, &manifest, mock_txn(count_mismatch), 1)
        .await
        .err()
        .expect("count mismatch");
    assert_eq!(err.kind(), ErrorKind::Corruption);

    // Corrupt entry bytes fail closed without caching, and a repaired snapshot loads cleanly.
    let mut corrupt = leaf_data(&manifest, &[b"a"], 11);
    corrupt.insert(ek.clone(), vec![0xFF; 3]);
    let err = load(&cache, &manifest, mock_txn(corrupt.clone()), 1)
        .await
        .err()
        .expect("corrupt entry");
    assert_eq!(err.kind(), ErrorKind::Corruption);
    assert_eq!(cache.len(), 0);

    corrupt.insert(ek, ev);
    let (_, mock) = load(&cache, &manifest, mock_txn(corrupt), 1)
        .await
        .expect("repaired load");
    assert_eq!(mock.scans, 1);
    assert_eq!(cache.len(), 1);
}

#[tokio::test]
async fn lockstep_batch_coalesces_continuation_pages_and_caches_in_order() {
    let manifest = manifest();
    let cache = PartitionCache::new(1 << 20);
    let mut data = BTreeMap::new();
    for partition in 1..=3 {
        let (key, value) = center_item(&manifest, partition);
        data.insert(key, value);
    }
    let ids_a: Vec<_> = (0_u32..300).map(|id| id.to_be_bytes()).collect();
    let ids_b: Vec<_> = (300_u32..600).map(|id| id.to_be_bytes()).collect();
    for id in &ids_a {
        let (key, value) = leaf_item(&manifest, 1, id);
        data.insert(key, value);
    }
    for id in &ids_b {
        let (key, value) = leaf_item(&manifest, 2, id);
        data.insert(key, value);
    }
    let (key3, val3) = leaf_item(&manifest, 3, b"solo");
    data.insert(key3, val3);

    let scans = leaf_scans(&manifest, &[300, 300, 1], 11);
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
    let bodies = super::load_bodies_lockstep(
        &mut txn,
        &manifest,
        scans,
        Some(&cache),
        PAGED_SCAN_LIMITS,
        &|| Ok(()),
    )
    .await
    .expect("lockstep load");
    assert_eq!(bodies.len(), 3);
    assert_eq!(
        leaf_ids(&bodies[0]),
        ids_a
            .iter()
            .map(|id| Bytes::copy_from_slice(id))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        leaf_ids(&bodies[1]),
        ids_b
            .iter()
            .map(|id| Bytes::copy_from_slice(id))
            .collect::<Vec<_>>()
    );
    assert_eq!(leaf_ids(&bodies[2]), vec![Bytes::from_static(b"solo")]);
    assert_eq!(cache.len(), 3);
    let raw = txn.into_raw();
    assert_eq!(
        raw.batch_scan_sizes,
        vec![3, 2],
        "round 0 scans all 3 misses; round 1 locksteps the 2 multi-page continuations"
    );
    assert_eq!(raw.scans, 5);
}

#[tokio::test]
async fn lockstep_corruption_in_continuation_page_fails_closed_and_caches_nothing() {
    let manifest = manifest();
    let cache = PartitionCache::new(1 << 20);
    let mut data = BTreeMap::new();
    for id in 0_u32..257 {
        let (key, mut value) = leaf_item(&manifest, 1, &id.to_be_bytes());
        if id == 256 {
            value = vec![0xff];
        }
        data.insert(key, value);
    }
    let (key2, val2) = leaf_item(&manifest, 2, b"good");
    data.insert(key2, val2);

    let scans = leaf_scans(&manifest, &[257, 1], 11);
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
    let error = super::load_bodies_lockstep(
        &mut txn,
        &manifest,
        scans,
        Some(&cache),
        BODY_SCAN_LIMITS,
        &|| Ok(()),
    )
    .await
    .err()
    .expect("corrupt continuation fails closed");
    assert_eq!(error.kind(), ErrorKind::Corruption);
    assert_eq!(cache.len(), 0);
}

#[test]
fn record_cache_validates_ready_epochs_emits_metrics_and_shares_capacity() {
    let tree = tree_id();
    let vec_v1: Arc<[u8]> = [1.0_f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let vec_v2: Arc<[u8]> = [9.0_f32, 8.0, 7.0, 6.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let entry_bytes = record_entry_bytes(2, vec_v1.len());

    // Zero capacity disables record caching completely without storing anything.
    let disabled = PartitionCache::new(0);
    disabled.install_record_batch(vec![record_install(tree, 1, b"r1", 5, &vec_v1)]);
    assert_eq!(disabled.len(), 0);
    assert_eq!(disabled.total_bytes(), 0);
    assert_eq!(
        disabled.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 5)]),
        vec![None]
    );

    let cache = PartitionCache::new(entry_bytes * 4);
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        // Cold lookup misses.
        assert!(cache.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 5)])[0].is_none());

        // Install epoch 5 -> hit on epoch 5.
        cache.install_record_batch(vec![record_install(tree, 1, b"r1", 5, &vec_v1)]);
        let hit = cache.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 5)]);
        assert_eq!(
            hit[0].as_ref().map(CachedRecord::bytes),
            Some(vec_v1.as_ref())
        );

        // Newer epoch 6 observes StaleMiss and replaces epoch 5 on install.
        assert!(cache.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 6)])[0].is_none());
        cache.install_record_batch(vec![record_install(tree, 1, b"r1", 6, &vec_v2)]);

        // Historical snapshot epoch 5 observes Miss and cannot downgrade epoch 6.
        assert!(cache.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 5)])[0].is_none());
        cache.install_record_batch(vec![record_install(tree, 1, b"r1", 5, &vec_v1)]);
        let kept = cache.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 6)]);
        assert_eq!(
            kept[0].as_ref().map(CachedRecord::bytes),
            Some(vec_v2.as_ref())
        );
    });

    cache.assert_invariants();
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.total_bytes(), entry_bytes);

    let counters = snapshot_counters(&snapshotter);
    let count = |name: &str, result: &str| {
        counter_sum(&counters, name, &[("level", "record"), ("result", result)])
    };
    assert_eq!(count("ktann.cache.lookup", "hit"), 2);
    assert_eq!(count("ktann.cache.lookup", "stale_miss"), 1);
    assert_eq!(count("ktann.cache.lookup", "miss"), 2);
    assert_eq!(count("ktann.cache.install", "installed"), 2);
    assert_eq!(count("ktann.cache.install", "skipped_stale"), 1);

    // Shared byte capacity bounds records + leaf bodies combined.
    for i in 0..32_u8 {
        cache.install_record_batch(vec![record_install(tree, 1, &[b'k', i], 6, &vec_v2)]);
    }
    cache.assert_invariants();
    assert!(cache.total_bytes() <= entry_bytes * 4);
}

#[test]
fn record_cache_keys_do_not_collide_across_trees_partitions_or_kinds() {
    let tree_a = tid(10);
    let tree_b = tid(11);
    let vec_a: Arc<[u8]> = Arc::from(1.0_f32.to_le_bytes());
    let vec_b: Arc<[u8]> = Arc::from(2.0_f32.to_le_bytes());
    let vec_c: Arc<[u8]> = Arc::from(3.0_f32.to_le_bytes());

    let cache = PartitionCache::new(1 << 20);
    // Install a LeafBody at the same (index, tree_a, pk(1), epoch=3).
    cache.install_leaf(index(), tree_a, pk(1), 3, test_leaf_body(&[b"c"]));
    cache.install_record_batch(vec![
        record_install(tree_a, 1, b"c", 3, &vec_a),
        record_install(tree_b, 1, b"c", 3, &vec_b),
        record_install(tree_a, 2, b"c", 3, &vec_c),
    ]);

    let hits = cache.lookup_record_batch(
        index(),
        &[
            (tree_a, pk(1), b"c", 3),
            (tree_b, pk(1), b"c", 3),
            (tree_a, pk(2), b"c", 3),
        ],
    );
    assert_eq!(
        hits[0].as_ref().map(CachedRecord::bytes),
        Some(vec_a.as_ref())
    );
    assert_eq!(
        hits[1].as_ref().map(CachedRecord::bytes),
        Some(vec_b.as_ref())
    );
    assert_eq!(
        hits[2].as_ref().map(CachedRecord::bytes),
        Some(vec_c.as_ref())
    );
    assert!(cache.lookup_leaf_batch(1, |_| (index(), tree_a, pk(1), 3))[0].is_some());
    cache.assert_invariants();
}

#[test]
fn internal_body_builder_exact_capacity_preserves_values() {
    let manifest = manifest();
    let tree = tree_id();
    let range = keys::child_entry_range(manifest.logical_index_id(), tree, pk(1));
    let n = 300_usize;
    let mut builder = InternalBodyBuilder::new(1, 2);

    let items: Vec<_> = (2..2 + n as u64)
        .map(|child| {
            let (k, v) = child_item(&manifest, 1, child);
            (Bytes::from(k), Bytes::from(v))
        })
        .collect();
    let expected_digest = items
        .iter()
        .enumerate()
        .fold(MultisetDigest::ZERO, |acc, (idx, (_, v))| {
            acc + crate::storage::values::child_entry_digest_from_raw(pk(2 + idx as u64), v)
        })
        .to_be_bytes();
    builder
        .push_raw_page(range.start(), &manifest, n, items)
        .expect("push exact");

    let body = builder.finish(n, expected_digest).expect("finish");
    assert_eq!(body.len(), n);
    assert_close(body.centroid(0), &[1.0]);
    assert_close(body.centroid(n - 1), &[1.0]);
}

#[test]
fn internal_body_builder_rejects_duplicate_and_unsorted_child_keys() {
    let manifest = manifest();
    let tree = tree_id();
    let range = keys::child_entry_range(manifest.logical_index_id(), tree, pk(1));
    let pair = |child: u64| {
        let (k, v) = child_item(&manifest, 1, child);
        (Bytes::from(k), Bytes::from(v))
    };
    let (e2, e3) = (pair(2), pair(3));

    // Duplicate child key fails closed as Corruption.
    let err = InternalBodyBuilder::new(1, 2)
        .push_raw_page(range.start(), &manifest, 2, vec![e2.clone(), e2.clone()])
        .expect_err("duplicate child key must fail closed");
    assert_eq!(err.kind(), ErrorKind::Corruption);

    // Descending child key across or within a page fails closed as Corruption.
    let mut desc = InternalBodyBuilder::new(1, 2);
    desc.push_raw_page(range.start(), &manifest, 2, vec![e3])
        .expect("first page");
    let err = desc
        .push_raw_page(range.start(), &manifest, 2, vec![e2])
        .expect_err("descending child key must fail closed");
    assert_eq!(err.kind(), ErrorKind::Corruption);
}

#[test]
fn one_hit_record_churn_preserves_leaves_and_bounds_capacity() {
    let tree = tree_id();
    let vec_data: Arc<[u8]> = vec![1.0_f32; 64]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let rec_bytes = record_entry_bytes(8, vec_data.len());
    let leaf = test_leaf_body(&[b"a", b"b", b"c", b"d"]);
    let leaf_bytes = leaf_entry_bytes(&leaf);

    // 1. Residual-capacity regime: 16 leaves + room for ~64 records.
    let leaf_count = 16_u64;
    let capacity = leaf_bytes * leaf_count + rec_bytes * 64;
    let cache = PartitionCache::new(capacity);

    for p in 1..=leaf_count {
        cache.install_leaf(index(), tree, pk(p), 1, Arc::clone(&leaf));
    }
    for i in 0..80_u64 {
        let id = i.to_be_bytes();
        cache.install_record_batch(vec![record_install(tree, 1, &id, 1, &vec_data)]);
    }
    assert!(cache.total_bytes() <= capacity);

    // Pump 2,000 distinct 1-hit records across batches: Leaves must never be displaced.
    for batch_start in (1_000..3_000_u64).step_by(32) {
        let batch: Vec<_> = (batch_start..batch_start + 32)
            .map(|i| record_install(tree, 1, &i.to_be_bytes(), 1, &vec_data))
            .collect();
        cache.install_record_batch(batch);
    }
    for p in 1..=leaf_count {
        assert!(
            lookup_leaf(&cache, p, 1).is_some(),
            "Leaf {p} was displaced by Record churn"
        );
    }

    // 2nd-touch hot records ARE admitted into the residual Record queue and hit.
    let hot_id = 999_999_u64.to_be_bytes();
    cache.install_record_batch(vec![record_install(tree, 1, &hot_id, 1, &vec_data)]);
    cache.install_record_batch(vec![record_install(tree, 1, &hot_id, 1, &vec_data)]);
    let hit = cache.lookup_record_batch(index(), &[(tree, pk(1), &hot_id, 1)]);
    assert_eq!(
        hit[0].as_ref().map(CachedRecord::bytes),
        Some(vec_data.as_ref())
    );
    cache.assert_invariants();

    // 2. Tight-cache regime: Leaves fill 100% of capacity -> Record churn evicts 0 Leaves.
    let tight = PartitionCache::new(leaf_bytes * 16);
    for p in 1..=16_u64 {
        tight.install_leaf(index(), tree, pk(p), 1, Arc::clone(&leaf));
    }
    for round in 0..4_u64 {
        let batch: Vec<_> = (0..64_u64)
            .map(|i| record_install(tree, 1, &(round * 100 + i).to_be_bytes(), 1, &vec_data))
            .collect();
        tight.install_record_batch(batch);
    }
    for p in 1..=16_u64 {
        assert!(lookup_leaf(&tight, p, 1).is_some());
    }
    tight.assert_invariants();
}

#[test]
fn peek_leaf_batch_reports_residency_without_metrics_or_cross_tier_leakage() {
    let tree = tree_id();
    let cache = PartitionCache::new(1 << 20);
    let vec_data: Arc<[u8]> = [1.0_f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect();
    cache.install_leaf(index(), tree, pk(1), 5, test_leaf_body(&[b"a"]));
    cache.install_internal(index(), tree, pk(2), 5, 2, test_internal_body(&[10]));
    cache.install_record_batch(vec![record_install(tree, 3, b"r1", 5, &vec_data)]);

    let reqs = [(tree, pk(1)), (tree, pk(2)), (tree, pk(3)), (tree, pk(4))];
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let peeked = metrics::with_local_recorder(&recorder, || {
        cache.peek_leaf_batch(index(), reqs.len(), |i| reqs[i])
    });
    let present: Vec<bool> = peeked.iter().map(Option::is_some).collect();
    assert_eq!(present, vec![true, false, false, false]);
    assert_eq!(peeked[0].as_ref().map(|(e, _)| *e), Some(5));
    assert_eq!(
        counter_sum(&snapshot_counters(&snapshotter), "ktann.cache.lookup", &[]),
        0,
        "peek_leaf_batch must not emit cache lookup metrics"
    );

    let disabled = PartitionCache::new(0);
    let disabled_reqs = [(tree, pk(1)), (tree, pk(2))];
    assert!(
        disabled
            .peek_leaf_batch(index(), disabled_reqs.len(), |i| disabled_reqs[i])
            .into_iter()
            .all(|entry| entry.is_none())
    );
    cache.assert_invariants();
}

#[test]
fn resolve_leaf_batch_with_peeked_validates_epochs_falls_back_and_emits_exact_metrics() {
    let tree = tree_id();
    let cache = PartitionCache::new(1 << 20);
    cache.install_leaf(index(), tree, pk(1), 5, test_leaf_body(&[b"a"]));
    cache.install_leaf(index(), tree, pk(2), 5, test_leaf_body(&[b"b"]));
    cache.install_leaf(index(), tree, pk(3), 7, test_leaf_body(&[b"c"]));
    cache.install_leaf(index(), tree, pk(4), 5, test_leaf_body(&[b"d"]));
    cache.install_internal(index(), tree, pk(10), 2, 2, test_internal_body(&[1]));

    let leaf_reqs = [
        (tree, pk(1)),
        (tree, pk(2)),
        (tree, pk(3)),
        (tree, pk(4)),
        (tree, pk(5)),
    ];
    let mut peeked = cache.peek_leaf_batch(index(), leaf_reqs.len(), |i| leaf_reqs[i]);
    // Concurrently refresh leaf 4 to epoch 6 after peeking epoch 5.
    cache.install_leaf(index(), tree, pk(4), 6, test_leaf_body(&[b"d2"]));

    let requests = [
        (index(), tree, pk(1), 5), // peeked hit
        (index(), tree, pk(2), 6), // stale miss (5 < 6)
        (index(), tree, pk(3), 6), // newer cached epoch -> miss (7 > 6)
        (index(), tree, pk(4), 6), // stale peek -> concurrent refresh hit
        (index(), tree, pk(5), 1), // cold miss
    ];
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let int_out = metrics::with_local_recorder(&recorder, || {
        cache.resolve_leaf_batch_with_peeked(&mut peeked, |i| requests[i]);
        cache.lookup_internal_batch(1, |_| (index(), tree, pk(10), 3))
    });

    assert_eq!(peeked[0].as_ref().map(|(e, _)| *e), Some(5));
    assert!(peeked[1].is_none());
    assert!(peeked[2].is_none());
    assert_eq!(peeked[3].as_ref().map(|(e, _)| *e), Some(6));
    assert!(peeked[4].is_none());
    assert_eq!(int_out[0].as_ref().map(|b| b.epoch), Some(2));

    let counters = snapshot_counters(&snapshotter);
    assert_eq!(
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", "leaf"), ("result", "hit")]
        ),
        2
    );
    assert_eq!(
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", "leaf"), ("result", "stale_miss")]
        ),
        1
    );
    assert_eq!(
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", "leaf"), ("result", "miss")]
        ),
        2
    );
    assert_eq!(
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", "internal"), ("result", "stale_miss")]
        ),
        1
    );

    // Disabled cache clears any pre-populated slots and emits exact misses.
    let disabled = PartitionCache::new(0);
    let mut disabled_slots = vec![Some((5, test_leaf_body(&[b"x"])))];
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        disabled.resolve_leaf_batch_with_peeked(&mut disabled_slots, |_| (index(), tree, pk(1), 5));
        let _ = disabled.lookup_internal_batch(1, |_| (index(), tree, pk(10), 1));
    });
    assert!(disabled_slots.iter().all(Option::is_none));
    let counters = snapshot_counters(&snapshotter);
    assert_eq!(
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", "leaf"), ("result", "miss")]
        ),
        1
    );
    assert_eq!(
        counter_sum(
            &counters,
            "ktann.cache.lookup",
            &[("level", "internal"), ("result", "miss")]
        ),
        1
    );
    cache.assert_invariants();
}

#[test]
fn tier_eviction_preserves_strict_priority_internal_leaf_record() {
    let tree = tree_id();
    let vec_data: Arc<[u8]> = [1.0_f32; 64].iter().flat_map(|v| v.to_le_bytes()).collect();
    let rec_bytes = record_entry_bytes(4, vec_data.len());
    let leaf = test_leaf_body(&[b"a", b"b", b"c", b"d"]);
    let leaf_bytes = leaf_entry_bytes(&leaf);
    let internal = test_internal_body(&[10, 11, 12, 13]);
    let internal_bytes = internal_entry_bytes(&internal);

    // 1. Leaf install evicts Record before displacing Leaf or Internal.
    let tight_cap = internal_bytes + leaf_bytes + rec_bytes + 64;
    let tight = PartitionCache::new(tight_cap);
    tight.install_internal(index(), tree, pk(1), 1, 2, Arc::clone(&internal));
    tight.install_leaf(index(), tree, pk(10), 1, Arc::clone(&leaf));
    tight.install_record_batch(vec![record_install(tree, 10, b"rec1", 1, &vec_data)]);
    tight.assert_invariants();

    tight.install_leaf(index(), tree, pk(11), 1, Arc::clone(&leaf));
    assert!(tight.total_bytes() <= tight_cap);
    assert!(lookup_internal(&tight, 1, 1).is_some());
    assert!(lookup_leaf(&tight, 11, 1).is_some());
    assert_eq!(
        tight
            .lookup_record_batch(index(), &[(tree, pk(10), b"rec1", 1)])
            .into_iter()
            .flatten()
            .count(),
        0
    );
    tight.assert_invariants();

    // 2. Internal growth evicts Record -> Leaf before Internal.
    let capacity = internal_bytes + leaf_bytes * 2 + rec_bytes * 4;
    let cache = PartitionCache::new(capacity);
    cache.install_internal(index(), tree, pk(1), 1, 2, Arc::clone(&internal));
    cache.install_leaf(index(), tree, pk(10), 1, Arc::clone(&leaf));
    cache.install_leaf(index(), tree, pk(11), 1, Arc::clone(&leaf));
    for i in 0..4_u8 {
        cache.install_record_batch(vec![record_install(
            tree,
            10,
            &[b'r', b'e', b'c', i],
            1,
            &vec_data,
        )]);
    }
    cache.install_internal(index(), tree, pk(2), 1, 2, Arc::clone(&internal));
    assert!(lookup_internal(&cache, 1, 1).is_some());
    assert!(lookup_internal(&cache, 2, 1).is_some());
    assert!(cache.total_bytes() <= capacity);
    cache.assert_invariants();

    // 3. Leaf install never displaces higher-priority Internal entries even
    //    when a leaf batch exceeds residual capacity.
    let int_full = PartitionCache::new(internal_bytes + 16);
    int_full.install_internal(index(), tree, pk(1), 1, 2, Arc::clone(&internal));
    int_full.install_leaf(index(), tree, pk(10), 1, Arc::clone(&leaf));
    assert!(lookup_internal(&int_full, 1, 1).is_some());
    assert!(int_full.total_bytes() <= internal_bytes + 16);
    int_full.assert_invariants();

    // 4. Dropping an index frees its Internal and Leaf bodies, which live
    //    lower-priority entries could otherwise never displace.
    let dropped = id(99);
    let after_drop = PartitionCache::new(internal_bytes.max(leaf_bytes).max(rec_bytes) + 16);
    after_drop.install_internal(dropped, tree, pk(1), 1, 2, Arc::clone(&internal));
    after_drop.evict_index(dropped);
    after_drop.install_leaf(index(), tree, pk(10), 1, Arc::clone(&leaf));
    assert!(lookup_leaf(&after_drop, 10, 1).is_some());
    after_drop.evict_index(dropped);
    assert!(lookup_leaf(&after_drop, 10, 1).is_some());

    after_drop.evict_index(index());
    after_drop.install_leaf(dropped, tree, pk(10), 1, Arc::clone(&leaf));
    after_drop.evict_index(dropped);
    after_drop.install_record_batch(vec![record_install(tree, 10, b"rec1", 1, &vec_data)]);
    assert!(after_drop.lookup_record_batch(index(), &[(tree, pk(10), b"rec1", 1)])[0].is_some());
    after_drop.assert_invariants();
}

/// Bodies of a retired partition, of an index whose drop raced a search, and of
/// an index dropped by another Runtime are all just never read again. Each kind
/// of lower-tier pressure must reclaim them without costing a read body.
#[test]
fn idle_internal_bodies_age_out_under_pressure_while_read_ones_stay() {
    const MIB: u64 = 1024 * 1024;
    let tree = tree_id();
    // Large shared payloads turn over gigabytes of accounted bytes in few steps.
    let vector: Arc<[u8]> = vec![0_u8; MIB as usize].into();
    let rec_bytes = record_entry_bytes(8, vector.len());
    let long_id = vec![b'a'; MIB as usize];
    let leaf = test_leaf_body(&[&long_id]);
    let leaf_bytes = leaf_entry_bytes(&leaf);
    let internal = test_internal_body(&[10, 11, 12, 13]);
    let internal_bytes = internal_entry_bytes(&internal);
    let (raced_drop, remote_drop) = (id(98), id(99));

    let churn_leaves = |cache: &PartitionCache, step: u64| {
        cache.install_leaf(index(), tree, pk(1_000 + step), 1, Arc::clone(&leaf));
    };
    let churn_records = |cache: &PartitionCache, step: u64| {
        cache.install_admitted_record_batch(
            vec![record_install(tree, 1, &step.to_be_bytes(), 1, &vector)],
            0,
        );
    };
    let refuse_records = |cache: &PartitionCache, step: u64| {
        let record_id = step.to_be_bytes();
        assert!(!cache.should_admit_record((index(), tree, pk(1), &record_id), rec_bytes, 0));
        cache.install_admitted_record_batch(Vec::new(), rec_bytes);
    };
    type Pressure<'a> = &'a dyn Fn(&PartitionCache, u64);
    let cases: [(&str, u64, Pressure<'_>); 3] = [
        // Room for one lower-tier entry beside all four bodies.
        (
            "leaf eviction",
            internal_bytes * 4 + leaf_bytes,
            &churn_leaves,
        ),
        (
            "record eviction",
            internal_bytes * 4 + rec_bytes,
            &churn_records,
        ),
        // Even one body leaves too little room for a record.
        (
            "record refusal",
            internal_bytes + rec_bytes - 1,
            &refuse_records,
        ),
    ];
    for (name, capacity, press) in cases {
        let cache = PartitionCache::new(capacity);
        let install = |index, partition| {
            cache.install_internal(index, tree, pk(partition), 1, 2, Arc::clone(&internal));
        };
        install(index(), 1);
        install(index(), 2);
        install(raced_drop, 1);
        cache.evict_index(raced_drop);
        install(raced_drop, 1);
        install(remote_drop, 1);
        assert_eq!(cache.len(), 4, "{name}");

        // Reading without pressure ages nothing.
        for _ in 0..1_000 {
            assert!(lookup_internal(&cache, 1, 1).is_some(), "{name}");
        }
        assert_eq!(cache.len(), 4, "{name}");

        // Turn over 128 GiB, several aging intervals, reading one body per GiB.
        for step in 0..128 * 1024 {
            press(&cache, step);
            if step % 1024 == 0 {
                assert!(lookup_internal(&cache, 1, 1).is_some(), "{name}");
                cache.assert_invariants();
            }
        }
        for (index, partition) in [(index(), 2), (raced_drop, 1), (remote_drop, 1)] {
            let dead = cache.lookup_internal_batch(1, |_| (index, tree, pk(partition), 1));
            assert!(dead[0].is_none(), "{name}");
        }
    }
}

#[test]
fn leaf_center_cache_serves_hits_falls_back_to_leaf_bodies_respects_bounds_and_evicts_by_index() {
    let tree = tree_id();
    let other_index = LogicalIndexId::new(99).expect("nonzero index");
    let c1 = Arc::new(LeafCenter::quantize(&[1.0_f32, 2.0, 3.0, 4.0]).expect("c1"));
    let c2 = Arc::new(LeafCenter::quantize(&[-5.0_f32, 0.5, 2.0, -1.0]).expect("c2"));

    // Disabled cache (`capacity_bytes == 0`) ignores installs and returns None.
    let disabled = PartitionCache::new(0);
    disabled.install_leaf_centers(index(), [(tree, pk(1), Arc::clone(&c1))]);
    assert!(disabled.lookup_leaf_center(index(), tree, pk(1)).is_none());
    assert_eq!(disabled.leaf_center_len(), 0);
    assert_eq!(disabled.leaf_center_bytes(), 0);
    disabled.assert_invariants();

    // Fallback to resident `LeafBody` serves its immutable center even before
    // any dedicated center entry is installed.
    let cache = PartitionCache::new(1 << 20);
    let leaf_body = test_leaf_body(&[b"a"]);
    cache.install_leaf(index(), tree, pk(10), 5, Arc::clone(&leaf_body));
    let from_body = cache
        .lookup_leaf_center(index(), tree, pk(10))
        .expect("fallback to LeafBody center");
    assert_eq!(from_body.as_ref(), leaf_body.center());
    assert_eq!(cache.leaf_center_len(), 0);

    // Dedicated immutable `LeafCenter` tier has its own independent clamped
    // budget (matching `root_hints` / `tree_keys`), does not charge against
    // global body/record `total_bytes()`, and evicts strictly by LogicalIndexId.
    let before_body_bytes = cache.total_bytes();
    cache.install_leaf_centers(index(), [(tree, pk(1), Arc::clone(&c1))]);
    cache.install_leaf_centers(other_index, [(tree, pk(1), Arc::clone(&c2))]);
    assert_eq!(cache.leaf_center_len(), 2);
    assert!(cache.leaf_center_bytes() > 0);
    assert_eq!(cache.total_bytes(), before_body_bytes);
    assert_eq!(
        cache.lookup_leaf_center(index(), tree, pk(1)).as_deref(),
        Some(c1.as_ref())
    );
    assert_eq!(
        cache
            .lookup_leaf_center(other_index, tree, pk(1))
            .as_deref(),
        Some(c2.as_ref())
    );

    cache.evict_index(index());
    assert!(cache.lookup_leaf_center(index(), tree, pk(1)).is_none());
    assert_eq!(
        cache
            .lookup_leaf_center(other_index, tree, pk(1))
            .as_deref(),
        Some(c2.as_ref())
    );
    assert_eq!(cache.leaf_center_len(), 1);
    cache.assert_invariants();

    // Small capacity stays strictly bounded under churn.
    let small = PartitionCache::new(2048);
    let big_center = Arc::new(LeafCenter::quantize(&vec![1.0_f32; 256]).expect("big center"));
    for p in 1..=64_u64 {
        small.install_leaf_centers(index(), [(tree, pk(p), Arc::clone(&big_center))]);
    }
    assert!(small.leaf_center_bytes() <= 2048);
    small.assert_invariants();
}

/// Loads `scans` over `data` through one [`BodyWave`] capped at `cap`,
/// returning every body in request order, the raw mock, and each group's size.
async fn load_wave(
    manifest: &IndexManifest,
    data: BTreeMap<Vec<u8>, Vec<u8>>,
    scans: Vec<BodyScan>,
    cap: usize,
) -> (Vec<LoadedBody>, MockReadTxn, Vec<usize>) {
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), manifest);
    let mut wave = BodyWave::new(scans, BODY_SCAN_LIMITS, cap);
    let (mut bodies, mut groups) = (Vec::new(), Vec::new());
    while !wave.is_empty() {
        let group = wave
            .next_group(&mut txn, manifest, None, &|| Ok(()))
            .await
            .expect("wave group");
        groups.push(group.len());
        bodies.extend(group);
    }
    (bodies, txn.into_raw(), groups)
}

/// Asserts every lockstep round of `raw` started at most `max_round_legs`
/// legs and read at most `max(2 * cap, MIN_LEG_PAGE_BYTES)` plus one
/// `max_item` per leg.
fn assert_rounds_within_cap(raw: &MockReadTxn, cap: usize, max_item: usize) {
    for (&legs, &bytes) in raw.batch_scan_sizes.iter().zip(&raw.batch_scan_bytes) {
        assert!(
            legs <= super::max_round_legs(cap),
            "{legs} legs in one round"
        );
        let bound = (2 * cap).max(MIN_LEG_PAGE_BYTES) + legs * max_item;
        assert!(bytes <= bound, "{legs} legs read {bytes} > {bound}");
    }
}

/// `leaves` 1D leaves of `entries` entries each carrying about 4 KiB of string
/// fields, with the largest raw item.
fn string_heavy_leaves(leaves: u64, entries: u32) -> (IndexManifest, BTreeMap<Vec<u8>, Vec<u8>>) {
    let fields = (0..4)
        .map(|i| FieldSchema::new(format!("blob{i}"), DataType::String))
        .collect::<Result<Vec<_>>>()
        .expect("fields");
    let config = IndexConfig::new(1, Metric::L2)
        .and_then(|config| config.with_fields(fields))
        .expect("field config");
    let manifest = test_manifest(7, config, [7; 32]);
    let code = ValidatedRaBitQ::encode_origin(&[1.0])
        .map(ValidatedRaBitQ::into_bytes)
        .expect("code");
    let mut data = BTreeMap::new();
    for partition in 1..=leaves {
        let (key, value) = center_item(&manifest, partition);
        data.insert(key, value);
        for id in 0..entries {
            let blob = Value::String("x".repeat(1_024));
            let entry = LeafEntry::new(vec![blob; 4], code.clone());
            let key = keys::leaf_entry_key(
                index(),
                tree_id(),
                pk(partition),
                &Bytes::copy_from_slice(&id.to_be_bytes()),
            )
            .expect("leaf entry key");
            data.insert(key, entry.encode(&manifest).expect("encode leaf"));
        }
    }
    (manifest, data)
}

/// A wave of heavy leaves, each far larger than its share of the cap, loads in
/// request-order groups: every round reads within twice the cap, every group
/// enters a round holding at most the cap in decoded bytes, and each leaf is
/// re-read at most once (only the first round's discarded pages are wasted).
/// The bodies match an uncapped load.
#[tokio::test]
async fn heavy_wave_groups_hold_actual_bytes_and_reread_each_leaf_at_most_once() {
    let (leaves, entries) = (32_u64, 64_u32);
    let (manifest, data) = string_heavy_leaves(leaves, entries);
    let max_item = data.iter().map(|(k, v)| k.len() + v.len()).max().unwrap();
    let total: usize = data.iter().map(|(k, v)| k.len() + v.len()).sum();
    let counts = vec![entries; leaves as usize];
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data.clone()), &manifest);
    let uncapped = load_bodies_lockstep(
        &mut txn,
        &manifest,
        leaf_scans(&manifest, &counts, 11),
        None,
        BODY_SCAN_LIMITS,
        &|| Ok(()),
    )
    .await
    .expect("uncapped load");
    assert_eq!(txn.into_raw().batch_scan_bytes, vec![total]);

    let cap = 1 << 20;
    assert!(total > 8 * cap, "the fixture must far exceed the cap");
    take_wave_peaks();
    let (bodies, raw, groups) =
        load_wave(&manifest, data, leaf_scans(&manifest, &counts, 11), cap).await;
    let (held, entering) = take_wave_peaks();
    assert_eq!(bodies.len(), uncapped.len());
    for (body, expected) in bodies.iter().zip(&uncapped) {
        assert_eq!(leaf_ids(body), leaf_ids(expected));
    }
    assert!(groups.len() > 4, "groups {groups:?}");
    assert_rounds_within_cap(&raw, cap, max_item);
    let max_round = raw.batch_scan_bytes.iter().copied().max().unwrap();
    assert!(
        entering <= cap,
        "a group entered a round holding {entering}"
    );
    assert!(held <= cap + 2 * max_round, "a group held {held}");
    assert!(raw.scans <= 2 * leaves as usize, "{} scans", raw.scans);
    let read: usize = raw.batch_scan_bytes.iter().sum();
    assert!(
        read <= total + raw.batch_scan_bytes[0],
        "read {read} of {total}"
    );
}

/// Common shapes keep one lockstep round per cold wave without any discard: a
/// full default-capacity (512-entry) leaf with 64-byte Record IDs and no
/// fields fits each leg's page share at 768, 1,536, and 3,072 dimensions in a
/// wave of 196 legs (the default leaf beam), and also of 512 legs
/// (`BODY_PREFETCH_BATCH`). A 196-leg wave of such decoded leaves also fits the
/// cap.
#[tokio::test]
async fn near_full_leaves_of_common_shapes_load_in_one_wave_round() {
    let cap = super::BODY_PREFETCH_MAX_BYTES;
    for dimension in [768_usize, 1_536, 3_072] {
        let manifest = test_manifest(
            7,
            IndexConfig::new(dimension, Metric::L2).expect("config"),
            [7; 32],
        );
        let vector: Vec<f32> = (0..dimension).map(|d| (d % 7) as f32 - 3.0).collect();
        let code = ValidatedRaBitQ::encode_origin(&vector)
            .map(ValidatedRaBitQ::into_bytes)
            .expect("code");
        let entries = 512_u32;
        let (key, value) = center_item(&manifest, 1);
        let mut data = BTreeMap::from([(key, value)]);
        for i in 0..entries {
            let mut id = vec![b'r'; 64];
            id[..4].copy_from_slice(&i.to_be_bytes());
            let key = keys::leaf_entry_key(index(), tree_id(), pk(1), &Bytes::from(id))
                .expect("leaf entry key");
            let entry = LeafEntry::new(Vec::new(), code.clone());
            data.insert(key, entry.encode(&manifest).expect("encode leaf"));
        }
        let raw: usize = data.iter().map(|(k, v)| k.len() + v.len()).sum();
        let share = super::leg_scan_limits(BODY_SCAN_LIMITS, cap, super::BODY_PREFETCH_BATCH);
        assert!(raw <= share.byte_limit, "{dimension}D: {raw} > {share:?}");
        // The leaf loads in one page at the smallest (512-leg) share.
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let body = load_bodies_lockstep(
            &mut txn,
            &manifest,
            leaf_scans(&manifest, &[entries], 3),
            None,
            share,
            &|| Ok(()),
        )
        .await
        .expect("near-full leaf load")
        .pop()
        .unwrap();
        assert_eq!(txn.into_raw().scans, 1, "{dimension}D leaf of {raw} bytes");
        let LoadedBody::Leaf(leaf) = &body else {
            panic!("expected leaf");
        };
        let decoded = leaf.heap_bytes() as usize;
        assert!(
            196 * decoded <= cap,
            "{dimension}D: 196 x {decoded} > {cap}"
        );
    }
}

/// Under a wave cap far below one Leaf Entry, each leg still pages at least
/// `MIN_LEG_PAGE_BYTES`, so a full 768D leaf loads in a few rounds rather than
/// one entry per round.
#[tokio::test]
async fn tiny_wave_caps_page_at_least_the_minimum_leg_bytes() {
    let dimension = 768;
    let manifest = test_manifest(
        7,
        IndexConfig::new(dimension, Metric::L2).expect("config"),
        [7; 32],
    );
    let vector: Vec<f32> = (0..dimension).map(|d| (d % 7) as f32 - 3.0).collect();
    let code = ValidatedRaBitQ::encode_origin(&vector)
        .map(ValidatedRaBitQ::into_bytes)
        .expect("code");
    let entries = 510_u32;
    let (key, value) = center_item(&manifest, 1);
    let mut data = BTreeMap::from([(key, value)]);
    for i in 0..entries {
        let mut id = vec![b'r'; 64];
        id[..4].copy_from_slice(&i.to_be_bytes());
        let key = keys::leaf_entry_key(index(), tree_id(), pk(1), &Bytes::from(id))
            .expect("leaf entry key");
        let entry = LeafEntry::new(Vec::new(), code.clone());
        data.insert(key, entry.encode(&manifest).expect("encode leaf"));
    }
    let max_item = data.iter().map(|(k, v)| k.len() + v.len()).max().unwrap();
    let total: usize = data.iter().map(|(k, v)| k.len() + v.len()).sum();
    let (bodies, raw, _) =
        load_wave(&manifest, data, leaf_scans(&manifest, &[entries], 3), 1).await;
    assert_eq!(leaf_ids(&bodies[0]).len(), entries as usize);
    assert_rounds_within_cap(&raw, 1, max_item);
    assert!(
        raw.scans <= total.div_ceil(MIN_LEG_PAGE_BYTES - max_item),
        "{} rounds for {total} bytes",
        raw.scans
    );
}

/// NULL numeric fields take one raw byte but eight decoded bytes plus a null
/// bit, so these 1,024-entry leaves decode to nearly twice their raw size. A
/// wave sizes its groups by actual decoded bytes: two leaves would fit the cap
/// by raw size but not decoded, so each group holds one leaf and every group
/// enters its rounds within the cap.
#[tokio::test]
async fn wave_groups_count_decoded_null_columns_against_the_cap() {
    let dimension = 128;
    let mut fields = vec![FieldSchema::new("k", DataType::I64).expect("field")];
    for i in 0..15 {
        let data_type = if i % 2 == 0 {
            DataType::I64
        } else {
            DataType::F64
        };
        fields.push(
            FieldSchema::new(format!("f{i}"), data_type)
                .expect("field")
                .nullable(),
        );
    }
    let config = IndexConfig::new(dimension, Metric::L2)
        .and_then(|config| config.with_fields(fields))
        .and_then(|config| config.with_tree_key_fields(vec![FieldId(0)]))
        .expect("config");
    let manifest = test_manifest(7, config, [7; 32]);
    let vector: Vec<f32> = (0..dimension).map(|d| (d % 5) as f32 - 2.0).collect();
    let code = ValidatedRaBitQ::encode_origin(&vector)
        .map(ValidatedRaBitQ::into_bytes)
        .expect("code");
    let (leaves, entries) = (8_u64, 1_024_u32);
    let mut data = BTreeMap::new();
    for partition in 1..=leaves {
        let (key, value) = center_item(&manifest, partition);
        data.insert(key, value);
        for row in 0..entries {
            let mut id = vec![b'r'; 16];
            id[..4].copy_from_slice(&row.to_be_bytes());
            let key = keys::leaf_entry_key(index(), tree_id(), pk(partition), &Bytes::from(id))
                .expect("leaf entry key");
            let entry = LeafEntry::new(vec![Value::Null; 15], code.clone());
            data.insert(key, entry.encode(&manifest).expect("encode leaf"));
        }
    }
    let leaf_raw = data.iter().map(|(k, v)| k.len() + v.len()).sum::<usize>() / leaves as usize;
    let counts = vec![entries; leaves as usize];
    let cap = 256 << 10;
    take_wave_peaks();
    let (bodies, raw, groups) =
        load_wave(&manifest, data, leaf_scans(&manifest, &counts, 3), cap).await;
    let (_, entering) = take_wave_peaks();
    let decoded = bodies
        .iter()
        .map(|body| match body {
            LoadedBody::Leaf(leaf) => leaf.heap_bytes() as usize,
            LoadedBody::Internal { .. } => panic!("expected leaf"),
        })
        .min()
        .unwrap();
    assert!(
        2 * leaf_raw <= cap && 2 * decoded > cap,
        "raw {leaf_raw}, decoded {decoded}"
    );
    assert_eq!(groups, vec![1; leaves as usize]);
    assert!(
        entering <= cap,
        "a group entered a round holding {entering}"
    );
    assert!(raw.scans <= 2 * leaves as usize, "{} scans", raw.scans);
}

/// Cold 768D internal partitions are projected at their exact bound from the
/// Header child count before any is read, so a capped wave of them groups by
/// that bound up front: each body is read exactly once, nothing is discarded,
/// and every group fits the cap.
#[tokio::test]
async fn cold_internal_misses_group_by_their_header_bound_without_discards() {
    let manifest = test_manifest(
        7,
        IndexConfig::new(768, Metric::L2).expect("768D config"),
        [7; 32],
    );
    let centroid = PartitionCentroid::new_for_level(&vec![0.25_f32; 768], 2).expect("centroid");
    let raw_value = ChildEntry::from_centroid(centroid.clone())
        .encode(&manifest)
        .expect("encode child entry");
    let (internals, children) = (8_u64, 1_200_u32);
    let mut data = BTreeMap::new();
    let mut scans = Vec::new();
    for partition in 1..=internals {
        let mut digest = MultisetDigest::ZERO;
        for idx in 0..u64::from(children) {
            let child = pk(10_000 * partition + idx);
            let key = keys::child_entry_key(index(), tree_id(), pk(partition), child);
            data.insert(key, raw_value.clone());
            digest += crate::storage::values::child_code_digest(
                child,
                centroid.code().code_ref(),
                centroid.dispersion(),
            );
        }
        let header = PartitionHeader::new_internal(
            2,
            children,
            1,
            None,
            PartitionTransition::Ready,
            digest.to_be_bytes(),
        )
        .expect("internal header");
        let request = BodyRequest {
            tree_id: tree_id(),
            partition: pk(partition),
            header: &header,
        };
        scans.push(BodyScan::new(&manifest, &request, None).expect("body scan"));
    }
    let total: usize = data.iter().map(|(k, v)| k.len() + v.len()).sum();
    let bound = InternalBody::checked_bytes(children as usize, 768, 2).unwrap();
    let cap = 1 << 20;
    assert_eq!(cap / bound, 2, "two internal bodies fit each group");
    take_wave_peaks();
    let (bodies, raw, groups) = load_wave(&manifest, data, scans, cap).await;
    let (held, _) = take_wave_peaks();
    assert_eq!(bodies.len(), internals as usize);
    assert_eq!(groups, vec![2; internals as usize / 2]);
    assert_eq!(raw.scans, internals as usize, "every body is read once");
    assert_eq!(raw.batch_scan_bytes.iter().sum::<usize>(), total);
    assert!(held <= cap, "a group held {held}");
}

/// Entry sizes that grow along Record ID order (here the last quarter of each
/// leaf's entries carry 4 KiB of strings, the rest none) make a leaf's first
/// pages underestimate it, so a carried figure can undercount and a leg can be
/// discarded again. The real bound still holds: only a group's first leg is
/// never discarded and every group completes it, so each leaf is read at most
/// once more than the leaves ahead of it, every group enters its rounds within
/// the cap, and the bodies match their entries.
#[tokio::test]
async fn growing_entry_sizes_bound_rereads_by_the_legs_ahead() {
    let fields = (0..4)
        .map(|i| FieldSchema::new(format!("blob{i}"), DataType::String))
        .collect::<Result<Vec<_>>>()
        .expect("fields");
    let config = IndexConfig::new(1, Metric::L2)
        .and_then(|config| config.with_fields(fields))
        .expect("field config");
    let manifest = test_manifest(7, config, [7; 32]);
    let code = ValidatedRaBitQ::encode_origin(&[1.0])
        .map(ValidatedRaBitQ::into_bytes)
        .expect("code");
    let (leaves, entries) = (16_u64, 256_u32);
    let mut data = BTreeMap::new();
    for partition in 1..=leaves {
        let (key, value) = center_item(&manifest, partition);
        data.insert(key, value);
        for id in 0..entries {
            let blob = Value::String("x".repeat(if id < 3 * entries / 4 { 0 } else { 1_024 }));
            let entry = LeafEntry::new(vec![blob; 4], code.clone());
            let key = keys::leaf_entry_key(
                index(),
                tree_id(),
                pk(partition),
                &Bytes::copy_from_slice(&id.to_be_bytes()),
            )
            .expect("leaf entry key");
            data.insert(key, entry.encode(&manifest).expect("encode leaf"));
        }
    }
    let counts = vec![entries; leaves as usize];
    let cap = 512 << 10;
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data).with_key_recording(), &manifest);
    let mut wave = BodyWave::new(leaf_scans(&manifest, &counts, 3), BODY_SCAN_LIMITS, cap);
    take_wave_peaks();
    let mut bodies = Vec::new();
    while !wave.is_empty() {
        bodies.extend(
            wave.next_group(&mut txn, &manifest, None, &|| Ok(()))
                .await
                .expect("wave group"),
        );
    }
    let (_, entering) = take_wave_peaks();
    let raw = txn.into_raw();
    assert!(
        bodies
            .iter()
            .all(|body| leaf_ids(body).len() == entries as usize)
    );
    assert!(
        entering <= cap,
        "a group entered a round holding {entering}"
    );
    let attempts: Vec<usize> = (1..=leaves)
        .map(|partition| {
            raw.scan_count_with_prefix(&keys::leaf_center_key(index(), tree_id(), pk(partition)))
        })
        .collect();
    for (ahead, &reads) in attempts.iter().enumerate() {
        assert!((1..=ahead + 1).contains(&reads), "attempts {attempts:?}");
    }
    assert!(
        attempts.iter().any(|&reads| reads > 1),
        "growing string leaves trigger the raw-byte OOM safety valve: {attempts:?}"
    );
}

/// Upfront byte-budgeted wave grouping eliminates the 3,072D discard cliff: a
/// 512-leaf 3,072D wave (512 entries/leaf) splits cleanly into two upfront
/// groups with zero discarded pages and exact 1.0x read amplification.
#[tokio::test]
async fn high_dim_512_leaf_wave_groups_upfront_with_zero_discards() {
    let cap = super::BODY_PREFETCH_MAX_BYTES;
    let dimension = 3_072;
    let manifest = test_manifest(
        7,
        IndexConfig::new(dimension, Metric::L2).expect("3072D config"),
        [7; 32],
    );
    let per_leaf = super::estimated_leaf_body_bytes(&manifest, 512);
    let group1 = cap / per_leaf;
    assert!(
        (200..512).contains(&group1),
        "expected 512 3072D leaves to split into 2 upfront groups (group1={group1}, per_leaf={per_leaf})"
    );
    assert!(
        group1 * 2 >= 512,
        "expected exactly 2 upfront groups for 512 3072D leaves (group1={group1})"
    );
    // Verify with 64-byte Record IDs across 4 leaves under a tight cap sized for 2 leaves:
    // upfront grouping loads in 2 clean groups with exact 1.0x read bytes and zero discards.
    let vector: Vec<f32> = (0..dimension).map(|d| (d % 7) as f32 - 3.0).collect();
    let code = ValidatedRaBitQ::encode_origin(&vector)
        .map(ValidatedRaBitQ::into_bytes)
        .expect("code");
    let entries = 512_u32;
    let leaves = 4_u64;
    let mut data = BTreeMap::new();
    for p in 1..=leaves {
        let (ck, cv) = center_item(&manifest, p);
        data.insert(ck, cv);
        for i in 0..entries {
            let mut id = vec![b'r'; 64];
            id[..4].copy_from_slice(&i.to_be_bytes());
            let key = keys::leaf_entry_key(index(), tree_id(), pk(p), &Bytes::from(id))
                .expect("leaf entry key");
            let entry = LeafEntry::new(Vec::new(), code.clone());
            data.insert(key, entry.encode(&manifest).expect("encode leaf"));
        }
    }
    let total_wire: usize = data.iter().map(|(k, v)| k.len() + v.len()).sum();
    let counts = vec![entries; leaves as usize];
    let tight_cap = per_leaf * 2;
    let (bodies, raw, groups) = load_wave(
        &manifest,
        data,
        leaf_scans(&manifest, &counts, 1),
        tight_cap,
    )
    .await;
    assert_eq!(bodies.len(), leaves as usize);
    assert_eq!(groups, vec![2, 2]);
    assert_eq!(raw.scans, leaves as usize, "every leaf scanned once");
    assert_eq!(
        raw.batch_scan_bytes.iter().sum::<usize>(),
        total_wire,
        "1.0x read amplification with zero discarded pages"
    );
}

/// A cold 768D `InternalBody` exceeding both 2 MiB wire bytes and 2,048 items
/// loads in a single `batch_scan` page under `BODY_SCAN_LIMITS` without 1 MiB
/// lockstep continuation stalls, even as the only leg of a capped search wave.
#[tokio::test]
async fn large_cold_internal_body_loads_in_one_scan_page() {
    let manifest = test_manifest(
        7,
        IndexConfig::new(768, Metric::L2).expect("768D config"),
        [7; 32],
    );
    let tree = tree_id();
    let count = 3_000_usize;
    let centroid = PartitionCentroid::new(&vec![0.25_f32; 768]).expect("centroid");
    let raw_value = ChildEntry::from_centroid(centroid.clone())
        .encode(&manifest)
        .expect("encode child entry");
    let mut data = BTreeMap::new();
    let mut digest = MultisetDigest::ZERO;
    let mut wire_bytes = 0_usize;
    for idx in 0..count {
        let child = pk(100 + idx as u64);
        let key = keys::child_entry_key(manifest.logical_index_id(), tree, pk(1), child);
        wire_bytes += key.len() + raw_value.len();
        data.insert(key, raw_value.clone());
        digest += crate::storage::values::child_code_digest(
            child,
            centroid.code().code_ref(),
            centroid.dispersion(),
        );
    }
    assert!(
        wire_bytes > 2 * 1024 * 1024,
        "fixture must exceed 2 MiB wire bytes (got {wire_bytes})"
    );

    let header = PartitionHeader::new_internal(
        3,
        count as u32,
        1,
        None,
        PartitionTransition::Ready,
        digest.to_be_bytes(),
    )
    .expect("internal header");
    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: pk(1),
            header: &header,
        },
        None,
    )
    .expect("body scan");
    let cache = PartitionCache::new(16 * 1024 * 1024);
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
    let mut wave = BodyWave::new(vec![scan], BODY_SCAN_LIMITS, super::BODY_PREFETCH_MAX_BYTES);
    let loaded = wave
        .next_group(&mut txn, &manifest, Some(&cache), &|| Ok(()))
        .await
        .expect("load large cold internal body");
    let raw = txn.into_raw();
    assert_eq!(loaded.len(), 1);
    assert_eq!(
        loaded[0]
            .internal_body(header, 768)
            .expect("internal body")
            .len(),
        count
    );
    assert_eq!(
        raw.scans, 1,
        "expected one single-page scan without 1 MiB or 2,048-item pagination stalls"
    );
}

/// Builds a committed internal partition fixture (Header, `ChildEntry`s, and
/// initial cached `InternalBody`) for `ChildDelta` and singleflight tests.
fn seed_internal_fixture(
    manifest: &IndexManifest,
    partition: PartitionKey,
    children: &[(PartitionKey, PartitionCentroid)],
    epoch: u64,
) -> (BTreeMap<Vec<u8>, Vec<u8>>, PartitionHeader, CachedInternal) {
    let tree = tree_id();
    let mut data = BTreeMap::new();
    let mut digest = MultisetDigest::ZERO;
    let mut entries = Vec::with_capacity(children.len());
    for (child, centroid) in children {
        let entry = ChildEntry::from_centroid(centroid.clone());
        data.insert(
            keys::child_entry_key(manifest.logical_index_id(), tree, partition, *child),
            entry.encode(manifest).expect("encode child entry"),
        );
        digest += child_entry_digest(*child, centroid);
        entries.push((*child, entry));
    }
    let header = PartitionHeader::new_internal(
        2,
        children.len() as u32,
        epoch,
        None,
        PartitionTransition::Ready,
        digest.to_be_bytes(),
    )
    .expect("internal header");
    let body = CachedInternal {
        epoch,
        level: 2,
        body: Arc::new(
            InternalBody::try_from_child_entries(&entries, manifest.config().dimension(), &|| {
                Ok(())
            })
            .expect("internal body"),
        ),
    };
    (data, header, body)
}

/// Inserts an encoded `ChildDelta` row at `(partition, epoch)` into `data`.
fn put_child_delta(
    data: &mut BTreeMap<Vec<u8>, Vec<u8>>,
    manifest: &IndexManifest,
    partition: PartitionKey,
    epoch: u64,
    delta: ChildDelta,
) {
    data.insert(
        keys::child_delta_key(manifest.logical_index_id(), tree_id(), partition, epoch),
        delta.encode(manifest).expect("encode delta"),
    );
}

fn manifest_dim(dim: usize) -> IndexManifest {
    test_manifest(
        7,
        IndexConfig::new(dim, Metric::L2).expect("valid config"),
        [7; 32],
    )
}

fn centroid_4d(x: f32) -> PartitionCentroid {
    PartitionCentroid::new(&[x, 0.5, -x, 0.25]).expect("centroid")
}

/// Runs one lockstep load over `data`, returning the result alongside the raw
/// `MockReadTxn` counters.
async fn run_lockstep(
    manifest: &IndexManifest,
    data: BTreeMap<Vec<u8>, Vec<u8>>,
    scans: Vec<BodyScan>,
    cache: Option<&PartitionCache>,
) -> (Result<Vec<LoadedBody>>, MockReadTxn) {
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), manifest);
    let result = load_bodies_lockstep(&mut txn, manifest, scans, cache, BODY_SCAN_LIMITS, &|| {
        Ok(())
    })
    .await;
    (result, txn.into_raw())
}

/// Polls until at least `expected` followers are subscribed to `(partition, epoch)`'s
/// active internal singleflight without relying on fixed wall-clock sleeps.
async fn wait_for_followers(
    cache: &PartitionCache,
    partition: PartitionKey,
    epoch: u64,
    expected: usize,
) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    while cache.internal_flight_followers(index(), tree_id(), partition, epoch) < expected {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {expected} singleflight followers (observed {})",
            cache.internal_flight_followers(index(), tree_id(), partition, epoch)
        );
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn inline_child_delta_catch_up_uses_one_scan_rtt_with_zero_batch_gets() {
    let manifest = manifest_dim(4);
    let parent = pk(1);
    let initial: Vec<_> = (10..=15_u64)
        .map(|k| (pk(k), centroid_4d(k as f32)))
        .collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);

    // Epoch 2 replaces pk(10) with pk(20..=21); Epoch 3 replaces pk(20) (cancelling
    // the add) with pk(22..=23). Omit `ChildEntry` rows for pk(21..=23) to prove
    // inline catch-up never fetches them.
    put_child_delta(
        &mut data,
        &manifest,
        parent,
        2,
        ChildDelta::new_inline(
            vec![(pk(20), centroid_4d(20.0)), (pk(21), centroid_4d(21.0))],
            vec![pk(10)],
        )
        .expect("d2"),
    );
    put_child_delta(
        &mut data,
        &manifest,
        parent,
        3,
        ChildDelta::new_inline(
            vec![(pk(22), centroid_4d(22.0)), (pk(23), centroid_4d(23.0))],
            vec![pk(20)],
        )
        .expect("d3"),
    );

    let final_children: Vec<_> = [11_u64, 12, 13, 14, 15, 21, 22, 23]
        .into_iter()
        .map(|k| (pk(k), centroid_4d(k as f32)))
        .collect();
    let (_, header_e3, expected_e3) = seed_internal_fixture(&manifest, parent, &final_children, 3);

    let cache = PartitionCache::new(1 << 20);
    cache.install_internal(
        index(),
        tree_id(),
        pk(1),
        cached_e1.epoch,
        cached_e1.level,
        Arc::clone(&cached_e1.body),
    );

    let scan = internal_scan(&manifest, parent, &header_e3, Some(cached_e1));
    let (loaded, raw) = run_lockstep(&manifest, data, vec![scan], Some(&cache)).await;
    let loaded = loaded.expect("1-RTT inline catch-up");
    assert_eq!(raw.scans, 1, "inline catch-up scans ChildDelta in 1 RTT");
    assert_eq!(raw.gets, 0, "no point gets");
    assert!(raw.batch_sizes.is_empty(), "zero fetch_added batch_gets");
    assert!(loaded[0].matches_internal_header(header_e3));
    assert_eq!(
        loaded[0]
            .internal_body(header_e3, 4)
            .unwrap()
            .child_digest(),
        expected_e3.body.child_digest()
    );
    assert!(lookup_internal(&cache, 1, 3).is_some());
}

#[tokio::test]
async fn mixed_inline_and_key_only_child_delta_window_fetches_only_key_only_children() {
    let manifest = manifest_dim(4);
    let parent = pk(1);
    let initial: Vec<_> = (10..=15_u64)
        .map(|k| (pk(k), centroid_4d(k as f32)))
        .collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);

    // Epoch 2: inline adds pk(25) and removes pk(10); Epoch 3: key-only adds pk(20).
    put_child_delta(
        &mut data,
        &manifest,
        parent,
        2,
        ChildDelta::new_inline(vec![(pk(25), centroid_4d(25.0))], vec![pk(10)]).expect("d2"),
    );
    put_child_delta(
        &mut data,
        &manifest,
        parent,
        3,
        ChildDelta::new(vec![pk(20)], Vec::new()).expect("d3"),
    );
    // Provide `ChildEntry` ONLY for key-only pk(20), omitting inline pk(25).
    data.insert(
        keys::child_entry_key(manifest.logical_index_id(), tree_id(), parent, pk(20)),
        ChildEntry::from_centroid(centroid_4d(20.0))
            .encode(&manifest)
            .expect("encode child 20"),
    );

    let final_children: Vec<_> = [11_u64, 12, 13, 14, 15, 20, 25]
        .into_iter()
        .map(|k| (pk(k), centroid_4d(k as f32)))
        .collect();
    let (_, header_e3, _) = seed_internal_fixture(&manifest, parent, &final_children, 3);

    let scan = internal_scan(&manifest, parent, &header_e3, Some(cached_e1));
    let (loaded, raw) = run_lockstep(&manifest, data, vec![scan], None).await;
    let loaded = loaded.expect("mixed catch-up");
    assert_eq!(raw.scans, 1);
    assert_eq!(raw.gets, 1, "fetches only key-only pk(20)");
    assert!(raw.batch_sizes.is_empty());
    let keys: Vec<PartitionKey> = loaded[0]
        .internal_body(header_e3, 4)
        .expect("internal body")
        .iter()
        .map(|(k, _, _)| k)
        .collect();
    assert_eq!(
        keys,
        vec![pk(11), pk(12), pk(13), pk(14), pk(15), pk(20), pk(25)]
    );
}

#[tokio::test]
async fn child_delta_catch_up_falls_back_to_full_scan_when_delta_exceeds_half_children() {
    let manifest = manifest_dim(2);
    let parent = pk(1);
    let c = |x: f32| PartitionCentroid::new(&[x, 1.0]).expect("centroid");
    let initial: Vec<_> = (10..=13_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header_e4, _) = seed_internal_fixture(&manifest, parent, &initial, 4);
    let (_, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);

    // 4 children with 3 elapsed epochs (`2 * 3 = 6 > 4`) skips ChildDelta for 1-RTT full scan.
    assert!(!cached_e1.can_catch_up(header_e4));
    let scan = internal_scan(&manifest, parent, &header_e4, Some(cached_e1));
    let (loaded, raw) = run_lockstep(&manifest, data, vec![scan], None).await;
    assert!(loaded.expect("full scan fallback")[0].matches_internal_header(header_e4));
    assert_eq!(raw.scans, 1);
    assert!(raw.batch_sizes.is_empty());
}

#[tokio::test]
async fn corrupt_inline_child_delta_fails_closed_and_is_never_cached() {
    let manifest = manifest_dim(2);
    let parent = pk(1);
    let c = |x: f32| PartitionCentroid::new(&[x, 1.0]).expect("centroid");

    let initial: Vec<_> = (10..=13_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);
    let expected_children: Vec<_> = [11_u64, 12, 13, 20]
        .into_iter()
        .map(|k| (pk(k), c(k as f32)))
        .collect();
    let (_, header_e2, _) = seed_internal_fixture(&manifest, parent, &expected_children, 2);
    // Header expects c(20.0), but inline delta carries tampered c(99.0).
    put_child_delta(
        &mut data,
        &manifest,
        parent,
        2,
        ChildDelta::new_inline(vec![(pk(20), c(99.0))], vec![pk(10)]).expect("tampered"),
    );

    let cache = PartitionCache::new(1 << 20);
    cache.install_internal(
        index(),
        tree_id(),
        pk(1),
        cached_e1.epoch,
        cached_e1.level,
        Arc::clone(&cached_e1.body),
    );
    let scan = internal_scan(&manifest, parent, &header_e2, Some(cached_e1));
    let (result, _) = run_lockstep(&manifest, data, vec![scan], Some(&cache)).await;
    assert_eq!(
        result
            .err()
            .expect("tampered inline delta must fail closed")
            .kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        lookup_internal(&cache, 1, 2)
            .expect("stale epoch-1 remains")
            .epoch,
        1
    );
    assert!(
        cache
            .probe_internal_exact(index(), tree_id(), pk(1), header_e2)
            .is_none()
    );
    cache.assert_invariants();
}

/// Shared scan counter and async gate for deterministic singleflight tests.
struct ScanGate {
    scans: AtomicUsize,
    entered: tokio::sync::Notify,
    release: tokio::sync::Notify,
    block_first: AtomicUsize,
}

impl ScanGate {
    fn new(block_first: usize) -> Arc<Self> {
        Arc::new(Self {
            scans: AtomicUsize::new(0),
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            block_first: AtomicUsize::new(block_first),
        })
    }

    fn scans(&self) -> usize {
        self.scans.load(Ordering::SeqCst)
    }

    async fn wait_for_scans(&self, target: usize) {
        while self.scans() < target {
            let notified = self.entered.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.scans() >= target {
                break;
            }
            tokio::time::timeout(std::time::Duration::from_secs(5), notified)
                .await
                .unwrap_or_else(|_| {
                    panic!(
                        "timed out waiting for {target} concurrent scans (observed {})",
                        self.scans()
                    )
                });
        }
    }

    fn release_all(&self) {
        self.block_first.store(0, Ordering::SeqCst);
        self.release.notify_waiters();
    }
}

/// `ReadOps` wrapper counting scans across tasks and optionally pausing or
/// failing a scan so concurrent singleflight tasks overlap deterministically.
struct GatedReadTxn {
    inner: MockReadTxn,
    gate: Arc<ScanGate>,
    fail_with: Option<ErrorKind>,
}

impl GatedReadTxn {
    async fn gate_before_scan(&self) -> Result<()> {
        let ordinal = self.gate.scans.fetch_add(1, Ordering::SeqCst);
        if ordinal < self.gate.block_first.load(Ordering::SeqCst) {
            let wait = self.gate.release.notified();
            tokio::pin!(wait);
            wait.as_mut().enable();
            self.gate.entered.notify_waiters();
            wait.await;
        }
        if let Some(kind) = self.fail_with {
            return Err(Error::new(kind));
        }
        Ok(())
    }
}

impl ReadOps for GatedReadTxn {
    async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
        self.inner.get(key).await
    }

    async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
        self.inner.batch_get(keys).await
    }

    async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
        self.gate_before_scan().await?;
        self.inner.scan(range, limits).await
    }

    async fn batch_scan(
        &mut self,
        ranges: &[KeyRange],
        limits: ScanLimits,
    ) -> Result<Vec<ScanPage>> {
        let mut pages = Vec::with_capacity(ranges.len());
        for range in ranges {
            self.gate_before_scan().await?;
            pages.push(self.inner.scan(range, limits).await?);
        }
        Ok(pages)
    }
}

fn internal_scan(
    manifest: &IndexManifest,
    partition: PartitionKey,
    header: &PartitionHeader,
    stale: Option<CachedInternal>,
) -> BodyScan {
    BodyScan::new(
        manifest,
        &BodyRequest {
            tree_id: tree_id(),
            partition,
            header,
        },
        stale,
    )
    .expect("internal scan")
}

fn spawn_gated_scans(
    manifest: &Arc<IndexManifest>,
    data: &Arc<BTreeMap<Vec<u8>, Vec<u8>>>,
    cache: Option<&Arc<PartitionCache>>,
    gate: &Arc<ScanGate>,
    scans: Vec<BodyScan>,
    limits: ScanLimits,
    fail_with: Option<ErrorKind>,
) -> tokio::task::JoinHandle<Result<Vec<LoadedBody>>> {
    let manifest = Arc::clone(manifest);
    let data = Arc::clone(data);
    let cache = cache.map(Arc::clone);
    let gate = Arc::clone(gate);
    tokio::spawn(async move {
        let mut txn = ReadLogicalTxn::for_index(
            GatedReadTxn {
                inner: MockReadTxn::new(data.as_ref().clone()),
                gate,
                fail_with,
            },
            &manifest,
        );
        load_bodies_lockstep(
            &mut txn,
            &manifest,
            scans,
            cache.as_deref(),
            limits,
            &|| Ok(()),
        )
        .await
    })
}

type MockData = Arc<BTreeMap<Vec<u8>, Vec<u8>>>;

fn fixture_4d(count: u64, epoch: u64) -> (Arc<IndexManifest>, MockData, PartitionHeader) {
    let manifest = Arc::new(manifest_dim(4));
    let children: Vec<_> = (10..10 + count)
        .map(|k| (pk(k), centroid_4d(k as f32)))
        .collect();
    let (data, header, _) = seed_internal_fixture(&manifest, pk(1), &children, epoch);
    (manifest, Arc::new(data), header)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_cold_internal_body_loads_coalesce_to_one_backend_scan() {
    let (manifest, data, header) = fixture_4d(8, 1);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(1);

    let handles: Vec<_> = (0..16)
        .map(|_| {
            spawn_gated_scans(
                &manifest,
                &data,
                Some(&cache),
                &gate,
                vec![internal_scan(&manifest, pk(1), &header, None)],
                BODY_SCAN_LIMITS,
                None,
            )
        })
        .collect();

    gate.wait_for_scans(1).await;
    wait_for_followers(&cache, pk(1), 1, 15).await;
    assert_eq!(gate.scans(), 1, "all 15 followers wait behind 1 leader");
    gate.release_all();

    for handle in handles {
        let bodies = handle.await.expect("join").expect("coalesced load");
        assert_eq!(bodies.len(), 1);
        assert!(bodies[0].matches_internal_header(header));
    }
    assert_eq!(gate.scans(), 1);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_child_delta_catch_up_coalesces_to_one_delta_scan() {
    let manifest = Arc::new(manifest_dim(4));
    let initial: Vec<_> = (10..=15_u64)
        .map(|k| (pk(k), centroid_4d(k as f32)))
        .collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, pk(1), &initial, 1);
    put_child_delta(
        &mut data,
        &manifest,
        pk(1),
        2,
        ChildDelta::new_inline(
            vec![(pk(20), centroid_4d(20.0)), (pk(21), centroid_4d(21.0))],
            vec![pk(10)],
        )
        .expect("d2"),
    );
    let final_children: Vec<_> = [11_u64, 12, 13, 14, 15, 20, 21]
        .into_iter()
        .map(|k| (pk(k), centroid_4d(k as f32)))
        .collect();
    let (_, header_e2, _) = seed_internal_fixture(&manifest, pk(1), &final_children, 2);

    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    cache.install_internal(
        index(),
        tree_id(),
        pk(1),
        cached_e1.epoch,
        cached_e1.level,
        Arc::clone(&cached_e1.body),
    );
    let gate = ScanGate::new(1);

    let handles: Vec<_> = (0..16)
        .map(|_| {
            spawn_gated_scans(
                &manifest,
                &data,
                Some(&cache),
                &gate,
                vec![internal_scan(
                    &manifest,
                    pk(1),
                    &header_e2,
                    Some(cached_e1.clone()),
                )],
                BODY_SCAN_LIMITS,
                None,
            )
        })
        .collect();

    gate.wait_for_scans(1).await;
    wait_for_followers(&cache, pk(1), 2, 15).await;
    assert_eq!(gate.scans(), 1);
    gate.release_all();

    let mut first_ptr = None;
    for handle in handles {
        let bodies = handle.await.expect("join").expect("coalesced catch-up");
        assert!(bodies[0].matches_internal_header(header_e2));
        let LoadedBody::Internal { body, .. } = &bodies[0] else {
            panic!("expected internal body");
        };
        let ptr = Arc::as_ptr(body);
        assert_eq!(*first_ptr.get_or_insert(ptr), ptr);
    }
    assert_eq!(gate.scans(), 1);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_singleflight_leader_transfers_leadership_without_stalling_followers() {
    let (manifest, data, header) = fixture_4d(6, 1);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(2);

    let leader = spawn_gated_scans(
        &manifest,
        &data,
        Some(&cache),
        &gate,
        vec![internal_scan(&manifest, pk(1), &header, None)],
        BODY_SCAN_LIMITS,
        None,
    );
    gate.wait_for_scans(1).await;

    let followers: Vec<_> = (0..15)
        .map(|_| {
            spawn_gated_scans(
                &manifest,
                &data,
                Some(&cache),
                &gate,
                vec![internal_scan(&manifest, pk(1), &header, None)],
                BODY_SCAN_LIMITS,
                None,
            )
        })
        .collect();
    wait_for_followers(&cache, pk(1), 1, 15).await;
    assert_eq!(gate.scans(), 1);

    leader.abort();
    let _ = leader.await;

    gate.wait_for_scans(2).await;
    wait_for_followers(&cache, pk(1), 1, 14).await;
    assert_eq!(gate.scans(), 2, "1 aborted leader + 1 coalesced takeover");

    gate.release_all();
    for handle in followers {
        let bodies = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("follower must not stall")
            .expect("join")
            .expect("follower load");
        assert!(bodies[0].matches_internal_header(header));
    }
    assert_eq!(gate.scans(), 2);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_leader_error_transfers_leadership_without_caching_or_stampede() {
    for error_kind in [ErrorKind::Corruption, ErrorKind::Backend] {
        let (manifest, data, header) = fixture_4d(6, 1);
        let cache = Arc::new(PartitionCache::new(1 << 20));
        let gate = ScanGate::new(2);

        let leader = spawn_gated_scans(
            &manifest,
            &data,
            Some(&cache),
            &gate,
            vec![internal_scan(&manifest, pk(1), &header, None)],
            BODY_SCAN_LIMITS,
            Some(error_kind),
        );
        gate.wait_for_scans(1).await;

        let followers: Vec<_> = (0..8)
            .map(|_| {
                spawn_gated_scans(
                    &manifest,
                    &data,
                    Some(&cache),
                    &gate,
                    vec![internal_scan(&manifest, pk(1), &header, None)],
                    BODY_SCAN_LIMITS,
                    None,
                )
            })
            .collect();
        wait_for_followers(&cache, pk(1), 1, 8).await;
        assert_eq!(gate.scans(), 1);

        gate.release.notify_waiters();
        gate.wait_for_scans(2).await;
        wait_for_followers(&cache, pk(1), 1, 7).await;
        assert_eq!(gate.scans(), 2, "error={error_kind:?} must not stampede");

        gate.release_all();
        assert_eq!(
            leader
                .await
                .expect("join")
                .err()
                .expect("leader fails")
                .kind(),
            error_kind
        );
        for handle in followers {
            let bodies = handle.await.expect("join").expect("follower recovers");
            assert!(bodies[0].matches_internal_header(header));
        }
        assert!(lookup_internal(&cache, 1, 1).is_some());
        cache.assert_invariants();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_skips_leaf_scans_disabled_cache_and_uncommitted_reads() {
    let manifest = Arc::new(manifest());
    let mut leaf_data = BTreeMap::new();
    let (ck, cv) = center_item(&manifest, 1);
    let (lk, lv) = leaf_item(&manifest, 1, b"rec");
    leaf_data.insert(ck, cv);
    leaf_data.insert(lk, lv);
    let leaf_data = Arc::new(leaf_data);

    // 1. Leaf scans must NEVER coalesce.
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(8);
    let handles: Vec<_> = (0..8)
        .map(|_| {
            spawn_gated_scans(
                &manifest,
                &leaf_data,
                Some(&cache),
                &gate,
                leaf_scans(&manifest, &[1], 1),
                BODY_SCAN_LIMITS,
                None,
            )
        })
        .collect();
    gate.wait_for_scans(8).await;
    gate.release_all();
    for h in handles {
        h.await.expect("join").expect("leaf load");
    }
    assert_eq!(gate.scans(), 8);

    // 2. Disabled cache (`capacity_bytes == 0`) and `cache == None` skip singleflight.
    let c = PartitionCentroid::new(&[1.0_f32]).expect("1d");
    let (int_data, header, _) = seed_internal_fixture(&manifest, pk(1), &[(pk(2), c)], 1);
    let int_data = Arc::new(int_data);
    let zero_cache = Arc::new(PartitionCache::new(0));
    for cache_opt in [Some(&zero_cache), None] {
        let gate = ScanGate::new(8);
        let handles: Vec<_> = (0..8)
            .map(|_| {
                spawn_gated_scans(
                    &manifest,
                    &int_data,
                    cache_opt,
                    &gate,
                    vec![internal_scan(&manifest, pk(1), &header, None)],
                    BODY_SCAN_LIMITS,
                    None,
                )
            })
            .collect();
        gate.wait_for_scans(8).await;
        gate.release_all();
        for h in handles {
            h.await.expect("join").expect("uncached internal load");
        }
        assert_eq!(gate.scans(), 8);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_overlapping_multi_partition_waves_never_deadlock() {
    let manifest = Arc::new(manifest_dim(2));
    let c = |x: f32| PartitionCentroid::new(&[x, 1.0]).expect("centroid");
    let (mut data, h1, _) =
        seed_internal_fixture(&manifest, pk(1), &[(pk(10), c(1.0)), (pk(11), c(2.0))], 1);
    let (data2, h2, _) =
        seed_internal_fixture(&manifest, pk(2), &[(pk(20), c(3.0)), (pk(21), c(4.0))], 1);
    data.extend(data2);
    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate1 = ScanGate::new(1);
    let gate2 = ScanGate::new(1);

    let task_a = spawn_gated_scans(
        &manifest,
        &data,
        Some(&cache),
        &gate1,
        vec![internal_scan(&manifest, pk(1), &h1, None)],
        BODY_SCAN_LIMITS,
        None,
    );
    gate1.wait_for_scans(1).await;

    let task_b = spawn_gated_scans(
        &manifest,
        &data,
        Some(&cache),
        &gate2,
        vec![
            internal_scan(&manifest, pk(1), &h1, None),
            internal_scan(&manifest, pk(2), &h2, None),
        ],
        BODY_SCAN_LIMITS,
        None,
    );
    gate2.wait_for_scans(1).await;

    let task_c = spawn_gated_scans(
        &manifest,
        &data,
        Some(&cache),
        &gate2,
        vec![internal_scan(&manifest, pk(2), &h2, None)],
        BODY_SCAN_LIMITS,
        None,
    );
    wait_for_followers(&cache, pk(2), 1, 1).await;
    gate2.release_all();
    let bodies_c = tokio::time::timeout(std::time::Duration::from_secs(5), task_c)
        .await
        .expect("pk(2) follower must complete while pk(1) stays paused")
        .expect("join")
        .expect("task C");
    assert!(bodies_c[0].matches_internal_header(h2));
    assert!(
        cache
            .probe_internal_exact(index(), tree_id(), pk(2), h2)
            .is_some()
    );

    gate1.release_all();
    task_a.await.expect("join").expect("task A");
    let bodies_b = task_b.await.expect("join").expect("task B");
    assert!(bodies_b[0].matches_internal_header(h1));
    assert!(bodies_b[1].matches_internal_header(h2));
    assert_eq!((gate1.scans(), gate2.scans()), (1, 1));
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_follower_wakes_immediately_on_cancellation_token() {
    let (manifest, data, header) = fixture_4d(6, 1);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(1);

    let leader = spawn_gated_scans(
        &manifest,
        &data,
        Some(&cache),
        &gate,
        vec![internal_scan(&manifest, pk(1), &header, None)],
        BODY_SCAN_LIMITS,
        None,
    );
    gate.wait_for_scans(1).await;

    let token = tokio_util::sync::CancellationToken::new();
    let follower = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        let token = token.clone();
        tokio::spawn(async move {
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            tokio::select! {
                biased;
                () = token.cancelled() => Err(Error::new(ErrorKind::Cancelled)),
                res = load_bodies_lockstep(
                    &mut txn,
                    &manifest,
                    vec![internal_scan(&manifest, pk(1), &header, None)],
                    Some(cache.as_ref()),
                    BODY_SCAN_LIMITS,
                    &|| Ok(()),
                ) => res,
            }
        })
    };
    wait_for_followers(&cache, pk(1), 1, 1).await;
    token.cancel();

    let err = tokio::time::timeout(std::time::Duration::from_secs(5), follower)
        .await
        .expect("cancelled follower must wake while leader is blocked")
        .expect("join")
        .err()
        .expect("cancelled");
    assert_eq!(err.kind(), ErrorKind::Cancelled);

    gate.release_all();
    leader.await.expect("join").expect("leader");
    assert_eq!(gate.scans(), 1);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_slow_page_limit_caller_does_not_claim_leadership_over_fast_search() {
    let manifest = Arc::new(manifest_dim(2));
    let c = |x: f32| PartitionCentroid::new(&[x, 1.0]).expect("centroid");
    let children: Vec<_> = (10..310_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header, _) = seed_internal_fixture(&manifest, pk(1), &children, 1);
    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let slow_gate = ScanGate::new(1);
    let fast_gate = ScanGate::new(0);

    let slow_task = spawn_gated_scans(
        &manifest,
        &data,
        Some(&cache),
        &slow_gate,
        vec![internal_scan(&manifest, pk(1), &header, None)],
        PAGED_SCAN_LIMITS,
        None,
    );
    slow_gate.wait_for_scans(1).await;

    let fast_task = spawn_gated_scans(
        &manifest,
        &data,
        Some(&cache),
        &fast_gate,
        vec![internal_scan(&manifest, pk(1), &header, None)],
        BODY_SCAN_LIMITS,
        None,
    );
    let bodies = tokio::time::timeout(std::time::Duration::from_secs(5), fast_task)
        .await
        .expect("fast search must not stall behind paused 256-item caller")
        .expect("join")
        .expect("fast load");
    assert!(bodies[0].matches_internal_header(header));
    assert_eq!(fast_gate.scans(), 1);

    slow_gate.release_all();
    slow_task.await.expect("join").expect("slow load");
    cache.assert_invariants();
}

#[tokio::test]
async fn child_delta_fold_rejects_cancelled_key_reuse_and_bounds_corrupt_inline_bytes() {
    let manifest = manifest_dim(64);
    let c = |x: f32| {
        let mut v = vec![0.25_f32; 64];
        v[0] = x;
        PartitionCentroid::new(&v).expect("centroid")
    };
    let initial: Vec<_> = (10..=19_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (_, _, cached_e1) = seed_internal_fixture(&manifest, pk(1), &initial, 1);
    let (_, header_e4, _) = seed_internal_fixture(&manifest, pk(1), &initial, 4);

    // 1. Both `add(20) -> remove(20) -> re-add(20)` and `-> remove(20)` fail closed.
    for final_delta in [
        ChildDelta::new_inline(vec![(pk(20), c(20.0))], Vec::new()).expect("re-add"),
        ChildDelta::new(Vec::new(), vec![pk(20)]).expect("re-remove"),
    ] {
        let (mut data, _, _) = seed_internal_fixture(&manifest, pk(1), &initial, 1);
        put_child_delta(
            &mut data,
            &manifest,
            pk(1),
            2,
            ChildDelta::new_inline(vec![(pk(20), c(20.0))], Vec::new()).expect("d2"),
        );
        put_child_delta(
            &mut data,
            &manifest,
            pk(1),
            3,
            ChildDelta::new(Vec::new(), vec![pk(20)]).expect("d3"),
        );
        put_child_delta(&mut data, &manifest, pk(1), 4, final_delta);
        let scan = internal_scan(&manifest, pk(1), &header_e4, Some(cached_e1.clone()));
        let (result, _) = run_lockstep(&manifest, data, vec![scan], None).await;
        assert_eq!(
            result
                .err()
                .expect("reusing cancelled key must fail closed")
                .kind(),
            ErrorKind::Corruption
        );
    }

    // 2. Corrupt oversized inline deltas fail closed while folding before OOM.
    let (mut data, _, _) = seed_internal_fixture(&manifest, pk(1), &initial, 1);
    let (_, header_e5, _) = seed_internal_fixture(&manifest, pk(1), &initial, 5);
    for step in 0..4_u64 {
        let base = 1_000 + step * 600;
        let added: Vec<_> = (0..600_u64).map(|i| (pk(base + i), c(i as f32))).collect();
        put_child_delta(
            &mut data,
            &manifest,
            pk(1),
            2 + step,
            ChildDelta::new_inline(added, Vec::new()).expect("corrupt big delta"),
        );
    }
    let scan = internal_scan(&manifest, pk(1), &header_e5, Some(cached_e1));
    let (result, _) = run_lockstep(&manifest, data, vec![scan], None).await;
    assert_eq!(
        result
            .err()
            .expect("corrupt oversized inline fold must fail closed")
            .kind(),
        ErrorKind::Corruption
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_internal_and_leaf_wave_preserves_order_without_coupling_groups() {
    let (manifest, mut data) = string_heavy_leaves(1, 64);
    let c = |x: f32| {
        let mut v = vec![0.5_f32; manifest.config().dimension()];
        v[0] = x;
        PartitionCentroid::new(&v).expect("centroid")
    };
    let (int_data, int_header, _) = seed_internal_fixture(
        &manifest,
        pk(100),
        &[(pk(101), c(1.0)), (pk(102), c(2.0))],
        1,
    );
    data.extend(int_data);
    let data = Arc::new(data);
    let manifest = Arc::new(manifest);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(1);

    let leader = spawn_gated_scans(
        &manifest,
        &data,
        Some(&cache),
        &gate,
        vec![internal_scan(&manifest, pk(100), &int_header, None)],
        BODY_SCAN_LIMITS,
        None,
    );
    gate.wait_for_scans(1).await;

    let int_scan = internal_scan(&manifest, pk(100), &int_header, None);
    let leaf_scan = leaf_scans(&manifest, &[64], 11).pop().expect("leaf scan");
    let mixed_wave = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        tokio::spawn(async move {
            let mut txn =
                ReadLogicalTxn::for_index(MockReadTxn::new(data.as_ref().clone()), &manifest);
            let mut wave = BodyWave::new(vec![int_scan, leaf_scan], PAGED_SCAN_LIMITS, 32 * 1024);
            let mut out = Vec::new();
            while !wave.is_empty() {
                out.extend(
                    wave.next_group(&mut txn, &manifest, Some(cache.as_ref()), &|| Ok(()))
                        .await
                        .expect("mixed group"),
                );
            }
            let raw = txn.into_raw();
            assert!(raw.batch_scan_sizes.iter().all(|&n| n > 0));
            out
        })
    };
    wait_for_followers(&cache, pk(100), 1, 1).await;
    gate.release_all();
    leader.await.expect("join").expect("leader");
    let bodies = mixed_wave.await.expect("join");
    assert_eq!(bodies.len(), 2);
    assert!(bodies[0].matches_internal_header(int_header));
    cache.assert_invariants();
}

#[test]
fn record_id_key_inline_heap_accounting_and_lookup_into_reuse() {
    use super::store::INLINE_RECORD_ID_MAX;

    let tree = tree_id();
    let cache = PartitionCache::new(1 << 20);
    let vec_a: Arc<[u8]> = [1.5_f32, -2.5, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let norm_a = 5.431_390_245_600_108_f64;

    // Inline sizes (0..=16) charge zero heap ID bytes; >16 charges exact heap length.
    let inline_0 = record_entry_bytes(0, vec_a.len());
    let inline_8 = record_entry_bytes(8, vec_a.len());
    let inline_16 = record_entry_bytes(INLINE_RECORD_ID_MAX, vec_a.len());
    let heap_17 = record_entry_bytes(INLINE_RECORD_ID_MAX + 1, vec_a.len());
    let heap_64 = record_entry_bytes(64, vec_a.len());
    // Binary16 payload charges exactly half the vector bytes of `f32`.
    assert_eq!(
        record_entry_bytes(8, 768 * 4) - record_entry_bytes(8, 768 * 2),
        768 * 2
    );
    assert_eq!(inline_0, inline_8);
    assert_eq!(inline_8, inline_16);
    assert_eq!(heap_17 - inline_16, (INLINE_RECORD_ID_MAX + 1) as u64);
    assert_eq!(heap_64 - inline_16, 64);

    let ids: [Vec<u8>; 5] = [
        vec![],
        b"short-08".to_vec(),
        vec![b'x'; INLINE_RECORD_ID_MAX],
        vec![b'y'; INLINE_RECORD_ID_MAX + 1],
        vec![b'z'; 64],
    ];
    for (idx, id) in ids.iter().enumerate() {
        let key = RecordIdKey::from_slice(id);
        assert_eq!(key.as_slice(), id.as_slice());
        assert_eq!(key.len(), id.len());
        if id.len() <= INLINE_RECORD_ID_MAX {
            assert!(matches!(key, RecordIdKey::Inline { .. }));
        } else {
            assert!(matches!(key, RecordIdKey::Heap(_)));
        }
        cache.install_record_batch(vec![CachedRecordInstall {
            index: index(),
            tree_id: tree,
            partition: pk(1),
            record_id: key,
            epoch: 9,
            record: CachedRecord::new(Arc::clone(&vec_a), norm_a + idx as f64),
        }]);
    }

    let expected_bytes: u64 = ids
        .iter()
        .map(|id| record_entry_bytes(id.len(), vec_a.len()))
        .sum();
    assert_eq!(cache.total_bytes(), expected_bytes);
    cache.assert_invariants();

    // `lookup_record_batch_into` reuses caller buffer allocation and preserves norm + vector.
    let mut out = Vec::with_capacity(16);
    let ptr_before = out.as_ptr();
    cache.lookup_record_batch_into(
        index(),
        ids.len() + 1,
        |i| {
            if i < ids.len() {
                (tree, pk(1), ids[i].as_slice(), 9)
            } else {
                (tree, pk(1), b"missing".as_slice(), 9)
            }
        },
        &mut out,
    );
    assert_eq!(out.as_ptr(), ptr_before, "caller buffer must be reused");
    assert_eq!(out.len(), ids.len() + 1);
    for (idx, hit) in out[..ids.len()].iter().enumerate() {
        let rec = hit.as_ref().expect("expected cached hit");
        assert_eq!(rec.bytes(), vec_a.as_ref());
        assert_eq!(rec.norm().to_bits(), (norm_a + idx as f64).to_bits());
    }
    assert!(out[ids.len()].is_none());

    // Subsequent shorter lookup overwrites stale slots without shrinking capacity.
    cache.lookup_record_batch_into(
        index(),
        2,
        |i| (tree, pk(1), ids[i + 2].as_slice(), 9),
        &mut out,
    );
    assert_eq!(out.as_ptr(), ptr_before);
    assert_eq!(out.len(), 2);
    assert_eq!(
        out[0].as_ref().unwrap().norm().to_bits(),
        (norm_a + 2.0).to_bits()
    );
    assert_eq!(
        out[1].as_ref().unwrap().norm().to_bits(),
        (norm_a + 3.0).to_bits()
    );
}

#[tokio::test]
async fn internal_body_u4_level2_halves_footprint_catches_up_and_rejects_level_format_mismatch() {
    use crate::search::rabitq::CentroidFormat;

    let dim = 768;
    let manifest = test_manifest(
        7,
        IndexConfig::new(dim, Metric::Cosine).expect("768D config"),
        [7; 32],
    );
    let tree = tree_id();
    let v1: Vec<f32> = (0..dim).map(|i| ((i % 31) as f32 - 15.0) / 20.0).collect();
    let v2: Vec<f32> = (0..dim).map(|i| ((i % 17) as f32 - 8.0) / 12.0).collect();
    let u4_c1 = PartitionCentroid::with_dispersion_for_level(&v1, 0.2, 2).expect("u4 c1");
    let u4_c2 = PartitionCentroid::with_dispersion_for_level(&v2, 0.1, 2).expect("u4 c2");
    let i8_c1 = PartitionCentroid::with_dispersion_for_level(&v1, 0.0, 3).expect("i8 c1");
    assert_eq!(u4_c1.format(), CentroidFormat::U4);
    assert_eq!(i8_c1.format(), CentroidFormat::I8);

    // 1. Level-2 U4 InternalBody heap footprint is ~48.5% smaller than Level-3 I8.
    let entries_u4: Vec<_> = (2..102_u64)
        .map(|k| (pk(k), ChildEntry::from_centroid(u4_c1.clone())))
        .collect();
    let entries_i8: Vec<_> = (2..102_u64)
        .map(|k| (pk(k), ChildEntry::from_centroid(i8_c1.clone())))
        .collect();
    let body_u4 = InternalBody::try_from_child_entries(&entries_u4, dim, &|| Ok(())).unwrap();
    let body_i8 = InternalBody::try_from_child_entries(&entries_i8, dim, &|| Ok(())).unwrap();
    assert_eq!(body_u4.format(), CentroidFormat::U4);
    assert_eq!(body_i8.format(), CentroidFormat::I8);
    assert!(
        body_u4.heap_bytes() * 100 < body_i8.heap_bytes() * 56,
        "expected U4 body ({}) << I8 body ({})",
        body_u4.heap_bytes(),
        body_i8.heap_bytes()
    );
    assert!(
        InternalBody::checked_bytes(100, dim, 2).unwrap()
            < InternalBody::checked_bytes(100, dim, 3).unwrap()
    );

    // 2. Inline U4 ChildDelta catch-up advances a cached level-2 body cleanly.
    let cached_entries = vec![(pk(2), ChildEntry::from_centroid(u4_c1.clone()))];
    let base_body = InternalBody::try_from_child_entries(&cached_entries, dim, &|| Ok(())).unwrap();
    let cached = CachedInternal {
        epoch: 1,
        level: 2,
        body: Arc::new(base_body),
    };
    let delta = ChildDelta::new_inline(vec![(pk(3), u4_c2.clone())], Vec::new()).unwrap();
    let mut data = BTreeMap::new();
    data.insert(
        keys::child_delta_key(index(), tree, pk(1), 2),
        delta.encode(&manifest).expect("encode u4 delta"),
    );
    let next_digest = (crate::storage::values::child_entry_digest(pk(2), &u4_c1)
        + crate::storage::values::child_entry_digest(pk(3), &u4_c2))
    .to_be_bytes();
    let next_header =
        PartitionHeader::new_internal(2, 2, 2, None, PartitionTransition::Ready, next_digest)
            .unwrap();
    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: pk(1),
            header: &next_header,
        },
        Some(cached.clone()),
    )
    .unwrap();
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
    let loaded = load_bodies_lockstep(
        &mut txn,
        &manifest,
        vec![scan],
        None,
        BODY_SCAN_LIMITS,
        &|| Ok(()),
    )
    .await
    .expect("u4 inline catch-up succeeds");
    let flat = loaded[0].internal_body(next_header, dim).unwrap();
    assert_eq!(flat.format(), CentroidFormat::U4);
    assert_eq!(flat.keys(), &[pk(2), pk(3)]);

    // 3. Cross-level format mismatch fails closed as Corruption on both scan and ChildDelta.
    let range = keys::child_entry_range(manifest.logical_index_id(), tree, pk(1));
    let raw_i8 = Bytes::from(
        ChildEntry::from_centroid(i8_c1.clone())
            .encode(&manifest)
            .unwrap(),
    );
    let raw_u4 = Bytes::from(
        ChildEntry::from_centroid(u4_c1.clone())
            .encode(&manifest)
            .unwrap(),
    );
    let child_key = Bytes::from(keys::child_entry_key(index(), tree, pk(1), pk(2)));
    assert_eq!(
        InternalBodyBuilder::new(dim, 2)
            .push_raw_page(
                range.start(),
                &manifest,
                1,
                vec![(child_key.clone(), raw_i8)]
            )
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption
    );
    assert_eq!(
        InternalBodyBuilder::new(dim, 3)
            .push_raw_page(range.start(), &manifest, 1, vec![(child_key, raw_u4)])
            .unwrap_err()
            .kind(),
        ErrorKind::Corruption
    );

    // Inline I8 ChildDelta under a level-2 768D parent fails closed as Corruption.
    let wrong_delta = ChildDelta::new_inline(vec![(pk(3), i8_c1)], Vec::new()).unwrap();
    let mut bad_data = BTreeMap::new();
    bad_data.insert(
        keys::child_delta_key(index(), tree, pk(1), 2),
        wrong_delta.encode(&manifest).unwrap(),
    );
    let bad_scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: pk(1),
            header: &next_header,
        },
        Some(cached),
    )
    .unwrap();
    let mut bad_txn = ReadLogicalTxn::for_index(mock_txn(bad_data), &manifest);
    assert_eq!(
        load_bodies_lockstep(
            &mut bad_txn,
            &manifest,
            vec![bad_scan],
            None,
            BODY_SCAN_LIMITS,
            &|| Ok(()),
        )
        .await
        .err()
        .expect("wrong-format inline delta must fail closed")
        .kind(),
        ErrorKind::Corruption
    );
}
