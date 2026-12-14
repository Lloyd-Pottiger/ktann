/// Asserts a centroid code dequantizes to `expected` within `f32` rounding.
fn assert_close(code: crate::search::rabitq::CodeRef<'_>, expected: &[f32]) {
    assert_eq!(code.codes.len(), expected.len());
    for (&c, &e) in code.codes.iter().zip(expected) {
        let got = f64::from(code.scale) * f64::from(c);
        assert!(
            (got - f64::from(e)).abs() <= 1e-6 * f64::from(e).abs().max(1.0),
            "{got} != {e}"
        );
    }
}

use std::collections::BTreeMap;
use std::sync::Arc;

use bytes::Bytes;
use metrics_util::debugging::DebuggingRecorder;

use crate::api::{
    DataType, Error, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
    PartitionKey, Result, TreeId, Value,
};
use crate::observe::test_support::{counter_sum, snapshot_counters};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::ScanLimits;
use crate::storage::digest::MultisetDigest;
use crate::storage::keys;
use crate::storage::test_support::{MockReadTxn, TestRng, id, pk, test_manifest, tid};
use crate::storage::values::{
    ChildEntry, IndexManifest, LeafCenterValue, LeafEntry, PartitionCentroid, PartitionHeader,
    PartitionTransition, PersistentValue, ValueCodec,
};

use super::super::rabitq::{LeafCenter, ValidatedRaBitQ};
use super::{
    BODY_SCAN_LIMITS, BodyEntries, BodyRequest, BodyScan, CacheKey, CacheKeyRef, CachedBody,
    CachedRecordInstall, InternalBody, InternalBodyBuilder, LeafBody, NUM_SHARDS, PartitionCache,
    PartitionKind, body_entry_bytes, load_bodies_lockstep, record_entry_bytes,
};

fn index() -> LogicalIndexId {
    id(7)
}

/// Looks up one body through the production batch path.
fn lookup(cache: &PartitionCache, key: CacheKeyRef<'_>, epoch: u64) -> Option<Arc<CachedBody>> {
    cache
        .lookup_batch(1, |_| (key, epoch))
        .pop()
        .and_then(|lookup| lookup.body)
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

fn key(partition: u64, kind: PartitionKind) -> CacheKey {
    CacheKey::new(index(), tree_id(), pk(partition), kind)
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

fn cached_leaf_body(epoch: u64, ids: &[&[u8]]) -> Arc<CachedBody> {
    let entries: Vec<(Bytes, LeafEntry)> = ids
        .iter()
        .map(|id| (Bytes::copy_from_slice(id), leaf_entry()))
        .collect();
    let leaf = LeafBody::from_test_entries(LeafCenter::origin(1).unwrap(), &[], entries);
    Arc::new(CachedBody::from_leaf_body(epoch, leaf))
}

fn cached_internal_body(epoch: u64, children: &[u64]) -> Arc<CachedBody> {
    let entries: Vec<(PartitionKey, ChildEntry)> = children
        .iter()
        .map(|child| (pk(*child), child_entry()))
        .collect();
    Arc::new(CachedBody::from_internal_body(
        epoch,
        2,
        InternalBody::try_from_child_entries(&entries, 1, &|| Ok(())).unwrap(),
    ))
}

fn empty_tree_body_bytes(body: &CachedBody) -> u64 {
    body_entry_bytes(body.bytes())
}

fn leaf_ids(body: &CachedBody) -> Vec<Bytes> {
    match body.entries() {
        BodyEntries::Leaf { body } => (0..body.len())
            .map(|row| Bytes::copy_from_slice(body.record_id(row)))
            .collect(),
        BodyEntries::Internal { .. } => {
            panic!("expected a leaf body")
        }
    }
}

fn record_install(
    tree: TreeId,
    partition: u64,
    id: &[u8],
    epoch: u64,
    vector: &Arc<[f32]>,
) -> CachedRecordInstall {
    CachedRecordInstall {
        index: index(),
        tree_id: tree,
        partition: pk(partition),
        record_id: Bytes::copy_from_slice(id),
        epoch,
        vector: Arc::clone(vector),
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
    // `large_bytes > capacity / NUM_SHARDS` proves there is no per-shard cap.
    let small = cached_leaf_body(1, &[b"a"]);
    let large_children: Vec<u64> = (1..=512).collect();
    let large = cached_internal_body(1, &large_children);
    let small_bytes = empty_tree_body_bytes(&small);
    let large_bytes = empty_tree_body_bytes(&large);
    let capacity = large_bytes + 4 * small_bytes;
    assert!(large_bytes > capacity / (NUM_SHARDS as u64));

    let cache = PartitionCache::new(capacity);
    for p in 1..=64 {
        cache.install(key(p, PartitionKind::Leaf), Arc::clone(&small));
    }
    let big_key = key(9_999, PartitionKind::Internal);
    cache.install(big_key, Arc::clone(&large));

    assert!(lookup(&cache, big_key.as_ref(), 1).is_some());
    assert!(cache.total_bytes() <= capacity);
    cache.assert_invariants();
}

#[test]
fn batched_lookup_and_install_preserve_order_and_metrics() {
    let cache = PartitionCache::new(1 << 20);
    let k1 = key(1, PartitionKind::Leaf);
    let k2 = key(2, PartitionKind::Leaf);
    let k3 = key(3, PartitionKind::Internal);
    cache.install_batch(vec![
        (k1, cached_leaf_body(5, &[b"a"])),
        (k3, cached_internal_body(7, &[10, 11])),
    ]);

    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let requests = [
        (k1.as_ref(), 5), // hit
        (k1.as_ref(), 6), // stale leaf miss: only its per-entry bytes returned
        (k2.as_ref(), 1), // miss
        (k3.as_ref(), 7), // internal hit
        (k3.as_ref(), 8), // stale internal miss: returned for catch-up
        (k3.as_ref(), 6), // historical snapshot: newer entry is a miss
    ];
    let results = metrics::with_local_recorder(&recorder, || {
        cache.lookup_batch(requests.len(), |i| requests[i])
    });
    let epochs: Vec<_> = results
        .iter()
        .map(|lookup| lookup.body.as_ref().map(|body| body.epoch()))
        .collect();
    assert_eq!(epochs, [Some(5), None, None, Some(7), Some(7), None]);
    // One entry fills one 16-slot FastScan block.
    let leaf = cached_leaf_body(5, &[b"a"]);
    let BodyEntries::Leaf { body } = leaf.entries() else {
        unreachable!("a leaf body");
    };
    let codes = body.codes().heap_bytes() as u64;
    let slot_bytes = body.entry_heap_bytes() - codes + codes.div_ceil(16);
    assert_eq!(body.entry_slot_bytes(), Some(slot_bytes));
    let stale_bytes: Vec<_> = results
        .iter()
        .map(|lookup| lookup.stale_leaf_entry_bytes)
        .collect();
    assert_eq!(
        stale_bytes,
        [None, Some(slot_bytes), None, None, None, None]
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
    let leaf = key(1, PartitionKind::Leaf);
    let internal = key(1, PartitionKind::Internal);

    // Equal epoch hits; borrowed TreeKey lookup matches owned key.
    cache.install(leaf, cached_leaf_body(5, &[b"a"]));
    let hit = lookup(&cache, leaf.as_ref(), 5).expect("equal epoch hit");
    assert_eq!(hit.epoch(), 5);
    assert_eq!(leaf_ids(&hit), vec![Bytes::from_static(b"a")]);

    let tenant_tree = tid(42);
    cache.install(
        CacheKey::new(index(), tenant_tree, pk(4), PartitionKind::Leaf),
        cached_leaf_body(9, &[b"t"]),
    );
    let borrowed = CacheKeyRef::new(index(), tenant_tree, pk(4), PartitionKind::Leaf);
    assert_eq!(
        lookup(&cache, borrowed, 9).expect("borrowed hit").epoch(),
        9
    );
    assert!(lookup(&cache, borrowed, 8).is_none());
    assert!(lookup(&cache, borrowed, 10).is_none());

    // Newer requested epoch reports stale_miss without evicting historical reader.
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        assert!(lookup(&cache, leaf.as_ref(), 6).is_none());
    });
    assert_eq!(
        counter_sum(
            &snapshot_counters(&snapshotter),
            "ktann.cache.lookup",
            &[("result", "stale_miss")]
        ),
        1
    );
    assert!(lookup(&cache, leaf.as_ref(), 5).is_some());

    // Installing epoch 6 replaces epoch 5; historical lookups miss without
    // evicting epoch 6, and older installs never downgrade epoch 6.
    cache.install(leaf, cached_leaf_body(6, &[b"new"]));
    assert!(lookup(&cache, leaf.as_ref(), 5).is_none());
    cache.install(leaf, cached_leaf_body(5, &[b"old"]));
    assert_eq!(
        leaf_ids(&lookup(&cache, leaf.as_ref(), 6).expect("epoch 6 stays")),
        vec![Bytes::from_static(b"new")]
    );
    // Racing equal-epoch install may replace cleanly.
    cache.install(leaf, cached_leaf_body(6, &[b"other"]));
    assert_eq!(
        leaf_ids(&lookup(&cache, leaf.as_ref(), 6).expect("equal replace")),
        vec![Bytes::from_static(b"other")]
    );

    // Leaf and Internal entries on the same PartitionKey stay isolated.
    cache.install(internal, cached_internal_body(6, &[2, 3]));
    assert!(matches!(
        lookup(&cache, leaf.as_ref(), 6).unwrap().entries(),
        BodyEntries::Leaf { .. }
    ));
    assert!(matches!(
        lookup(&cache, internal.as_ref(), 6).unwrap().entries(),
        BodyEntries::Internal { .. }
    ));
    cache.assert_invariants();

    // Zero capacity disables caching completely.
    let disabled = PartitionCache::new(0);
    disabled.install(leaf, cached_leaf_body(1, &[]));
    assert!(
        disabled
            .lookup_batch(1, |_| (leaf.as_ref(), 1))
            .pop()
            .and_then(|lookup| lookup.body)
            .is_none()
    );
    assert_eq!(disabled.len(), 0);
}

#[test]
fn total_bytes_and_intrusive_links_stay_valid_under_churn() {
    let cache = PartitionCache::new(4_096);
    let mut rng = TestRng::new(0x2545_F491);
    for round in 0..200_u64 {
        let partition = rng.next_u32() % 64 + 1;
        let epoch = round + 1;
        let id = [(rng.next_u32() % 26) as u8 + b'a'];
        let key = key(u64::from(partition), PartitionKind::Leaf);
        cache.install(key, cached_leaf_body(epoch, &[&id]));
        assert!(cache.total_bytes() <= cache.capacity_bytes());
        cache.assert_invariants();
        let query_epoch = u64::from(rng.next_u32()) % (epoch + 1);
        if let Some(hit) = lookup(&cache, key.as_ref(), query_epoch) {
            assert_eq!(hit.epoch(), query_epoch);
        }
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
                let key = key(partition, PartitionKind::Leaf);
                if state.is_multiple_of(2) {
                    if let Some(hit) = lookup(&cache, key.as_ref(), epoch) {
                        assert_eq!(hit.epoch(), epoch);
                    }
                } else {
                    cache.install(key, cached_leaf_body(epoch, &[b"x"]));
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("cache thread did not panic");
    }
    cache.assert_invariants();
    // Every remaining entry still validates against its own epoch.
    for partition in 1..=4_u64 {
        for epoch in 1..=8_u64 {
            let key = key(partition, PartitionKind::Leaf);
            if let Some(hit) = lookup(&cache, key.as_ref(), epoch) {
                assert_eq!(hit.epoch(), epoch);
            }
        }
    }
}

/// A cache fixture mock: body loads point-read and scan but never batch.
fn mock_txn(data: BTreeMap<Vec<u8>, Vec<u8>>) -> MockReadTxn {
    MockReadTxn::new(data).with_failing_batch_gets()
}

fn encode(manifest: &IndexManifest, value: &PersistentValue) -> Vec<u8> {
    ValueCodec::for_index(manifest)
        .encode(value)
        .expect("encode test value")
}

/// Encoded rows of one partition's complete view (`Header` and, for a
/// leaf, `LeafCounter`).
fn header_items(
    manifest: &IndexManifest,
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
        .map(|(key, value)| (keys::encode_key(&key).unwrap(), encode(manifest, &value)))
        .collect()
}

/// The origin `LeafCenter` every fixture leaf body starts with.
fn center_item(manifest: &IndexManifest, partition: u64) -> (Vec<u8>, Vec<u8>) {
    let center = LeafCenter::origin(manifest.config().dimension()).expect("origin");
    (
        keys::leaf_center_key(index(), tree_id(), pk(partition)),
        encode(
            manifest,
            &PersistentValue::LeafCenter(LeafCenterValue::new(center)),
        ),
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
    (
        key,
        encode(manifest, &PersistentValue::LeafEntry(leaf_entry())),
    )
}

fn child_item(manifest: &IndexManifest, partition: u64, child: u64) -> (Vec<u8>, Vec<u8>) {
    let key = keys::child_entry_key(index(), tree_id(), pk(partition), pk(child));
    (
        key,
        encode(manifest, &PersistentValue::ChildEntry(child_entry())),
    )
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
) -> Result<(Arc<CachedBody>, MockReadTxn)> {
    let mut txn = ReadLogicalTxn::for_index(mock, manifest);
    let tree = tree_id();
    // Two point reads (the mock fails batch reads so body loading is
    // proven scan-only).
    let [header_key, counter_key] =
        crate::storage::topology::header_keys(manifest.logical_index_id(), tree, pk(partition));
    let header = crate::storage::topology::compose_header(
        txn.get(header_key).await?,
        txn.get(counter_key).await?,
    )?
    .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    let kind = PartitionKind::from_level(header.level());
    let key_ref = CacheKeyRef::new(manifest.logical_index_id(), tree, pk(partition), kind);
    let body = match lookup(cache, key_ref, header.cache_epoch()) {
        Some(hit) if hit.epoch() == header.cache_epoch() => hit,
        stale => {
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
                usize::MAX,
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
        usize::MAX,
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
    assert!(Arc::ptr_eq(&first, &second));

    // Epoch bump forces reload and replaces stale entry.
    mock.data = leaf_data(&manifest, &[b"c"], 12);
    let (reloaded, mock) = load(&cache, &manifest, mock, 1).await.expect("reload");
    assert_eq!(mock.scans, 2);
    assert_eq!(reloaded.epoch(), 12);
    assert_eq!(leaf_ids(&reloaded), vec![Bytes::from_static(b"c")]);
    assert!(lookup(&cache, key(1, PartitionKind::Leaf).as_ref(), 11).is_none());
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
    assert!(Arc::ptr_eq(&empty_first, &empty_second));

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
        let v = encode(&manifest, &PersistentValue::ChildEntry(entry.clone()));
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
            .map(|(key, value)| (keys::encode_key(&key).unwrap(), encode(&manifest, &value))),
    );

    let (body, _) = load(&cache, &manifest, mock_txn(data), 1)
        .await
        .expect("load");
    match body.entries() {
        BodyEntries::Internal { body: entries, .. } => {
            let children: Vec<u64> = entries.keys().iter().map(|key| key.get()).collect();
            assert_eq!(children, vec![2, 3]);
            assert_close(entries.centroid(0), &[2.0]);
            assert_close(entries.centroid(1), &[3.0]);
            assert_eq!(entries.dispersion(0), 0.0);
            assert_eq!(entries.dispersion(1), 0.375);
        }
        BodyEntries::Leaf { .. } => {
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
        usize::MAX,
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
        usize::MAX,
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
    let vec_v1: Arc<[f32]> = Arc::from([1.0_f32, 2.0, 3.0, 4.0]);
    let vec_v2: Arc<[f32]> = Arc::from([9.0_f32, 8.0, 7.0, 6.0]);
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
        assert_eq!(hit[0].as_deref(), Some(vec_v1.as_ref()));

        // Newer epoch 6 observes StaleMiss and replaces epoch 5 on install.
        assert!(cache.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 6)])[0].is_none());
        cache.install_record_batch(vec![record_install(tree, 1, b"r1", 6, &vec_v2)]);

        // Historical snapshot epoch 5 observes Miss and cannot downgrade epoch 6.
        assert!(cache.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 5)])[0].is_none());
        cache.install_record_batch(vec![record_install(tree, 1, b"r1", 5, &vec_v1)]);
        let kept = cache.lookup_record_batch(index(), &[(tree, pk(1), b"r1", 6)]);
        assert_eq!(kept[0].as_deref(), Some(vec_v2.as_ref()));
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
    let vec_a: Arc<[f32]> = Arc::from([1.0_f32]);
    let vec_b: Arc<[f32]> = Arc::from([2.0_f32]);
    let vec_c: Arc<[f32]> = Arc::from([3.0_f32]);

    let cache = PartitionCache::new(1 << 20);
    // Install a LeafBody at the same (index, tree_a, pk(1), epoch=3).
    cache.install(
        CacheKey::new(index(), tree_a, pk(1), PartitionKind::Leaf),
        cached_leaf_body(3, &[b"c"]),
    );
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
    assert_eq!(hits[0].as_deref(), Some(vec_a.as_ref()));
    assert_eq!(hits[1].as_deref(), Some(vec_b.as_ref()));
    assert_eq!(hits[2].as_deref(), Some(vec_c.as_ref()));
    assert!(
        lookup(
            &cache,
            CacheKeyRef::new(index(), tree_a, pk(1), PartitionKind::Leaf),
            3
        )
        .is_some()
    );
    cache.assert_invariants();
}

#[test]
fn internal_body_builder_exact_capacity_preserves_values() {
    let manifest = manifest();
    let tree = tree_id();
    let range =
        crate::storage::LogicalRange::child_entries(&manifest, tree, pk(1)).expect("child range");
    let codec = ValueCodec::for_index(&manifest);
    let n = 300_usize;
    let mut builder = InternalBodyBuilder::new(1, n);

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
        .push_raw_page(range.prefix(), codec, n, items)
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
    let range =
        crate::storage::LogicalRange::child_entries(&manifest, tree, pk(1)).expect("child range");
    let codec = ValueCodec::for_index(&manifest);
    let pair = |child: u64| {
        let (k, v) = child_item(&manifest, 1, child);
        (Bytes::from(k), Bytes::from(v))
    };
    let (e2, e3) = (pair(2), pair(3));

    // Duplicate child key fails closed as Corruption.
    let err = InternalBodyBuilder::new(1, 2)
        .push_raw_page(range.prefix(), codec, 2, vec![e2.clone(), e2.clone()])
        .expect_err("duplicate child key must fail closed");
    assert_eq!(err.kind(), ErrorKind::Corruption);

    // Descending child key across or within a page fails closed as Corruption.
    let mut desc = InternalBodyBuilder::new(1, 2);
    desc.push_raw_page(range.prefix(), codec, 2, vec![e3])
        .expect("first page");
    let err = desc
        .push_raw_page(range.prefix(), codec, 2, vec![e2])
        .expect_err("descending child key must fail closed");
    assert_eq!(err.kind(), ErrorKind::Corruption);
}

#[test]
fn internal_full_eviction_acquires_at_most_one_shard_pass() {
    let body = cached_internal_body(1, &[10, 11, 12, 13]);
    let entry_bytes = empty_tree_body_bytes(&body);
    let capacity = entry_bytes * 64;
    let cache = PartitionCache::new(capacity);

    // Fill every byte of capacity with `Internal` entries spread across shards.
    for p in 1..=64_u64 {
        cache.install(key(p, PartitionKind::Internal), Arc::clone(&body));
    }
    assert_eq!(cache.total_bytes(), capacity);
    cache.assert_invariants();

    // 1. Installing another `Internal` entry into a full-Internal cache must
    //    evict directly from `Internal` without two 16-shard non-internal passes.
    cache.reset_write_lock_acquisitions();
    cache.install(key(10_001, PartitionKind::Internal), Arc::clone(&body));
    let internal_locks = cache.write_lock_acquisitions();
    assert!(
        internal_locks <= NUM_SHARDS,
        "Internal install into full-Internal cache acquired {internal_locks} write locks (> {NUM_SHARDS})"
    );
    assert!(cache.total_bytes() <= capacity);
    cache.assert_invariants();

    // 2. Installing a non-internal `Leaf` entry when `Internal` fills capacity
    //    marks only the newly installed Leaf as protected, so unprotected
    //    non-internal bytes remain 0 and eviction still jumps directly to
    //    `Internal` (<= 16 shard locks, not 32+).
    let leaf = cached_leaf_body(1, &[b"a", b"b", b"c"]);
    cache.reset_write_lock_acquisitions();
    cache.install(key(20_001, PartitionKind::Leaf), leaf);
    let leaf_locks = cache.write_lock_acquisitions();
    assert!(
        leaf_locks <= NUM_SHARDS,
        "Leaf install into full-Internal cache acquired {leaf_locks} write locks (> {NUM_SHARDS})"
    );
    assert!(cache.total_bytes() <= capacity);
    cache.assert_invariants();

    // 3. Even when every resident `Internal` entry is hot (`freq == 1`),
    //    global excess eviction demotes and evicts directly in `Internal`
    //    without any wasted non-internal pass.
    let cache_hot = PartitionCache::new(entry_bytes * 32);
    for p in 1..=32_u64 {
        let k = key(p, PartitionKind::Internal);
        cache_hot.install(k, Arc::clone(&body));
        // Bump frequency once so `evict_local_shard` demotes and falls through
        // to `evict_global_excess`.
        assert!(lookup(&cache_hot, k.as_ref(), 1).is_some());
    }
    cache_hot.reset_write_lock_acquisitions();
    cache_hot.install(key(30_001, PartitionKind::Internal), Arc::clone(&body));
    let hot_locks = cache_hot.write_lock_acquisitions();
    assert!(
        hot_locks <= NUM_SHARDS * 2,
        "hot-Internal fallback acquired {hot_locks} write locks (expected <= 2 passes of Internal, no wasted non-internal passes)"
    );
    assert!(cache_hot.total_bytes() <= entry_bytes * 32);
    cache_hot.assert_invariants();
}

#[test]
fn one_hit_record_churn_preserves_leaves_avoids_write_locks_and_bounds_metadata() {
    let tree = tree_id();
    let vec_data: Arc<[f32]> = Arc::from(vec![1.0_f32; 64]);
    let rec_bytes = record_entry_bytes(8, vec_data.len());
    let leaf = cached_leaf_body(1, &[b"a", b"b", b"c", b"d"]);
    let leaf_bytes = empty_tree_body_bytes(&leaf);

    // 1. Residual-capacity regime: 16 leaves + room for ~64 records.
    let leaf_count = 16_u64;
    let capacity = leaf_bytes * leaf_count + rec_bytes * 64;
    let cache = PartitionCache::new(capacity);

    for p in 1..=leaf_count {
        let k = key(p, PartitionKind::Leaf);
        cache.install(k, Arc::clone(&leaf));
    }
    // Fill residual capacity with initial records so the cache reaches full.
    for i in 0..80_u64 {
        let id = i.to_be_bytes();
        cache.install_record_batch(vec![record_install(tree, 1, &id, 1, &vec_data)]);
    }
    assert!(cache.total_bytes() <= capacity);

    // Pump 2,000 distinct 1-hit records across batches (simulating random
    // rerank misses at scale).
    cache.reset_write_lock_acquisitions();
    for batch_start in (1_000..3_000_u64).step_by(32) {
        let batch: Vec<_> = (batch_start..batch_start + 32)
            .map(|i| {
                let id = i.to_be_bytes();
                record_install(tree, 1, &id, 1, &vec_data)
            })
            .collect();
        cache.install_record_batch(batch);
    }
    let churn_write_locks = cache.write_lock_acquisitions();
    // Without the lock-free doorkeeper, 63 batches x 16 shards = ~1,008 write
    // locks (plus global eviction locks). With doorkeeper gating, almost all
    // 1-hit records are rejected lock-free.
    assert!(
        churn_write_locks < 250,
        "1-hit record churn acquired {churn_write_locks} shard write locks; expected doorkeeper gating"
    );

    // Every single Leaf must still be a 100% cache hit despite 2,000 record installs.
    for p in 1..=leaf_count {
        assert!(
            lookup(&cache, key(p, PartitionKind::Leaf).as_ref(), 1).is_some(),
            "Leaf {p} was displaced by Record churn"
        );
    }

    // 2nd-touch hot records ARE admitted into the residual Record queue and hit.
    let hot_id = 999_999_u64.to_be_bytes();
    cache.install_record_batch(vec![record_install(tree, 1, &hot_id, 1, &vec_data)]);
    cache.install_record_batch(vec![record_install(tree, 1, &hot_id, 1, &vec_data)]);
    let hit = cache.lookup_record_batch(index(), &[(tree, pk(1), &hot_id, 1)]);
    assert_eq!(hit[0].as_deref(), Some(vec_data.as_ref()));

    // Dense slot tables keep spare capacity strictly bounded under Record churn.
    let (live, slot_cap) = cache.slot_capacity_stats();
    assert!(
        slot_cap <= live * 4 + NUM_SHARDS * 256,
        "slot capacity ({slot_cap}) grew unbounded relative to live slots ({live})"
    );
    cache.assert_invariants();

    // 2. Tight-cache regime: Leaves fill 100% of capacity -> Record admission
    //    rejects immediately with 0 write locks and 0 Leaf evictions.
    let tight_cap = leaf_bytes * 16;
    let tight = PartitionCache::new(tight_cap);
    for p in 1..=16_u64 {
        tight.install(key(p, PartitionKind::Leaf), Arc::clone(&leaf));
    }
    tight.reset_write_lock_acquisitions();
    for round in 0..4_u64 {
        let batch: Vec<_> = (0..64_u64)
            .map(|i| {
                let id = (round * 100 + i).to_be_bytes();
                record_install(tree, 1, &id, 1, &vec_data)
            })
            .collect();
        tight.install_record_batch(batch);
    }
    assert_eq!(
        tight.write_lock_acquisitions(),
        0,
        "Record installs must take zero shard write locks when Leaves fill capacity"
    );
    for p in 1..=16_u64 {
        assert!(lookup(&tight, key(p, PartitionKind::Leaf).as_ref(), 1).is_some());
    }
    tight.assert_invariants();
}

#[test]
fn probe_leaf_batch_reports_residency_without_metrics_or_cross_tier_leakage() {
    let tree = tree_id();
    let cache = PartitionCache::new(1 << 20);
    let vec_data: Arc<[f32]> = Arc::from([1.0_f32; 8]);
    cache.install(key(1, PartitionKind::Leaf), cached_leaf_body(5, &[b"a"]));
    cache.install(
        key(2, PartitionKind::Internal),
        cached_internal_body(5, &[10]),
    );
    cache.install_record_batch(vec![record_install(tree, 3, b"r1", 5, &vec_data)]);

    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let present = metrics::with_local_recorder(&recorder, || {
        cache.probe_leaf_batch(
            index(),
            &[(tree, pk(1)), (tree, pk(2)), (tree, pk(3)), (tree, pk(4))],
        )
    });
    assert_eq!(present, vec![true, false, false, false]);
    assert_eq!(
        counter_sum(&snapshot_counters(&snapshotter), "ktann.cache.lookup", &[]),
        0,
        "probe_leaf_batch must not emit cache lookup metrics"
    );

    let disabled = PartitionCache::new(0);
    assert_eq!(
        disabled.probe_leaf_batch(index(), &[(tree, pk(1)), (tree, pk(2))]),
        vec![false, false]
    );
    cache.assert_invariants();
}

#[test]
fn internal_growth_evicts_records_then_leaves_before_internal() {
    let tree = tree_id();
    let vec_data: Arc<[f32]> = Arc::from([1.0_f32; 64]);
    let rec_bytes = record_entry_bytes(2, vec_data.len());
    let leaf = cached_leaf_body(1, &[b"a", b"b", b"c", b"d"]);
    let leaf_bytes = empty_tree_body_bytes(&leaf);
    let internal = cached_internal_body(1, &[10, 11, 12, 13]);
    let internal_bytes = empty_tree_body_bytes(&internal);

    // Capacity holds 1 Internal + 2 Leaves + 4 Records.
    let capacity = internal_bytes + leaf_bytes * 2 + rec_bytes * 4;
    let cache = PartitionCache::new(capacity);
    cache.install(key(1, PartitionKind::Internal), Arc::clone(&internal));
    cache.install(key(10, PartitionKind::Leaf), Arc::clone(&leaf));
    cache.install(key(11, PartitionKind::Leaf), Arc::clone(&leaf));
    for i in 0..4_u8 {
        cache.install_record_batch(vec![record_install(tree, 10, &[b'r', i], 1, &vec_data)]);
    }
    cache.assert_invariants();

    // Installing a second Internal body must reclaim Records and Leaves first,
    // preserving the existing Internal body.
    cache.install(key(2, PartitionKind::Internal), Arc::clone(&internal));
    assert!(lookup(&cache, key(1, PartitionKind::Internal).as_ref(), 1).is_some());
    assert!(lookup(&cache, key(2, PartitionKind::Internal).as_ref(), 1).is_some());
    assert!(cache.total_bytes() <= capacity);
    cache.assert_invariants();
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
    let leaf_body = cached_leaf_body(5, &[b"a"]);
    cache.install(key(10, PartitionKind::Leaf), Arc::clone(&leaf_body));
    let from_body = cache
        .lookup_leaf_center(index(), tree, pk(10))
        .expect("fallback to LeafBody center");
    let BodyEntries::Leaf { body: leaf } = leaf_body.entries() else {
        panic!("expected leaf body");
    };
    assert_eq!(from_body.as_ref(), leaf.center());
    assert_eq!(cache.leaf_center_len(), 0);

    // Dedicated immutable `LeafCenter` tier stores entries independently of
    // search body accounting and evicts strictly by LogicalIndexId.
    let before_body_bytes = cache.total_bytes();
    cache.install_leaf_centers(index(), [(tree, pk(1), Arc::clone(&c1))]);
    cache.install_leaf_centers(other_index, [(tree, pk(1), Arc::clone(&c2))]);
    assert_eq!(cache.total_bytes(), before_body_bytes);
    assert_eq!(cache.leaf_center_len(), 2);
    assert!(cache.leaf_center_bytes() > 0);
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

/// Field-heavy leaves whose bodies far exceed their admission estimate still
/// keep every lockstep round within twice the wave's byte cap (plus one
/// oversized first item per leg): each leg pages an even share, and unfinished
/// legs continue in later rounds. Without a cap, one round reads every body
/// whole.
#[tokio::test]
async fn field_heavy_lockstep_rounds_stay_within_twice_the_wave_byte_cap() {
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
    let (leaves, entries) = (4_u64, 100_u32);
    let mut data = BTreeMap::new();
    for partition in 1..=leaves {
        let (key, value) = center_item(&manifest, partition);
        data.insert(key, value);
        for id in 0..entries {
            // About 4 KiB of maximal string fields per entry.
            let blob = Value::String("x".repeat(1_024));
            let entry = LeafEntry::new(vec![blob; 4], code.clone());
            let key = keys::leaf_entry_key(
                index(),
                tree_id(),
                pk(partition),
                &Bytes::copy_from_slice(&id.to_be_bytes()),
            )
            .expect("leaf entry key");
            data.insert(key, encode(&manifest, &PersistentValue::LeafEntry(entry)));
        }
    }
    let max_item = data.iter().map(|(k, v)| k.len() + v.len()).max().unwrap();
    let counts = vec![entries; leaves as usize];
    let cap = 256 * 1024;
    let mut per_round = Vec::new();
    for round_bytes in [cap, usize::MAX] {
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data.clone()), &manifest);
        let bodies = load_bodies_lockstep(
            &mut txn,
            &manifest,
            leaf_scans(&manifest, &counts, 11),
            None,
            BODY_SCAN_LIMITS,
            round_bytes,
            &|| Ok(()),
        )
        .await
        .expect("field-heavy load");
        assert!(
            bodies
                .iter()
                .all(|body| leaf_ids(body).len() == entries as usize)
        );
        per_round.push(txn.into_raw().batch_scan_bytes);
    }
    let total: usize = data.iter().map(|(k, v)| k.len() + v.len()).sum();
    assert!(total > 6 * cap, "the fixture must exceed twice the cap");
    let bound = 2 * cap + leaves as usize * max_item;
    assert!(per_round[0].len() > 1 && per_round[0].iter().all(|&bytes| bytes <= bound));
    assert_eq!(per_round[0].iter().sum::<usize>(), total);
    assert_eq!(per_round[1], vec![total]);
}

/// Common shapes keep one lockstep round per cold wave: a wave of near-full
/// default-capacity (512-entry) leaves admitted under the 64 MiB cap by
/// [`LeafSizeObserver`] gives each leg a page share that holds a whole raw leaf
/// with Record IDs up to 64 bytes at 768, 1,536, and 3,072 dimensions.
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
        let estimate = super::leaf_body_estimate(&manifest, 512, 0);
        // Legs one wave admits: at most `BODY_PREFETCH_BATCH`, and as many
        // estimated full leaves as fit the cap.
        let legs = (cap / estimate).min(super::BODY_PREFETCH_BATCH);
        for id_len in [36_usize, 64] {
            let entries = 510_u32;
            let (key, value) = center_item(&manifest, 1);
            let mut data = BTreeMap::from([(key, value)]);
            for i in 0..entries {
                let mut id = vec![b'r'; id_len];
                id[..4].copy_from_slice(&i.to_be_bytes());
                let key = keys::leaf_entry_key(index(), tree_id(), pk(1), &Bytes::from(id))
                    .expect("leaf entry key");
                let entry = LeafEntry::new(Vec::new(), code.clone());
                data.insert(key, encode(&manifest, &PersistentValue::LeafEntry(entry)));
            }
            let raw: usize = data.iter().map(|(k, v)| k.len() + v.len()).sum();
            assert!(
                raw <= estimate,
                "{dimension}D/{id_len}B: {raw} > {estimate}"
            );
            // One leg alone under `cap / legs` gets the page share each of
            // `legs` legs gets under `cap`.
            let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                leaf_scans(&manifest, &[entries], 3),
                None,
                BODY_SCAN_LIMITS,
                cap / legs,
                &|| Ok(()),
            )
            .await
            .expect("near-full leaf load");
            assert_eq!(
                txn.into_raw().scans,
                1,
                "{dimension}D/{id_len}B leaf of {raw} bytes must load in one round"
            );
        }
    }
}

/// Under a wave cap far below one Leaf Entry, each leg still pages at least one
/// FastScan block of static entry allowances, so a full 768D leaf loads in about
/// `entries / BLOCK` rounds rather than one entry per round.
#[tokio::test]
async fn tiny_wave_caps_page_whole_blocks_of_leaf_entries() {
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
        data.insert(key, encode(&manifest, &PersistentValue::LeafEntry(entry)));
    }
    let max_item = data.iter().map(|(k, v)| k.len() + v.len()).max().unwrap();
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
    load_bodies_lockstep(
        &mut txn,
        &manifest,
        leaf_scans(&manifest, &[entries], 3),
        None,
        BODY_SCAN_LIMITS,
        1,
        &|| Ok(()),
    )
    .await
    .expect("tiny-cap leaf load");
    let raw = txn.into_raw();
    let block = crate::search::rabitq::BLOCK;
    assert!(
        raw.scans <= (entries as usize).div_ceil(block) + 2,
        "{} rounds",
        raw.scans
    );
    let floor = super::leaf_body_estimate(&manifest, block, 0) - (2 * dimension + 64);
    assert!(
        raw.batch_scan_bytes
            .iter()
            .all(|&bytes| bytes <= floor + max_item)
    );
}

/// Raw 128D leaf bodies of `counts` entries each, with 16-byte Record IDs and
/// 15 all-NULL `I64`/`F64` fields, loaded and decoded; returns the decoded
/// bodies and each body's raw bytes per Leaf Entry.
async fn all_null_numeric_leaves(
    manifest: &IndexManifest,
    counts: &[u32],
) -> (Vec<Arc<CachedBody>>, Vec<u64>) {
    let dimension = manifest.config().dimension();
    let vector: Vec<f32> = (0..dimension).map(|d| (d % 5) as f32 - 2.0).collect();
    let code = ValidatedRaBitQ::encode_origin(&vector)
        .map(ValidatedRaBitQ::into_bytes)
        .expect("code");
    let mut data = BTreeMap::new();
    let mut raw_per_entry = Vec::new();
    for (i, &count) in counts.iter().enumerate() {
        let partition = i as u64 + 1;
        let (key, value) = center_item(manifest, partition);
        data.insert(key, value);
        let mut raw = 0;
        for row in 0..count {
            let mut id = vec![b'r'; 16];
            id[..4].copy_from_slice(&row.to_be_bytes());
            let key = keys::leaf_entry_key(index(), tree_id(), pk(partition), &Bytes::from(id))
                .expect("leaf entry key");
            let entry = LeafEntry::new(vec![Value::Null; 15], code.clone());
            let value = encode(manifest, &PersistentValue::LeafEntry(entry));
            raw += (key.len() + value.len()) as u64;
            data.insert(key, value);
        }
        raw_per_entry.push(raw.div_ceil(u64::from(count)));
    }
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), manifest);
    let bodies = load_bodies_lockstep(
        &mut txn,
        manifest,
        leaf_scans(manifest, counts, 3),
        None,
        BODY_SCAN_LIMITS,
        usize::MAX,
        &|| Ok(()),
    )
    .await
    .expect("all-NULL leaf load");
    (bodies, raw_per_entry)
}

/// NULL numeric fields take one raw byte but eight decoded bytes plus a null
/// bit, so the static per-entry allowance counts each non-Tree-Key field's
/// decoded fixed width: a leaf estimated from its raw first-page evidence
/// still covers its decoded entries. A decoded body's own per-entry figure
/// counts its variable bytes per actual entry, so a 17-entry body (padded to
/// 32 slots) sizes a full 32-entry body of the same entries.
#[tokio::test]
async fn leaf_estimates_cover_decoded_null_columns_and_partial_blocks() {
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
    let (bodies, raw_per_entry) = all_null_numeric_leaves(&manifest, &[17, 32]).await;
    let center = 2 * dimension + 64;
    let entry_heap = |body: &CachedBody| -> (u64, Option<u64>, u64) {
        let BodyEntries::Leaf { body } = body.entries() else {
            unreachable!("a leaf body");
        };
        (
            body.entry_heap_bytes(),
            body.entry_slot_bytes(),
            body.codes().heap_bytes() as u64,
        )
    };
    let (heap_17, slot_17, codes_17) = entry_heap(&bodies[0]);
    let (heap_32, _, _) = entry_heap(&bodies[1]);
    for (count, heap, raw) in [
        (17, heap_17, raw_per_entry[0]),
        (32, heap_32, raw_per_entry[1]),
    ] {
        let estimate = (super::leaf_body_estimate(&manifest, count, raw) - center) as u64;
        assert!(
            raw < heap / count as u64,
            "raw {raw} must undercount decoded bytes"
        );
        assert!(estimate >= heap, "{count} entries: {estimate} < {heap}");
    }
    assert_eq!(
        slot_17,
        Some((heap_17 - codes_17).div_ceil(17) + codes_17.div_ceil(32))
    );
    let own = super::leaf_body_estimate(&manifest, 32, slot_17.unwrap()) - center;
    assert!(own as u64 >= heap_32, "{own} < {heap_32}");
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
    let codec = ValueCodec::for_index(&manifest);
    let tree = tree_id();
    let count = 3_000_usize;
    let centroid = PartitionCentroid::new(&vec![0.25_f32; 768]).expect("centroid");
    let raw_value = codec
        .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
            centroid.clone(),
        )))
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
        2,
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
    let loaded = load_bodies_lockstep(
        &mut txn,
        &manifest,
        vec![scan],
        Some(&cache),
        BODY_SCAN_LIMITS,
        super::BODY_PREFETCH_MAX_BYTES,
        &|| Ok(()),
    )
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
