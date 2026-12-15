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
    PartitionHeader, PartitionTransition, PersistentValue, ValueCodec, child_entry_digest,
};

use super::super::rabitq::{LeafCenter, ValidatedRaBitQ};
use super::{
    BODY_SCAN_LIMITS, BodyEntries, BodyKind, BodyRequest, BodyScan, BodyWave, CacheKey, CachedBody,
    CachedRecordInstall, InternalBody, InternalBodyBuilder, LeafBody, MIN_LEG_PAGE_BYTES,
    NUM_SHARDS, PartitionCache, body_entry_bytes, load_bodies_lockstep, record_entry_bytes,
    take_wave_peaks,
};

fn index() -> LogicalIndexId {
    id(7)
}

/// Looks up one body through the production batch path.
fn lookup(cache: &PartitionCache, key: CacheKey, epoch: u64) -> Option<Arc<CachedBody>> {
    cache.lookup_batch(1, |_| (key, epoch)).pop().flatten()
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

fn key(partition: u64, kind: BodyKind) -> CacheKey {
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
        cache.install(key(p, BodyKind::Leaf), Arc::clone(&small));
    }
    let big_key = key(9_999, BodyKind::Internal);
    cache.install(big_key, Arc::clone(&large));

    assert!(lookup(&cache, big_key, 1).is_some());
    assert!(cache.total_bytes() <= capacity);
    cache.assert_invariants();
}

#[test]
fn batched_lookup_and_install_preserve_order_and_metrics() {
    let cache = PartitionCache::new(1 << 20);
    let k1 = key(1, BodyKind::Leaf);
    let k2 = key(2, BodyKind::Leaf);
    let k3 = key(3, BodyKind::Internal);
    cache.install_batch(vec![
        (k1, cached_leaf_body(5, &[b"a"])),
        (k3, cached_internal_body(7, &[10, 11])),
    ]);

    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    let requests = [
        (k1, 5), // hit
        (k1, 6), // stale leaf miss: never returned
        (k2, 1), // miss
        (k3, 7), // internal hit
        (k3, 8), // stale internal miss: returned for catch-up
        (k3, 6), // historical snapshot: newer entry is a miss
    ];
    let results = metrics::with_local_recorder(&recorder, || {
        cache.lookup_batch(requests.len(), |i| requests[i])
    });
    let epochs: Vec<_> = results
        .iter()
        .map(|body| body.as_ref().map(|body| body.epoch()))
        .collect();
    assert_eq!(epochs, [Some(5), None, None, Some(7), Some(7), None]);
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
    let leaf = key(1, BodyKind::Leaf);
    let internal = key(1, BodyKind::Internal);

    // Equal epoch hits.
    cache.install(leaf, cached_leaf_body(5, &[b"a"]));
    let hit = lookup(&cache, leaf, 5).expect("equal epoch hit");
    assert_eq!(hit.epoch(), 5);
    assert_eq!(leaf_ids(&hit), vec![Bytes::from_static(b"a")]);

    let tenant = CacheKey::new(index(), tid(42), pk(4), BodyKind::Leaf);
    cache.install(tenant, cached_leaf_body(9, &[b"t"]));
    assert_eq!(lookup(&cache, tenant, 9).expect("tenant hit").epoch(), 9);
    assert!(lookup(&cache, tenant, 8).is_none());
    assert!(lookup(&cache, tenant, 10).is_none());

    // Newer requested epoch reports stale_miss without evicting historical reader.
    let recorder = DebuggingRecorder::new();
    let snapshotter = recorder.snapshotter();
    metrics::with_local_recorder(&recorder, || {
        assert!(lookup(&cache, leaf, 6).is_none());
    });
    assert_eq!(
        counter_sum(
            &snapshot_counters(&snapshotter),
            "ktann.cache.lookup",
            &[("result", "stale_miss")]
        ),
        1
    );
    assert!(lookup(&cache, leaf, 5).is_some());

    // Installing epoch 6 replaces epoch 5; historical lookups miss without
    // evicting epoch 6, and older installs never downgrade epoch 6.
    cache.install(leaf, cached_leaf_body(6, &[b"new"]));
    assert!(lookup(&cache, leaf, 5).is_none());
    cache.install(leaf, cached_leaf_body(5, &[b"old"]));
    assert_eq!(
        leaf_ids(&lookup(&cache, leaf, 6).expect("epoch 6 stays")),
        vec![Bytes::from_static(b"new")]
    );
    // Racing equal-epoch install may replace cleanly.
    cache.install(leaf, cached_leaf_body(6, &[b"other"]));
    assert_eq!(
        leaf_ids(&lookup(&cache, leaf, 6).expect("equal replace")),
        vec![Bytes::from_static(b"other")]
    );

    // Leaf and Internal entries on the same PartitionKey stay isolated.
    cache.install(internal, cached_internal_body(6, &[2, 3]));
    assert!(matches!(
        lookup(&cache, leaf, 6).unwrap().entries(),
        BodyEntries::Leaf { .. }
    ));
    assert!(matches!(
        lookup(&cache, internal, 6).unwrap().entries(),
        BodyEntries::Internal { .. }
    ));
    cache.assert_invariants();

    // Zero capacity disables caching completely.
    let disabled = PartitionCache::new(0);
    disabled.install(leaf, cached_leaf_body(1, &[]));
    assert!(
        disabled
            .lookup_batch(1, |_| (leaf, 1))
            .pop()
            .flatten()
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
        let key = key(u64::from(partition), BodyKind::Leaf);
        cache.install(key, cached_leaf_body(epoch, &[&id]));
        assert!(cache.total_bytes() <= cache.capacity_bytes());
        cache.assert_invariants();
        let query_epoch = u64::from(rng.next_u32()) % (epoch + 1);
        if let Some(hit) = lookup(&cache, key, query_epoch) {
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
                let key = key(partition, BodyKind::Leaf);
                if state.is_multiple_of(2) {
                    if let Some(hit) = lookup(&cache, key, epoch) {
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
            let key = key(partition, BodyKind::Leaf);
            if let Some(hit) = lookup(&cache, key, epoch) {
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
    let kind = BodyKind::from_level(header.level());
    let cache_key = CacheKey::new(manifest.logical_index_id(), tree, pk(partition), kind);
    let body = match lookup(cache, cache_key, header.cache_epoch()) {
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
                None,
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
        None,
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
    assert!(lookup(&cache, key(1, BodyKind::Leaf), 11).is_none());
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
        None,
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
        None,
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
        CacheKey::new(index(), tree_a, pk(1), BodyKind::Leaf),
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
            CacheKey::new(index(), tree_a, pk(1), BodyKind::Leaf),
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
        cache.install(key(p, BodyKind::Internal), Arc::clone(&body));
    }
    assert_eq!(cache.total_bytes(), capacity);
    cache.assert_invariants();

    // 1. Installing another `Internal` entry into a full-Internal cache must
    //    evict directly from `Internal` without two 16-shard non-internal passes.
    cache.reset_write_lock_acquisitions();
    cache.install(key(10_001, BodyKind::Internal), Arc::clone(&body));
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
    cache.install(key(20_001, BodyKind::Leaf), leaf);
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
        let k = key(p, BodyKind::Internal);
        cache_hot.install(k, Arc::clone(&body));
        // Bump frequency once so `evict_local_shard` demotes and falls through
        // to `evict_global_excess`.
        assert!(lookup(&cache_hot, k, 1).is_some());
    }
    cache_hot.reset_write_lock_acquisitions();
    cache_hot.install(key(30_001, BodyKind::Internal), Arc::clone(&body));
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
        let k = key(p, BodyKind::Leaf);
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
            lookup(&cache, key(p, BodyKind::Leaf), 1).is_some(),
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
        tight.install(key(p, BodyKind::Leaf), Arc::clone(&leaf));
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
        assert!(lookup(&tight, key(p, BodyKind::Leaf), 1).is_some());
    }
    tight.assert_invariants();
}

#[test]
fn probe_leaf_batch_reports_residency_without_metrics_or_cross_tier_leakage() {
    let tree = tree_id();
    let cache = PartitionCache::new(1 << 20);
    let vec_data: Arc<[f32]> = Arc::from([1.0_f32; 8]);
    cache.install(key(1, BodyKind::Leaf), cached_leaf_body(5, &[b"a"]));
    cache.install(key(2, BodyKind::Internal), cached_internal_body(5, &[10]));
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
    cache.install(key(1, BodyKind::Internal), Arc::clone(&internal));
    cache.install(key(10, BodyKind::Leaf), Arc::clone(&leaf));
    cache.install(key(11, BodyKind::Leaf), Arc::clone(&leaf));
    for i in 0..4_u8 {
        cache.install_record_batch(vec![record_install(tree, 10, &[b'r', i], 1, &vec_data)]);
    }
    cache.assert_invariants();

    // Installing a second Internal body must reclaim Records and Leaves first,
    // preserving the existing Internal body.
    cache.install(key(2, BodyKind::Internal), Arc::clone(&internal));
    assert!(lookup(&cache, key(1, BodyKind::Internal), 1).is_some());
    assert!(lookup(&cache, key(2, BodyKind::Internal), 1).is_some());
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
    cache.install(key(10, BodyKind::Leaf), Arc::clone(&leaf_body));
    let from_body = cache
        .lookup_leaf_center(index(), tree, pk(10))
        .expect("fallback to LeafBody center");
    let BodyEntries::Leaf { body: leaf } = leaf_body.entries() else {
        panic!("expected leaf body");
    };
    assert_eq!(from_body.as_ref(), leaf.center());
    assert_eq!(cache.leaf_center_len(), 0);

    // Dedicated immutable `LeafCenter` tier is accounted inside `capacity_bytes`
    // and evicts strictly by LogicalIndexId.
    let before_body_bytes = cache.total_bytes();
    cache.install_leaf_centers(index(), [(tree, pk(1), Arc::clone(&c1))]);
    cache.install_leaf_centers(other_index, [(tree, pk(1), Arc::clone(&c2))]);
    assert_eq!(cache.leaf_center_len(), 2);
    assert!(cache.leaf_center_bytes() > 0);
    assert_eq!(
        cache.total_bytes(),
        before_body_bytes + cache.leaf_center_bytes()
    );
    assert!(cache.total_bytes() <= cache.capacity_bytes());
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
) -> (Vec<Arc<CachedBody>>, MockReadTxn, Vec<usize>) {
    let mut txn = ReadLogicalTxn::for_index(mock_txn(data), manifest);
    let mut wave = BodyWave::new(scans, BODY_SCAN_LIMITS, cap);
    let (mut bodies, mut groups) = (Vec::new(), Vec::new());
    while !wave.is_empty() {
        let group = wave
            .next_group(&mut txn, manifest, None, None, &|| Ok(()))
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
            data.insert(key, encode(&manifest, &PersistentValue::LeafEntry(entry)));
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
        None,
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
            data.insert(key, encode(&manifest, &PersistentValue::LeafEntry(entry)));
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
            None,
            &|| Ok(()),
        )
        .await
        .expect("near-full leaf load")
        .pop()
        .unwrap();
        assert_eq!(txn.into_raw().scans, 1, "{dimension}D leaf of {raw} bytes");
        let decoded = body.bytes() as usize;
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
        data.insert(key, encode(&manifest, &PersistentValue::LeafEntry(entry)));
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
            data.insert(key, encode(&manifest, &PersistentValue::LeafEntry(entry)));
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
        .map(|body| body.bytes() as usize)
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
    let codec = ValueCodec::for_index(&manifest);
    let centroid = PartitionCentroid::new(&vec![0.25_f32; 768]).expect("centroid");
    let raw_value = codec
        .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(
            centroid.clone(),
        )))
        .expect("encode child entry");
    let (internals, children) = (8_u64, 600_u32);
    let mut data = BTreeMap::new();
    let mut scans = Vec::new();
    for partition in 1..=internals {
        let mut digest = MultisetDigest::ZERO;
        for idx in 0..u64::from(children) {
            let child = pk(1_000 * partition + idx);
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
    let bound = InternalBody::checked_bytes(children as usize, 768).unwrap();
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

/// Pins the one-round cliff of a 512-leg 3,072-D wave: the per-leg share is
/// `2 * cap / 512`, and leaves about 5% larger than it are all unfinished
/// after round one, holding about twice the cap. The re-check then keeps the
/// prefix fitting the cap and discards the rest's first pages, so the wave
/// takes four rounds and reads about 1.5 times its bodies. The cap is scaled
/// to 16 MiB (share = `MIN_LEG_PAGE_BYTES`) so the fixture stays small; the
/// geometry is the same as 64 MiB with 257 KB leaves.
#[tokio::test]
async fn wave_of_512_leaves_just_over_their_share_pins_the_one_round_cliff() {
    let dimension = 3_072;
    let manifest = test_manifest(
        7,
        IndexConfig::new(dimension, Metric::L2).expect("config"),
        [7; 32],
    );
    let vector: Vec<f32> = (0..dimension).map(|d| (d % 7) as f32 - 3.0).collect();
    let code = ValidatedRaBitQ::encode_origin(&vector)
        .map(ValidatedRaBitQ::into_bytes)
        .expect("code");
    let value = encode(
        &manifest,
        &PersistentValue::LeafEntry(LeafEntry::new(Vec::new(), code)),
    );
    let (cap, legs) = (16 << 20, super::BODY_PREFETCH_BATCH);
    let share = super::leg_scan_limits(BODY_SCAN_LIMITS, cap, legs).byte_limit;
    assert_eq!(
        (share, super::max_round_legs(cap)),
        (MIN_LEG_PAGE_BYTES, legs)
    );
    let center = center_item(&manifest, 1);
    let entry_raw = 27 + 64 + value.len();
    let entries = ((share * 105 / 100 - center.0.len() - center.1.len()) / entry_raw) as u32;
    let mut data = BTreeMap::new();
    for partition in 1..=legs as u64 {
        let (key, center) = center_item(&manifest, partition);
        data.insert(key, center);
        for i in 0..entries {
            let mut id = vec![b'r'; 64];
            id[..4].copy_from_slice(&i.to_be_bytes());
            let key = keys::leaf_entry_key(index(), tree_id(), pk(partition), &Bytes::from(id))
                .expect("leaf entry key");
            data.insert(key, value.clone());
        }
    }
    let total: usize = data.iter().map(|(k, v)| k.len() + v.len()).sum();
    let leaf_raw = total / legs;
    assert!(
        (share * 104 / 100..share * 106 / 100).contains(&leaf_raw),
        "leaf {leaf_raw} vs share {share}"
    );
    let counts = vec![entries; legs];
    take_wave_peaks();
    let (bodies, raw, groups) =
        load_wave(&manifest, data, leaf_scans(&manifest, &counts, 3), cap).await;
    let (held, entering) = take_wave_peaks();
    assert_eq!(bodies.len(), legs);
    let read: usize = raw.batch_scan_bytes.iter().sum();
    assert_eq!(
        raw.batch_scan_sizes.len(),
        4,
        "rounds {:?}",
        raw.batch_scan_sizes
    );
    assert!(
        (total * 14 / 10..total * 16 / 10).contains(&read),
        "read {read} of {total}"
    );
    assert_eq!(groups.len(), 3, "groups {groups:?}");
    assert!(held > 2 * cap - cap / 8, "round one held {held}");
    assert!(
        entering <= cap,
        "a group entered a round holding {entering}"
    );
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
            data.insert(key, encode(&manifest, &PersistentValue::LeafEntry(entry)));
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
            wave.next_group(&mut txn, &manifest, None, None, &|| Ok(()))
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
        attempts.iter().any(|&reads| reads > 2),
        "some leaf is discarded more than once: {attempts:?}"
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
    let mut wave = BodyWave::new(vec![scan], BODY_SCAN_LIMITS, super::BODY_PREFETCH_MAX_BYTES);
    let loaded = wave
        .next_group(&mut txn, &manifest, Some(&cache), None, &|| Ok(()))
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

#[test]
fn partition_cache_accounts_leaf_centers_within_capacity_and_preserves_tier_priority() {
    let tree = tree_id();
    let vec_1d: Arc<[f32]> = Arc::from([1.0_f32]);

    // Disabled cache (`capacity_bytes == 0`) disables all four tiers.
    let disabled = PartitionCache::new(0);
    let c = Arc::new(LeafCenter::quantize(&[1.0_f32, 2.0, 3.0, 4.0]).expect("center"));
    disabled.install(key(1, BodyKind::Internal), cached_internal_body(1, &[2, 3]));
    disabled.install(key(2, BodyKind::Leaf), cached_leaf_body(1, &[b"a"]));
    disabled.install_record_batch(vec![record_install(tree, 2, b"a", 1, &vec_1d)]);
    disabled.install_leaf_centers(index(), [(tree, pk(2), Arc::clone(&c))]);
    assert_eq!(disabled.total_bytes(), 0);
    assert_eq!(disabled.leaf_center_bytes(), 0);
    disabled.assert_invariants();

    // Small capacity: Internal + Leaf + Record + LeafCenter <= partition_cache_bytes,
    // and LeafCenter never displaces Internal while Internal displaces LeafCenter.
    let internal = cached_internal_body(1, &[10, 11, 12, 13]);
    let leaf = cached_leaf_body(1, &[b"a", b"b"]);
    let internal_bytes = empty_tree_body_bytes(&internal);
    let leaf_bytes = empty_tree_body_bytes(&leaf);
    let big_center = Arc::new(LeafCenter::quantize(&vec![1.0_f32; 256]).expect("big center"));

    // Capacity fits Internal + Leaf + ~1 LeafCenter, leaving room for Record churn.
    let capacity = internal_bytes + leaf_bytes + 4_096;
    let cache = PartitionCache::new(capacity);
    cache.install(key(1, BodyKind::Internal), Arc::clone(&internal));
    cache.install(key(10, BodyKind::Leaf), Arc::clone(&leaf));
    for r in 0..32_u32 {
        let rid = r.to_be_bytes();
        cache.install_record_batch(vec![record_install(tree, 10, &rid, 1, &vec_1d)]);
    }
    for p in 100..164_u64 {
        cache.install_leaf_centers(index(), [(tree, pk(p), Arc::clone(&big_center))]);
        assert!(cache.total_bytes() <= capacity);
        cache.assert_invariants();
    }
    // Internal must survive LeafCenter and Record pressure.
    assert!(lookup(&cache, key(1, BodyKind::Internal), 1).is_some());

    // Verify strict eviction priority: Internal > Leaf > LeafCenter > Record.
    let center_bytes = super::store::leaf_center_entry_bytes(big_center.heap_bytes());
    let record_bytes = record_entry_bytes(4, 1);
    let tight_cap = internal_bytes + leaf_bytes + center_bytes + record_bytes + 64;
    let tight = PartitionCache::new(tight_cap);
    tight.install(key(1, BodyKind::Internal), Arc::clone(&internal));
    tight.install(key(10, BodyKind::Leaf), Arc::clone(&leaf));
    tight.install_leaf_centers(index(), [(tree, pk(50), Arc::clone(&big_center))]);
    tight.install_record_batch(vec![record_install(tree, 10, b"rec1", 1, &vec_1d)]);
    assert!(tight.total_bytes() <= tight_cap);
    assert!(lookup(&tight, key(1, BodyKind::Internal), 1).is_some());
    assert!(lookup(&tight, key(10, BodyKind::Leaf), 1).is_some());
    assert_eq!(tight.leaf_center_len(), 1);
    assert_eq!(
        tight
            .lookup_record_batch(index(), &[(tree, pk(10), b"rec1", 1)])
            .into_iter()
            .flatten()
            .count(),
        1
    );
    tight.assert_invariants();

    // Installing a second Leaf evicts Record and LeafCenter before touching
    // the resident Leaf or Internal.
    tight.install(key(11, BodyKind::Leaf), Arc::clone(&leaf));
    assert!(tight.total_bytes() <= tight_cap);
    assert!(lookup(&tight, key(1, BodyKind::Internal), 1).is_some());
    assert!(lookup(&tight, key(11, BodyKind::Leaf), 1).is_some());
    assert_eq!(
        tight.leaf_center_len(),
        0,
        "Leaf install must evict LeafCenter before displacing hot Leaf bodies"
    );
    assert_eq!(
        tight
            .lookup_record_batch(index(), &[(tree, pk(10), b"rec1", 1)])
            .into_iter()
            .flatten()
            .count(),
        0
    );
    tight.assert_invariants();

    // Installing a second Internal evicts Record -> LeafCenter -> Leaf.
    let int_cap = internal_bytes * 2 + 64;
    let int_cache = PartitionCache::new(int_cap);
    int_cache.install(key(1, BodyKind::Internal), Arc::clone(&internal));
    int_cache.install_leaf_centers(index(), [(tree, pk(50), Arc::clone(&big_center))]);
    assert_eq!(int_cache.leaf_center_len(), 1);
    int_cache.install(key(2, BodyKind::Internal), Arc::clone(&internal));
    assert!(int_cache.total_bytes() <= int_cap);
    assert_eq!(int_cache.leaf_center_len(), 0);
    assert!(lookup(&int_cache, key(1, BodyKind::Internal), 1).is_some());
    assert!(lookup(&int_cache, key(2, BodyKind::Internal), 1).is_some());
    int_cache.assert_invariants();
}

/// Builds a committed internal partition fixture (Header, `ChildEntry`s, and
/// initial cached `InternalBody`) for `ChildDelta` and singleflight tests.
fn seed_internal_fixture(
    manifest: &IndexManifest,
    partition: PartitionKey,
    children: &[(PartitionKey, PartitionCentroid)],
    epoch: u64,
) -> (BTreeMap<Vec<u8>, Vec<u8>>, PartitionHeader, Arc<CachedBody>) {
    let codec = ValueCodec::for_index(manifest);
    let tree = tree_id();
    let mut data = BTreeMap::new();
    let mut digest = MultisetDigest::ZERO;
    let mut entries = Vec::with_capacity(children.len());
    for (child, centroid) in children {
        let entry = ChildEntry::from_centroid(centroid.clone());
        data.insert(
            keys::child_entry_key(manifest.logical_index_id(), tree, partition, *child),
            codec
                .encode(&PersistentValue::ChildEntry(entry.clone()))
                .expect("encode child entry"),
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
    let body = Arc::new(CachedBody::from_internal_body(
        epoch,
        2,
        InternalBody::try_from_child_entries(&entries, manifest.config().dimension(), &|| Ok(()))
            .expect("internal body"),
    ));
    (data, header, body)
}

#[tokio::test]
async fn inline_child_delta_catch_up_uses_one_scan_rtt_with_zero_batch_gets() {
    let manifest = test_manifest(
        7,
        IndexConfig::new(4, Metric::L2).expect("4D config"),
        [7; 32],
    );
    let codec = ValueCodec::for_index(&manifest);
    let tree = tree_id();
    let parent = pk(1);

    let c = |x: f32| PartitionCentroid::new(&[x, x * 0.5, -x, 0.25]).expect("centroid");
    // Initial epoch 1: 6 children (pk 10..=15).
    let initial: Vec<_> = (10..=15_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);

    // Epoch 2: inline +2/-1 leaf split replaces pk(10) with pk(20), pk(21).
    let d2 = ChildDelta::new_inline(vec![(pk(20), c(20.0)), (pk(21), c(21.0))], vec![pk(10)])
        .expect("d2");
    // Epoch 3: inline +2/-1 replaces newly added pk(20) (add-then-remove cancels!)
    // with pk(22), pk(23).
    let d3 = ChildDelta::new_inline(vec![(pk(22), c(22.0)), (pk(23), c(23.0))], vec![pk(20)])
        .expect("d3");
    for (epoch, delta) in [(2_u64, d2), (3_u64, d3)] {
        data.insert(
            keys::child_delta_key(manifest.logical_index_id(), tree, parent, epoch),
            codec
                .encode(&PersistentValue::ChildDelta(delta))
                .expect("encode delta"),
        );
    }

    // Final membership at epoch 3: pk 11..=15, 21, 22, 23 (8 children; 2 * 2 <= 8).
    // Deliberately omit `ChildEntry` rows for pk(21..=23) to prove catch-up never fetches them.
    let final_children: Vec<_> = [11_u64, 12, 13, 14, 15, 21, 22, 23]
        .into_iter()
        .map(|k| (pk(k), c(k as f32)))
        .collect();
    let (_, header_e3, expected_e3) = seed_internal_fixture(&manifest, parent, &final_children, 3);

    let cache = PartitionCache::new(1 << 20);
    cache.install(key(1, BodyKind::Internal), Arc::clone(&cached_e1));

    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: parent,
            header: &header_e3,
        },
        Some(cached_e1),
    )
    .expect("body scan");
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
    let loaded = load_bodies_lockstep(
        &mut txn,
        &manifest,
        vec![scan],
        Some(&cache),
        BODY_SCAN_LIMITS,
        None,
        &|| Ok(()),
    )
    .await
    .expect("1-RTT inline catch-up");
    let raw = txn.into_raw();
    assert_eq!(raw.scans, 1, "inline catch-up scans ChildDelta in 1 RTT");
    assert_eq!(raw.gets, 0, "no point gets");
    assert!(
        raw.batch_sizes.is_empty(),
        "inline catch-up must issue zero fetch_added batch_get calls, got {:?}",
        raw.batch_sizes
    );
    assert!(loaded[0].matches_internal_header(header_e3));
    assert_eq!(
        loaded[0]
            .internal_body(header_e3, 4)
            .unwrap()
            .child_digest(),
        expected_e3
            .internal_body(header_e3, 4)
            .unwrap()
            .child_digest()
    );
    assert!(lookup(&cache, key(1, BodyKind::Internal), 3).is_some());
}

#[tokio::test]
async fn mixed_inline_and_key_only_child_delta_window_fetches_only_key_only_children() {
    let manifest = test_manifest(
        7,
        IndexConfig::new(4, Metric::L2).expect("4D config"),
        [7; 32],
    );
    let codec = ValueCodec::for_index(&manifest);
    let tree = tree_id();
    let parent = pk(1);
    let c = |x: f32| PartitionCentroid::new(&[x, 0.25, -x, 0.5]).expect("centroid");

    let initial: Vec<_> = (10..=15_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);

    // Epoch 2: inline adds pk(25) (interleaved after key-only pk(20)) and removes pk(10).
    let d2 = ChildDelta::new_inline(vec![(pk(25), c(25.0))], vec![pk(10)]).expect("d2");
    // Epoch 3: key-only fallback adds pk(20).
    let d3 = ChildDelta::new(vec![pk(20)], Vec::new()).expect("d3");
    data.insert(
        keys::child_delta_key(manifest.logical_index_id(), tree, parent, 2),
        codec
            .encode(&PersistentValue::ChildDelta(d2))
            .expect("encode d2"),
    );
    data.insert(
        keys::child_delta_key(manifest.logical_index_id(), tree, parent, 3),
        codec
            .encode(&PersistentValue::ChildDelta(d3))
            .expect("encode d3"),
    );
    // Provide `ChildEntry` ONLY for key-only pk(20), omitting inline pk(25).
    data.insert(
        keys::child_entry_key(manifest.logical_index_id(), tree, parent, pk(20)),
        codec
            .encode(&PersistentValue::ChildEntry(ChildEntry::from_centroid(c(
                20.0,
            ))))
            .expect("encode child 20"),
    );

    let final_children: Vec<_> = [11_u64, 12, 13, 14, 15, 20, 25]
        .into_iter()
        .map(|k| (pk(k), c(k as f32)))
        .collect();
    let (_, header_e3, _) = seed_internal_fixture(&manifest, parent, &final_children, 3);

    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: parent,
            header: &header_e3,
        },
        Some(cached_e1),
    )
    .expect("scan");
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
    let loaded = load_bodies_lockstep(
        &mut txn,
        &manifest,
        vec![scan],
        None,
        BODY_SCAN_LIMITS,
        None,
        &|| Ok(()),
    )
    .await
    .expect("mixed catch-up");
    let raw = txn.into_raw();
    assert_eq!(raw.scans, 1);
    assert_eq!(
        raw.gets, 1,
        "1-key fallback fetches only key-only pk(20) via single get"
    );
    assert!(raw.batch_sizes.is_empty());
    let body = loaded[0]
        .internal_body(header_e3, 4)
        .expect("internal body");
    let keys: Vec<PartitionKey> = body.iter().map(|(k, _, _)| k).collect();
    assert_eq!(
        keys,
        vec![pk(11), pk(12), pk(13), pk(14), pk(15), pk(20), pk(25)]
    );
}

#[tokio::test]
async fn child_delta_catch_up_falls_back_to_full_scan_when_delta_exceeds_half_children() {
    let manifest = test_manifest(
        7,
        IndexConfig::new(2, Metric::L2).expect("2D config"),
        [7; 32],
    );
    let tree = tree_id();
    let parent = pk(1);
    let c = |x: f32| PartitionCentroid::new(&[x, 1.0]).expect("centroid");
    let initial: Vec<_> = (10..=13_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header_e4, _) = seed_internal_fixture(&manifest, parent, &initial, 4);
    let (_, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);

    // 4 children with 3 elapsed epochs (`2 * 3 = 6 > 4`) must skip ChildDelta
    // and perform a direct 1-RTT full ChildEntry scan (even with zero deltas stored).
    assert!(!cached_e1.can_catch_up_internal(header_e4));
    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: parent,
            header: &header_e4,
        },
        Some(cached_e1),
    )
    .expect("scan");
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
    let loaded = load_bodies_lockstep(
        &mut txn,
        &manifest,
        vec![scan],
        None,
        BODY_SCAN_LIMITS,
        None,
        &|| Ok(()),
    )
    .await
    .expect("full scan fallback");
    assert!(loaded[0].matches_internal_header(header_e4));
    let raw = txn.into_raw();
    assert_eq!(raw.scans, 1);
    assert!(raw.batch_sizes.is_empty());
}

#[tokio::test]
async fn corrupt_inline_child_delta_fails_closed_and_is_never_cached() {
    let manifest = test_manifest(
        7,
        IndexConfig::new(2, Metric::L2).expect("2D config"),
        [7; 32],
    );
    let codec = ValueCodec::for_index(&manifest);
    let tree = tree_id();
    let parent = pk(1);
    let c = |x: f32| PartitionCentroid::new(&[x, 1.0]).expect("centroid");

    let initial: Vec<_> = (10..=13_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);
    // Header at epoch 2 expects pk(20) with c(20.0), but inline delta carries tampered c(99.0).
    let expected_children: Vec<_> = [11_u64, 12, 13, 20]
        .into_iter()
        .map(|k| (pk(k), c(k as f32)))
        .collect();
    let (_, header_e2, _) = seed_internal_fixture(&manifest, parent, &expected_children, 2);
    let tampered = ChildDelta::new_inline(vec![(pk(20), c(99.0))], vec![pk(10)]).expect("tampered");
    data.insert(
        keys::child_delta_key(manifest.logical_index_id(), tree, parent, 2),
        codec
            .encode(&PersistentValue::ChildDelta(tampered))
            .expect("encode tampered"),
    );

    let cache = PartitionCache::new(1 << 20);
    cache.install(key(1, BodyKind::Internal), Arc::clone(&cached_e1));
    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: parent,
            header: &header_e2,
        },
        Some(cached_e1),
    )
    .expect("scan");
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
    let err = load_bodies_lockstep(
        &mut txn,
        &manifest,
        vec![scan],
        Some(&cache),
        BODY_SCAN_LIMITS,
        None,
        &|| Ok(()),
    )
    .await
    .err()
    .expect("tampered inline delta must fail closed");
    assert_eq!(err.kind(), ErrorKind::Corruption);
    // Cache retains the original valid epoch-1 body (lookup returns stale epoch 1,
    // never installing corrupt epoch 2).
    assert_eq!(
        lookup(&cache, key(1, BodyKind::Internal), 2)
            .expect("stale epoch-1 remains")
            .epoch(),
        1
    );
    assert!(
        cache
            .probe_internal_exact(key(1, BodyKind::Internal), header_e2)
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_cold_internal_body_loads_coalesce_to_one_backend_scan() {
    let manifest = Arc::new(test_manifest(
        7,
        IndexConfig::new(4, Metric::L2).expect("4D config"),
        [7; 32],
    ));
    let c = |x: f32| PartitionCentroid::new(&[x, 0.5, -x, 0.25]).expect("centroid");
    let children: Vec<_> = (10..=17_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header, _) = seed_internal_fixture(&manifest, pk(1), &children, 1);
    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(1);

    let entered = gate.entered.notified();
    tokio::pin!(entered);
    entered.as_mut().enable();

    let mut handles = Vec::with_capacity(16);
    for _ in 0..16 {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        handles.push(tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("coalesced load")
        }));
    }

    // Wait for the single leader to enter its scan and give followers time to attach.
    entered.await;
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    assert_eq!(
        gate.scans(),
        1,
        "all 15 followers must wait behind 1 leader"
    );
    gate.release_all();

    for handle in handles {
        let bodies = handle.await.expect("task join");
        assert_eq!(bodies.len(), 1);
        assert!(bodies[0].matches_internal_header(header));
    }
    assert_eq!(
        gate.scans(),
        1,
        "16 concurrent cold InternalBody loads must execute exactly 1 scan"
    );
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_child_delta_catch_up_coalesces_to_one_delta_scan() {
    let manifest = Arc::new(test_manifest(
        7,
        IndexConfig::new(4, Metric::L2).expect("4D config"),
        [7; 32],
    ));
    let codec = ValueCodec::for_index(&manifest);
    let tree = tree_id();
    let c = |x: f32| PartitionCentroid::new(&[x, 0.5, -x, 0.25]).expect("centroid");

    let initial: Vec<_> = (10..=15_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, pk(1), &initial, 1);
    let d2 = ChildDelta::new_inline(vec![(pk(20), c(20.0)), (pk(21), c(21.0))], vec![pk(10)])
        .expect("d2");
    data.insert(
        keys::child_delta_key(manifest.logical_index_id(), tree, pk(1), 2),
        codec
            .encode(&PersistentValue::ChildDelta(d2))
            .expect("encode d2"),
    );
    let final_children: Vec<_> = [11_u64, 12, 13, 14, 15, 20, 21]
        .into_iter()
        .map(|k| (pk(k), c(k as f32)))
        .collect();
    let (_, header_e2, _) = seed_internal_fixture(&manifest, pk(1), &final_children, 2);

    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    cache.install(key(1, BodyKind::Internal), Arc::clone(&cached_e1));
    let gate = ScanGate::new(1);

    let entered = gate.entered.notified();
    tokio::pin!(entered);
    entered.as_mut().enable();

    let mut handles = Vec::with_capacity(16);
    for _ in 0..16 {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        let stale = Arc::clone(&cached_e1);
        handles.push(tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree,
                    partition: pk(1),
                    header: &header_e2,
                },
                Some(stale),
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("coalesced catch-up")
        }));
    }

    entered.await;
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    assert_eq!(gate.scans(), 1);
    gate.release_all();

    let mut first_ptr = None;
    for handle in handles {
        let bodies = handle.await.expect("join");
        assert!(bodies[0].matches_internal_header(header_e2));
        let ptr = Arc::as_ptr(&bodies[0]);
        if let Some(expected) = first_ptr {
            assert_eq!(
                ptr, expected,
                "coalesced catch-up shares one Arc<CachedBody> without duplicate apply_delta"
            );
        } else {
            first_ptr = Some(ptr);
        }
    }
    assert_eq!(gate.scans(), 1);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_singleflight_leader_transfers_leadership_without_stalling_followers() {
    let manifest = Arc::new(test_manifest(
        7,
        IndexConfig::new(4, Metric::L2).expect("4D config"),
        [7; 32],
    ));
    let c = |x: f32| PartitionCentroid::new(&[x, 0.5, -x, 0.25]).expect("centroid");
    let children: Vec<_> = (10..=15_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header, _) = seed_internal_fixture(&manifest, pk(1), &children, 1);
    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    // Pause both the initial leader (scan 0) and the single takeover leader (scan 1)
    // so all 14 remaining followers re-coalesce behind scan 1 instead of storming.
    let gate = ScanGate::new(2);

    let spawn_reader = |manifest: Arc<IndexManifest>,
                        data: Arc<BTreeMap<Vec<u8>, Vec<u8>>>,
                        cache: Arc<PartitionCache>,
                        gate: Arc<ScanGate>| {
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("follower succeeds after leader abort")
        })
    };

    // Start the leader first and wait until it blocks inside `scan`.
    let leader_entered = gate.entered.notified();
    tokio::pin!(leader_entered);
    leader_entered.as_mut().enable();
    let leader = spawn_reader(
        Arc::clone(&manifest),
        Arc::clone(&data),
        Arc::clone(&cache),
        Arc::clone(&gate),
    );
    leader_entered.await;
    assert_eq!(gate.scans(), 1);

    // Attach 15 followers behind the paused leader.
    let mut followers = Vec::with_capacity(15);
    for _ in 0..15 {
        followers.push(spawn_reader(
            Arc::clone(&manifest),
            Arc::clone(&data),
            Arc::clone(&cache),
            Arc::clone(&gate),
        ));
    }
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    assert_eq!(gate.scans(), 1);

    // Drop/abort the leader mid-scan; exactly one follower should take over.
    let takeover_entered = gate.entered.notified();
    tokio::pin!(takeover_entered);
    takeover_entered.as_mut().enable();
    leader.abort();
    let _ = leader.await;

    tokio::time::timeout(std::time::Duration::from_secs(5), takeover_entered)
        .await
        .expect("a waking follower must take over after leader abort");
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    assert_eq!(
        gate.scans(),
        2,
        "1 aborted leader + 1 coalesced takeover leader"
    );

    gate.release_all();
    for handle in followers {
        let bodies = tokio::time::timeout(std::time::Duration::from_secs(5), handle)
            .await
            .expect("follower must not deadlock")
            .expect("follower join");
        assert!(bodies[0].matches_internal_header(header));
    }
    assert_eq!(gate.scans(), 2);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_leader_error_never_caches_or_poisons_followers() {
    let manifest = Arc::new(test_manifest(
        7,
        IndexConfig::new(4, Metric::L2).expect("4D config"),
        [7; 32],
    ));
    let c = |x: f32| PartitionCentroid::new(&[x, 0.5, -x, 0.25]).expect("centroid");
    let children: Vec<_> = (10..=15_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header, _) = seed_internal_fixture(&manifest, pk(1), &children, 1);
    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(1);

    let entered = gate.entered.notified();
    tokio::pin!(entered);
    entered.as_mut().enable();

    // Leader's reader fails with `Corruption`; followers have healthy readers.
    let leader_handle = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: Some(ErrorKind::Corruption),
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
        })
    };
    entered.await;

    let mut followers = Vec::with_capacity(8);
    for _ in 0..8 {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        followers.push(tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("follower must fall back cleanly on leader error")
        }));
    }
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    gate.release_all();

    let leader_err = leader_handle
        .await
        .expect("leader join")
        .err()
        .expect("leader fails");
    assert_eq!(leader_err.kind(), ErrorKind::Corruption);

    for handle in followers {
        let bodies = handle.await.expect("follower join");
        assert!(bodies[0].matches_internal_header(header));
    }
    assert!(lookup(&cache, key(1, BodyKind::Internal), 1).is_some());
    cache.assert_invariants();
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

    // 1. Leaf scans must NEVER coalesce even when cache is enabled: gate all 8
    //    tasks simultaneously so any accidental coalescing deadlocks/fails.
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(8);
    let mut handles = Vec::new();
    for _ in 0..8 {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&leaf_data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        handles.push(tokio::spawn(async move {
            let scans = leaf_scans(&manifest, &[1], 1);
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                scans,
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("leaf load")
        }));
    }
    gate.wait_for_scans(8).await;
    gate.release_all();
    for h in handles {
        h.await.expect("join");
    }
    assert_eq!(gate.scans(), 8, "leaf scans must never singleflight");

    // 2. Disabled cache (`capacity_bytes == 0`) and `cache == None` skip singleflight.
    let c = PartitionCentroid::new(&[1.0_f32]).expect("1d");
    let (int_data, header, _) = seed_internal_fixture(&manifest, pk(1), &[(pk(2), c)], 1);
    let int_data = Arc::new(int_data);
    let zero_cache = Arc::new(PartitionCache::new(0));
    for use_zero_cache in [true, false] {
        let gate = ScanGate::new(8);
        let mut handles = Vec::new();
        for _ in 0..8 {
            let manifest = Arc::clone(&manifest);
            let data = Arc::clone(&int_data);
            let zero_cache = Arc::clone(&zero_cache);
            let gate = Arc::clone(&gate);
            handles.push(tokio::spawn(async move {
                let scan = BodyScan::new(
                    &manifest,
                    &BodyRequest {
                        tree_id: tree_id(),
                        partition: pk(1),
                        header: &header,
                    },
                    None,
                )
                .expect("scan");
                let mut txn = ReadLogicalTxn::for_index(
                    GatedReadTxn {
                        inner: MockReadTxn::new(data.as_ref().clone()),
                        gate,
                        fail_with: None,
                    },
                    &manifest,
                );
                let cache_opt = use_zero_cache.then_some(zero_cache.as_ref());
                load_bodies_lockstep(
                    &mut txn,
                    &manifest,
                    vec![scan],
                    cache_opt,
                    BODY_SCAN_LIMITS,
                    None,
                    &|| Ok(()),
                )
                .await
                .expect("uncached internal load")
            }));
        }
        gate.wait_for_scans(8).await;
        gate.release_all();
        for h in handles {
            h.await.expect("join");
        }
        assert_eq!(
            gate.scans(),
            8,
            "use_zero_cache={use_zero_cache} must not singleflight"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_overlapping_multi_partition_waves_never_deadlock() {
    let manifest = Arc::new(test_manifest(
        7,
        IndexConfig::new(2, Metric::L2).expect("2D config"),
        [7; 32],
    ));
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

    // Task A claims Leader(pk(1)) and pauses mid-scan inside `gate1`.
    let task_a = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate1 = Arc::clone(&gate1);
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &h1,
                },
                None,
            )
            .expect("scan 1");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate: gate1,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("task A")
        })
    };
    gate1.wait_for_scans(1).await;

    // Task B requests `[pk(1), pk(2)]`: it attaches as Follower(pk(1)) and
    // claims Leader(pk(2)), so it MUST complete and publish pk(2) before
    // awaiting Follower(pk(1)) (wait-for depth <= 1).
    let task_b = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate2 = Arc::clone(&gate2);
        tokio::spawn(async move {
            let scans = vec![
                BodyScan::new(
                    &manifest,
                    &BodyRequest {
                        tree_id: tree_id(),
                        partition: pk(1),
                        header: &h1,
                    },
                    None,
                )
                .expect("scan 1"),
                BodyScan::new(
                    &manifest,
                    &BodyRequest {
                        tree_id: tree_id(),
                        partition: pk(2),
                        header: &h2,
                    },
                    None,
                )
                .expect("scan 2"),
            ];
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate: gate2,
                    fail_with: None,
                },
                &manifest,
            );
            let bodies = load_bodies_lockstep(
                &mut txn,
                &manifest,
                scans,
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("task B");
            assert!(bodies[0].matches_internal_header(h1));
            assert!(bodies[1].matches_internal_header(h2));
        })
    };
    // Task B must enter gate2 for pk(2) while pk(1) is still paused in gate1.
    gate2.wait_for_scans(1).await;

    // Task C requests only pk(2) while pk(1) stays paused: releasing gate2 must
    // publish pk(2) and unblock Task C even though Task B is still awaiting pk(1).
    let task_c = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate2 = Arc::clone(&gate2);
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(2),
                    header: &h2,
                },
                None,
            )
            .expect("scan 2");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate: gate2,
                    fail_with: None,
                },
                &manifest,
            );
            let bodies = load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("task C");
            assert!(bodies[0].matches_internal_header(h2));
        })
    };
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    gate2.release_all();
    tokio::time::timeout(std::time::Duration::from_secs(5), task_c)
        .await
        .expect("pk(2) follower must complete while pk(1) is still paused")
        .expect("task C join");
    assert!(
        cache
            .probe_internal_exact(key(2, BodyKind::Internal), h2)
            .is_some()
    );

    gate1.release_all();
    tokio::time::timeout(std::time::Duration::from_secs(5), task_a)
        .await
        .expect("task A finishes")
        .expect("task A join");
    tokio::time::timeout(std::time::Duration::from_secs(5), task_b)
        .await
        .expect("task B finishes")
        .expect("task B join");
    assert_eq!(gate1.scans(), 1);
    assert_eq!(gate2.scans(), 1);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_transient_backend_error_transfers_leadership_without_stampede() {
    let manifest = Arc::new(test_manifest(
        7,
        IndexConfig::new(4, Metric::L2).expect("4D config"),
        [7; 32],
    ));
    let c = |x: f32| PartitionCentroid::new(&[x, 0.5, -x, 0.25]).expect("centroid");
    let children: Vec<_> = (10..=15_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header, _) = seed_internal_fixture(&manifest, pk(1), &children, 1);
    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    // Pause both the failing leader (scan 0) and the single takeover leader (scan 1).
    let gate = ScanGate::new(2);

    let leader = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: Some(ErrorKind::Backend),
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
        })
    };
    gate.wait_for_scans(1).await;

    let mut followers = Vec::with_capacity(8);
    for _ in 0..8 {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        followers.push(tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("coalesced takeover")
        }));
    }
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(gate.scans(), 1);

    // Release scan 0 (fails with Backend); scan 1 must pause the single takeover leader.
    gate.release.notify_waiters();
    gate.wait_for_scans(2).await;
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(
        gate.scans(),
        2,
        "transient Backend error must transfer leadership to 1 follower, not stampede all 8"
    );

    gate.release_all();
    assert_eq!(
        leader
            .await
            .expect("leader join")
            .err()
            .expect("leader fails")
            .kind(),
        ErrorKind::Backend
    );
    for handle in followers {
        let bodies = handle.await.expect("follower join");
        assert!(bodies[0].matches_internal_header(header));
    }
    assert_eq!(gate.scans(), 2);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_follower_wakes_immediately_on_cancellation_token() {
    let manifest = Arc::new(test_manifest(
        7,
        IndexConfig::new(4, Metric::L2).expect("4D config"),
        [7; 32],
    ));
    let c = |x: f32| PartitionCentroid::new(&[x, 0.5, -x, 0.25]).expect("centroid");
    let children: Vec<_> = (10..=15_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header, _) = seed_internal_fixture(&manifest, pk(1), &children, 1);
    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(1);

    let leader = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("leader")
        })
    };
    gate.wait_for_scans(1).await;

    let token = tokio_util::sync::CancellationToken::new();
    let follower_token = token.clone();
    let follower = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                Some(&follower_token),
                &|| {
                    if follower_token.is_cancelled() {
                        Err(Error::new(ErrorKind::Cancelled))
                    } else {
                        Ok(())
                    }
                },
            )
            .await
        })
    };

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    token.cancel();
    let err = tokio::time::timeout(std::time::Duration::from_secs(5), follower)
        .await
        .expect("cancelled follower must wake while leader is still blocked")
        .expect("follower join")
        .err()
        .expect("cancelled");
    assert_eq!(err.kind(), ErrorKind::Cancelled);

    gate.release_all();
    leader.await.expect("leader join");
    assert_eq!(gate.scans(), 1);
    cache.assert_invariants();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn singleflight_slow_page_limit_caller_does_not_claim_leadership_over_fast_search() {
    let manifest = Arc::new(test_manifest(
        7,
        IndexConfig::new(2, Metric::L2).expect("2D config"),
        [7; 32],
    ));
    let c = |x: f32| PartitionCentroid::new(&[x, 1.0]).expect("centroid");
    // 300 children exceed a 256-item routing page, so a 256-item caller must
    // not register as a slow leader that stalls concurrent 8,192-item searches.
    let children: Vec<_> = (10..310_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (data, header, _) = seed_internal_fixture(&manifest, pk(1), &children, 1);
    let data = Arc::new(data);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let slow_gate = ScanGate::new(1);
    let fast_gate = ScanGate::new(0);

    let slow_task = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let slow_gate = Arc::clone(&slow_gate);
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(1),
                    header: &header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate: slow_gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                PAGED_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("slow scan")
        })
    };
    slow_gate.wait_for_scans(1).await;

    // A full-speed search must proceed immediately without blocking behind the paused slow caller.
    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree_id(),
            partition: pk(1),
            header: &header,
        },
        None,
    )
    .expect("fast scan");
    let mut fast_txn = ReadLogicalTxn::for_index(
        GatedReadTxn {
            inner: MockReadTxn::new(data.as_ref().clone()),
            gate: Arc::clone(&fast_gate),
            fail_with: None,
        },
        &manifest,
    );
    let bodies = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        load_bodies_lockstep(
            &mut fast_txn,
            &manifest,
            vec![scan],
            Some(cache.as_ref()),
            BODY_SCAN_LIMITS,
            None,
            &|| Ok(()),
        ),
    )
    .await
    .expect("fast search must not stall behind paused 256-item caller")
    .expect("fast load");
    assert!(bodies[0].matches_internal_header(header));
    assert_eq!(fast_gate.scans(), 1);

    slow_gate.release_all();
    slow_task.await.expect("slow join");
    cache.assert_invariants();
}

#[tokio::test]
async fn child_delta_fold_rejects_cancelled_key_reuse_and_bounds_corrupt_inline_bytes() {
    let manifest = test_manifest(
        7,
        IndexConfig::new(64, Metric::L2).expect("64D config"),
        [7; 32],
    );
    let codec = ValueCodec::for_index(&manifest);
    let tree = tree_id();
    let parent = pk(1);
    let c = |x: f32| {
        let mut v = vec![0.25_f32; 64];
        v[0] = x;
        PartitionCentroid::new(&v).expect("centroid")
    };

    // 1. Corrupt `add(20) -> remove(20) -> re-add(20)` inside one window fails closed.
    let initial: Vec<_> = (10..=19_u64).map(|k| (pk(k), c(k as f32))).collect();
    let (mut data, _, cached_e1) = seed_internal_fixture(&manifest, parent, &initial, 1);
    let (_, header_e4, _) = seed_internal_fixture(&manifest, parent, &initial, 4);
    for (epoch, delta) in [
        (
            2_u64,
            ChildDelta::new_inline(vec![(pk(20), c(20.0))], Vec::new()).expect("d2"),
        ),
        (3, ChildDelta::new(Vec::new(), vec![pk(20)]).expect("d3")),
        (
            4,
            ChildDelta::new_inline(vec![(pk(20), c(20.0))], Vec::new()).expect("d4"),
        ),
    ] {
        data.insert(
            keys::child_delta_key(manifest.logical_index_id(), tree, parent, epoch),
            codec
                .encode(&PersistentValue::ChildDelta(delta))
                .expect("encode"),
        );
    }
    let scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: parent,
            header: &header_e4,
        },
        Some(Arc::clone(&cached_e1)),
    )
    .expect("scan");
    let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
    let err = load_bodies_lockstep(
        &mut txn,
        &manifest,
        vec![scan],
        None,
        BODY_SCAN_LIMITS,
        None,
        &|| Ok(()),
    )
    .await
    .err()
    .expect("re-adding cancelled key must fail closed");
    assert_eq!(err.kind(), ErrorKind::Corruption);

    // 2. Corrupt `add(20) -> remove(20) -> remove(20)` inside one window fails closed.
    let (mut data2, _, _) = seed_internal_fixture(&manifest, parent, &initial, 1);
    for (epoch, delta) in [
        (
            2_u64,
            ChildDelta::new_inline(vec![(pk(20), c(20.0))], Vec::new()).expect("d2"),
        ),
        (3, ChildDelta::new(Vec::new(), vec![pk(20)]).expect("d3")),
        (4, ChildDelta::new(Vec::new(), vec![pk(20)]).expect("d4")),
    ] {
        data2.insert(
            keys::child_delta_key(manifest.logical_index_id(), tree, parent, epoch),
            codec
                .encode(&PersistentValue::ChildDelta(delta))
                .expect("encode"),
        );
    }
    let scan2 = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: parent,
            header: &header_e4,
        },
        Some(Arc::clone(&cached_e1)),
    )
    .expect("scan2");
    let mut txn2 = ReadLogicalTxn::for_index(MockReadTxn::new(data2), &manifest);
    let err2 = load_bodies_lockstep(
        &mut txn2,
        &manifest,
        vec![scan2],
        None,
        BODY_SCAN_LIMITS,
        None,
        &|| Ok(()),
    )
    .await
    .err()
    .expect("re-removing cancelled key must fail closed");
    assert_eq!(err2.kind(), ErrorKind::Corruption);

    // 3. Corrupt oversized inline deltas exceeding the fold's inline byte bound
    //    must fail closed while folding rather than buffering unbounded centroids.
    let (mut data3, _, _) = seed_internal_fixture(&manifest, parent, &initial, 1);
    let (_, header_e5, _) = seed_internal_fixture(&manifest, parent, &initial, 5);
    // 4 epochs * 600 inline centroids @ 64D (~48 KiB/epoch = ~192 KiB > max_inline_bytes ~130 KiB).
    for step in 0..4_u64 {
        let base = 1_000 + step * 600;
        let added: Vec<_> = (0..600_u64).map(|i| (pk(base + i), c(i as f32))).collect();
        let delta = ChildDelta::new_inline(added, Vec::new()).expect("corrupt big inline delta");
        data3.insert(
            keys::child_delta_key(manifest.logical_index_id(), tree, parent, 2 + step),
            codec
                .encode(&PersistentValue::ChildDelta(delta))
                .expect("encode"),
        );
    }
    let scan3 = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree,
            partition: parent,
            header: &header_e5,
        },
        Some(cached_e1),
    )
    .expect("scan3");
    let mut txn3 = ReadLogicalTxn::for_index(MockReadTxn::new(data3), &manifest);
    let err3 = load_bodies_lockstep(
        &mut txn3,
        &manifest,
        vec![scan3],
        None,
        BODY_SCAN_LIMITS,
        None,
        &|| Ok(()),
    )
    .await
    .err()
    .expect("corrupt oversized inline delta fold must fail closed");
    assert_eq!(err3.kind(), ErrorKind::Corruption);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mixed_follow_and_leaf_requeue_never_issues_empty_scan_round() {
    let (manifest, mut leaf_data) = string_heavy_leaves(1, 64);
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
    leaf_data.extend(int_data);
    let data = Arc::new(leaf_data);
    let manifest = Arc::new(manifest);
    let cache = Arc::new(PartitionCache::new(1 << 20));
    let gate = ScanGate::new(1);

    // Hold pk(100) open as a singleflight Leader so the mixed wave attaches as Follow.
    let leader = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        let gate = Arc::clone(&gate);
        tokio::spawn(async move {
            let scan = BodyScan::new(
                &manifest,
                &BodyRequest {
                    tree_id: tree_id(),
                    partition: pk(100),
                    header: &int_header,
                },
                None,
            )
            .expect("scan");
            let mut txn = ReadLogicalTxn::for_index(
                GatedReadTxn {
                    inner: MockReadTxn::new(data.as_ref().clone()),
                    gate,
                    fail_with: None,
                },
                &manifest,
            );
            load_bodies_lockstep(
                &mut txn,
                &manifest,
                vec![scan],
                Some(cache.as_ref()),
                BODY_SCAN_LIMITS,
                None,
                &|| Ok(()),
            )
            .await
            .expect("leader")
        })
    };
    gate.wait_for_scans(1).await;

    // Build a mixed wave `[Internal(100, Follow), Leaf(1, heavy unfinished)]`
    // with a tight cap smaller than Leaf(1) so `allow_requeue` drains Leaf(1),
    // leaving only `[Follow(100)]`. It must NOT call `batch_scan` with 0 legs.
    let int_scan = BodyScan::new(
        &manifest,
        &BodyRequest {
            tree_id: tree_id(),
            partition: pk(100),
            header: &int_header,
        },
        None,
    )
    .expect("int scan");
    let leaf_scan = leaf_scans(&manifest, &[64], 11).pop().expect("leaf scan");
    let tight_cap = 32 * 1024;
    let mixed_wave = {
        let manifest = Arc::clone(&manifest);
        let data = Arc::clone(&data);
        let cache = Arc::clone(&cache);
        tokio::spawn(async move {
            let mut txn =
                ReadLogicalTxn::for_index(MockReadTxn::new(data.as_ref().clone()), &manifest);
            let mut wave = BodyWave::new(vec![int_scan, leaf_scan], PAGED_SCAN_LIMITS, tight_cap);
            let mut out = Vec::new();
            while !wave.is_empty() {
                out.extend(
                    wave.next_group(&mut txn, &manifest, Some(cache.as_ref()), None, &|| Ok(()))
                        .await
                        .expect("mixed group"),
                );
            }
            let raw = txn.into_raw();
            assert!(
                raw.batch_scan_sizes.iter().all(|&n| n > 0),
                "requeue draining last unfinished Scan must never invoke empty batch_scan: {:?}",
                raw.batch_scan_sizes
            );
            out
        })
    };
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    gate.release_all();
    leader.await.expect("leader join");
    let bodies = mixed_wave.await.expect("mixed wave join");
    assert_eq!(bodies.len(), 2);
    assert!(bodies[0].matches_internal_header(int_header));
    cache.assert_invariants();
}
