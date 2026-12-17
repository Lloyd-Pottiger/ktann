//! Focused contract checks against a temporary local RocksDB database.
//!
//! Every test here owns one `tempfile` directory that is removed when the test
//! finishes, so databases are isolated from each other and from any caller-owned
//! database, and cleanup never depends on a shared path. Each adapter binds a
//! distinct Backend Namespace, and every test writes a bounded number of small
//! keys and values.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkWorkerOptions, ErrorKind, IndexConfig, LogicalIndexId, Metric, Record,
    RuntimeConfig, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann::storage::WriteLogicalTxn;
use ktann::storage::backend::{
    Backend, BulkRun, BulkRunWriter, Mutation, ReadOps, ScanLimits, WriteTxn, fold_adds,
};
use ktann::storage::keys::{self, KeyRange};
use ktann::storage::values::{IndexLifecycle, IndexManifest};
use ktann_rocksdb::{BackendNamespace, RocksDbBackend, RocksDbConfig};
use rocksdb::statistics::Ticker;
use rocksdb::{MemtableFactory, Options, SliceTransform};

#[path = "../../tests/support/backend_contract.rs"]
mod shared_backend_contract;
mod support;

use shared_backend_contract::{BackendHarness, Fault, FaultInjection, RestartMode};
use support::{key, open_database, open_database_with, range};

/// Adapts a [`RocksDbBackend`] to the shared harness seam.
///
/// RocksDB cannot stage a controlled commit outcome, so fault injection is
/// declared unavailable. Backend restart is likewise declared unsupported
/// rather than silently skipped: the only honest restart is dropping the one
/// live database handle and reopening the path, but RocksDB locks the path for
/// the handle's whole lifetime and the unchanged shared suite keeps using this
/// harness after `restart()`. The two-phase `rocksdb_durability` binary proves
/// committed data survives a fresh process, and this file's reopen check proves
/// visibility through a new adapter after an orderly close.
struct RocksDbHarness {
    backend: RocksDbBackend,
}

impl BackendHarness for RocksDbHarness {
    type Backend = RocksDbBackend;

    fn backend(&self) -> &RocksDbBackend {
        &self.backend
    }

    fn fault_injection(&self) -> FaultInjection {
        FaultInjection::Unavailable
    }

    fn inject_fault(&self, _fault: Fault) {
        unreachable!("RocksDB cannot stage controlled commit faults");
    }

    fn restart_mode(&self) -> RestartMode {
        RestartMode::Unsupported
    }

    fn restart(&self) -> Self {
        unreachable!("RocksDB durability requires the external two-phase durability test");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn rocksdb_adapter_preserves_the_backend_contract() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let database_path = directory.path().join("database");
    let primary_namespace = BackendNamespace::new("ktann-issue-34-contract").expect("namespace");
    let isolated_namespace =
        BackendNamespace::new("ktann-issue-34-contract-isolated").expect("namespace");

    {
        let database = open_database(&database_path);
        let config = RocksDbConfig::default()
            .with_blocking_resource_limit(64)
            .expect("blocking limit");
        let primary =
            RocksDbBackend::with_config(database.clone(), primary_namespace.clone(), config);
        let isolated = RocksDbBackend::new(database.clone(), isolated_namespace.clone());

        // Adapter-declared facts are asserted here; the shared suite checks the
        // rest of the common contract.
        assert_eq!(primary.config().blocking_resource_limit(), 64);
        assert_eq!(primary.admission_budget().max_mutations, 10_000);
        assert_eq!(primary.admission_budget().max_mutation_bytes, 9_000_000);
        assert_eq!(primary.hard_limits().max_value_bytes, u32::MAX as usize);

        let harness = RocksDbHarness { backend: primary };
        shared_backend_contract::run_suite(&harness).await;
        let primary = harness.backend;

        // Adapter-specific: two namespaces over one database are isolated.
        let mut write = primary.begin_write().await.expect("begin write");
        write
            .put(key(b"shared"), key(b"primary"))
            .await
            .expect("put");
        write.commit().await.expect("commit primary");

        let mut isolated_write = isolated.begin_write().await.expect("begin isolated write");
        isolated_write
            .put(key(b"shared"), key(b"isolated"))
            .await
            .expect("isolated put");
        isolated_write.commit().await.expect("commit isolated");
        let mut isolated_read = isolated.begin_read().await.expect("begin isolated read");
        assert_eq!(
            isolated_read
                .get(key(b"shared"))
                .await
                .expect("isolated get"),
            Some(key(b"isolated")),
        );

        // Adapter-specific: multi-entry pages fit within the adapter's 4 MiB
        // scan-page byte ceiling, while larger scans cap at 4 MiB even when
        // the caller requests an unbounded byte limit.
        let mut seed = primary.begin_write().await.expect("begin scan seed");
        let medium_value = Bytes::from(vec![5; 60_000]);
        seed.put(key(b"med/a"), medium_value.clone())
            .await
            .expect("seed med a");
        seed.put(key(b"med/b"), medium_value)
            .await
            .expect("seed med b");
        let large_value = Bytes::from(vec![7; 2_500_000]);
        seed.put(key(b"large/a"), large_value.clone())
            .await
            .expect("seed large a");
        seed.put(key(b"large/b"), large_value)
            .await
            .expect("seed large b");
        seed.commit().await.expect("commit scan seed");
        let mut scan = primary.begin_read().await.expect("begin scan");
        let medium_page = scan
            .scan(
                &range(b"med/", b"med0"),
                ScanLimits {
                    item_limit: 10,
                    byte_limit: usize::MAX,
                },
            )
            .await
            .expect("medium scan fits in 4 MiB");
        assert_eq!(medium_page.items().len(), 2);
        assert!(medium_page.is_terminal());

        let capped_page = scan
            .scan(
                &range(b"large/", b"large0"),
                ScanLimits {
                    item_limit: 10,
                    byte_limit: usize::MAX,
                },
            )
            .await
            .expect("adapter-capped scan");
        assert_eq!(capped_page.items().len(), 1);
        assert_eq!(
            capped_page.next_start().expect("adapter cursor").as_ref(),
            b"large/a\x00",
        );

        // Adapter-specific: exceeding the declared admission budget is rejected.
        let mut count_limited = primary.begin_write().await.expect("begin count limit");
        let too_many = (0..=primary.admission_budget().max_mutations)
            .map(|_| Mutation::Delete {
                key: key(b"limit/count"),
            })
            .collect();
        assert_eq!(
            count_limited
                .batch_mutate(too_many)
                .await
                .expect_err("mutation count limit")
                .kind(),
            ErrorKind::LimitExceeded,
        );
        count_limited.rollback().await;

        let mut bytes_limited = primary.begin_write().await.expect("begin byte limit");
        assert_eq!(
            bytes_limited
                .put(
                    key(b"limit/bytes"),
                    Bytes::from(vec![0; primary.admission_budget().max_mutation_bytes]),
                )
                .await
                .expect_err("mutation byte limit")
                .kind(),
            ErrorKind::LimitExceeded,
        );
        bytes_limited.rollback().await;
        // Adapter-specific: range clears persist durably across reopen.
        let mut clear_seed = primary.begin_write().await.expect("begin clear seed");
        clear_seed
            .put(key(b"durable_clear/a"), key(b"gone"))
            .await
            .expect("put a");
        clear_seed
            .put(key(b"durable_clear/b"), key(b"gone"))
            .await
            .expect("put b");
        clear_seed
            .put(key(b"durable_keep"), key(b"kept"))
            .await
            .expect("put keep");
        clear_seed.commit().await.expect("commit clear seed");
        let mut clearer = primary.begin_write().await.expect("begin clear");
        clearer
            .clear_range(&range(b"durable_clear/", b"durable_clear0"))
            .await
            .expect("clear range");
        clearer.commit().await.expect("commit clear");

        drop(scan);
        drop(isolated_read);
        primary.shutdown().await;
        isolated.shutdown().await;
    }

    // Adapter-specific: committed data and range clears survive a real reopen at the same path.
    let reopened = RocksDbBackend::new(open_database(&database_path), primary_namespace);
    let mut durable = reopened.begin_read().await.expect("begin durable read");
    assert_eq!(
        durable.get(key(b"shared")).await.expect("durable get"),
        Some(key(b"primary")),
    );
    assert_eq!(
        durable
            .get(key(b"durable_clear/a"))
            .await
            .expect("durable cleared a"),
        None,
    );
    assert_eq!(
        durable
            .get(key(b"durable_clear/b"))
            .await
            .expect("durable cleared b"),
        None,
    );
    assert_eq!(
        durable
            .get(key(b"durable_keep"))
            .await
            .expect("durable keep"),
        Some(key(b"kept")),
    );
    drop(durable);
    reopened.shutdown().await;

    let isolated = RocksDbBackend::new(open_database(&database_path), isolated_namespace);
    let mut isolated_durable = isolated
        .begin_read()
        .await
        .expect("begin isolated durable read");
    assert_eq!(
        isolated_durable
            .get(key(b"shared"))
            .await
            .expect("isolated durable get"),
        Some(key(b"isolated")),
    );
    drop(isolated_durable);
    isolated.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn concurrent_protected_create_conflicts_instead_of_overwriting() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-issue-34-insert-conflict").expect("namespace");
    let backend = RocksDbBackend::new(open_database(directory.path()), namespace);

    let mut first = backend.begin_write().await.expect("begin first");
    let mut second = backend.begin_write().await.expect("begin second");
    assert_eq!(
        first
            .get_for_update(key(b"unique"))
            .await
            .expect("first read"),
        None,
    );
    assert_eq!(
        second
            .get_for_update(key(b"unique"))
            .await
            .expect("second read"),
        None,
    );
    first
        .put(key(b"unique"), key(b"1"))
        .await
        .expect("first put");
    second
        .put(key(b"unique"), key(b"2"))
        .await
        .expect("second put");

    first.commit().await.expect("first commit wins");
    // The loser conflicts in the adapter's ConflictTracker and aborts with a
    // retryable abort rather than silently overwriting the winner.
    let error = second.commit().await.expect_err("second create conflicts");
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);

    let mut read = backend.begin_read().await.expect("begin read");
    assert_eq!(
        read.get(key(b"unique")).await.expect("get"),
        Some(key(b"1"))
    );
    drop(read);
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn open_snapshot_paginates_consistently_across_concurrent_commits() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-issue-34-snapshot-pages").expect("namespace");
    let backend = RocksDbBackend::new(open_database(directory.path()), namespace);

    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        for (suffix, value) in ["a", "b", "c", "d", "e", "f"].iter().zip(1_u8..=6) {
            seed.put(
                Bytes::from(format!("snap/{suffix}").into_bytes()),
                Bytes::from(vec![value]),
            )
            .await
            .expect("seed put");
        }
        seed.commit().await.expect("commit seed");
    }

    // The snapshot opens before the concurrent commit, so every page below
    // must observe the pre-commit state.
    let mut reader = backend.begin_read().await.expect("begin snapshot");
    {
        let mut concurrent = backend.begin_write().await.expect("begin concurrent");
        concurrent
            .delete(key(b"snap/d"))
            .await
            .expect("concurrent delete");
        concurrent
            .put(key(b"snap/z"), key(b"7"))
            .await
            .expect("concurrent put");
        concurrent.commit().await.expect("commit concurrent");
    }

    let limits = ScanLimits {
        item_limit: 2,
        byte_limit: 1_024,
    };
    let range = range(b"snap/", b"snap0");
    let mut pages = 0_usize;
    let mut start = range.start().to_vec();
    let mut items = Vec::new();
    loop {
        let page = reader
            .scan(&KeyRange::new(start.clone(), range.end().to_vec()), limits)
            .await
            .expect("snapshot page");
        for item in page.items() {
            items.push((item.key().to_vec(), item.value().to_vec()));
        }
        pages += 1;
        match page.next_start() {
            Some(next) => start = next.to_vec(),
            None => break,
        }
    }

    let expected: Vec<(Vec<u8>, Vec<u8>)> = ["a", "b", "c", "d", "e", "f"]
        .iter()
        .zip(1_u8..=6)
        .map(|(suffix, value)| (format!("snap/{suffix}").into_bytes(), vec![value]))
        .collect();
    assert_eq!(
        pages, 3,
        "six keys paginate as three pages of two without gaps or duplicates",
    );
    assert_eq!(
        items, expected,
        "the open snapshot keeps the deleted key and hides the inserted key",
    );
    drop(reader);
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn write_snapshots_do_not_pin_blocking_slots_across_awaits() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-issue-347-decoupled-writes").expect("namespace");
    let config = RocksDbConfig::default()
        .with_blocking_resource_limit(1)
        .expect("blocking limit");
    let backend = RocksDbBackend::with_config(open_database(directory.path()), namespace, config);

    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        seed.put(key(b"seed"), key(b"1")).await.expect("seed put");
        seed.commit().await.expect("commit seed");
    }

    // Multiple open write transactions must coexist under a single blocking
    // permit without starving each other or concurrent reads.
    let mut first = backend.begin_write().await.expect("first write");
    let mut second = tokio::time::timeout(Duration::from_secs(1), backend.begin_write())
        .await
        .expect("second write open must not block on idle write snapshots")
        .expect("second write");
    assert_eq!(
        first.get(key(b"seed")).await.expect("first get"),
        Some(key(b"1")),
    );
    second
        .put(key(b"seed"), key(b"2"))
        .await
        .expect("second put");
    second.commit().await.expect("second commit");

    // `first` keeps its pre-commit snapshot while concurrent reads see the commit.
    assert_eq!(
        first.get(key(b"seed")).await.expect("first snapshot"),
        Some(key(b"1")),
    );
    let mut reader = backend.begin_read().await.expect("begin read");
    assert_eq!(
        reader.get(key(b"seed")).await.expect("reader get"),
        Some(key(b"2")),
    );
    first.rollback().await;
    drop(reader);
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn read_snapshots_do_not_pin_blocking_slots_across_awaits() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-decoupled-reads").expect("namespace");
    let config = RocksDbConfig::default()
        .with_blocking_resource_limit(1)
        .expect("blocking limit");
    let backend = RocksDbBackend::with_config(open_database(directory.path()), namespace, config);

    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        seed.put(key(b"k"), key(b"v1")).await.expect("seed put");
        seed.commit().await.expect("commit seed");
    }

    // Multiple open read snapshots must coexist under a single blocking slot.
    let mut readers = Vec::new();
    for _ in 0..4 {
        readers.push(
            tokio::time::timeout(Duration::from_secs(1), backend.begin_read())
                .await
                .expect("read open must not block on idle snapshots")
                .expect("begin read"),
        );
    }

    // Idle read snapshots must not starve concurrent writes.
    {
        let mut write = tokio::time::timeout(Duration::from_secs(1), backend.begin_write())
            .await
            .expect("write open must not block on idle read snapshots")
            .expect("begin write");
        write.put(key(b"k"), key(b"v2")).await.expect("write put");
        write.commit().await.expect("commit write");
    }

    // Every pre-commit snapshot keeps observing its original snapshot state.
    for reader in &mut readers {
        assert_eq!(
            reader.get(key(b"k")).await.expect("snapshot get"),
            Some(key(b"v1")),
        );
    }
    let mut after = backend.begin_read().await.expect("post-commit read");
    assert_eq!(
        after.get(key(b"k")).await.expect("post-commit get"),
        Some(key(b"v2")),
    );
    drop(readers);
    drop(after);
    backend.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn current_thread_runtime_supports_reads_and_writes_without_panicking() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-current-thread").expect("namespace");
    let backend = RocksDbBackend::new(open_database(directory.path()), namespace);

    let mut write = backend.begin_write().await.expect("begin write");
    write.put(key(b"ct/a"), key(b"1")).await.expect("put a");
    write.put(key(b"ct/b"), key(b"2")).await.expect("put b");
    write.commit().await.expect("commit");

    let mut read = backend.begin_read().await.expect("begin read");
    assert_eq!(read.get(key(b"ct/a")).await.expect("get"), Some(key(b"1")));
    assert_eq!(
        read.batch_get(vec![key(b"ct/b"), key(b"ct/a"), key(b"ct/b"), key(b"ct/x")])
            .await
            .expect("batch get"),
        vec![Some(key(b"2")), Some(key(b"1")), Some(key(b"2")), None],
    );
    let page = read
        .scan(
            &range(b"ct/", b"ct0"),
            ScanLimits {
                item_limit: 10,
                byte_limit: 1_024,
            },
        )
        .await
        .expect("scan");
    assert_eq!(page.items().len(), 2);
    let pages = read
        .batch_scan(
            &[range(b"ct/a", b"ct/b"), range(b"ct/b", b"ct0")],
            ScanLimits {
                item_limit: 10,
                byte_limit: 1_024,
            },
        )
        .await
        .expect("batch scan");
    assert_eq!(pages.len(), 2);
    assert_eq!(pages[0].items().len(), 1);
    assert_eq!(pages[1].items().len(), 1);

    drop(read);
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_get_preserves_unsorted_order_duplicates_missing_and_chunks() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-sorted-batch-get").expect("namespace");
    let backend = RocksDbBackend::new(open_database(directory.path()), namespace);

    const COUNT: usize = 1_100;
    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        for i in 0..COUNT {
            seed.put(
                Bytes::from(format!("k/{i:04}")),
                Bytes::from(format!("v/{i:04}")),
            )
            .await
            .expect("seed put");
        }
        seed.commit().await.expect("commit seed");
    }

    // Build an unsorted request spanning > MAX_BATCH_POINT_READS (1,024) keys
    // with duplicates and missing keys interspersed throughout.
    let mut requested = Vec::with_capacity(COUNT + 128);
    let mut expected = Vec::with_capacity(COUNT + 128);
    for step in 0..COUNT {
        let index = (step * 73 + 19) % COUNT;
        requested.push(Bytes::from(format!("k/{index:04}")));
        expected.push(Some(Bytes::from(format!("v/{index:04}"))));
        if step % 17 == 0 {
            requested.push(Bytes::from(format!("k/{index:04}")));
            expected.push(Some(Bytes::from(format!("v/{index:04}"))));
        }
        if step % 23 == 0 {
            requested.push(Bytes::from(format!("missing/{step:04}")));
            expected.push(None);
        }
    }
    assert!(requested.len() > 1_024);

    let mut read = backend.begin_read().await.expect("begin read");
    assert!(
        read.batch_get(Vec::new())
            .await
            .expect("empty batch_get")
            .is_empty()
    );
    assert_eq!(
        read.batch_get(vec![Bytes::from_static(b"k/0042")])
            .await
            .expect("single batch_get"),
        vec![Some(Bytes::from_static(b"v/0042"))],
    );
    let got = read.batch_get(requested.clone()).await.expect("batch_get");
    assert_eq!(got, expected);
    drop(read);

    // Write transactions share the sorted batch_get path and must still observe
    // uncommitted mutations in caller order.
    let mut write = backend.begin_write().await.expect("begin write");
    write
        .put(Bytes::from_static(b"k/0019"), Bytes::from_static(b"staged"))
        .await
        .expect("staged put");
    write
        .delete(Bytes::from_static(b"k/0092"))
        .await
        .expect("staged delete");
    let got_write = write
        .batch_get(vec![
            Bytes::from_static(b"k/0092"),
            Bytes::from_static(b"k/0019"),
            Bytes::from_static(b"k/0000"),
            Bytes::from_static(b"k/0019"),
            Bytes::from_static(b"missing/x"),
        ])
        .await
        .expect("write batch_get");
    assert_eq!(
        got_write,
        vec![
            None,
            Some(Bytes::from_static(b"staged")),
            Some(Bytes::from_static(b"v/0000")),
            Some(Bytes::from_static(b"staged")),
            None,
        ],
    );
    write.rollback().await;
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn scan_uses_total_order_with_a_hash_memtable() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new([]).expect("namespace");
    let physical_prefix_bytes = b"\0ktann-rocksdb".len() + 1;
    let mut options = Options::default();
    options.create_if_missing(true);
    options.set_prefix_extractor(SliceTransform::create_fixed_prefix(
        physical_prefix_bytes + 1,
    ));
    options.set_allow_concurrent_memtable_write(false);
    options.set_memtable_factory(MemtableFactory::HashSkipList {
        bucket_count: 1_000,
        height: 4,
        branching_factor: 4,
    });
    let database = open_database_with(directory.path(), &options);
    let backend = RocksDbBackend::new(database, namespace);

    let mut seed = backend.begin_write().await.expect("begin seed");
    seed.put(key(b"a/item"), key(b"a")).await.expect("put a");
    seed.put(key(b"b/item"), key(b"b")).await.expect("put b");
    seed.commit().await.expect("commit seed");

    let mut read = backend.begin_read().await.expect("begin read");
    let page = read
        .scan(
            &range(b"", b"\xff"),
            ScanLimits {
                item_limit: 10,
                byte_limit: 1_024,
            },
        )
        .await
        .expect("scan across prefixes");
    assert_eq!(
        page.items()
            .iter()
            .map(|item| item.key().as_ref())
            .collect::<Vec<_>>(),
        vec![&b"a/item"[..], &b"b/item"[..]],
    );
    assert!(page.next_start().is_none());

    let batched = read
        .batch_scan(
            &[range(b"b/", b"c/"), range(b"a/", b"b/")],
            ScanLimits {
                item_limit: 10,
                byte_limit: 1_024,
            },
        )
        .await
        .expect("batch scan across prefixes with hash memtable");
    assert_eq!(batched.len(), 2);
    assert_eq!(batched[0].items().len(), 1);
    assert_eq!(batched[0].items()[0].key().as_ref(), b"b/item");
    assert_eq!(batched[1].items().len(), 1);
    assert_eq!(batched[1].items()[0].key().as_ref(), b"a/item");
    drop(read);
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_get_uses_total_order_with_prefix_extractor_and_hash_memtable() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new([]).expect("namespace");
    let physical_prefix_bytes = b"\0ktann-rocksdb".len() + 1;
    let mut options = Options::default();
    options.create_if_missing(true);
    options.set_prefix_extractor(SliceTransform::create_fixed_prefix(
        physical_prefix_bytes + 1,
    ));
    options.set_allow_concurrent_memtable_write(false);
    options.set_memtable_factory(MemtableFactory::HashSkipList {
        bucket_count: 1_000,
        height: 4,
        branching_factor: 4,
    });
    let mut table = rocksdb::BlockBasedOptions::default();
    table.set_bloom_filter(10.0, false);
    table.set_whole_key_filtering(false);
    options.set_block_based_table_factory(&table);
    let database = open_database_with(directory.path(), &options);
    let backend = RocksDbBackend::new(database.clone(), namespace);

    // Seed 10 keys across distinct 1-byte prefixes so `batch_get` exercises the
    // sorted `DBRawIterator` resident probe (`>= 8` keys) across prefix buckets.
    let mut seed = backend.begin_write().await.expect("begin seed");
    for prefix_byte in b'a'..=b'j' {
        let k = Bytes::from(vec![prefix_byte, b'/', b'1']);
        let v = Bytes::from(vec![prefix_byte]);
        seed.put(k, v).await.expect("put");
    }
    seed.commit().await.expect("commit seed");

    // Mix present prefixes, absent prefixes (`0/`, `e2`->`m/`, `z/`), unsorted order.
    let query = vec![
        key(b"j/1"),
        key(b"0/absent"),
        key(b"a/1"),
        key(b"m/absent"),
        key(b"c/1"),
        key(b"e/1"),
        key(b"g/1"),
        key(b"b/1"),
        key(b"d/1"),
        key(b"f/1"),
        key(b"h/1"),
        key(b"i/1"),
        key(b"z/absent"),
    ];
    let expected = vec![
        Some(key(b"j")),
        None,
        Some(key(b"a")),
        None,
        Some(key(b"c")),
        Some(key(b"e")),
        Some(key(b"g")),
        Some(key(b"b")),
        Some(key(b"d")),
        Some(key(b"f")),
        Some(key(b"h")),
        Some(key(b"i")),
        None,
    ];

    // 1. Memtable-resident (HashSkipList + prefix_extractor).
    let mut read_mem = backend.begin_read().await.expect("begin read mem");
    assert_eq!(
        read_mem.batch_get(query.clone()).await.expect("mem batch"),
        expected
    );
    drop(read_mem);

    // 2. Flushed SST with prefix bloom filter (warmed in block cache).
    database.flush().expect("flush");
    let mut read_cold = backend.begin_read().await.expect("begin read cold");
    assert_eq!(
        read_cold
            .batch_get(query.clone())
            .await
            .expect("cold sst batch"),
        expected
    );
    drop(read_cold);
    let mut read_warm = backend.begin_read().await.expect("begin read warm");
    assert_eq!(
        read_warm.batch_get(query).await.expect("warm sst batch"),
        expected
    );
    drop(read_warm);
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_scan_matches_single_scan_oracle_across_edge_cases() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-batch-scan-oracle").expect("namespace");
    let backend = RocksDbBackend::new(open_database(directory.path()), namespace);

    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        for i in 0_u8..6 {
            seed.put(
                Bytes::from(format!("p0/{i}")),
                Bytes::from(vec![b'0' + i; usize::from(i + 1) * 4]),
            )
            .await
            .expect("put p0");
            seed.put(
                Bytes::from(format!("p1/{i}")),
                Bytes::from(vec![b'a' + i; usize::from(i + 1) * 5]),
            )
            .await
            .expect("put p1");
        }
        for i in 0_u8..4 {
            seed.put(
                Bytes::from(format!("p2/{i}")),
                Bytes::from(format!("v2-{i:02}")),
            )
            .await
            .expect("put p2");
        }
        for i in 0_u8..3 {
            seed.put(
                Bytes::from(format!("p4/{i}")),
                Bytes::from(format!("v4-{i:02}")),
            )
            .await
            .expect("put p4");
        }
        seed.put(key(b"p5/big"), Bytes::from(vec![0xab; 200]))
            .await
            .expect("put big");
        seed.put(key(b"p5/next"), key(b"tail"))
            .await
            .expect("put tail");
        seed.commit().await.expect("commit seed");
    }

    // Unsorted, duplicate, overlapping, nested, adjacent (exact boundary key
    // `p0/3`), same-start/different-end, empty, inverted, gap, out-of-bounds,
    // and oversized-item ranges.
    let ranges = vec![
        range(b"p4/", b"p5/"),
        range(b"p0/1", b"p2/2"),
        range(b"p1/2", b"p1/2"),
        range(b"p0/0", b"p0/3"),
        range(b"p0/3", b"p1/0"),
        range(b"p2/3", b"p2/0"),
        range(b"p0/1", b"p2/2"),
        range(b"p0/1", b"p1/1"),
        range(b"p3/", b"p4/"),
        range(b"a/", b"b/"),
        range(b"z/", b"zz/"),
        range(b"p5/", b"p6/"),
        range(b"p0/3", b"p1/0"),
    ];

    let limit_cases = [
        ScanLimits {
            item_limit: 100,
            byte_limit: 1 << 20,
        },
        ScanLimits {
            item_limit: 1,
            byte_limit: 1_024,
        },
        ScanLimits {
            item_limit: 2,
            byte_limit: 1_024,
        },
        ScanLimits {
            item_limit: 10,
            byte_limit: 24,
        },
        ScanLimits {
            item_limit: 10,
            byte_limit: 100,
        },
    ];

    let mut read = backend.begin_read().await.expect("begin read");

    // Zero limits fail closed even for empty or all-empty range slices.
    for invalid in [
        ScanLimits {
            item_limit: 0,
            byte_limit: 64,
        },
        ScanLimits {
            item_limit: 4,
            byte_limit: 0,
        },
    ] {
        assert_eq!(
            read.batch_scan(&[], invalid)
                .await
                .expect_err("zero limit on empty batch")
                .kind(),
            ErrorKind::InvalidArgument,
        );
        assert_eq!(
            read.batch_scan(&[range(b"p1/2", b"p1/2")], invalid)
                .await
                .expect_err("zero limit on empty range")
                .kind(),
            ErrorKind::InvalidArgument,
        );
    }

    // All-empty/inverted batch returns matching empty terminal pages.
    let valid_limits = ScanLimits {
        item_limit: 4,
        byte_limit: 256,
    };
    let all_empty = read
        .batch_scan(
            &[range(b"b", b"b"), range(b"z", b"a"), range(b"", b"")],
            valid_limits,
        )
        .await
        .expect("all empty batch");
    assert_eq!(all_empty.len(), 3);
    assert!(
        all_empty
            .iter()
            .all(|page| page.items().is_empty() && page.is_terminal())
    );

    // One non-empty range mixed with empty/inverted ranges matches single scan.
    let single_non_empty = [
        range(b"z", b"a"),
        range(b"p0/1", b"p0/4"),
        range(b"p1/0", b"p1/0"),
    ];
    let mixed_pages = read
        .batch_scan(&single_non_empty, valid_limits)
        .await
        .expect("mixed single non-empty");
    assert!(mixed_pages[0].items().is_empty() && mixed_pages[0].is_terminal());
    assert_eq!(
        mixed_pages[1],
        read.scan(&single_non_empty[1], valid_limits)
            .await
            .expect("oracle single scan"),
    );
    assert!(mixed_pages[2].items().is_empty() && mixed_pages[2].is_terminal());

    // Exact page-by-page parity against single-range `scan()` across all limits.
    for limits in limit_cases {
        let batched = read
            .batch_scan(&ranges, limits)
            .await
            .expect("read batch_scan");
        assert_eq!(batched.len(), ranges.len());
        for (idx, r) in ranges.iter().enumerate() {
            let expected = read.scan(r, limits).await.expect("oracle scan");
            assert_eq!(
                batched[idx], expected,
                "read batch_scan mismatch at index {idx} under limits {limits:?}"
            );
        }

        // Full multi-page lockstep pagination via `batch_scan` must collect the
        // exact same complete stream per leg as single-range pagination.
        let mut active: Vec<(usize, KeyRange)> = ranges.iter().cloned().enumerate().collect();
        let mut collected: Vec<Vec<(Bytes, Bytes)>> = vec![Vec::new(); ranges.len()];
        while !active.is_empty() {
            let wave: Vec<KeyRange> = active.iter().map(|(_, r)| r.clone()).collect();
            let pages = read
                .batch_scan(&wave, limits)
                .await
                .expect("paginated batch_scan");
            let mut next_active = Vec::new();
            for ((orig_idx, r), page) in active.into_iter().zip(pages) {
                collected[orig_idx].extend(
                    page.items()
                        .iter()
                        .map(|item| (item.key().clone(), item.value().clone())),
                );
                if let Some(next_start) = page.next_start() {
                    next_active.push((
                        orig_idx,
                        KeyRange::new(next_start.to_vec(), r.end().to_vec()),
                    ));
                }
            }
            active = next_active;
        }
        for (idx, r) in ranges.iter().enumerate() {
            let full = read
                .scan(
                    r,
                    ScanLimits {
                        item_limit: 1_000,
                        byte_limit: 1 << 20,
                    },
                )
                .await
                .expect("full oracle scan");
            assert!(full.is_terminal());
            let expected: Vec<(Bytes, Bytes)> = full
                .items()
                .iter()
                .map(|item| (item.key().clone(), item.value().clone()))
                .collect();
            assert_eq!(
                collected[idx], expected,
                "paginated batch_scan stream mismatch at index {idx} under limits {limits:?}"
            );
        }
    }
    drop(read);

    // Write transaction read-your-writes parity (uncommitted puts, overwrites,
    // deletes, range clears, post-clear writes, and adds across unsorted,
    // overlapping, adjacent, duplicate, and empty ranges).
    let mut write = backend.begin_write().await.expect("begin write");
    write
        .put(key(b"p0/2"), key(b"overwritten"))
        .await
        .expect("overwrite p0/2");
    write.delete(key(b"p0/3")).await.expect("delete boundary");
    write
        .clear_range(&range(b"p1/1", b"p1/4"))
        .await
        .expect("clear subrange");
    write
        .put(key(b"p1/2"), key(b"revived"))
        .await
        .expect("revive cleared key");
    write
        .batch_mutate(vec![Mutation::Add {
            key: key(b"p2/1"),
            operand: Bytes::copy_from_slice(&1_u64.to_le_bytes()),
        }])
        .await
        .expect("stage add");
    write
        .put(key(b"p3/1"), key(b"staged-gap"))
        .await
        .expect("stage gap key");
    write
        .put(key(b"p5/mid"), key(b"staged-mid"))
        .await
        .expect("stage mid key");

    // `scan` and `batch_scan` share one merge engine, so also check the merged
    // stream against a model (committed rows with the staged mutations
    // applied), paginated under every limit.
    let everything = range(b"p0/", b"p6/");
    let mut model_read = backend.begin_read().await.expect("begin model read");
    let committed = model_read
        .scan(
            &everything,
            ScanLimits {
                item_limit: 1_000,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("committed rows");
    assert!(committed.is_terminal());
    drop(model_read);
    let mut model: BTreeMap<Bytes, Bytes> = committed
        .items()
        .iter()
        .map(|item| (item.key().clone(), item.value().clone()))
        .collect();
    model.insert(key(b"p0/2"), key(b"overwritten"));
    model.remove(&key(b"p0/3"));
    model.retain(|k, _| !(b"p1/1".as_slice()..b"p1/4".as_slice()).contains(&k.as_ref()));
    model.insert(key(b"p1/2"), key(b"revived"));
    let added = fold_adds(
        model.get(&key(b"p2/1")).map(|value| value.as_ref()),
        &[Bytes::copy_from_slice(&1_u64.to_le_bytes())],
    );
    model.insert(key(b"p2/1"), added);
    model.insert(key(b"p3/1"), key(b"staged-gap"));
    model.insert(key(b"p5/mid"), key(b"staged-mid"));
    let model: Vec<(Bytes, Bytes)> = model.into_iter().collect();
    for limits in limit_cases {
        let mut cursor = everything.clone();
        let mut merged = Vec::new();
        loop {
            let page = write.scan(&cursor, limits).await.expect("merged page");
            merged.extend(
                page.items()
                    .iter()
                    .map(|item| (item.key().clone(), item.value().clone())),
            );
            let Some(next_start) = page.next_start() else {
                break;
            };
            cursor = KeyRange::new(next_start.to_vec(), everything.end().to_vec());
        }
        assert_eq!(merged, model, "merged write scan under limits {limits:?}");
    }

    for limits in [limit_cases[0], limit_cases[2], limit_cases[4]] {
        let batched = write
            .batch_scan(&ranges, limits)
            .await
            .expect("write batch_scan");
        assert_eq!(batched.len(), ranges.len());
        for (idx, r) in ranges.iter().enumerate() {
            let expected = write.scan(r, limits).await.expect("write oracle scan");
            assert_eq!(
                batched[idx], expected,
                "write batch_scan mismatch at index {idx} under limits {limits:?}"
            );
        }
    }
    assert!(
        write
            .batch_scan(&[], valid_limits)
            .await
            .expect("empty write batch_scan")
            .is_empty()
    );
    let write_all_empty = write
        .batch_scan(&[range(b"z", b"a"), range(b"m", b"m")], valid_limits)
        .await
        .expect("all-empty write batch_scan");
    assert_eq!(write_all_empty.len(), 2);
    assert!(
        write_all_empty
            .iter()
            .all(|p| p.items().is_empty() && p.is_terminal())
    );
    let invalid_write = write
        .batch_scan(
            &[],
            ScanLimits {
                item_limit: 0,
                byte_limit: 16,
            },
        )
        .await
        .expect_err("zero item_limit rejected on write batch_scan");
    assert_eq!(invalid_write.kind(), ErrorKind::InvalidArgument);
    write.rollback().await;
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batch_get_for_update_rejects_oversized_key_without_registering_earlier_locks() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-bgfu-prevalidate").expect("namespace");
    let backend = RocksDbBackend::new(open_database(directory.path()), namespace);

    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        seed.put(key(b"lock-target"), key(b"v1"))
            .await
            .expect("seed target");
        seed.commit().await.expect("commit seed");
    }

    let oversized = Bytes::from(vec![b'x'; backend.hard_limits().max_key_bytes + 1]);
    let mut txn_a = backend.begin_write().await.expect("begin txn_a");
    let err = txn_a
        .batch_get_for_update(vec![key(b"lock-target"), oversized])
        .await
        .expect_err("oversized second key must fail");
    assert_eq!(err.kind(), ErrorKind::LimitExceeded);

    // Concurrently update `lock-target` in txn_b. Because txn_a validated all
    // keys before locking any key, txn_a must still commit an unrelated write
    // without observing a spurious conflict on `lock-target`.
    let mut txn_b = backend.begin_write().await.expect("begin txn_b");
    txn_b
        .put(key(b"lock-target"), key(b"v2"))
        .await
        .expect("txn_b put");
    txn_b.commit().await.expect("txn_b commit");

    txn_a
        .put(key(b"unrelated"), key(b"ok"))
        .await
        .expect("txn_a put");
    txn_a
        .commit()
        .await
        .expect("txn_a must commit cleanly without spurious conflict lock");

    let mut read = backend.begin_read().await.expect("begin read");
    assert_eq!(
        read.get(key(b"lock-target")).await.expect("read target"),
        Some(key(b"v2")),
    );
    assert_eq!(
        read.get(key(b"unrelated")).await.expect("read unrelated"),
        Some(key(b"ok")),
    );
    drop(read);
    backend.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_group_commits_preserve_protected_put_and_blind_add_order() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-group-commit-serializability").expect("namespace");
    let config = RocksDbConfig::default()
        .with_blocking_resource_limit(16)
        .expect("blocking limit");
    let backend = Arc::new(RocksDbBackend::with_config(
        open_database(directory.path()),
        namespace,
        config,
    ));

    let counter_key = key(b"counter");
    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        seed.put(
            counter_key.clone(),
            Bytes::copy_from_slice(&0_u64.to_le_bytes()),
        )
        .await
        .expect("seed counter");
        seed.commit().await.expect("commit seed");
    }

    const ADD_TASKS: usize = 8;
    const ADDS_PER_TASK: usize = 25;
    const RMW_TASKS: usize = 4;
    const RMWS_PER_TASK: usize = 15;
    const RMW_DELTA: u64 = 10;

    let mut handles = Vec::new();
    for task in 0..ADD_TASKS {
        let backend = Arc::clone(&backend);
        let counter_key = counter_key.clone();
        handles.push(tokio::spawn(async move {
            for step in 0..ADDS_PER_TASK {
                let mut txn = backend.begin_write().await.expect("begin add");
                txn.batch_mutate(vec![
                    Mutation::Add {
                        key: counter_key.clone(),
                        operand: Bytes::copy_from_slice(&1_u64.to_le_bytes()),
                    },
                    Mutation::Put {
                        key: Bytes::from(format!("add/{task}/{step}")),
                        value: key(b"1"),
                    },
                ])
                .await
                .expect("stage add");
                txn.commit().await.expect("blind add never conflicts");
            }
        }));
    }

    for _ in 0..RMW_TASKS {
        let backend = Arc::clone(&backend);
        let counter_key = counter_key.clone();
        handles.push(tokio::spawn(async move {
            for _ in 0..RMWS_PER_TASK {
                loop {
                    let mut txn = backend.begin_write().await.expect("begin rmw");
                    let raw = txn
                        .get_for_update(counter_key.clone())
                        .await
                        .expect("get_for_update counter")
                        .expect("counter exists");
                    let current = u64::from_le_bytes(raw.as_ref().try_into().expect("u64 counter"));
                    txn.put(
                        counter_key.clone(),
                        Bytes::copy_from_slice(&(current + RMW_DELTA).to_le_bytes()),
                    )
                    .await
                    .expect("put counter");
                    match txn.commit().await {
                        Ok(()) => break,
                        Err(error) if error.kind() == ErrorKind::RetryableAbort => continue,
                        Err(error) => panic!("unexpected rmw commit error: {error}"),
                    }
                }
            }
        }));
    }

    for handle in handles {
        handle.await.expect("writer task");
    }

    let mut read = backend.begin_read().await.expect("begin final read");
    let raw = read
        .get(counter_key)
        .await
        .expect("read final counter")
        .expect("counter exists");
    let final_value = u64::from_le_bytes(raw.as_ref().try_into().expect("u64 counter"));
    let expected =
        (ADD_TASKS * ADDS_PER_TASK) as u64 + (RMW_TASKS * RMWS_PER_TASK) as u64 * RMW_DELTA;
    assert_eq!(
        final_value, expected,
        "every blind Add and protected Put must conserve exact total under concurrent group commits",
    );
    drop(read);
    Arc::try_unwrap(backend)
        .expect("unique backend handle")
        .shutdown()
        .await;
}

/// Bulk Build emission commits thousands of sorted blind puts into a hidden
/// Building index per transaction. Those commits must not evict the conflict
/// evidence an unrelated online writer on another index depends on, while a
/// writer protecting a key inside an emitted run still aborts.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sorted_bulk_runs_do_not_abort_writers_of_other_indexes() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-sorted-bulk-runs").expect("namespace");
    let backend = RocksDbBackend::new(open_database(directory.path()), namespace);
    let building = LogicalIndexId::new(1).expect("index id");
    let active = LogicalIndexId::new(2).expect("index id");
    let manifest = IndexManifest::new(
        IndexLifecycle::Building,
        building,
        IndexConfig::new(2, Metric::L2).expect("config"),
        [1; 32],
    )
    .expect("manifest");
    let record_id = |n: u32| Bytes::copy_from_slice(&n.to_be_bytes());
    let record = |index, n| Bytes::from(keys::record_key(index, &record_id(n)).expect("key"));

    let mut online = backend.begin_write().await.expect("begin online writer");
    online
        .get_for_update(record(active, 7))
        .await
        .expect("protected read");
    online
        .put(record(active, 7), key(b"1"))
        .await
        .expect("stage online write");
    let mut inside_run = backend
        .begin_write()
        .await
        .expect("begin overlapping writer");
    inside_run
        .get_for_update(record(building, 3 * 5_000 + 7))
        .await
        .expect("protected read");
    inside_run
        .put(record(active, 8), key(b"1"))
        .await
        .expect("stage overlapping write");

    // More written keys than the adapter retains as per-key conflict evidence,
    // emitted the way Bulk Build commits its chunks.
    for chunk in 0..25_u32 {
        let raw = backend.begin_write().await.expect("begin bulk chunk");
        let mut txn = WriteLogicalTxn::for_index(
            raw,
            &manifest,
            backend.hard_limits(),
            backend.admission_budget(),
        );
        let kvs: Vec<(Bytes, Bytes)> = (chunk * 5_000..(chunk + 1) * 5_000)
            .map(|n| (record(building, n), Bytes::from_static(b"v")))
            .collect();
        txn.apply_sorted_blind_puts(&kvs)
            .await
            .expect("stage sorted run");
        txn.commit().await.expect("commit bulk chunk");
    }

    online
        .commit()
        .await
        .expect("bulk runs into another index must not abort the online writer");
    let error = inside_run.commit().await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::RetryableAbort);
}

/// A commit whose writes are all sorted runs skips its WAL sync; any other
/// write, and [`Backend::sync_commits`], syncs the WAL.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn only_sorted_run_commits_defer_their_wal_sync() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let mut options = Options::default();
    options.create_if_missing(true);
    options.enable_statistics();
    let backend = RocksDbBackend::new(
        open_database_with(directory.path(), &options),
        BackendNamespace::new("ktann-deferred-wal-sync").expect("namespace"),
    );
    let synced = || options.get_ticker_count(Ticker::WalFileSynced);

    let before = synced();
    let mut bulk = backend.begin_write().await.expect("begin run");
    bulk.get_for_update(key(b"fence"))
        .await
        .expect("fence read");
    bulk.put_sorted_run(vec![(key(b"a/1"), key(b"1")), (key(b"a/2"), key(b"2"))])
        .await
        .expect("stage run");
    bulk.commit().await.expect("commit run");
    assert_eq!(synced(), before, "a sorted-run-only commit defers its sync");

    backend.sync_commits().await.expect("sync commits");
    let after_barrier = synced();
    assert!(after_barrier > before, "the barrier syncs the WAL");

    let mut mixed = backend.begin_write().await.expect("begin mixed");
    mixed
        .put_sorted_run(vec![(key(b"b/1"), key(b"1"))])
        .await
        .expect("stage run");
    mixed.put(key(b"c"), key(b"1")).await.expect("stage put");
    mixed.commit().await.expect("commit mixed");
    let mut last = synced();
    assert!(last > after_barrier, "any other write syncs its commit");

    // A point write whose key lies inside a run's range is still a point
    // write: its commit syncs even though the range covers its conflict evidence.
    for point in ["put", "delete", "add"] {
        let mut txn = backend
            .begin_write()
            .await
            .expect("begin run + point write");
        txn.put_sorted_run(vec![(key(b"d/1"), key(b"1")), (key(b"d/3"), key(b"3"))])
            .await
            .expect("stage run");
        match point {
            "put" => txn.put(key(b"d/2"), key(b"2")).await,
            "delete" => txn.delete(key(b"d/2")).await,
            _ => {
                txn.batch_mutate(vec![Mutation::Add {
                    key: key(b"d/2"),
                    operand: Bytes::copy_from_slice(&1_u64.to_le_bytes()),
                }])
                .await
            }
        }
        .expect("stage point write inside the run");
        txn.commit().await.expect("commit run + point write");
        let now = synced();
        assert!(now > last, "a run plus a {point} inside its range syncs");
        last = now;
    }
}

/// Staged SST bulk runs bypass the WAL and memtable, land directly in the
/// bottommost LSM level (`level == 6`), respect concurrent snapshots, enforce
/// protected-key fencing with intact retryability on `RetryableAbort`, and
/// record range conflict evidence without aborting unrelated writers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_run_sst_ingest_bypasses_wal_lands_in_bottommost_level_and_preserves_fencing() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let mut options = Options::default();
    options.create_if_missing(true);
    options.enable_statistics();
    let database = open_database_with(directory.path(), &options);
    let backend = RocksDbBackend::new(
        database.clone(),
        BackendNamespace::new("ktann-sst-ingest").expect("namespace"),
    );

    // Seed an unrelated fence and another index key in the memtable; neither
    // overlaps the SST range, so ingestion must not flush the memtable.
    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        seed.put(key(b"fence"), key(b"v1"))
            .await
            .expect("put fence");
        seed.put(key(b"other/1"), key(b"keep"))
            .await
            .expect("put other");
        seed.commit().await.expect("commit seed");
    }

    // Build an SST run outside any transaction.
    let mut writer = backend
        .begin_bulk_run()
        .expect("begin bulk run")
        .expect("RocksDB supports bulk runs");
    for i in 0..64_u32 {
        let k = format!("bulk/{i:04}");
        let v = format!("val-{i:04}");
        assert!(
            writer
                .push(k.as_bytes(), v.as_bytes())
                .expect("push kv")
                .is_none()
        );
    }
    let run = writer
        .finish()
        .expect("finish bulk run")
        .expect("non-empty run");
    assert_eq!(run.len(), 64);

    // A snapshot taken before ingestion must not see the ingested keys.
    let mut before_snap = backend.begin_read().await.expect("begin read before");

    // A writer protecting `fence` must abort with `RetryableAbort` when a
    // concurrent commit updates `fence`, leaving `run` intact for retry.
    let mut fenced = backend.begin_write().await.expect("begin fenced");
    assert_eq!(
        fenced
            .get_for_update(key(b"fence"))
            .await
            .expect("read fence"),
        Some(key(b"v1"))
    );
    fenced.ingest_bulk_run(&run).await.expect("stage sst");

    let mut bumper = backend.begin_write().await.expect("begin bumper");
    bumper
        .put(key(b"fence"), key(b"v2"))
        .await
        .expect("bump fence");
    bumper.commit().await.expect("commit bumper");

    assert_eq!(
        fenced.commit().await.unwrap_err().kind(),
        ErrorKind::RetryableAbort
    );
    assert_eq!(
        before_snap.get(key(b"bulk/0000")).await.expect("get"),
        None,
        "aborted ingest must leave no keys visible"
    );

    // Open an unrelated writer and a writer overlapping the SST range before retrying.
    let mut unrelated = backend.begin_write().await.expect("begin unrelated");
    unrelated
        .get_for_update(key(b"other/1"))
        .await
        .expect("protect other");
    unrelated
        .put(key(b"other/1"), key(b"updated"))
        .await
        .expect("stage other");

    let mut overlapping = backend.begin_write().await.expect("begin overlapping");
    overlapping
        .get_for_update(key(b"bulk/0032"))
        .await
        .expect("protect inside sst");
    overlapping
        .put(key(b"other/2"), key(b"x"))
        .await
        .expect("stage overlapping");

    // Retry the exact same staged `run` on a fresh snapshot; it must succeed
    // without WAL writes or memtable flushes and land at the bottommost level.
    let wal_before = options.get_ticker_count(Ticker::WalFileBytes);
    let flush_before = options.get_ticker_count(Ticker::FlushWriteBytes);
    let mut retry = backend.begin_write().await.expect("begin retry");
    assert_eq!(
        retry
            .get_for_update(key(b"fence"))
            .await
            .expect("read fence"),
        Some(key(b"v2"))
    );
    retry.ingest_bulk_run(&run).await.expect("stage retry sst");
    retry.commit().await.expect("commit retry sst");

    assert_eq!(
        options.get_ticker_count(Ticker::WalFileBytes),
        wal_before,
        "SST ingestion must write zero WAL bytes"
    );
    assert_eq!(
        options.get_ticker_count(Ticker::FlushWriteBytes),
        flush_before,
        "disjoint SST ingestion must not flush the memtable"
    );
    let live = database.live_files().expect("live files");
    assert!(
        live.iter().any(|file| file.level == 6),
        "disjoint SST should ingest straight into L6, got levels: {:?}",
        live.iter().map(|f| f.level).collect::<Vec<_>>()
    );

    // Pre-ingest snapshot still sees nothing; fresh snapshot sees all 64 keys.
    assert_eq!(
        before_snap.get(key(b"bulk/0000")).await.expect("pre snap"),
        None
    );
    drop(before_snap);
    let mut after_snap = backend.begin_read().await.expect("post snap");
    for i in 0..64_u32 {
        assert_eq!(
            after_snap
                .get(Bytes::from(format!("bulk/{i:04}")))
                .await
                .expect("get ingested"),
            Some(Bytes::from(format!("val-{i:04}")))
        );
    }
    drop(after_snap);

    // Range conflict evidence aborts the overlapping writer while letting the
    // unrelated writer commit.
    unrelated
        .commit()
        .await
        .expect("unrelated writer must commit");
    assert_eq!(
        overlapping.commit().await.unwrap_err().kind(),
        ErrorKind::RetryableAbort
    );

    // Re-ingesting an already-consumed run fails closed with `InvalidArgument`.
    let mut dup = backend.begin_write().await.expect("begin dup");
    assert_eq!(
        dup.ingest_bulk_run(&run).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    drop(dup);

    // Even when zero external snapshots exist in RocksDB (`db_snapshots_` is
    // empty), ingesting a disjoint SST must still advance `latest_sequence_number`
    // via a short-lived snapshot guard (without flushing the memtable or writing
    // WAL bytes) so concurrent readers opening snapshots during `LogAndApply`
    // cannot observe torn visibility.
    let mut writer2 = backend
        .begin_bulk_run()
        .expect("begin bulk run 2")
        .expect("rocksdb supports bulk runs");
    assert!(
        writer2
            .push(b"bulk2/0000", b"val-0")
            .expect("push 2")
            .is_none()
    );
    let run2 = writer2.finish().expect("finish 2").expect("final run 2");
    let seq_before = database.latest_sequence_number();
    let wal_before2 = options.get_ticker_count(Ticker::WalFileBytes);
    let flush_before2 = options.get_ticker_count(Ticker::FlushWriteBytes);
    let mut ingest2 = backend.begin_write().await.expect("begin ingest 2");
    ingest2.ingest_bulk_run(&run2).await.expect("stage sst 2");
    ingest2.commit().await.expect("commit sst 2");
    assert!(
        database.latest_sequence_number() > seq_before,
        "disjoint SST ingest must still allocate a global seqno when db_snapshots_ is empty"
    );
    assert_eq!(options.get_ticker_count(Ticker::WalFileBytes), wal_before2);
    assert_eq!(
        options.get_ticker_count(Ticker::FlushWriteBytes),
        flush_before2
    );

    backend.shutdown().await;
}

/// Retrying a unit clears its slice with `clear_range` (`DeleteRange`) and then
/// ingests a fresh SST over the same key range; RocksDB flushes the tombstone
/// and assigns a higher global sequence number so the new SST cleanly shadows
/// both the deleted old keys and the range tombstone across flush/compaction
/// and reopen. Mixing bulk ingest with point writes, reads, or another backend
/// fails closed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bulk_run_sst_ingest_shadows_retry_clear_and_rejects_invalid_mixing() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let database = open_database(directory.path());
    let backend = RocksDbBackend::new(
        database.clone(),
        BackendNamespace::new("ktann-sst-retry").expect("namespace"),
    );
    let other_backend = RocksDbBackend::new(
        database.clone(),
        BackendNamespace::new("ktann-sst-other").expect("namespace"),
    );

    let build_run = |b: &RocksDbBackend, prefix: &str, value: &str| {
        let mut w = b.begin_bulk_run().expect("begin").expect("writer");
        for i in 0..16_u32 {
            let k = format!("{prefix}/{i:04}");
            w.push(k.as_bytes(), value.as_bytes()).expect("push");
        }
        w.finish().expect("finish").expect("run")
    };

    // Attempt 1 ingests old values.
    let run1 = build_run(&backend, "slice", "old");
    let mut t1 = backend.begin_write().await.expect("t1");
    t1.ingest_bulk_run(&run1).await.expect("stage run1");
    // Cannot read or mix mutations after staging a bulk run.
    assert_eq!(
        t1.get(key(b"slice/0000")).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        t1.put(key(b"x"), key(b"y")).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    assert_eq!(
        t1.clear_range(&range(b"a", b"b")).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    t1.commit().await.expect("commit run1");

    // Cross-backend run and mixing after point writes fail closed.
    let foreign_run = build_run(&other_backend, "slice", "foreign");
    let mut mixed = backend.begin_write().await.expect("mixed");
    assert_eq!(
        mixed
            .ingest_bulk_run(&foreign_run)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArgument
    );
    mixed.put(key(b"z"), key(b"1")).await.expect("put");
    let run2 = build_run(&backend, "slice", "new");
    assert_eq!(
        mixed.ingest_bulk_run(&run2).await.unwrap_err().kind(),
        ErrorKind::InvalidArgument
    );
    mixed.rollback().await;
    drop(foreign_run);

    // Retry attempt clears `[slice/, slice0)` with `DeleteRange` in the memtable
    // and ingests `run2` over the same range.
    let mut clear = backend.begin_write().await.expect("clear");
    clear
        .clear_range(&range(b"slice/", b"slice0"))
        .await
        .expect("clear_range");
    clear.commit().await.expect("commit clear");

    let mut t2 = backend.begin_write().await.expect("t2");
    t2.ingest_bulk_run(&run2).await.expect("stage run2");
    t2.commit().await.expect("commit run2");

    // Force flush + compaction and reopen to verify `run2` permanently shadows
    // both `run1` and the `DeleteRange` tombstone.
    database.flush().expect("flush");
    database.compact_range(None::<&[u8]>, None::<&[u8]>);
    backend.shutdown().await;
    other_backend.shutdown().await;
    drop(database);

    let reopened = RocksDbBackend::new(
        open_database(directory.path()),
        BackendNamespace::new("ktann-sst-retry").expect("namespace"),
    );
    let mut read = reopened.begin_read().await.expect("read reopened");
    for i in 0..16_u32 {
        assert_eq!(
            read.get(Bytes::from(format!("slice/{i:04}")))
                .await
                .expect("get"),
            Some(key(b"new"))
        );
    }
    drop(read);
    reopened.shutdown().await;
}

/// Opening a database with [`ktann_rocksdb::open_database`] sweeps orphaned
/// staging SST files left behind by a crashed process.
#[test]
fn open_database_sweeps_orphaned_sst_staging_files() {
    let directory = tempfile::tempdir().expect("tempdir");
    {
        let _db = open_database(directory.path());
    }
    let staging = directory.path().join(".ktann-sst-staging");
    std::fs::create_dir_all(&staging).expect("create staging dir");
    let orphan = staging.join("sst-999-1.sst");
    std::fs::write(&orphan, b"partial-sst-bytes").expect("write orphan");
    assert!(orphan.exists());

    let _reopened = open_database(directory.path());
    assert!(
        !staging.exists(),
        "open_database must sweep orphaned SST staging directory after acquiring DB lock"
    );
}

/// End-to-end Bulk Build on RocksDB promotes overflowing serving families into
/// L6 SSTs, leaves zero staging files behind, passes `Index::verify` before and
/// after reopen, and supports subsequent foreground mutations cleanly.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rocksdb_bulk_build_ingests_ssts_and_verifies_across_reopen() {
    let directory = tempfile::tempdir().expect("tempdir");
    let db_path = directory.path().join("database");
    let namespace = BackendNamespace::new("ktann-e2e-sst-bulk").expect("namespace");
    let count = 600_u64;
    let dim = 16_usize;
    let records: Arc<Vec<Record>> = Arc::new(
        (0..count)
            .map(|id| {
                let vector = (0..dim)
                    .map(|axis| (((id * 29 + axis as u64 * 13) % 97) as f32) / 10.0)
                    .collect::<Vec<_>>();
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vector,
                    Vec::new(),
                )
                .expect("record")
            })
            .collect(),
    );

    {
        let mut options = Options::default();
        options.create_if_missing(true);
        let mut table = rocksdb::BlockBasedOptions::default();
        table.set_bloom_filter(10.0, false);
        options.set_block_based_table_factory(&table);
        let db = open_database_with(&db_path, &options);
        let backend = RocksDbBackend::new(db.clone(), namespace.clone());
        let runtime = Runtime::new(
            backend,
            RuntimeConfig::default()
                .with_maintenance(0, 1)
                .expect("maintenance"),
        )
        .expect("runtime");

        let config = IndexConfig::new(dim, Metric::L2)
            .and_then(|c| c.with_leaf_partition_entries(4, 16))
            .expect("config");
        let job = runtime
            .start_bulk_build("sst-index", config)
            .await
            .expect("start bulk build");
        let worker = BulkWorkerOptions::new()
            .with_txn_limits(64, 16 * 1024)
            .expect("worker");
        let source = Arc::clone(&records);
        let index = job
            .complete(
                move || {
                    let s = Arc::clone(&source);
                    (0..s.len()).map(move |i| Ok(s[i].clone()))
                },
                BulkBuildOptions::new(),
                worker,
            )
            .await
            .expect("complete bulk build");

        let live = db.live_files().expect("live files");
        assert!(
            live.iter().any(|f| f.level == 6),
            "Bulk Build on RocksDB must ingest SSTs into L6"
        );
        let staging = db_path.join(".ktann-sst-staging");
        if staging.exists() {
            assert_eq!(
                std::fs::read_dir(&staging).expect("read staging").count(),
                0,
                "no staging SST files may remain after completion"
            );
        }

        let report = index
            .verify(VerifyOptions::default())
            .await
            .expect("verify before reopen");
        assert!(
            report.complete && report.issues.is_empty(),
            "{:?}",
            report.issues
        );
        assert_eq!(report.objects.vector_records, count);

        // Foreground mutation after SST bulk build must cleanly shadow L6 keys.
        let extra = Record::new(Bytes::from_static(b"fg-extra"), vec![1.0; dim], Vec::new())
            .expect("extra record");
        index.insert(extra).await.expect("insert after bulk build");
        index
            .delete(Bytes::copy_from_slice(&0_u64.to_be_bytes()))
            .await
            .expect("delete ingested record");

        runtime.shutdown().await.expect("shutdown");
    }

    // Reopen and verify all records and foreground updates persisted.
    let db = open_database(&db_path);
    let backend = RocksDbBackend::new(db, namespace);
    let runtime = Runtime::new(
        backend,
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .expect("maintenance"),
    )
    .expect("runtime");
    let index = runtime.open_index("sst-index").await.expect("open index");
    let report = index
        .verify(VerifyOptions::default())
        .await
        .expect("verify after reopen");
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    assert_eq!(report.objects.vector_records, count);
    assert!(
        index
            .get(Bytes::from_static(b"fg-extra"), Default::default())
            .await
            .expect("get extra")
            .is_some()
    );
    assert!(
        index
            .get(
                Bytes::copy_from_slice(&0_u64.to_be_bytes()),
                Default::default()
            )
            .await
            .expect("get deleted")
            .is_none()
    );
    runtime.shutdown().await.expect("shutdown");
}
