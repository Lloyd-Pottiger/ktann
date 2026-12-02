//! Focused contract checks against a temporary local RocksDB database.
//!
//! Every test here owns one `tempfile` directory that is removed when the test
//! finishes, so databases are isolated from each other and from any caller-owned
//! database, and cleanup never depends on a shared path. Each adapter binds a
//! distinct Backend Namespace, and every test writes a bounded number of small
//! keys and values.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use ktann::api::ErrorKind;
use ktann::storage::backend::{Backend, InsertOutcome, Mutation, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::KeyRange;
use ktann_rocksdb::{BackendNamespace, RocksDbBackend, RocksDbConfig};
use rocksdb::{MemtableFactory, OptimisticTransactionDB, Options, SliceTransform};

#[path = "../../tests/support/backend_contract.rs"]
mod shared_backend_contract;
mod support;

use shared_backend_contract::{BackendHarness, Fault, FaultInjection, RestartMode};
use support::{key, open_database, range};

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
        let database = Arc::new(open_database(&database_path));
        let config = RocksDbConfig::default()
            .with_blocking_resource_limit(64)
            .expect("blocking limit");
        let primary =
            RocksDbBackend::with_config(Arc::clone(&database), primary_namespace.clone(), config);
        let isolated = RocksDbBackend::new(Arc::clone(&database), isolated_namespace.clone());

        // Adapter-declared facts are asserted here; the shared suite checks the
        // rest of the common contract.
        assert_eq!(primary.config().blocking_resource_limit(), 64);
        assert_eq!(primary.admission_budget().max_mutations, 10_000);
        assert_eq!(primary.admission_budget().max_mutation_bytes, 9_000_000);
        assert_eq!(primary.hard_limits().max_value_bytes, u32::MAX as usize);
        assert!(!primary.capabilities().transactional_clear_range);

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

        // Adapter-specific: pages above the previous 80 KiB ceiling fit in one
        // page while a scan page is capped at the adapter's 1 MiB byte ceiling
        // even when the caller requests an unbounded byte limit.
        let mut seed = primary.begin_write().await.expect("begin scan seed");
        let medium_value = Bytes::from(vec![5; 60_000]);
        seed.put(key(b"med/a"), medium_value.clone())
            .await
            .expect("seed med a");
        seed.put(key(b"med/b"), medium_value)
            .await
            .expect("seed med b");
        let large_value = Bytes::from(vec![7; 600_000]);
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
            .expect("medium scan fits in 1 MiB");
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
        drop(scan);
        drop(isolated_read);
        primary.shutdown().await;
        isolated.shutdown().await;
    }

    // Adapter-specific: committed data survives a real reopen at the same path.
    let reopened = RocksDbBackend::new(open_database(&database_path), primary_namespace);
    let mut durable = reopened.begin_read().await.expect("begin durable read");
    assert_eq!(
        durable.get(key(b"shared")).await.expect("durable get"),
        Some(key(b"primary")),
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
async fn concurrent_unique_insert_conflicts_instead_of_overwriting() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-issue-34-insert-conflict").expect("namespace");
    let backend = RocksDbBackend::new(open_database(directory.path()), namespace);

    let mut first = backend.begin_write().await.expect("begin first");
    let mut second = backend.begin_write().await.expect("begin second");
    assert_eq!(
        first
            .insert(key(b"unique"), key(b"1"))
            .await
            .expect("first insert"),
        InsertOutcome::Inserted,
    );
    assert_eq!(
        second
            .insert(key(b"unique"), key(b"2"))
            .await
            .expect("second insert"),
        InsertOutcome::Inserted,
    );

    first.commit().await.expect("first commit wins");
    // The loser observes RocksDB's real optimistic-conflict error, classified
    // as a retryable abort rather than a silent overwrite.
    let error = second.commit().await.expect_err("second insert conflicts");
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
async fn blocking_resource_limit_waits_for_a_live_transaction_slot() {
    let directory = tempfile::tempdir().expect("temporary database directory");
    let namespace = BackendNamespace::new("ktann-issue-34-blocking-limit").expect("namespace");
    let config = RocksDbConfig::default()
        .with_blocking_resource_limit(1)
        .expect("blocking limit");
    let backend = RocksDbBackend::with_config(open_database(directory.path()), namespace, config);

    {
        let mut seed = backend.begin_write().await.expect("begin seed");
        seed.put(key(b"seed"), key(b"1")).await.expect("seed put");
        seed.commit().await.expect("commit seed");
    }

    let mut holder = backend.begin_write().await.expect("first write slot");
    // The one native actor slot is held by the live write transaction, so the
    // next admission must wait asynchronously instead of failing or overtaking
    // the live transaction.
    assert!(
        tokio::time::timeout(Duration::from_millis(100), backend.begin_write())
            .await
            .is_err(),
        "second write open must wait while the only slot is held",
    );
    assert_eq!(
        holder.get(key(b"seed")).await.expect("holder get"),
        Some(key(b"1")),
        "the live write transaction keeps making progress while another open waits",
    );

    holder.rollback().await;
    let successor = tokio::time::timeout(Duration::from_secs(1), backend.begin_write())
        .await
        .expect("native cleanup releases the slot")
        .expect("successor admits after release");
    successor.rollback().await;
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
    let database = OptimisticTransactionDB::open(&options, directory.path()).expect("open RocksDB");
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
    drop(read);
    backend.shutdown().await;
}
