//! Focused contract checks against a local FoundationDB 7.3 cluster.

use bytes::Bytes;
use foundationdb::Database;
use foundationdb::options::DatabaseOption;
use ktann::api::ErrorKind;
use ktann::storage::backend::{Backend, ReadOps, ScanLimits, WriteTxn};
use ktann::storage::keys::KeyRange;
use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};

#[path = "../../tests/support/backend_contract.rs"]
mod shared_backend_contract;
mod support;

use shared_backend_contract::{BackendHarness, Fault, FaultInjection, RestartMode};
use support::{boot_foundationdb, clear_test_keys};

fn key(value: &'static [u8]) -> Bytes {
    Bytes::from_static(value)
}

fn range(start: &[u8], end: &[u8]) -> KeyRange {
    KeyRange::new(start.to_vec(), end.to_vec())
}

/// Paired snapshot reads retain point-read semantics even across intervening
/// keys, missing targets, duplicate inputs, large values, and old snapshots.
async fn check_paired_reads(backend: &FoundationDbBackend) {
    let mut seed = backend.begin_write().await.expect("begin paired seed");
    for name in [
        b"paired/a0".as_slice(),
        b"paired/a1",
        b"paired/b0",
        b"paired/b0/x",
        b"paired/b0/y",
        b"paired/b1",
        b"paired/c0/x",
        b"paired/c0/y",
        b"paired/c1",
        b"paired/e0",
        b"paired/f1",
    ] {
        seed.put(key(name), key(name))
            .await
            .expect("seed paired key");
    }
    let large = Bytes::from(vec![7; backend.hard_limits().max_value_bytes]);
    for name in [b"paired/large0".as_slice(), b"paired/large1"] {
        seed.put(key(name), large.clone())
            .await
            .expect("large value");
    }
    let mut boundary = vec![b'z'; backend.hard_limits().max_key_bytes];
    *boundary.last_mut().unwrap() = 1;
    let boundary_first = Bytes::from(boundary.clone());
    *boundary.last_mut().unwrap() = 2;
    let boundary_second = Bytes::from(boundary);
    seed.put(boundary_first.clone(), key(b"first"))
        .await
        .unwrap();
    seed.put(boundary_second.clone(), key(b"second"))
        .await
        .unwrap();
    seed.commit().await.expect("commit paired seed");

    let mut snapshot = backend.begin_read().await.expect("pin paired snapshot");
    let mut update = backend.begin_write().await.unwrap();
    update.put(key(b"paired/a0"), key(b"new")).await.unwrap();
    update.commit().await.unwrap();
    let names: &[&'static [u8]] = &[
        b"paired/a0",
        b"paired/a1",
        b"paired/a1",
        b"paired/a0",
        b"paired/b0",
        b"paired/b1",
        b"paired/c0",
        b"paired/c1",
        b"paired/d0",
        b"paired/d1",
        b"paired/e0",
        b"paired/e1",
        b"paired/f0",
        b"paired/f1",
    ];
    let expected: Vec<_> = names
        .iter()
        .map(|&name| match name {
            b"paired/c0" | b"paired/d0" | b"paired/d1" | b"paired/e1" | b"paired/f0" => None,
            _ => Some(key(name)),
        })
        .collect();
    assert_eq!(
        snapshot
            .batch_get(names.iter().map(|&name| key(name)).collect())
            .await
            .unwrap(),
        expected
    );
    assert_eq!(
        snapshot
            .batch_get(vec![key(b"paired/large0"), key(b"paired/large1")])
            .await
            .unwrap(),
        vec![Some(large.clone()), Some(large)]
    );
    assert_eq!(
        snapshot
            .batch_get(vec![boundary_first, boundary_second])
            .await
            .unwrap(),
        vec![Some(key(b"first")), Some(key(b"second"))]
    );
    drop(snapshot);

    // Update-protected reads must not acquire conflicts on intervening keys.
    let mut protected = backend.begin_write().await.unwrap();
    assert_eq!(
        protected
            .batch_get_for_update(vec![key(b"paired/conflict0"), key(b"paired/conflict1")])
            .await
            .unwrap(),
        vec![None, None]
    );
    let mut intervening = backend.begin_write().await.unwrap();
    intervening
        .put(key(b"paired/conflict0/child"), key(b"unrelated"))
        .await
        .unwrap();
    intervening.commit().await.unwrap();
    protected
        .put(key(b"paired/result"), key(b"ok"))
        .await
        .unwrap();
    protected
        .commit()
        .await
        .expect("point conflict scope unchanged");
}

/// Adapts a [`FoundationDbBackend`] to the shared harness seam.
///
/// FoundationDB reports unknown commit outcomes naturally but cannot stage a
/// specific outcome or restart the external cluster from the shared suite.
struct FoundationDbHarness {
    backend: FoundationDbBackend,
}

impl BackendHarness for FoundationDbHarness {
    type Backend = FoundationDbBackend;

    fn backend(&self) -> &FoundationDbBackend {
        &self.backend
    }

    fn fault_injection(&self) -> FaultInjection {
        FaultInjection::Unavailable
    }

    fn inject_fault(&self, _fault: Fault) {
        unreachable!("FoundationDB cannot stage controlled commit faults");
    }

    fn restart_mode(&self) -> RestartMode {
        RestartMode::Unsupported
    }

    fn restart(&self) -> Self {
        unreachable!("FoundationDB process restart requires the external durability test");
    }
}

/// Proves that pages above the old 80 KiB ceiling fit in one scan page while
/// unbounded scan requests still cap at the adapter's 1 MiB ceiling.
async fn check_scan_page_cap(backend: &FoundationDbBackend) {
    let mut seed = backend.begin_write().await.expect("begin scan cap seed");
    let value = Bytes::from(vec![5_u8; 90_000]);
    for idx in 0_u8..12 {
        seed.put(Bytes::from(format!("cap/{idx:02}")), value.clone())
            .await
            .expect("seed cap key");
    }
    seed.commit().await.expect("commit scan cap seed");

    let mut read = backend.begin_read().await.expect("begin scan cap read");
    let medium_page = read
        .scan(
            &range(b"cap/00", b"cap/02"),
            ScanLimits {
                item_limit: 10,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect("medium scan fits in 1 MiB");
    assert_eq!(medium_page.items().len(), 2);
    assert!(medium_page.is_terminal());

    let capped_page = read
        .scan(
            &range(b"cap/", b"cap0"),
            ScanLimits {
                item_limit: 20,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect("adapter-capped scan");
    assert_eq!(capped_page.items().len(), 11);
    let next_start = capped_page.next_start().expect("adapter cursor");
    assert_eq!(next_start.as_ref(), b"cap/10\x00");

    let tail_page = read
        .scan(
            &range(next_start.as_ref(), b"cap0"),
            ScanLimits {
                item_limit: 20,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect("tail scan");
    assert_eq!(tail_page.items().len(), 1);
    assert_eq!(tail_page.items()[0].key().as_ref(), b"cap/11");
    assert!(tail_page.is_terminal());
}

/// Proves that FoundationDB's native transaction-size rejection is preserved.
async fn check_native_transaction_limit(cluster_file: Option<&str>) {
    let database = Database::new(cluster_file).expect("open size-limited database");
    database
        .set_option(DatabaseOption::TransactionSizeLimit(128))
        .expect("set transaction size limit");
    let backend = FoundationDbBackend::new(
        database,
        BackendNamespace::new("ktann-issue-20-native-limit").expect("namespace"),
    );

    // This write is below the adapter's admission budget but above the lower
    // native limit configured on this database handle.
    let mut transaction = backend.begin_write().await.expect("begin limited write");
    transaction
        .put(key(b"native-limit"), Bytes::from(vec![0_u8; 256]))
        .await
        .expect("stage limited write");
    let error = transaction
        .commit()
        .await
        .expect_err("native size rejection");
    assert_eq!(error.kind(), ErrorKind::TransactionTooLarge);
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a local FoundationDB 7.3 client and cluster"]
async fn foundationdb_adapter_preserves_the_backend_contract() {
    let _network = boot_foundationdb();
    let cluster_file = std::env::var("FDB_CLUSTER_FILE").ok();
    let database = Database::new(cluster_file.as_deref()).expect("open FoundationDB");
    let primary = FoundationDbBackend::new(
        database,
        BackendNamespace::new("ktann-issue-20-contract").expect("namespace"),
    );
    let isolated = FoundationDbBackend::new(
        Database::new(cluster_file.as_deref()).expect("open isolated database handle"),
        BackendNamespace::new("ktann-issue-20-contract-isolated").expect("namespace"),
    );
    clear_test_keys(&primary).await;
    clear_test_keys(&isolated).await;

    // Adapter-declared facts are asserted here; the shared suite checks the
    // rest of the common contract.
    assert_eq!(primary.admission_budget().max_mutations, 10_000);
    assert_eq!(primary.admission_budget().max_mutation_bytes, 9_000_000);
    assert_eq!(primary.hard_limits().max_value_bytes, 100_000);
    assert!(primary.capabilities().transactional_clear_range);

    let harness = FoundationDbHarness { backend: primary };
    shared_backend_contract::run_suite(&harness).await;
    let primary = harness.backend;

    check_native_transaction_limit(cluster_file.as_deref()).await;
    check_paired_reads(&primary).await;
    check_scan_page_cap(&primary).await;

    // Adapter-specific: two namespaces over one cluster are isolated.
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

    // Adapter-specific: a transactional range clear removes a bounded logical
    // range while a later point put in the same transaction is retained, and
    // both survive a reopen against the same cluster.
    let mut clear = primary.begin_write().await.expect("begin range clear");
    clear
        .put(key(b"scan/before-clear"), key(b"removed"))
        .await
        .expect("put before clear");
    clear
        .clear_range(&range(b"scan/", b"scan0"))
        .await
        .expect("range clear");
    clear
        .put(key(b"scan/after-clear"), key(b"retained"))
        .await
        .expect("put after clear");
    clear.commit().await.expect("commit range clear");

    let reopened = FoundationDbBackend::new(
        Database::new(cluster_file.as_deref()).expect("reopen database"),
        BackendNamespace::new("ktann-issue-20-contract").expect("namespace"),
    );
    let mut durable = reopened.begin_read().await.expect("begin durable read");
    assert_eq!(
        durable.get(key(b"shared")).await.expect("durable get"),
        Some(key(b"primary")),
    );
    let after_clear = durable
        .scan(
            &range(b"scan/", b"scan0"),
            ScanLimits {
                item_limit: 10,
                byte_limit: 1_024,
            },
        )
        .await
        .expect("scan cleared range");
    assert_eq!(after_clear.items().len(), 1);
    assert_eq!(after_clear.items()[0].key().as_ref(), b"scan/after-clear");
    drop(durable);
    clear_test_keys(&reopened).await;
    clear_test_keys(&isolated).await;
}
