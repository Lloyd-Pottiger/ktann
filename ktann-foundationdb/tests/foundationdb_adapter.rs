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

/// Proves that multi-entry ranges within 1 MiB fit in one scan page while
/// unbounded scan requests still cap at the adapter's 1 MiB ceiling.
async fn check_scan_page_cap(backend: &FoundationDbBackend) {
    let mut seed = backend.begin_write().await.expect("begin scan cap seed");
    let value = Bytes::from(vec![5_u8; 90_000]);
    for idx in 0_u8..47 {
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
        .expect("medium scan fits in 4 MiB");
    assert_eq!(medium_page.items().len(), 2);
    assert!(medium_page.is_terminal());

    let capped_page = read
        .scan(
            &range(b"cap/", b"cap0"),
            ScanLimits {
                item_limit: 50,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect("adapter-capped scan");
    assert_eq!(capped_page.items().len(), 46);
    let next_start = capped_page.next_start().expect("adapter cursor");
    assert_eq!(next_start.as_ref(), b"cap/45\x00");

    let tail_page = read
        .scan(
            &range(next_start.as_ref(), b"cap0"),
            ScanLimits {
                item_limit: 50,
                byte_limit: usize::MAX,
            },
        )
        .await
        .expect("tail scan");
    assert_eq!(tail_page.items().len(), 1);
    assert_eq!(tail_page.items()[0].key().as_ref(), b"cap/46");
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

/// Opens a write transaction protecting `protected` and staging an unrelated
/// output key so committing it reports whether `protected` conflicted.
async fn begin_conflict_probe<'a>(
    backend: &'a FoundationDbBackend,
    protected: Bytes,
    output: &'static [u8],
) -> ktann_foundationdb::FoundationDbWriteTxn<'a> {
    let mut probe = backend.begin_write().await.expect("begin conflict probe");
    probe
        .protect(std::slice::from_ref(&protected))
        .expect("protect probe key");
    probe
        .put(key(output), key(b"1"))
        .await
        .expect("stage probe write");
    probe
}

/// Proves that `put_sorted_run` records one covering write-conflict range
/// `[first, keyAfter(last))`, does not leak `NextWriteNoWriteConflictRange` to
/// later mutations, handles single-key and max-length runs, validates limits
/// atomically, and shrinks native commit size.
async fn check_sorted_run_conflict_range(
    backend: &FoundationDbBackend,
    cluster_file: Option<&str>,
) {
    // Probes opened before `[run/a, run/c]` + trailing `put(run-trailing/k)`:
    // inclusive endpoints (`run/a`, `run/c`), interior unwritten (`run/b`),
    // outside keys (`run/9`, `run/c\x00`, `run/d`), and trailing normal `put`.
    let at_first = begin_conflict_probe(backend, key(b"run/a"), b"run-out/first").await;
    let inside_unwritten = begin_conflict_probe(backend, key(b"run/b"), b"run-out/inside").await;
    let at_last = begin_conflict_probe(backend, key(b"run/c"), b"run-out/last").await;
    let outside_before = begin_conflict_probe(backend, key(b"run/9"), b"run-out/before").await;
    let outside_extension =
        begin_conflict_probe(backend, key(b"run/c\x00"), b"run-out/extension").await;
    let outside_after = begin_conflict_probe(backend, key(b"run/d"), b"run-out/after").await;
    let trailing_put_reader =
        begin_conflict_probe(backend, key(b"run-trailing/k"), b"run-out/trailing").await;

    let mut writer = backend.begin_write().await.expect("begin run writer");
    writer
        .put_sorted_run(vec![
            (key(b"run/a"), key(b"va")),
            (key(b"run/c"), key(b"vc")),
        ])
        .await
        .expect("stage sorted run");
    writer
        .put(key(b"run-trailing/k"), key(b"vt"))
        .await
        .expect("stage trailing put after run");
    writer.commit().await.expect("commit run writer");

    for (label, probe) in [
        ("inclusive first key", at_first),
        ("unwritten interior key", inside_unwritten),
        ("inclusive last key", at_last),
        ("normal put after put_sorted_run", trailing_put_reader),
    ] {
        assert_eq!(
            probe
                .commit()
                .await
                .expect_err(&format!("{label} must conflict"))
                .kind(),
            ErrorKind::RetryableAbort,
        );
    }
    outside_before
        .commit()
        .await
        .expect("key before run must not conflict");
    outside_extension
        .commit()
        .await
        .expect("key extending last key is at keyAfter(last) and must not conflict");
    outside_after
        .commit()
        .await
        .expect("key after run must not conflict");

    // Single-key run: `[k, keyAfter(k))` must conflict on `k` and not on `k || 0x00`.
    let single_at = begin_conflict_probe(backend, key(b"run-single/k"), b"run-out/single-at").await;
    let single_ext =
        begin_conflict_probe(backend, key(b"run-single/k\x00"), b"run-out/single-ext").await;
    let mut single_writer = backend.begin_write().await.expect("begin single-key run");
    single_writer
        .put_sorted_run(vec![(key(b"run-single/k"), key(b"v"))])
        .await
        .expect("stage single-key run");
    single_writer.commit().await.expect("commit single-key run");
    assert_eq!(
        single_at
            .commit()
            .await
            .expect_err("single-key run must conflict on its key")
            .kind(),
        ErrorKind::RetryableAbort,
    );
    single_ext
        .commit()
        .await
        .expect("single-key run must not conflict on keyAfter(k)");

    // Boundary check: a run ending at `max_logical_key_bytes` produces a
    // `keyAfter(last)` physical end key of `FDB_MAX_KEY_BYTES + 1` (10,001B).
    // Protecting `last_max` directly proves the 10,001B upper bound covers it.
    let max_len = backend.hard_limits().max_key_bytes;
    let first_max = Bytes::from(vec![b'x'; max_len]);
    let mut mid_max_vec = vec![b'x'; max_len];
    *mid_max_vec.last_mut().unwrap() = b'y';
    let mid_max = Bytes::from(mid_max_vec);
    let mut last_max_vec = vec![b'x'; max_len];
    *last_max_vec.last_mut().unwrap() = b'z';
    let last_max = Bytes::from(last_max_vec);

    let max_first_reader =
        begin_conflict_probe(backend, first_max.clone(), b"run-out/max-first").await;
    let max_mid_reader = begin_conflict_probe(backend, mid_max, b"run-out/max-mid").await;
    let max_last_reader =
        begin_conflict_probe(backend, last_max.clone(), b"run-out/max-last").await;

    let mut max_writer = backend.begin_write().await.expect("begin max-key run");
    max_writer
        .put_sorted_run(vec![(first_max, key(b"1")), (last_max, key(b"2"))])
        .await
        .expect("stage max-key run");
    max_writer.commit().await.expect("commit max-key run");

    for (label, probe) in [
        ("max-length first key", max_first_reader),
        ("max-length interior key", max_mid_reader),
        (
            "max-length last key (10,001B keyAfter bound)",
            max_last_reader,
        ),
    ] {
        assert_eq!(
            probe
                .commit()
                .await
                .expect_err(&format!("{label} must conflict"))
                .kind(),
            ErrorKind::RetryableAbort,
        );
    }

    // Negative validation: limit and admission-budget rejections must fail before
    // staging any write, conflict range, or size charge.
    let max_val = backend.hard_limits().max_value_bytes;
    let budget = backend.admission_budget();
    let reject_probe =
        begin_conflict_probe(backend, key(b"run-reject/a"), b"run-out/reject-probe").await;
    let mut reject_txn = backend.begin_write().await.expect("begin reject txn");
    assert_eq!(
        reject_txn
            .put_sorted_run(vec![
                (key(b"run-reject/a"), key(b"ok")),
                (Bytes::from(vec![b'z'; max_len + 1]), key(b"ok")),
            ])
            .await
            .expect_err("oversized key in sorted run")
            .kind(),
        ErrorKind::LimitExceeded,
    );
    assert_eq!(
        reject_txn
            .put_sorted_run(vec![
                (key(b"run-reject/a"), key(b"ok")),
                (key(b"run-reject/b"), Bytes::from(vec![0_u8; max_val + 1])),
            ])
            .await
            .expect_err("oversized value in sorted run")
            .kind(),
        ErrorKind::LimitExceeded,
    );
    let too_many: Vec<(Bytes, Bytes)> = (0..=budget.max_mutations)
        .map(|i| (Bytes::from(format!("run-reject/m/{i:06}")), key(b"v")))
        .collect();
    assert_eq!(
        reject_txn
            .put_sorted_run(too_many)
            .await
            .expect_err("mutation count over admission budget")
            .kind(),
        ErrorKind::LimitExceeded,
    );
    let large_val = Bytes::from(vec![1_u8; max_val]);
    let over_bytes_count = budget.max_mutation_bytes / max_val + 1;
    let too_large: Vec<(Bytes, Bytes)> = (0..over_bytes_count)
        .map(|i| {
            (
                Bytes::from(format!("run-reject/b/{i:06}")),
                large_val.clone(),
            )
        })
        .collect();
    assert_eq!(
        reject_txn
            .put_sorted_run(too_large)
            .await
            .expect_err("mutation bytes over admission budget")
            .kind(),
        ErrorKind::LimitExceeded,
    );
    reject_txn
        .put(key(b"run-reject/after-error"), key(b"ok"))
        .await
        .expect("rejected sorted runs leave transaction size and state intact");
    reject_txn
        .commit()
        .await
        .expect("commit after rejected sorted runs");
    reject_probe
        .commit()
        .await
        .expect("rejected sorted runs must not add write-conflict ranges");
    let mut check = backend.begin_read().await.expect("begin reject verify");
    assert_eq!(
        check
            .batch_get(vec![key(b"run-reject/a"), key(b"run-reject/after-error")])
            .await
            .expect("read reject keys"),
        vec![None, Some(key(b"ok"))],
    );
    drop(check);

    // Native transaction-size savings: 500 keys of 100B each carry ~65 KiB of
    // mutations plus ~125 KiB of per-key write-conflict ranges in `batch_mutate`,
    // exceeding a 100 KiB native size limit, while `put_sorted_run` collapses
    // them into one range and fits cleanly.
    let limited_db = Database::new(cluster_file).expect("open limited database");
    limited_db
        .set_option(DatabaseOption::TransactionSizeLimit(100_000))
        .expect("set transaction size limit");
    let limited = FoundationDbBackend::new(
        limited_db,
        BackendNamespace::new("ktann-issue-407-size").expect("namespace"),
    );
    clear_test_keys(&limited).await;

    let kvs: Vec<(Bytes, Bytes)> = (0_u32..500)
        .map(|i| {
            let mut k = vec![b'k'; 100];
            k[92..100].copy_from_slice(&format!("{i:08}").into_bytes());
            (Bytes::from(k), key(b"v"))
        })
        .collect();

    let mut per_key = limited.begin_write().await.expect("begin per-key batch");
    per_key
        .batch_mutate(
            kvs.iter()
                .map(|(k, v)| ktann::storage::backend::Mutation::Put {
                    key: k.clone(),
                    value: v.clone(),
                })
                .collect(),
        )
        .await
        .expect("stage per-key batch");
    assert_eq!(
        per_key
            .commit()
            .await
            .expect_err("per-key conflict ranges should exceed 100 KiB limit")
            .kind(),
        ErrorKind::TransactionTooLarge,
    );

    let mut single_range = limited.begin_write().await.expect("begin sorted run");
    single_range
        .put_sorted_run(kvs)
        .await
        .expect("stage sorted run");
    single_range
        .commit()
        .await
        .expect("single-range sorted run should fit within 100 KiB limit");
    clear_test_keys(&limited).await;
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

    let harness = FoundationDbHarness { backend: primary };
    shared_backend_contract::run_suite(&harness).await;
    let primary = harness.backend;

    check_native_transaction_limit(cluster_file.as_deref()).await;
    check_paired_reads(&primary).await;
    check_scan_page_cap(&primary).await;
    check_sorted_run_conflict_range(&primary, cluster_file.as_deref()).await;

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
