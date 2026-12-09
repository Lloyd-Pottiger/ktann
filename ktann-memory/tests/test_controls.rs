//! Deterministic test-control contract tests for [`MemoryBackend`].
//!
//! Covers durable shared-contract execution, configurable hard limits and
//! admission budgets, scan ceiling resumption, fault-plan bounds, commit
//! history redaction/replay, and transactional range-clear conflict/union rules.

use bytes::Bytes;
use ktann::api::ErrorKind;
use ktann::storage::backend::{
    AdmissionBudget, Backend, Capabilities, HardLimits, ReadOps, ScanLimits, ScanPage, WriteTxn,
};
use ktann::storage::keys::KeyRange;
use ktann_memory::MemoryBackend;
use ktann_memory::test_support::{
    CommitFault, CommitOutcome, Durability, HistoryEntry, TestConfig, WriteFaultPoint,
};

#[path = "../../tests/support/backend_contract.rs"]
mod shared_backend_contract;

use shared_backend_contract::{BackendHarness, Fault, FaultInjection, RestartMode};

fn key(bytes: &'static [u8]) -> Bytes {
    Bytes::from_static(bytes)
}

fn range(start: &[u8], end: &[u8]) -> KeyRange {
    KeyRange::new(start.to_vec(), end.to_vec())
}

fn mock() -> MemoryBackend {
    MemoryBackend::with_test_config(TestConfig::default())
}

fn mock_with_clear() -> MemoryBackend {
    MemoryBackend::with_test_config(TestConfig {
        capabilities: Capabilities {
            transactional_clear_range: true,
        },
        ..Default::default()
    })
}

async fn seed(backend: &MemoryBackend, entries: &[(&'static [u8], &'static [u8])]) {
    let mut txn = backend.begin_write().await.expect("begin write");
    for (entry_key, entry_value) in entries {
        txn.put(key(entry_key), key(entry_value))
            .await
            .expect("seed put succeeds");
    }
    txn.commit().await.expect("seed commit succeeds");
}

fn scanned_keys(page: &ScanPage) -> Vec<&[u8]> {
    page.items()
        .iter()
        .map(|item| item.key().as_ref())
        .collect()
}

fn outcomes(history: &[HistoryEntry]) -> Vec<CommitOutcome> {
    history.iter().map(|entry| entry.outcome).collect()
}

struct DeterministicHarness {
    backend: MemoryBackend,
    restart: RestartMode,
}

impl DeterministicHarness {
    fn new(mut config: TestConfig) -> Self {
        config.hard_limits.max_value_bytes = ktann::storage::values::MAX_GRAPH_VALUE_BYTES;
        let restart = match config.durability {
            Durability::Durable => RestartMode::Durable,
            Durability::Ephemeral => RestartMode::Ephemeral,
        };
        Self {
            backend: MemoryBackend::with_test_config(config),
            restart,
        }
    }
}

impl BackendHarness for DeterministicHarness {
    type Backend = MemoryBackend;

    fn backend(&self) -> &MemoryBackend {
        &self.backend
    }

    fn fault_injection(&self) -> FaultInjection {
        FaultInjection::Controlled
    }

    fn inject_fault(&self, fault: Fault) {
        let commit_fault = match fault {
            Fault::Abort => CommitFault::Abort,
            Fault::UnknownApplied => CommitFault::UnknownApplied,
            Fault::UnknownNotApplied => CommitFault::UnknownNotApplied,
        };
        self.backend
            .set_fault_plan(vec![commit_fault])
            .expect("single-step fault plan fits");
    }

    fn restart_mode(&self) -> RestartMode {
        self.restart
    }

    fn restart(&self) -> Self {
        Self {
            backend: self.backend.reopen(),
            restart: self.restart,
        }
    }
}

#[tokio::test]
async fn memory_backend_runs_the_shared_contract_suite_durable() {
    let harness = DeterministicHarness::new(TestConfig {
        durability: Durability::Durable,
        capabilities: Capabilities {
            transactional_clear_range: true,
        },
        ..Default::default()
    });
    shared_backend_contract::run_suite(&harness).await;
}

#[tokio::test]
async fn test_config_hard_and_resource_limits_are_enforced() {
    // Hard key limits reject oversized keys on every read and write path
    // without consuming protected read-set capacity on rejection.
    let key_limited = MemoryBackend::with_test_config(TestConfig {
        hard_limits: HardLimits {
            max_key_bytes: 1,
            max_value_bytes: 2,
        },
        max_read_set: 1,
        ..Default::default()
    });
    let oversized = Bytes::from_static(b"too long");
    let mut reader = key_limited.begin_read().await.expect("begin read");
    assert_eq!(
        reader.get(oversized.clone()).await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        reader
            .batch_get(vec![oversized.clone()])
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    drop(reader);

    let mut writer = key_limited.begin_write().await.expect("begin write");
    assert_eq!(
        writer
            .put(oversized.clone(), key(b"v"))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        writer.put(key(b"a"), key(b"vvv")).await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        writer.get(oversized.clone()).await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        writer
            .batch_get(vec![oversized.clone()])
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        writer
            .get_for_update(oversized.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    writer
        .get_for_update(key(b"a"))
        .await
        .expect("failed protected read does not consume read-set capacity");
    writer.rollback().await;

    let mut batch_writer = key_limited.begin_write().await.expect("begin write");
    assert_eq!(
        batch_writer
            .batch_get_for_update(vec![oversized])
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    batch_writer
        .get_for_update(key(b"a"))
        .await
        .expect("failed protected batch does not consume read-set capacity");
    batch_writer.rollback().await;

    // Active transaction cap.
    let active_limited = MemoryBackend::with_test_config(TestConfig {
        max_active_transactions: 1,
        ..Default::default()
    });
    let open = active_limited.begin_read().await.expect("first admits");
    assert_eq!(active_limited.active_transactions(), 1);
    assert_eq!(
        active_limited.begin_write().await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    drop(open);
    assert_eq!(active_limited.active_transactions(), 0);
    active_limited
        .begin_write()
        .await
        .expect("admits after release")
        .rollback()
        .await;

    // Read-set cap (deduplicates repeated keys).
    let read_set_limited = MemoryBackend::with_test_config(TestConfig {
        max_read_set: 1,
        ..Default::default()
    });
    for first_reads in [vec![key(b"a")], vec![key(b"a"), key(b"a")]] {
        let mut txn = read_set_limited.begin_write().await.expect("begin write");
        txn.batch_get_for_update(first_reads)
            .await
            .expect("one distinct key fits");
        txn.get_for_update(key(b"a"))
            .await
            .expect("already-protected key needs no capacity");
        assert_eq!(
            txn.get_for_update(key(b"b")).await.unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        txn.rollback().await;
    }

    // Mutation buffer and batch size caps.
    let buf_limited = MemoryBackend::with_test_config(TestConfig {
        max_mutation_buffer: 1,
        max_batch_size: 2,
        ..Default::default()
    });
    let mut txn = buf_limited.begin_write().await.expect("begin write");
    txn.put(key(b"a"), key(b"1")).await.expect("first key");
    assert_eq!(
        txn.put(key(b"b"), key(b"2")).await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    txn.rollback().await;

    let mut reader = buf_limited.begin_read().await.expect("begin read");
    assert_eq!(
        reader
            .batch_get(vec![key(b"a"), key(b"b"), key(b"c")])
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(
        reader
            .batch_scan(
                &[range(b"a", b"b"), range(b"b", b"c"), range(b"c", b"d")],
                ScanLimits {
                    item_limit: 1,
                    byte_limit: 1,
                },
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    drop(reader);

    // Scan page item and byte caps.
    let scan_item_capped = MemoryBackend::with_test_config(TestConfig {
        max_scan_page_items: 1,
        ..Default::default()
    });
    seed(&scan_item_capped, &[(b"a", b"1"), (b"b", b"2")]).await;
    let mut reader = scan_item_capped.begin_read().await.expect("begin read");
    let page = reader
        .scan(
            &range(b"a", b"\xff"),
            ScanLimits {
                item_limit: 100,
                byte_limit: 1_024,
            },
        )
        .await
        .expect("scan");
    assert_eq!(scanned_keys(&page), vec![&b"a"[..]]);
    assert!(page.next_start().is_some());

    let scan_byte_capped = MemoryBackend::with_test_config(TestConfig {
        max_scan_page_bytes: 2,
        ..Default::default()
    });
    seed(&scan_byte_capped, &[(b"a", b"1"), (b"b", b"2")]).await;
    let mut reader = scan_byte_capped.begin_read().await.expect("begin read");
    let page = reader
        .scan(
            &range(b"a", b"\xff"),
            ScanLimits {
                item_limit: 100,
                byte_limit: 1_024,
            },
        )
        .await
        .expect("scan");
    assert_eq!(scanned_keys(&page), vec![&b"a"[..]]);

    // Database key and byte caps.
    let db_key_capped = MemoryBackend::with_test_config(TestConfig {
        max_db_keys: 1,
        ..Default::default()
    });
    seed(&db_key_capped, &[(b"a", b"1")]).await;
    let mut txn = db_key_capped.begin_write().await.expect("begin write");
    txn.put(key(b"b"), key(b"2")).await.expect("put accepted");
    assert_eq!(
        txn.commit().await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(db_key_capped.db_key_count(), 1);

    let db_byte_capped = MemoryBackend::with_test_config(TestConfig {
        max_db_bytes: 4,
        ..Default::default()
    });
    seed(&db_byte_capped, &[(b"a", b"1"), (b"b", b"2")]).await;
    let mut txn = db_byte_capped.begin_write().await.expect("begin write");
    txn.put(key(b"c"), key(b"3")).await.expect("put accepted");
    assert_eq!(
        txn.commit().await.unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
    assert_eq!(db_byte_capped.db_byte_count(), 4);

    // Retained version eviction aborts stale protected commits.
    let version_capped = MemoryBackend::with_test_config(TestConfig {
        max_retained_versions: 1,
        ..Default::default()
    });
    let mut stale = version_capped.begin_write().await.expect("begin stale");
    stale.get_for_update(key(b"k")).await.expect("read v0");
    seed(&version_capped, &[(b"x", b"1")]).await;
    seed(&version_capped, &[(b"y", b"2")]).await;
    stale.put(key(b"k"), key(b"v")).await.expect("put");
    assert_eq!(
        stale.commit().await.unwrap_err().kind(),
        ErrorKind::RetryableAbort
    );

    // Fault plan caps (commit and write fault plans).
    let fault_capped = MemoryBackend::with_test_config(TestConfig {
        max_fault_plan: 2,
        ..Default::default()
    });
    fault_capped
        .set_fault_plan(vec![CommitFault::Normal, CommitFault::Abort])
        .expect("plan fits");
    assert_eq!(
        fault_capped
            .push_fault(CommitFault::Abort)
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    fault_capped
        .set_write_fault_plan(
            WriteFaultPoint::GetForUpdate,
            vec![ErrorKind::RetryableAbort; 2],
        )
        .expect("write plan fits");
    assert_eq!(
        fault_capped
            .set_write_fault_plan(
                WriteFaultPoint::GetForUpdate,
                vec![ErrorKind::RetryableAbort; 3],
            )
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
}

#[tokio::test]
async fn scan_resumes_at_key_length_ceiling_and_rejects_zero_limits_on_empty_ranges() {
    let backend = MemoryBackend::with_test_config(TestConfig {
        hard_limits: HardLimits {
            max_key_bytes: 2,
            max_value_bytes: 4_096,
        },
        ..Default::default()
    });
    seed(&backend, &[(b"\x01\x01", b"1"), (b"\x01\x02", b"2")]).await;

    let mut txn = backend.begin_read().await.expect("begin read");
    let limits = ScanLimits {
        item_limit: 1,
        byte_limit: 1_024,
    };
    let first = txn
        .scan(&range(b"\x01\x01", b"\x02"), limits)
        .await
        .expect("first page");
    assert_eq!(scanned_keys(&first), vec![&b"\x01\x01"[..]]);
    let next = first.next_start().expect("non-terminal at ceiling").clone();
    assert_eq!(next.as_ref(), b"\x01\x02");

    let second = txn
        .scan(&KeyRange::new(next.to_vec(), b"\x02".to_vec()), limits)
        .await
        .expect("second page at ceiling");
    assert_eq!(scanned_keys(&second), vec![&b"\x01\x02"[..]]);
    assert!(second.next_start().is_none());

    for empty_range in [range(b"a", b"a"), range(b"z", b"a")] {
        let mut reader = backend.begin_read().await.expect("begin read");
        assert_eq!(
            reader
                .scan(
                    &empty_range,
                    ScanLimits {
                        item_limit: 0,
                        byte_limit: 1,
                    },
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        let mut writer = backend.begin_write().await.expect("begin write");
        assert_eq!(
            writer
                .scan(
                    &empty_range,
                    ScanLimits {
                        item_limit: 1,
                        byte_limit: 0,
                    },
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        writer.rollback().await;
    }
}

#[tokio::test]
async fn ephemeral_restart_starts_empty_and_clears_fault_plans() {
    let backend = mock();
    seed(&backend, &[(b"a", b"1")]).await;
    backend
        .set_write_fault_plan(WriteFaultPoint::BeginWrite, vec![ErrorKind::RetryableAbort])
        .expect("plan fits");

    let restarted = backend.reopen();
    assert_eq!(restarted.db_key_count(), 0);
    restarted
        .begin_write()
        .await
        .expect("restart clears fault plans")
        .rollback()
        .await;
    let mut txn = restarted.begin_read().await.expect("begin read");
    assert_eq!(txn.get(key(b"a")).await.expect("get"), None);
}

#[tokio::test]
async fn history_and_debug_redact_bytes_record_outcomes_and_reproduce() {
    let plan = vec![
        CommitFault::Normal,
        CommitFault::UnknownApplied,
        CommitFault::Abort,
        CommitFault::UnknownNotApplied,
    ];
    async fn run(backend: &MemoryBackend, plan: Vec<CommitFault>) -> Vec<HistoryEntry> {
        backend.set_fault_plan(plan).expect("plan fits");
        for value in [b"secret-1", b"secret-2", b"secret-3", b"secret-4"] {
            let mut txn = backend.begin_write().await.expect("begin write");
            txn.put(key(b"secret-key"), key(value)).await.expect("put");
            let txn_debug = format!("{txn:?}");
            assert!(!txn_debug.contains("secret-key"));
            assert!(!txn_debug.contains("secret-"));
            let _ = txn.commit().await;
        }
        backend.history()
    }

    let backend_a = mock();
    let backend_b = mock();
    let history_a = run(&backend_a, plan.clone()).await;
    let history_b = run(&backend_b, plan).await;
    assert_eq!(history_a, history_b);
    assert_eq!(
        outcomes(&history_a),
        vec![
            CommitOutcome::Committed,
            CommitOutcome::UnknownApplied,
            CommitOutcome::Aborted,
            CommitOutcome::UnknownNotApplied,
        ]
    );
    let backend_debug = format!("{backend_a:?}");
    assert!(!backend_debug.contains("secret-key"));
    assert!(!backend_debug.contains("secret-"));
    for entry in &history_a {
        let debug = format!("{entry:?}");
        assert!(!debug.contains("secret-key"));
        assert!(!debug.contains("secret-"));
    }

    // Ring truncation flag.
    let truncated = MemoryBackend::with_test_config(TestConfig {
        max_history_entries: 2,
        ..Default::default()
    });
    assert!(!truncated.history_truncated());
    seed(&truncated, &[(b"a", b"1")]).await;
    seed(&truncated, &[(b"b", b"2")]).await;
    seed(&truncated, &[(b"c", b"3")]).await;
    assert_eq!(truncated.history().len(), 2);
    assert!(truncated.history_truncated());

    // Fingerprints delimit keys and values unambiguously.
    let left = mock();
    let right = mock();
    seed(&left, &[(b"a", b"bc")]).await;
    seed(&right, &[(b"ab", b"c")]).await;
    assert_ne!(left.history(), right.history());
}

#[tokio::test]
async fn unknown_applied_fault_does_not_bypass_point_conflicts() {
    let backend = mock();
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
        .put(key(b"unique"), key(b"first"))
        .await
        .expect("first put");
    second
        .put(key(b"unique"), key(b"second"))
        .await
        .expect("second put");

    first.commit().await.expect("first commit");
    backend
        .push_fault(CommitFault::UnknownApplied)
        .expect("inject fault");
    assert_eq!(
        second
            .commit()
            .await
            .expect_err("conflicting commit aborts")
            .kind(),
        ErrorKind::RetryableAbort,
    );

    let mut reader = backend.begin_read().await.expect("begin read");
    assert_eq!(
        reader.get(key(b"unique")).await.expect("read winner"),
        Some(key(b"first")),
    );
}

#[tokio::test]
async fn clear_range_budget_conflicts_and_union_normalization() {
    // Clearing a range charges only one mutation and its endpoints.
    let budgeted = MemoryBackend::with_test_config(TestConfig {
        admission_budget: AdmissionBudget {
            max_mutations: 1,
            max_mutation_bytes: 2,
            mutation_key_overhead_bytes: 0,
        },
        capabilities: Capabilities {
            transactional_clear_range: true,
        },
        max_mutation_buffer: 1,
        ..Default::default()
    });
    seed(&budgeted, &[(b"a", b"")]).await;
    seed(&budgeted, &[(b"b", b"")]).await;
    let mut txn = budgeted.begin_write().await.expect("begin clear");
    txn.clear_range(&range(b"a", b"c"))
        .await
        .expect("range contents do not count against mutation budget");
    txn.commit().await.expect("commit clear");
    let mut reader = budgeted.begin_read().await.expect("begin read");
    assert_eq!(reader.get(key(b"a")).await.expect("get a"), None);
    assert_eq!(reader.get(key(b"b")).await.expect("get b"), None);

    // Committed range clear conflicts with a protected point read.
    let conflict_backend = mock_with_clear();
    let mut stale = conflict_backend.begin_write().await.expect("begin stale");
    stale
        .get_for_update(key(b"middle"))
        .await
        .expect("protected read");
    let mut clear = conflict_backend.begin_write().await.expect("begin clear");
    clear.clear_range(&range(b"a", b"z")).await.expect("clear");
    clear.commit().await.expect("commit clear");
    stale
        .put(key(b"middle"), key(b"stale"))
        .await
        .expect("stage stale");
    assert_eq!(
        stale.commit().await.unwrap_err().kind(),
        ErrorKind::RetryableAbort
    );

    // Overlapping, adjacent, and out-of-order range clears normalize into one union entry.
    let union_backend = MemoryBackend::with_test_config(TestConfig {
        capabilities: Capabilities {
            transactional_clear_range: true,
        },
        max_mutation_buffer: 1,
        ..Default::default()
    });
    for pair in [
        (b"b".as_slice(), b"1".as_slice()),
        (b"y".as_slice(), b"2".as_slice()),
        (b"z".as_slice(), b"3".as_slice()),
        (b"zz".as_slice(), b"4".as_slice()),
    ] {
        seed(&union_backend, &[pair]).await;
    }
    let mut txn = union_backend.begin_write().await.expect("begin write");
    txn.clear_range(&range(b"m", b"z")).await.expect("first");
    txn.clear_range(&range(b"a", b"n"))
        .await
        .expect("overlapping merges");
    txn.clear_range(&range(b"z", b"zz"))
        .await
        .expect("adjacent merges");
    txn.clear_range(&range(b"b", b"c"))
        .await
        .expect("contained merges");
    txn.commit().await.expect("commit normalized clears");

    let mut reader = union_backend.begin_read().await.expect("begin read");
    assert_eq!(
        reader
            .batch_get(vec![key(b"b"), key(b"y"), key(b"z"), key(b"zz")])
            .await
            .expect("read normalized clear result"),
        vec![None, None, None, Some(key(b"4"))],
    );
}
