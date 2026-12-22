//! Whole-attempt retries include backend admission and precommit reads.

use std::time::Duration;

use bytes::Bytes;
use ktann::api::{
    DataType, Error, ErrorKind, FieldId, FieldSchema, GetOptions, IndexConfig, LogicalIndexId,
    Metric, OperationOptions, PartitionKey, Record, RuntimeConfig, Value,
};
use ktann::maintenance::fixup::{self, FixupKind, StepDriver};
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::backend::TxnPriority;
use ktann::storage::keys;
use ktann_memory::MemoryBackend;
use ktann_memory::test_support::{CommitFault, TestConfig, WriteFaultPoint};
use tokio_util::sync::CancellationToken;

fn backend() -> MemoryBackend {
    MemoryBackend::with_test_config(TestConfig {
        max_active_transactions: 1,
        ..TestConfig::default()
    })
}

fn arm(backend: &MemoryBackend, point: WriteFaultPoint, count: usize, kind: ErrorKind) {
    backend
        .set_write_fault_plan(point, vec![kind; count])
        .unwrap();
    backend.reset_operation_counts();
}

fn assert_attempts(backend: &MemoryBackend, expected: usize) {
    assert_eq!(backend.operation_counts().begin_write, expected);
    assert_eq!(
        backend.active_transactions(),
        0,
        "every attempt releases its snapshot"
    );
}

fn config() -> IndexConfig {
    IndexConfig::new(2, Metric::L2).unwrap()
}

fn runtime(backend: &MemoryBackend) -> Runtime<MemoryBackend> {
    Runtime::new(
        backend.clone(),
        RuntimeConfig::read_only()
            .with_attempts(3, 3)
            .unwrap()
            .with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
            .unwrap(),
    )
    .unwrap()
}

fn record() -> Record {
    Record::new(Bytes::from_static(b"r"), vec![1.0, 2.0], vec![]).unwrap()
}

/// An index whose every new `tenant` value creates one tree, and so needs a
/// `TreeId` from the Runtime's key pool.
fn keyed_config() -> IndexConfig {
    config()
        .with_fields(vec![FieldSchema::new("tenant", DataType::I64).unwrap()])
        .unwrap()
        .with_tree_key_fields(vec![FieldId(0)])
        .unwrap()
}

fn keyed_record(tenant: i64) -> Record {
    Record::new(
        Bytes::from(format!("tenant-{tenant}")),
        vec![1.0, 2.0],
        vec![Value::I64(tenant)],
    )
    .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreground_retries_open_and_manifest_aborts() {
    for stage in [WriteFaultPoint::BeginWrite, WriteFaultPoint::Protect] {
        let backend = backend();
        let runtime = runtime(&backend);
        let index = runtime.create_index("index", config()).await.unwrap();
        arm(&backend, stage, 1, ErrorKind::RetryableAbort);
        index.insert(record()).await.unwrap();
        assert_attempts(&backend, 2);
        assert!(
            index
                .get(Bytes::from_static(b"r"), GetOptions::default())
                .await
                .unwrap()
                .is_some()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn foreground_precommit_aborts_exhaust_and_other_errors_are_not_replayed() {
    for stage in [WriteFaultPoint::BeginWrite, WriteFaultPoint::Protect] {
        for (kind, expected, attempts) in [
            (ErrorKind::RetryableAbort, ErrorKind::ContentionExhausted, 3),
            (ErrorKind::Backend, ErrorKind::Backend, 1),
            (ErrorKind::Corruption, ErrorKind::Corruption, 1),
        ] {
            let backend = backend();
            let runtime = runtime(&backend);
            let index = runtime.create_index("index", config()).await.unwrap();
            arm(&backend, stage, 10, kind);
            assert_eq!(index.insert(record()).await.unwrap_err().kind(), expected);
            assert_attempts(&backend, attempts);
            assert!(
                index
                    .get(Bytes::from_static(b"r"), GetOptions::default())
                    .await
                    .unwrap()
                    .is_none()
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_commit_after_precommit_retry_is_not_replayed() {
    for fault in [CommitFault::UnknownApplied, CommitFault::UnknownNotApplied] {
        let backend = backend();
        let runtime = runtime(&backend);
        let index = runtime.create_index("index", config()).await.unwrap();
        arm(
            &backend,
            WriteFaultPoint::Protect,
            1,
            ErrorKind::RetryableAbort,
        );
        backend.push_fault(fault).unwrap();
        assert_eq!(
            index.insert(record()).await.unwrap_err().kind(),
            ErrorKind::CommitOutcomeUnknown
        );
        assert_attempts(&backend, 2);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_and_deadline_interrupt_precommit_backoff() {
    for stage in [WriteFaultPoint::BeginWrite, WriteFaultPoint::Protect] {
        for deadline in [false, true] {
            let backend = backend();
            let runtime = Runtime::new(
                backend.clone(),
                RuntimeConfig::read_only()
                    .with_retry_backoff(Duration::from_secs(60), Duration::from_secs(60))
                    .unwrap(),
            )
            .unwrap();
            let index = runtime.create_index("index", config()).await.unwrap();
            let cancel = CancellationToken::new();
            let options = if deadline {
                OperationOptions::default()
                    .with_deadline(std::time::Instant::now() + Duration::from_secs(1))
            } else {
                OperationOptions::default().with_cancellation(cancel.clone())
            };
            arm(&backend, stage, 10, ErrorKind::RetryableAbort);
            // Synchronize through the existing counter, without a custom hook or task.
            let interrupt = async {
                while backend.operation_counts().begin_write == 0 {
                    tokio::task::yield_now().await;
                }
                if !deadline {
                    cancel.cancel();
                }
            };
            let scoped = index.with_operation(options);
            let (result, ()) = tokio::time::timeout(Duration::from_secs(2), async {
                tokio::join!(scoped.insert(record()), interrupt)
            })
            .await
            .unwrap();
            assert_eq!(
                result.unwrap_err().kind(),
                if deadline {
                    ErrorKind::DeadlineExceeded
                } else {
                    ErrorKind::Cancelled
                }
            );
            // The caller may return before the owned task observes cancellation.
            runtime.shutdown().await.unwrap();
            assert!(backend.operation_counts().begin_write > 0);
            assert_eq!(backend.active_transactions(), 0);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn maintenance_retries_manifest_and_open_with_its_own_budget() {
    for stage in [WriteFaultPoint::BeginWrite, WriteFaultPoint::Protect] {
        for aborts in [1, 10] {
            let backend = backend();
            let runtime = runtime(&backend);
            let index = runtime
                .create_index("index", config().with_leaf_partition_entries(1, 2).unwrap())
                .await
                .unwrap();
            for i in 0..3_u8 {
                index
                    .insert(
                        Record::new(
                            Bytes::copy_from_slice(&[b'r', i]),
                            vec![f32::from(i), 0.0],
                            vec![],
                        )
                        .unwrap(),
                    )
                    .await
                    .unwrap();
            }
            let manifest = crate::support::read_manifest(&backend, index.logical_index_id()).await;
            arm(&backend, stage, aborts, ErrorKind::RetryableAbort);
            let retry = RetryPolicy::for_fixup(
                &RuntimeConfig::default()
                    .with_attempts(2, 3)
                    .unwrap()
                    .with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
                    .unwrap(),
            );
            let result = fixup::advance_partition(
                StepDriver::Standalone(&backend),
                &manifest,
                ktann::api::TreeId::new(1).unwrap(),
                PartitionKey::new(1).unwrap(),
                Some(FixupKind::Split),
                &retry,
            )
            .await;
            // A standalone split first reserves its target keys in its own
            // write step, which absorbs the injected aborts: one retried
            // reservation then the split write, or an exhausted reservation.
            if aborts == 1 {
                assert!(result.is_ok());
                assert_attempts(&backend, 3);
            } else {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::ContentionExhausted);
                assert_attempts(&backend, 2);
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lifecycle_retries_complete_precommit_attempts() {
    for stage in [
        WriteFaultPoint::BeginWrite,
        WriteFaultPoint::Protect,
        WriteFaultPoint::BatchMutate,
    ] {
        let backend = backend();
        let runtime = runtime(&backend);
        arm(&backend, stage, 1, ErrorKind::RetryableAbort);
        let index = runtime.create_index("index", config()).await.unwrap();
        assert_eq!(
            index.logical_index_id().get(),
            1,
            "failed create allocates no durable identity"
        );
        assert_attempts(&backend, 2);
        arm(&backend, stage, 1, ErrorKind::RetryableAbort);
        runtime.drop_index("index").await.unwrap();
        assert_eq!(
            runtime.open_index("index").await.unwrap_err().kind(),
            ErrorKind::IndexNotFound
        );
        assert_eq!(backend.active_transactions(), 0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lifecycle_precommit_errors_are_bounded_and_classified() {
    for stage in [
        WriteFaultPoint::BeginWrite,
        WriteFaultPoint::Protect,
        WriteFaultPoint::BatchMutate,
    ] {
        for (kind, expected, attempts) in [
            (ErrorKind::RetryableAbort, ErrorKind::ContentionExhausted, 3),
            (ErrorKind::Backend, ErrorKind::Backend, 1),
        ] {
            let backend = backend();
            let runtime = runtime(&backend);
            arm(&backend, stage, 10, kind);
            assert_eq!(
                runtime
                    .create_index("index", config())
                    .await
                    .unwrap_err()
                    .kind(),
                expected
            );
            assert_attempts(&backend, attempts);
            arm(&backend, stage, 0, kind);
            runtime.create_index("index", config()).await.unwrap();
            arm(&backend, stage, 10, kind);
            assert_eq!(
                runtime.drop_index("index").await.unwrap_err().kind(),
                expected
            );
            assert_attempts(&backend, attempts);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_and_deadline_interrupt_retry_after_commit_abort() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    use crate::support::hook_backend::HookBackend;

    // 1. After attempt 1 hits a definite `CommitFault::Abort`, attempt 2's
    //    blocked backend call must still be interrupted by `run_foreground`'s
    //    re-armed `CommitBoundary` for both cancellation and deadline.
    for deadline in [false, true] {
        let shared = backend();
        let writes = Arc::new(AtomicUsize::new(0));
        let entered_attempt2 = Arc::new(Notify::new());
        let release_attempt2 = Arc::new(Notify::new());
        let (w_c, entered_c, release_c) = (
            Arc::clone(&writes),
            Arc::clone(&entered_attempt2),
            Arc::clone(&release_attempt2),
        );
        let hooked = HookBackend::new(shared.clone()).on_before_write(move |_| {
            let (w, entered, release) = (
                Arc::clone(&w_c),
                Arc::clone(&entered_c),
                Arc::clone(&release_c),
            );
            async move {
                // Attempt 1 is create_index; attempt 2 is insert try 1; attempt 3 is insert try 2.
                if w.fetch_add(1, Ordering::SeqCst) == 2 {
                    entered.notify_one();
                    release.notified().await;
                }
                Ok(())
            }
        });
        let runtime = Runtime::new(
            hooked,
            RuntimeConfig::read_only()
                .with_attempts(3, 3)
                .unwrap()
                .with_retry_backoff(Duration::from_nanos(1), Duration::from_nanos(1))
                .unwrap(),
        )
        .unwrap();
        let index = runtime.create_index("index", config()).await.unwrap();
        shared.push_fault(CommitFault::Abort).unwrap();

        let cancel = CancellationToken::new();
        let options = if deadline {
            OperationOptions::default()
                .with_deadline(std::time::Instant::now() + Duration::from_millis(80))
        } else {
            OperationOptions::default().with_cancellation(cancel.clone())
        };
        let scoped = index.with_operation(options);
        let op = tokio::spawn(async move { scoped.insert(record()).await });

        tokio::time::timeout(Duration::from_secs(2), entered_attempt2.notified())
            .await
            .expect("attempt 2 entered begin_write");
        if !deadline {
            cancel.cancel();
        }
        let err = tokio::time::timeout(Duration::from_secs(2), op)
            .await
            .expect("attempt 2 interrupted promptly")
            .unwrap()
            .unwrap_err();
        assert_eq!(
            err.kind(),
            if deadline {
                ErrorKind::DeadlineExceeded
            } else {
                ErrorKind::Cancelled
            }
        );
        release_attempt2.notify_one();
        runtime.shutdown().await.unwrap();
        assert_eq!(shared.active_transactions(), 0);
    }

    // 2. Retry backoff sleeps after `CommitFault::Abort` honor both
    //    `CancellationToken` and `deadline` across insert, create_index, and drop_index.
    for op_kind in 0..3_u8 {
        for deadline in [false, true] {
            let shared = backend();
            let runtime = Runtime::new(
                shared.clone(),
                RuntimeConfig::read_only()
                    .with_attempts(4, 4)
                    .unwrap()
                    .with_retry_backoff(Duration::from_secs(60), Duration::from_secs(60))
                    .unwrap(),
            )
            .unwrap();
            let index = if op_kind != 1 {
                Some(runtime.create_index("index", config()).await.unwrap())
            } else {
                None
            };
            shared.set_fault_plan(vec![CommitFault::Abort; 4]).unwrap();
            shared.reset_operation_counts();

            let cancel = CancellationToken::new();
            let options = if deadline {
                OperationOptions::default()
                    .with_deadline(std::time::Instant::now() + Duration::from_millis(60))
            } else {
                OperationOptions::default().with_cancellation(cancel.clone())
            };
            let interrupt = async {
                while shared.operation_counts().begin_write == 0 {
                    tokio::task::yield_now().await;
                }
                if !deadline {
                    cancel.cancel();
                }
            };
            let rt_scoped = runtime.with_operation(options.clone());
            let fut = async {
                match op_kind {
                    0 => index
                        .as_ref()
                        .unwrap()
                        .with_operation(options)
                        .insert(record())
                        .await
                        .map(|_| ()),
                    1 => rt_scoped.create_index("index", config()).await.map(|_| ()),
                    _ => rt_scoped.drop_index("index").await,
                }
            };
            let (result, ()) = tokio::time::timeout(Duration::from_secs(2), async {
                tokio::join!(fut, interrupt)
            })
            .await
            .expect("backoff interrupted promptly");
            assert_eq!(
                result.unwrap_err().kind(),
                if deadline {
                    ErrorKind::DeadlineExceeded
                } else {
                    ErrorKind::Cancelled
                }
            );
            runtime.shutdown().await.unwrap();
            assert_eq!(shared.active_transactions(), 0);
        }
    }
}

/// A backend that rejects all background-priority writes, as Ratekeeper does
/// to batch traffic under load, must not fail an insert that creates a tree.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tree_id_refill_does_not_depend_on_background_priority() {
    use crate::support::hook_backend::HookBackend;

    let hooked = HookBackend::new(MemoryBackend::new()).on_before_write(|priority| async move {
        match priority {
            TxnPriority::Background => Err(Error::new(ErrorKind::RetryableAbort)),
            _ => Ok(()),
        }
    });
    let runtime = Runtime::new(hooked, RuntimeConfig::read_only()).unwrap();
    let index = runtime.create_index("keyed", keyed_config()).await.unwrap();
    index.insert(keyed_record(1)).await.unwrap();
    runtime.shutdown().await.unwrap();
}

/// The operation deadline and cancellation interrupt both the insert that runs
/// a `TreeId` refill and one that waits for another caller's refill.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_and_deadline_interrupt_a_tree_id_refill_and_its_waiters() {
    use std::pin::Pin;
    use std::sync::Arc;

    use tokio::sync::Semaphore;

    use crate::support::hook_backend::HookBackend;

    type BoxFuture<'a> = Pin<Box<dyn Future<Output = ()> + Send + 'a>>;

    let shared = MemoryBackend::new();
    // Holds every `KeyAllocator` commit until the test releases it.
    let entered = Arc::new(Semaphore::new(0));
    let release = Arc::new(Semaphore::new(0));
    let (entered_hook, release_hook) = (Arc::clone(&entered), Arc::clone(&release));
    let allocator = keys::key_allocator_key(LogicalIndexId::new(1).unwrap());
    let hooked = HookBackend::new(shared.clone()).on_commit(move |protected| {
        let refill = protected.iter().any(|key| key[..] == allocator[..]);
        let (entered, release) = (Arc::clone(&entered_hook), Arc::clone(&release_hook));
        Box::pin(async move {
            if refill {
                entered.add_permits(1);
                release.acquire().await.unwrap().forget();
            }
            Ok(())
        })
    });
    let runtime = Runtime::new(hooked, RuntimeConfig::read_only()).unwrap();
    let index = runtime.create_index("keyed", keyed_config()).await.unwrap();
    assert_eq!(index.logical_index_id().get(), 1);

    // Inserts a record of a new tenant and interrupts it once `reached`
    // resolves, or by a deadline that leaves ample time to get there.
    let interrupted = async |tenant: i64, deadline: bool, reached: BoxFuture<'_>| {
        let cancel = CancellationToken::new();
        let options = if deadline {
            OperationOptions::default()
                .with_deadline(std::time::Instant::now() + Duration::from_millis(500))
        } else {
            OperationOptions::default().with_cancellation(cancel.clone())
        };
        let scoped = index.with_operation(options);
        let insert = scoped.insert(keyed_record(tenant));
        let trigger = async {
            reached.await;
            cancel.cancel();
        };
        let (result, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(insert, trigger)
        })
        .await
        .expect("insert is interrupted promptly");
        assert_eq!(
            result.unwrap_err().kind(),
            if deadline {
                ErrorKind::DeadlineExceeded
            } else {
                ErrorKind::Cancelled
            }
        );
    };
    let refill_started =
        || -> BoxFuture<'_> { Box::pin(async { entered.acquire().await.unwrap().forget() }) };

    for deadline in [false, true] {
        interrupted(1, deadline, refill_started()).await;
    }
    let refiller = {
        let index = index.clone();
        tokio::spawn(async move { index.insert(keyed_record(2)).await })
    };
    refill_started().await;
    for deadline in [false, true] {
        // The waiter has rolled back the attempt that found the pool empty,
        // leaving only the refill transaction open.
        shared.reset_operation_counts();
        let waiting = Box::pin(async {
            while shared.operation_counts().begin_write == 0 || shared.active_transactions() > 1 {
                tokio::task::yield_now().await;
            }
        });
        interrupted(3, deadline, waiting).await;
    }
    assert_eq!(entered.available_permits(), 0, "waiters started no refill");

    release.add_permits(1);
    refiller.await.unwrap().unwrap();
    runtime.shutdown().await.unwrap();
    assert_eq!(shared.active_transactions(), 0);
}
