//! Transaction fencing, chunk budget bounds, cancellation, and recovery tests for Bulk Build workers.

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildStatus, BulkWorkerOptions, Error, ErrorKind, Metric, OperationOptions,
    Record, RuntimeConfig, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, TxnPriority};
use ktann::storage::keys::{VerifyKey, decode_for_verify};
use ktann_memory::MemoryBackend;
use ktann_memory::test_support::{CommitFault, CommitOutcome, TestConfig};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::bulk_driver::load;
use crate::common::{assert_verified, config, construction_options, record, runtime};
use crate::support::hook_backend::HookBackend;

pub(crate) const TEST_MAX_TXN_MUTATIONS: usize = 7;
pub(crate) const TEST_MAX_TXN_BYTES: usize = 2048;

pub(crate) async fn reservation<B: Backend>(
    runtime: &Runtime<B>,
    count: u64,
) -> (BulkBuildJob<B>, Arc<Vec<Record>>) {
    let records: Arc<Vec<Record>> = Arc::new((0..count).map(record).collect());
    let job = runtime
        .start_bulk_build("bulk", config(Metric::L2, true))
        .await
        .unwrap();
    (job, records)
}

/// Pauses one chosen commit without sleeps or scheduler assumptions.
#[derive(Default)]
pub(crate) struct Gate {
    remaining: AtomicUsize,
    reached: Notify,
    pub(crate) release: Notify,
}

impl Gate {
    /// Returns a backend over `memory` whose write commits pass through this gate.
    pub(crate) fn backend(self: &Arc<Self>, memory: MemoryBackend) -> HookBackend {
        let gate = Arc::clone(self);
        HookBackend::new(memory).on_commit(move |_| {
            let gate = Arc::clone(&gate);
            Box::pin(async move {
                gate.before_commit().await;
                Ok(())
            })
        })
    }

    /// Pauses the `commit`-th (1-based) commit attempt after arming.
    pub(crate) fn arm(&self, commit: usize) {
        self.remaining.store(commit, Ordering::SeqCst);
    }

    pub(crate) async fn wait(&self) {
        tokio::time::timeout(Duration::from_secs(10), self.reached.notified())
            .await
            .unwrap();
    }

    async fn before_commit(&self) {
        if self
            .remaining
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |v| v.checked_sub(1))
            == Ok(1)
        {
            self.pause().await;
        }
    }

    async fn pause(&self) {
        // Register the release waiter before signaling `reached` so an immediate
        // `release.notify_waiters()` or `release.notify_one()` cannot lose the wakeup.
        let release = self.release.notified();
        tokio::pin!(release);
        release.as_mut().enable();
        self.reached.notify_one();
        release.await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn claims_and_chunks_respect_budgets_and_recover_unknown_outcomes() {
    for fault in [
        CommitFault::Abort,
        CommitFault::UnknownApplied,
        CommitFault::UnknownNotApplied,
    ] {
        for at_claim in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let memory = MemoryBackend::with_test_config(TestConfig::default());
            let rt = runtime(memory.clone());
            let (job, records) = reservation(&rt, 19).await;
            let work = dir.path().join("work");
            fs::create_dir(&work).unwrap();
            let opts = BulkWorkerOptions::new()
                .with_workspace(work)
                .unwrap()
                .with_parallelism(1)
                .unwrap()
                .with_txn_limits(24, 4096)
                .unwrap();

            let mut faults = vec![];
            if !at_claim {
                faults.push(CommitFault::Normal);
            }
            faults.push(fault);
            memory.set_fault_plan(faults).unwrap();
            let result = load(&job, Arc::clone(&records), construction_options(), &opts).await;
            let receipts = if at_claim && fault != CommitFault::Abort {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::CommitOutcomeUnknown);
                let reopened = rt.open_bulk_build("bulk").await.unwrap();
                load(&reopened, records, construction_options(), &opts)
                    .await
                    .unwrap()
            } else {
                result.unwrap()
            };
            assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);

            // Every committed transaction respects the configured mutation and byte bounds.
            for h in memory
                .history()
                .iter()
                .filter(|h| h.outcome == CommitOutcome::Committed)
            {
                assert!(h.mutations <= opts.max_txn_mutations());
                assert!(h.mutation_bytes <= opts.max_txn_bytes());
            }
            let index = job.publish(receipts).await.unwrap();
            assert_verified(&index, Some(19)).await;
            rt.shutdown().await.unwrap();
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_mid_load_recovers_cleanly_on_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::with_test_config(TestConfig::default());
    let gate = Arc::new(Gate::default());
    let rt = Runtime::new(gate.backend(memory.clone()), RuntimeConfig::read_only()).unwrap();
    let (job, records) = reservation(&rt, 19).await;
    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let opts = BulkWorkerOptions::new()
        .with_workspace(work)
        .unwrap()
        .with_parallelism(1)
        .unwrap()
        .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
        .unwrap();

    gate.arm(3);
    let cancel = CancellationToken::new();
    let ctrl = OperationOptions::default().with_cancellation(cancel.clone());
    let worker_job = job.with_operation(ctrl);
    let opts_c = opts.clone();
    let recs_c = Arc::clone(&records);
    let pending = tokio::spawn(async move {
        worker_job
            .complete(
                super::common::record_stream(recs_c),
                construction_options(),
                opts_c,
            )
            .await
    });
    gate.wait().await;
    cancel.cancel();
    gate.release.notify_one();
    assert_eq!(
        pending.await.unwrap().unwrap_err().kind(),
        ErrorKind::Cancelled
    );

    let reopened = rt.open_bulk_build("bulk").await.unwrap();
    let index = reopened
        .complete(
            super::common::record_stream(records),
            construction_options(),
            opts,
        )
        .await
        .unwrap();
    assert_verified(&index, Some(19)).await;
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failing_record_stream_fails_closed_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let memory = MemoryBackend::new();
    let rt = runtime(memory);
    let (job, records) = reservation(&rt, 19).await;

    let work = dir.path().join("work");
    fs::create_dir(&work).unwrap();
    let opts = BulkWorkerOptions::new().with_workspace(work).unwrap();
    assert_eq!(
        job.complete(
            move || {
                let recs = Arc::clone(&records);
                (0..5)
                    .map(move |i| Ok(recs[i].clone()))
                    .chain(std::iter::once(Err(Error::new(ErrorKind::Corruption))))
            },
            construction_options(),
            opts,
        )
        .await
        .unwrap_err()
        .kind(),
        ErrorKind::Corruption
    );
    // Stream errors surface before any claim or write.
    assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
    job.abort().await.unwrap();
    rt.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_in_flight_worker_future_cancels_background_execution() {
    for parallelism in [1, 2] {
        let dir = tempfile::tempdir().unwrap();
        let memory = MemoryBackend::with_test_config(TestConfig::default());
        let gate = Arc::new(Gate::default());
        let rt = Runtime::new(gate.backend(memory.clone()), RuntimeConfig::read_only()).unwrap();
        let (job, records) = reservation(&rt, 40).await;
        let work = dir.path().join("work");
        fs::create_dir(&work).unwrap();
        let opts = BulkWorkerOptions::new()
            .with_workspace(work.clone())
            .unwrap()
            .with_parallelism(parallelism)
            .unwrap()
            .with_memory_bytes(8 * 1024)
            .unwrap()
            .with_txn_limits(TEST_MAX_TXN_MUTATIONS, TEST_MAX_TXN_BYTES)
            .unwrap();

        // Pause on commit #3 (after `claim` already committed and consumed `CancelBeforeCommit`).
        gate.arm(3);
        let fut_job = job.clone();
        let fut_opts = opts.clone();
        let fut_recs = Arc::clone(&records);
        let mut worker_fut = Box::pin(async move {
            fut_job
                .complete(
                    super::common::record_stream(fut_recs),
                    construction_options(),
                    fut_opts,
                )
                .await
        });
        tokio::select! {
            res = &mut worker_fut => panic!("unexpected early completion: {res:?}"),
            () = gate.wait() => {}
        }
        drop(worker_fut);
        gate.release.notify_one();
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Background execution must have stopped rather than publishing, and the
        // cancelled attempt removes its private spill directory.
        assert_eq!(job.status().await.unwrap(), BulkBuildStatus::Building);
        tokio::time::timeout(Duration::from_secs(10), async {
            while fs::read_dir(&work).unwrap().next().is_some() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("cancelled attempt removes its spill directory");
        let index = job
            .complete(
                super::common::record_stream(records),
                construction_options(),
                opts,
            )
            .await
            .unwrap();
        assert_eq!(
            index
                .verify(VerifyOptions::default())
                .await
                .unwrap()
                .objects
                .vector_records,
            40
        );
        tokio::time::timeout(Duration::from_secs(10), rt.shutdown())
            .await
            .expect("runtime shutdown must drain cancelled background worker")
            .unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gate_pause_does_not_lose_immediate_notify_waiters_wakeup() {
    let gate = Arc::new(Gate::default());
    for _ in 0..64 {
        let gate_c = Arc::clone(&gate);
        let paused = tokio::spawn(async move {
            gate_c.pause().await;
        });
        gate.wait().await;
        gate.release.notify_waiters();
        tokio::time::timeout(Duration::from_secs(5), paused)
            .await
            .expect("notify_waiters must not lose wakeup after gate.wait()")
            .unwrap();
    }
}

/// How a [`throttled_runtime`] answers the opening of one Background write transaction.
#[derive(Clone, Copy, Debug)]
enum Admission {
    Admit,
    /// Rejects it at once, as FoundationDB does while it admits no batch-priority work.
    Reject,
    /// Never answers, as FoundationDB's queue of throttled batch-priority transactions.
    Queue,
}

/// Decides every Background write transaction by its 0-based sequence number.
fn throttled_runtime(
    admission: impl Fn(usize) -> Admission + Send + Sync + 'static,
) -> Runtime<HookBackend> {
    let opened = AtomicUsize::new(0);
    let backend = HookBackend::new(MemoryBackend::new()).on_before_write(move |priority| {
        let answer = match priority {
            TxnPriority::Normal => Admission::Admit,
            TxnPriority::Background => admission(opened.fetch_add(1, Ordering::SeqCst)),
        };
        async move {
            match answer {
                Admission::Admit => Ok(()),
                Admission::Reject => Err(Error::new(ErrorKind::RetryableAbort)),
                Admission::Queue => std::future::pending().await,
            }
        }
    });
    Runtime::new(backend, RuntimeConfig::read_only()).unwrap()
}

/// Regression: a throttle outlasting the foreground retry budget failed the whole build with
/// `ContentionExhausted`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_throttled_backend_delays_a_build_without_failing_it() {
    let budget = RuntimeConfig::read_only().foreground_attempts() as usize;
    // One spell while a unit claims its attempt, and one while its first chunk commits.
    let rt = throttled_runtime(move |open| {
        if open != budget && open <= 2 * budget {
            Admission::Reject
        } else {
            Admission::Admit
        }
    });
    let (job, records) = reservation(&rt, 19).await;
    let options = BulkWorkerOptions::new().with_parallelism(1).unwrap();
    let index = job
        .complete(
            super::common::record_stream(records),
            construction_options(),
            options,
        )
        .await
        .unwrap();
    assert_verified(&index, Some(19)).await;
    rt.shutdown().await.unwrap();
}

/// Cancellation and the deadline end the wait for a throttled backend, whether it rejects or
/// queues transactions, in a unit's claim (no transaction admitted) and in its commit lanes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancellation_and_deadline_interrupt_a_throttled_build() {
    for throttle in [Admission::Reject, Admission::Queue] {
        for admitted in [0, 1] {
            for expected in [ErrorKind::Cancelled, ErrorKind::DeadlineExceeded] {
                let cancel = CancellationToken::new();
                let options = OperationOptions::default().with_cancellation(cancel.clone());
                let options = if expected == ErrorKind::DeadlineExceeded {
                    options.with_deadline(Instant::now() + Duration::from_millis(500))
                } else {
                    options
                };
                let rt = throttled_runtime(move |open| {
                    if open < admitted {
                        return Admission::Admit;
                    }
                    if expected == ErrorKind::Cancelled {
                        cancel.cancel();
                    }
                    throttle
                });
                let (job, records) = reservation(&rt, 19).await;
                let error = tokio::time::timeout(
                    Duration::from_secs(20),
                    job.with_operation(options).complete(
                        super::common::record_stream(records),
                        construction_options(),
                        BulkWorkerOptions::new().with_parallelism(2).unwrap(),
                    ),
                )
                .await
                .expect("an interrupted build must not wait out the throttle")
                .unwrap_err();
                assert_eq!(error.kind(), expected, "{throttle:?} after {admitted}");
                rt.shutdown().await.unwrap();
            }
        }
    }
}

/// The failure of one unit, in its claim or in a commit lane, ends a sibling unit's wait for a
/// throttled backend.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_unit_interrupts_a_throttled_sibling() {
    for fail_claim in [true, false] {
        // The first unit to claim fails there or at its first chunk, but only once the other
        // unit's claim has been rejected for about a second. The first unit has then sent all
        // its chunks, so only the failed lane itself can interrupt the other claim.
        let first = Arc::new(Mutex::new(None::<Bytes>));
        let (reject, rejected) = tokio::sync::watch::channel(0_u32);
        let backend = HookBackend::new(MemoryBackend::new()).on_commit(move |protected| {
            // Every unit transaction protects its unit's attempt counter.
            let attempt = protected.iter().find(|key| {
                matches!(
                    decode_for_verify(&[], key),
                    Ok(VerifyKey::UnitAttempt { .. })
                )
            });
            let attempt = attempt.cloned();
            let (first, reject, mut rejected) =
                (Arc::clone(&first), reject.clone(), rejected.clone());
            Box::pin(async move {
                let Some(attempt) = attempt else {
                    return Ok(());
                };
                let claims_first = {
                    let mut first = first.lock().unwrap();
                    if first.as_ref().is_some_and(|first| *first != attempt) {
                        reject.send_modify(|rejections| *rejections += 1);
                        return Err(Error::new(ErrorKind::RetryableAbort));
                    }
                    first.replace(attempt).is_none()
                };
                if claims_first && !fail_claim {
                    return Ok(());
                }
                rejected
                    .wait_for(|&rejections| rejections >= 8)
                    .await
                    .unwrap();
                Err(Error::new(ErrorKind::Backend))
            })
        });
        let rt = Runtime::new(backend, RuntimeConfig::read_only()).unwrap();
        // More rows than one Coarse Shard targets, so that Wave 0 runs two units at once,
        // and enough lanes to take every chunk of the first.
        let (job, records) = reservation(&rt, 17_000).await;
        let error = tokio::time::timeout(
            Duration::from_secs(60),
            job.complete(
                super::common::record_stream(records),
                construction_options(),
                BulkWorkerOptions::new().with_parallelism(16).unwrap(),
            ),
        )
        .await
        .expect("a failed build must not wait out the throttle")
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Backend);
        rt.shutdown().await.unwrap();
    }
}
