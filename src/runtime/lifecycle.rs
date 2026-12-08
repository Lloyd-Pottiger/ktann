//! Runtime-owned Logical Index lifecycle over typed storage operations.
//!
//! Create, open, and drop compose the storage module's typed transactions into
//! idempotent persistent state machines. Create reserves one never-reused
//! Logical Index ID and installs the Index Name mapping with an Active Index
//! Manifest. Open validates one named Manifest. Drop first persists the
//! Dropping lifecycle state, then removes the complete index-owned range with
//! transactional range clear when the backend advertises it, or with bounded
//! point-delete pages otherwise, and removes the Index Name mapping last.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tokio_util::sync::CancellationToken;
use xxhash_rust::xxh3::{xxh3_64, xxh3_128_with_seed};

use crate::api::{
    Error, ErrorKind, IndexConfig, IndexName, LogicalIndexId, OperationOptions, Result,
    RuntimeConfig,
};
use crate::observe::labels::Operation;
use crate::observe::{metrics, trace};
use crate::storage::backend::{Backend, Capabilities, ScanLimits, WriteTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{
    IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry, PersistentValue,
};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn, WriteLogicalTxn};

use super::OperationContext;
use super::reads::retry_read;

const ROTATION_SEED_DOMAIN: u64 = 0x4b54_414e_4e01_b101;
const ROTATION_SEED_SECOND_DOMAIN: u64 = 0x4b54_414e_4e01_b102;

/// Process-local retry-jitter sequence; timing is not persistent protocol.
static RETRY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Returns one process-local pseudorandom jitter word seeded with per-process
/// wall-clock, PID, and address entropy so concurrent processes pick disjoint
/// backoff delays and hint shuffles.
pub(crate) fn next_jitter_word() -> u64 {
    static PROCESS_SEED: OnceLock<u64> = OnceLock::new();
    let seed = *PROCESS_SEED.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0_u128, |elapsed| elapsed.as_nanos());
        let pid = u64::from(std::process::id());
        let addr = (&RETRY_SEQUENCE as *const AtomicU64 as usize) as u64;
        let mut buf = [0_u8; 32];
        buf[..16].copy_from_slice(&nanos.to_le_bytes());
        buf[16..24].copy_from_slice(&pid.to_le_bytes());
        buf[24..32].copy_from_slice(&addr.to_le_bytes());
        xxh3_64(&buf)
    });
    let sequence = RETRY_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    xxh3_64(&(sequence ^ seed).to_le_bytes())
}

/// Returns the capped pre-jitter exponential backoff interval for `attempt`.
pub(crate) fn backoff_interval(initial: Duration, max: Duration, attempt: u32) -> Duration {
    let shift = attempt.min(31);
    initial
        .checked_mul(1_u32.checked_shl(shift).unwrap_or(u32::MAX))
        .map_or(max, |backoff| backoff.min(max))
}

/// Applies full jitter within `[0, interval]` for one sample word.
///
/// The scaled product never exceeds `interval`; saturating conversion keeps
/// even `u64::MAX`-scale intervals inside a `Duration`.
pub(crate) fn full_jitter(interval: Duration, sample: u64) -> Duration {
    let jittered_nanos = u128::from(sample)
        .checked_mul(interval.as_nanos())
        .map_or(u128::MAX, |product| product / u128::from(u64::MAX));
    Duration::from_nanos(u64::try_from(jittered_nanos).unwrap_or(u64::MAX))
}

/// Computes one full-jittered exponential backoff delay in
/// `[0, min(initial * 2^attempt, max)]`.
pub(crate) fn backoff_delay(initial: Duration, max: Duration, attempt: u32) -> Duration {
    let interval = backoff_interval(initial, max, attempt);
    if interval.is_zero() {
        return Duration::ZERO;
    }
    full_jitter(interval, next_jitter_word())
}

/// Applies equal jitter within `[interval / 2, interval]` for low-frequency
/// periodic timers so sweeps spread across processes without firing near zero.
pub(crate) fn half_jitter(interval: Duration) -> Duration {
    let half = interval / 2;
    let remainder = interval.saturating_sub(half);
    half.saturating_add(full_jitter(remainder, next_jitter_word()))
}

/// Whole-operation retry policy copied from one validated RuntimeConfig.
#[derive(Clone, Copy, Debug)]
pub struct RetryPolicy {
    attempts: u32,
    initial_backoff: Duration,
    max_backoff: Duration,
}

impl RetryPolicy {
    pub(crate) fn from_config(config: &RuntimeConfig) -> Self {
        Self {
            attempts: config.foreground_attempts(),
            initial_backoff: config.retry_initial_backoff(),
            max_backoff: config.retry_max_backoff(),
        }
    }

    /// Builds the whole-step retry policy for Structure Maintenance from one
    /// validated RuntimeConfig.
    pub fn for_fixup(config: &RuntimeConfig) -> Self {
        Self {
            attempts: config.fixup_attempts(),
            initial_backoff: config.retry_initial_backoff(),
            max_backoff: config.retry_max_backoff(),
        }
    }

    /// Whether one more failed attempt would exhaust the policy.
    pub fn would_exhaust(self, failed_attempts: u32) -> bool {
        failed_attempts.saturating_add(1) >= self.attempts
    }

    /// Returns the capped pre-jitter backoff interval for one failed attempt.
    #[cfg(test)]
    fn interval(self, failed_attempts: u32) -> Duration {
        backoff_interval(self.initial_backoff, self.max_backoff, failed_attempts)
    }

    /// Waits the jittered backoff interval for one failed attempt.
    pub(crate) async fn wait(self, failed_attempts: u32) {
        let jittered = backoff_delay(self.initial_backoff, self.max_backoff, failed_attempts);
        if !jittered.is_zero() {
            tokio::time::sleep(jittered).await;
        }
    }

    /// Waits the jittered backoff interval for one failed attempt, aborting
    /// immediately with `ErrorKind::Cancelled` if `cancel` triggers.
    pub(crate) async fn wait_cancellable(
        self,
        failed_attempts: u32,
        cancel: Option<&CancellationToken>,
    ) -> Result<()> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(Error::new(ErrorKind::Cancelled));
        }
        let jittered = backoff_delay(self.initial_backoff, self.max_backoff, failed_attempts);
        if jittered.is_zero() {
            return Ok(());
        }
        match cancel {
            Some(token) => tokio::select! {
                biased;
                () = token.cancelled() => Err(Error::new(ErrorKind::Cancelled)),
                () = tokio::time::sleep(jittered) => Ok(()),
            },
            None => {
                tokio::time::sleep(jittered).await;
                Ok(())
            }
        }
    }

    /// Retries a failed commit without hiding an unknown outcome on exhaustion.
    /// Callers remain responsible for resolving uncertain commits before retrying.
    pub(crate) async fn after_commit_error(
        self,
        operation: Operation,
        failed_attempts: &mut u32,
        error: Error,
    ) -> Result<()> {
        if !matches!(
            error.kind(),
            ErrorKind::RetryableAbort | ErrorKind::CommitOutcomeUnknown
        ) {
            return Err(error);
        }
        self.wait_or_exhaust(operation, failed_attempts)
            .await
            .map_err(|exhausted| {
                if error.kind() == ErrorKind::CommitOutcomeUnknown {
                    error
                } else {
                    exhausted
                }
            })
    }

    /// The shared tail of every whole-retry loop: observes the retry, waits
    /// out one failed attempt under the bounded policy, or returns
    /// `ContentionExhausted` when one more failure would exhaust it. The retry
    /// is observed only when it actually proceeds.
    pub(crate) async fn wait_or_exhaust(
        self,
        operation: Operation,
        failed_attempts: &mut u32,
    ) -> Result<()> {
        self.wait_or_exhaust_cancellable(operation, failed_attempts, None)
            .await
    }

    /// Cancellation-aware variant of [`Self::wait_or_exhaust`] for maintenance
    /// loops that must exit promptly on Runtime shutdown.
    pub(crate) async fn wait_or_exhaust_cancellable(
        self,
        operation: Operation,
        failed_attempts: &mut u32,
        cancel: Option<&CancellationToken>,
    ) -> Result<()> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(Error::new(ErrorKind::Cancelled));
        }
        if self.would_exhaust(*failed_attempts) {
            return Err(Error::new(ErrorKind::ContentionExhausted));
        }
        metrics::write_retried(operation);
        trace::write_retrying(operation, failed_attempts.saturating_add(1));
        self.wait_cancellable(*failed_attempts, cancel).await?;
        *failed_attempts += 1;
        Ok(())
    }
}

/// Returns the current Unix time in milliseconds, or zero when wall time is
/// before the epoch or exceeds the `u64` millisecond range. Zero denotes an
/// unavailable timestamp for recovery age checks and diagnostic metrics.
pub(crate) fn now_unix_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .and_then(|elapsed| u64::try_from(elapsed.as_millis()).ok())
        .unwrap_or(0)
}

/// Result of [`create_index`] / [`reserve_index`], distinguishing a brand-new
/// empty index committed by this call from an idempotent reopen or recovery.
pub(crate) struct CreateOutcome {
    pub(crate) manifest: IndexManifest,
    pub(crate) freshly_created: bool,
}

/// Creates one Active Logical Index idempotently for `name`.
///
/// A definite transaction abort restarts the complete create attempt from a
/// fresh snapshot. A commit of unknown outcome is never retried blindly:
/// recovery reads the Index Name once from a fresh snapshot and either returns
/// the current matching index, reports the current conflicting or Dropping
/// state, or — when the Name is absent — returns `CommitOutcomeUnknown`
/// without reserving another ID.
pub(crate) async fn create_index<B: Backend>(
    context: &mut OperationContext<B>,
    name: IndexName,
    config: IndexConfig,
    retry: RetryPolicy,
) -> Result<CreateOutcome> {
    reserve_index(context, name, config, None, retry).await
}

/// Atomically allocates identity, reserves the name, and writes lifecycle metadata.
/// A descriptor selects a hidden Building reservation; ordinary create is Active.
pub(crate) async fn reserve_index<B: Backend>(
    context: &mut OperationContext<B>,
    name: IndexName,
    config: IndexConfig,
    descriptor: Option<crate::storage::values::BuildDescriptor>,
    retry: RetryPolicy,
) -> Result<CreateOutcome> {
    let mut failed_attempts = 0_u32;
    loop {
        context.checkpoint()?;
        let backend = context.backend();
        let attempted = async {
            let hard_limits = backend.hard_limits();
            let budget = backend.admission_budget();
            let raw = backend.begin_write().await?;
            let mut txn = WriteLogicalTxn::bootstrap(raw, hard_limits, budget);

            let allocator = match txn.get_for_update(LogicalKey::IndexIdAllocator).await? {
                None => IndexIdAllocator::new(0),
                Some(PersistentValue::IndexIdAllocator(allocator)) => allocator,
                Some(_) => return Err(Error::new(ErrorKind::Corruption)),
            };
            let name_key = LogicalKey::IndexNameDirectory(name.clone());
            let existing = txn.get_for_update(name_key.clone()).await?;
            if let Some(existing) = existing {
                let PersistentValue::IndexNameEntry(entry) = existing else {
                    return Err(Error::new(ErrorKind::Corruption));
                };
                let manifest = read_manifest_for_update(&mut txn, entry.logical_index_id()).await?;
                if let Some(expected) = &descriptor {
                    let stored = txn
                        .get_for_update(LogicalKey::BuildState(entry.logical_index_id()))
                        .await?;
                    txn.rollback().await;
                    return classify_build(manifest, &config, expected, stored).map(|manifest| {
                        ReservationAttempt::Complete(CreateOutcome {
                            manifest,
                            freshly_created: false,
                        })
                    });
                }
                txn.rollback().await;
                return classify_existing(manifest, &config).map(|manifest| {
                    ReservationAttempt::Complete(CreateOutcome {
                        manifest,
                        freshly_created: false,
                    })
                });
            }

            let next_high_water = allocator
                .high_water()
                .checked_add(1)
                .ok_or_else(id_exhausted)?;
            let logical_index_id =
                LogicalIndexId::new(next_high_water).map_err(|_| id_exhausted())?;
            let manifest = IndexManifest::new(
                if descriptor.is_some() {
                    IndexLifecycle::Building
                } else {
                    IndexLifecycle::Active
                },
                logical_index_id,
                config.clone(),
                derive_rotation_seed(logical_index_id),
            )?;

            let inserted = txn
                .insert(
                    name_key,
                    PersistentValue::IndexNameEntry(IndexNameEntry::new(logical_index_id)),
                )
                .await?;
            if inserted != crate::storage::backend::InsertOutcome::Inserted {
                return Err(Error::new(ErrorKind::Backend));
            }
            txn.put(
                LogicalKey::IndexIdAllocator,
                PersistentValue::IndexIdAllocator(IndexIdAllocator::new(next_high_water)),
            )
            .await?;
            txn.put(
                LogicalKey::Manifest(logical_index_id),
                PersistentValue::IndexManifest(Box::new(manifest.clone())),
            )
            .await?;

            if let Some(descriptor) = &descriptor {
                txn.put(
                    LogicalKey::BuildState(logical_index_id),
                    PersistentValue::BuildState(Box::new(
                        crate::storage::values::BuildState::reserved(descriptor.clone()),
                    )),
                )
                .await?;
            }

            match context.commit(move |start| txn.commit_with(start)).await {
                Ok(()) => Ok(ReservationAttempt::Complete(CreateOutcome {
                    manifest,
                    freshly_created: true,
                })),
                Err(error) if error.kind() == ErrorKind::CommitOutcomeUnknown => {
                    Ok(ReservationAttempt::Recover(logical_index_id))
                }
                Err(error) => Err(error),
            }
        }
        .await;
        // Keep recovery outside the retryable attempt: an error while resolving
        // an uncertain commit must never allocate a new identity.
        match attempted {
            Ok(ReservationAttempt::Complete(outcome)) => return Ok(outcome),
            Ok(ReservationAttempt::Recover(id)) => {
                let manifest = recover_create(
                    backend.as_ref(),
                    &name,
                    &config,
                    descriptor.as_ref().map(|d| (id, d)),
                )
                .await?;
                return Ok(CreateOutcome {
                    manifest,
                    freshly_created: false,
                });
            }
            Err(error) if error.kind() == ErrorKind::RetryableAbort => {}
            Err(error) => return Err(error),
        }
        retry
            .wait_or_exhaust(
                if descriptor.is_some() {
                    Operation::StartBulkBuild
                } else {
                    Operation::CreateIndex
                },
                &mut failed_attempts,
            )
            .await?;
    }
}

/// A reservation is complete, or its uncertain commit needs identity-bound recovery.
enum ReservationAttempt {
    Complete(CreateOutcome),
    Recover(LogicalIndexId),
}

/// Resolves an uncertain reservation from a fresh snapshot. Bulk recovery must
/// match the attempted ID as well as the request, so name reuse cannot retarget it.
async fn recover_create<B: Backend>(
    backend: &B,
    name: &IndexName,
    config: &IndexConfig,
    build: Option<(LogicalIndexId, &crate::storage::values::BuildDescriptor)>,
) -> Result<IndexManifest> {
    let raw = backend.begin_read().await?;
    let mut txn = ReadLogicalTxn::bootstrap(raw);
    let name_key = LogicalKey::IndexNameDirectory(name.clone());
    let Some(existing) = txn.get(name_key).await? else {
        return Err(Error::new(ErrorKind::CommitOutcomeUnknown));
    };
    let PersistentValue::IndexNameEntry(entry) = existing else {
        return Err(Error::new(ErrorKind::Corruption));
    };
    if build.is_some_and(|(id, _)| id != entry.logical_index_id()) {
        return Err(Error::new(ErrorKind::CommitOutcomeUnknown));
    }
    let manifest = read_manifest(&mut txn, entry.logical_index_id()).await?;
    if let Some((id, expected)) = build {
        let stored = txn.get(LogicalKey::BuildState(id)).await?;
        return classify_build(manifest, config, expected, stored);
    }
    classify_existing(manifest, config)
}

/// Reopens only the same configuration and immutable build request; a matching
/// name alone is insufficient to claim an existing reservation.
fn classify_build(
    manifest: IndexManifest,
    config: &IndexConfig,
    expected: &crate::storage::values::BuildDescriptor,
    stored: Option<PersistentValue>,
) -> Result<IndexManifest> {
    match manifest.lifecycle() {
        IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
        IndexLifecycle::Active => Err(Error::new(ErrorKind::IndexAlreadyExists)),
        IndexLifecycle::Building => match stored {
            Some(PersistentValue::BuildState(actual))
                if actual.descriptor() == expected && manifest.config() == config =>
            {
                Ok(manifest)
            }
            Some(PersistentValue::BuildState(_)) => Err(Error::new(ErrorKind::IndexAlreadyExists)),
            _ => Err(Error::new(ErrorKind::Corruption)),
        },
    }
}

fn classify_existing(manifest: IndexManifest, config: &IndexConfig) -> Result<IndexManifest> {
    match manifest.lifecycle() {
        IndexLifecycle::Building => Err(Error::new(ErrorKind::IndexBuilding)),
        IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
        IndexLifecycle::Active if manifest.config() == config => Ok(manifest),
        IndexLifecycle::Active => Err(Error::new(ErrorKind::IndexAlreadyExists)),
    }
}

/// Opens the current Active Manifest for one Index Name using a borrowed
/// backend and operation control.
pub(crate) async fn open_index<B: Backend>(
    backend: &B,
    options: &OperationOptions,
    name: &IndexName,
    retry: RetryPolicy,
) -> Result<IndexManifest> {
    retry_read(options, retry, || async move {
        let raw = backend.begin_read().await?;
        let mut txn = ReadLogicalTxn::bootstrap(raw);
        let name_key = LogicalKey::IndexNameDirectory(name.clone());
        let Some(existing) = txn.get(name_key).await? else {
            return Err(Error::new(ErrorKind::IndexNotFound));
        };
        let PersistentValue::IndexNameEntry(entry) = existing else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        let manifest = read_manifest(&mut txn, entry.logical_index_id()).await?;
        match manifest.lifecycle() {
            IndexLifecycle::Active => Ok(manifest),
            IndexLifecycle::Building => Err(Error::new(ErrorKind::IndexBuilding)),
            IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
        }
    })
    .await
}

/// Drops one Logical Index idempotently.
///
/// The initially resolved Logical Index ID remains the target across retries
/// and recovery; removal or replacement of its name mapping completes the drop.
/// The first committed transaction changes Active to Dropping. A range-clear
/// backend then atomically clears the index-owned range and removes the Index
/// Name mapping. A point-delete backend repeatedly deletes one bounded scan
/// page, preserving the Dropping Manifest, and finally removes the empty
/// Manifest and Index Name mapping atomically. After a commit of unknown
/// outcome the next step starts from a fresh snapshot and, for point deletion,
/// restarts the remaining range from its prefix beginning because no page
/// cursor is persisted.
pub(crate) async fn drop_index<B: Backend>(
    context: &mut OperationContext<B>,
    name: IndexName,
    retry: RetryPolicy,
) -> Result<Option<LogicalIndexId>> {
    drop_index_bound(context, name, retry, None).await
}

/// A build abort can only remove its original, unpublished identity.
pub(crate) async fn drop_index_bound<B: Backend>(
    context: &mut OperationContext<B>,
    name: IndexName,
    retry: RetryPolicy,
    build_id: Option<LogicalIndexId>,
) -> Result<Option<LogicalIndexId>> {
    let name_key = LogicalKey::IndexNameDirectory(name);
    let mut cursor: Option<LogicalScanCursor> = None;
    let mut failed_attempts = 0_u32;
    let mut unknown_attempts = 0_u32;
    // Bind before the first commit attempt, including attempts that abort or
    // have unknown outcomes. Only build aborts also forbid an Active target.
    let mut target_id = build_id;

    loop {
        context.checkpoint()?;
        let backend = context.backend();
        let attempted = async {
            let capabilities = backend.capabilities();
            let hard_limits = backend.hard_limits();
            let budget = backend.admission_budget();

            let raw = backend.begin_write().await?;
            let mut txn = WriteLogicalTxn::bootstrap(raw, hard_limits, budget);
            let Some(existing) = txn.get_for_update(name_key.clone()).await? else {
                txn.rollback().await;
                return Ok(DropAttempt::Complete);
            };
            let PersistentValue::IndexNameEntry(entry) = existing else {
                return Err(Error::new(ErrorKind::Corruption));
            };
            let id = *target_id.get_or_insert(entry.logical_index_id());
            if id != entry.logical_index_id() {
                txn.rollback().await;
                return Ok(DropAttempt::Complete);
            }
            let manifest = read_manifest_for_update(&mut txn, id).await?;
            if build_id.is_some() && manifest.lifecycle() == IndexLifecycle::Active {
                return Err(Error::invalid_argument());
            }
            let (txn, step) = match manifest.lifecycle() {
                IndexLifecycle::Active | IndexLifecycle::Building => {
                    let dropping = manifest.with_lifecycle(IndexLifecycle::Dropping);
                    txn.put(
                        LogicalKey::Manifest(manifest.logical_index_id()),
                        PersistentValue::IndexManifest(Box::new(dropping)),
                    )
                    .await?;
                    (
                        txn,
                        DropStep::Commit {
                            cursor: None,
                            complete: false,
                        },
                    )
                }
                IndexLifecycle::Dropping => {
                    let mut txn = txn.rebind_for_drop(&manifest)?;
                    let step = prepare_delete_step(
                        &mut txn,
                        &name_key,
                        &manifest,
                        capabilities,
                        cursor.as_ref(),
                    )
                    .await?;
                    (txn, step)
                }
            };
            match step {
                DropStep::Advance { cursor: next } => {
                    txn.rollback().await;
                    cursor = Some(next);
                    Ok(DropAttempt::Continue)
                }
                DropStep::Commit {
                    cursor: next,
                    complete,
                } => match context.commit(move |start| txn.commit_with(start)).await {
                    Ok(()) => {
                        cursor = next;
                        Ok(if complete {
                            DropAttempt::Complete
                        } else {
                            DropAttempt::Continue
                        })
                    }
                    Err(error) if error.kind() == ErrorKind::CommitOutcomeUnknown => {
                        Ok(DropAttempt::Recover(id))
                    }
                    Err(error) => Err(error),
                },
            }
        }
        .await;
        match attempted {
            Ok(DropAttempt::Complete) => return Ok(target_id),
            Ok(DropAttempt::Continue) => {}
            Err(error) if error.kind() == ErrorKind::RetryableAbort => {
                retry
                    .wait_or_exhaust(Operation::DropIndex, &mut failed_attempts)
                    .await?;
            }
            Ok(DropAttempt::Recover(id)) => {
                cursor = None;
                unknown_attempts += 1;
                if unknown_attempts >= retry.attempts {
                    recover_drop_after_unknown(backend.as_ref(), &name_key, id).await?;
                    return Ok(Some(id));
                }
            }
            Err(error) => return Err(error),
        }
    }
}

/// Result of one drop attempt, retaining the target for uncertain-commit recovery.
enum DropAttempt {
    Continue,
    Complete,
    Recover(LogicalIndexId),
}

/// Separates scan-only progress from a deletion batch that must commit before advancing.
enum DropStep {
    Advance {
        cursor: LogicalScanCursor,
    },
    Commit {
        cursor: Option<LogicalScanCursor>,
        complete: bool,
    },
}

/// Result of staging one bounded transactional range-clear or point-delete step.
pub(crate) enum RangeClearStep {
    /// Transactional `clear_range` cleared the entire range in this transaction.
    ClearedAll,
    /// One bounded point-delete batch was staged; `more` indicates keys may remain.
    DeletedBatch {
        next_cursor: Option<LogicalScanCursor>,
        more: bool,
    },
    /// The scanned page contained only skipped keys; advance without committing.
    Advance { cursor: LogicalScanCursor },
    /// No deletable keys remain in the range.
    Empty,
}

/// Stages either one transactional `clear_range` or one budget-bounded point-delete
/// page from `range` onto `txn`, skipping keys where `skip(key)` returns `true`.
pub(crate) async fn prepare_range_clear_step<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    range: &LogicalRange,
    capabilities: Capabilities,
    cursor: Option<&LogicalScanCursor>,
    mut skip: impl FnMut(&LogicalKey) -> bool,
) -> Result<RangeClearStep> {
    if capabilities.transactional_clear_range {
        txn.clear_range(range).await?;
        return Ok(RangeClearStep::ClearedAll);
    }

    let budget = txn.admission_budget();
    let page = txn
        .scan(
            range,
            cursor,
            ScanLimits {
                item_limit: budget.max_mutations.max(1),
                byte_limit: budget.max_mutation_bytes.max(1),
            },
        )
        .await?;
    let page_next = page.next_cursor().cloned();
    let mut batch = txn.mutations();
    let mut deleted = 0_usize;
    let mut stopped_early = false;
    for item in page.items() {
        if skip(item.key()) {
            continue;
        }
        match batch.delete(item.key().clone()) {
            Ok(()) => deleted += 1,
            Err(e) if e.kind() == ErrorKind::LimitExceeded && deleted > 0 => {
                stopped_early = true;
                break;
            }
            Err(e) => return Err(e),
        }
    }

    if deleted == 0 {
        return Ok(match page_next {
            Some(cursor) => RangeClearStep::Advance { cursor },
            None => RangeClearStep::Empty,
        });
    }
    txn.apply(batch).await?;
    let more = stopped_early || page_next.is_some();
    Ok(RangeClearStep::DeletedBatch {
        next_cursor: if stopped_early {
            cursor.cloned()
        } else {
            page_next
        },
        more,
    })
}

/// Prepares one bounded deletion step, removing the name and manifest only when deletion is complete.
async fn prepare_delete_step<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    name_key: &LogicalKey,
    manifest: &IndexManifest,
    capabilities: Capabilities,
    cursor: Option<&LogicalScanCursor>,
) -> Result<DropStep> {
    let range = LogicalRange::index(manifest);
    match prepare_range_clear_step(txn, &range, capabilities, cursor, |key| {
        matches!(key, LogicalKey::Manifest(_))
    })
    .await?
    {
        RangeClearStep::ClearedAll => {
            txn.delete(name_key.clone()).await?;
            Ok(DropStep::Commit {
                cursor: None,
                complete: true,
            })
        }
        RangeClearStep::Advance { cursor } => Ok(DropStep::Advance { cursor }),
        RangeClearStep::Empty => {
            txn.delete(LogicalKey::Manifest(manifest.logical_index_id()))
                .await?;
            txn.delete(name_key.clone()).await?;
            Ok(DropStep::Commit {
                cursor: None,
                complete: true,
            })
        }
        RangeClearStep::DeletedBatch { next_cursor, .. } => Ok(DropStep::Commit {
            cursor: next_cursor,
            complete: false,
        }),
    }
}

/// Resolves an unknown drop outcome against its original Logical Index ID.
/// A missing or replaced name proves completion because IDs are never reused.
async fn recover_drop_after_unknown<B: Backend>(
    backend: &B,
    name_key: &LogicalKey,
    target_id: LogicalIndexId,
) -> Result<()> {
    let raw = backend.begin_read().await?;
    let mut txn = ReadLogicalTxn::bootstrap(raw);
    let Some(existing) = txn.get(name_key.clone()).await? else {
        return Ok(());
    };
    let PersistentValue::IndexNameEntry(entry) = existing else {
        return Err(Error::new(ErrorKind::Corruption));
    };
    if target_id != entry.logical_index_id() {
        return Ok(());
    }
    let _ = read_manifest(&mut txn, entry.logical_index_id()).await?;
    Err(Error::new(ErrorKind::CommitOutcomeUnknown))
}

async fn read_manifest<T: crate::storage::backend::ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    logical_index_id: LogicalIndexId,
) -> Result<IndexManifest> {
    match txn.get(LogicalKey::Manifest(logical_index_id)).await? {
        Some(PersistentValue::IndexManifest(manifest)) => Ok(*manifest),
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

async fn read_manifest_for_update<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    logical_index_id: LogicalIndexId,
) -> Result<IndexManifest> {
    match txn
        .get_for_update(LogicalKey::Manifest(logical_index_id))
        .await?
    {
        Some(PersistentValue::IndexManifest(manifest)) => Ok(*manifest),
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

fn derive_rotation_seed(logical_index_id: LogicalIndexId) -> [u8; 32] {
    let first = xxh3_128_with_seed(&logical_index_id.get().to_be_bytes(), ROTATION_SEED_DOMAIN);
    let second = xxh3_128_with_seed(
        &first.to_le_bytes(),
        ROTATION_SEED_SECOND_DOMAIN ^ (first as u64),
    );
    let mut seed = [0_u8; 32];
    seed[..16].copy_from_slice(&first.to_le_bytes());
    seed[16..].copy_from_slice(&second.to_le_bytes());
    seed
}

fn id_exhausted() -> Error {
    Error::new(ErrorKind::IdExhausted)
}

/// Reopens durable request metadata; no source file IO runs on the executor.
pub(crate) async fn open_build<B: Backend>(
    context: &mut OperationContext<B>,
    name: IndexName,
    retry: RetryPolicy,
) -> Result<(IndexManifest, crate::storage::values::BuildDescriptor)> {
    let backend = context.backend_ref();
    let name = &name;
    retry_read(&context.options, retry, || async move {
        let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
        let entry = match txn
            .get(LogicalKey::IndexNameDirectory(name.clone()))
            .await?
        {
            Some(PersistentValue::IndexNameEntry(entry)) => entry,
            None => return Err(Error::new(ErrorKind::IndexNotFound)),
            _ => return Err(Error::new(ErrorKind::Corruption)),
        };
        let manifest = read_manifest(&mut txn, entry.logical_index_id()).await?;
        match manifest.lifecycle() {
            IndexLifecycle::Dropping => return Err(Error::new(ErrorKind::IndexDropping)),
            IndexLifecycle::Active => return Err(Error::invalid_argument()),
            IndexLifecycle::Building => {}
        }
        let descriptor = match txn
            .get(LogicalKey::BuildState(entry.logical_index_id()))
            .await?
        {
            Some(PersistentValue::BuildState(state)) => state.descriptor,
            _ => return Err(Error::new(ErrorKind::Corruption)),
        };
        Ok((manifest, descriptor))
    })
    .await
}

/// Reads only the original identity; a reused name cannot retarget a job.
pub(crate) async fn build_status<B: Backend>(
    context: &mut OperationContext<B>,
    expected: IndexManifest,
    descriptor: crate::storage::values::BuildDescriptor,
    retry: RetryPolicy,
) -> Result<crate::api::BulkBuildStatus> {
    use crate::api::BulkBuildStatus;
    use crate::storage::values::{BuildPhase, BuildUnit};
    let backend = context.backend_ref();
    let expected = &expected;
    let descriptor = &descriptor;
    retry_read(&context.options, retry, || async move {
        let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
        let id = expected.logical_index_id();
        let manifest = match txn.get(LogicalKey::Manifest(id)).await? {
            None => return Ok(BulkBuildStatus::Aborted),
            Some(PersistentValue::IndexManifest(manifest)) => manifest,
            _ => return Err(Error::new(ErrorKind::Corruption)),
        };
        if !manifest.has_same_immutable_identity(expected) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match manifest.lifecycle() {
            IndexLifecycle::Dropping => return Ok(BulkBuildStatus::Dropping),
            IndexLifecycle::Active => return Ok(BulkBuildStatus::Published),
            IndexLifecycle::Building => {}
        }
        let state = match txn.get(LogicalKey::BuildState(id)).await? {
            Some(PersistentValue::BuildState(state)) if &state.descriptor == descriptor => state,
            _ => return Err(Error::new(ErrorKind::Corruption)),
        };
        if let Some(kind) = state.failure {
            return Ok(BulkBuildStatus::Failed { kind });
        }
        Ok(match state.phase {
            BuildPhase::Preparing => BulkBuildStatus::Preparing,
            BuildPhase::Loading => BulkBuildStatus::Loading,
            BuildPhase::Loaded => BulkBuildStatus::Loaded {
                entries: state.total_entries,
            },
            BuildPhase::Validating => {
                let range = crate::storage::LogicalRange::build_units(
                    id,
                    crate::runtime::bulk_publish::STAGE_VALIDATE,
                );
                let mut cursor = None;
                let mut verified_entries = 0_u64;
                loop {
                    let page = txn
                        .scan(
                            &range,
                            cursor.as_ref(),
                            crate::storage::backend::ScanLimits {
                                item_limit: 260,
                                byte_limit: 256 * 1024,
                            },
                        )
                        .await?;
                    for item in page.items() {
                        let PersistentValue::BuildUnit(u) = item.value() else {
                            return Err(Error::new(ErrorKind::Corruption));
                        };
                        if u.epoch() != state.epoch {
                            return Err(Error::new(ErrorKind::Corruption));
                        }
                        if let BuildUnit::Complete { kv_count, .. } = u.as_ref() {
                            verified_entries = verified_entries
                                .checked_add(*kv_count)
                                .filter(|&sum| sum <= state.total_entries)
                                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                        }
                    }
                    cursor = page.into_next_cursor();
                    if cursor.is_none() {
                        break;
                    }
                }
                BulkBuildStatus::Validating {
                    verified_entries,
                    total_entries: state.total_entries,
                }
            }
        })
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(attempts: u32, initial: Duration, maximum: Duration) -> RetryPolicy {
        RetryPolicy {
            attempts,
            initial_backoff: initial,
            max_backoff: maximum,
        }
    }

    #[test]
    fn backoff_interval_doubles_and_caps() {
        let retry = policy(8, Duration::from_millis(1), Duration::from_millis(100));
        let expected_ms = [1, 2, 4, 8, 16, 32, 64, 100, 100, 100];
        for (failed, expected) in expected_ms.into_iter().enumerate() {
            assert_eq!(
                retry.interval(failed as u32),
                Duration::from_millis(expected),
                "failed_attempts {failed}"
            );
        }
        // Saturating shifts and multiplications stay at the cap.
        assert_eq!(retry.interval(u32::MAX), Duration::from_millis(100));
    }

    #[test]
    fn backoff_interval_stays_exact_when_uncapped() {
        let retry = policy(8, Duration::from_millis(10), Duration::from_secs(3600));
        assert_eq!(retry.interval(0), Duration::from_millis(10));
        assert_eq!(retry.interval(5), Duration::from_millis(320));
    }

    #[test]
    fn jitter_stays_within_the_interval() {
        let interval = Duration::from_millis(100);
        // Boundary and patterned samples keep the result inside [0, interval].
        let samples = [
            0_u64,
            1,
            u64::MAX / 2,
            u64::MAX - 1,
            u64::MAX,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0123_4567_89AB_CDEF,
        ];
        for sample in samples {
            let jittered = full_jitter(interval, sample);
            assert!(jittered <= interval, "sample {sample}: {jittered:?}");
        }
        assert_eq!(full_jitter(interval, 0), Duration::ZERO);
        // A full-range sample scales to exactly the interval.
        assert_eq!(full_jitter(interval, u64::MAX), interval);
        // A zero interval never sleeps.
        assert_eq!(full_jitter(Duration::ZERO, u64::MAX), Duration::ZERO);
        // Huge intervals saturate conversion instead of panicking.
        let huge = Duration::from_secs(u64::MAX);
        assert!(full_jitter(huge, u64::MAX) <= huge);

        // Equal jitter stays within [interval / 2, interval].
        for _ in 0..32 {
            let d = half_jitter(interval);
            assert!(d >= interval / 2 && d <= interval, "half_jitter={d:?}");
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wait_cancellable_aborts_long_backoff_promptly() {
        let retry = policy(4, Duration::from_secs(60), Duration::from_secs(60));
        let cancel = CancellationToken::new();
        let trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            trigger.cancel();
        });
        let mut failed_attempts = 0_u32;
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            retry.wait_or_exhaust_cancellable(
                Operation::SplitFixup,
                &mut failed_attempts,
                Some(&cancel),
            ),
        )
        .await
        .expect("cancelled wait exits promptly");
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Cancelled);
        assert_eq!(failed_attempts, 0);
    }

    #[test]
    fn exhaustion_is_exactly_at_the_attempt_limit() {
        let retry = policy(3, Duration::from_millis(1), Duration::from_millis(1));
        assert!(!retry.would_exhaust(0));
        assert!(!retry.would_exhaust(1));
        assert!(retry.would_exhaust(2));
        assert!(retry.would_exhaust(u32::MAX));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wait_or_exhaust_waits_then_fails() {
        let retry = policy(2, Duration::from_millis(1), Duration::from_millis(1));
        let mut failed_attempts = 0_u32;
        retry
            .wait_or_exhaust(Operation::Insert, &mut failed_attempts)
            .await
            .expect("first failure waits");
        assert_eq!(failed_attempts, 1);
        let error = retry
            .wait_or_exhaust(Operation::Insert, &mut failed_attempts)
            .await
            .expect_err("the attempt limit is reached");
        assert_eq!(error.kind(), ErrorKind::ContentionExhausted);
        assert_eq!(failed_attempts, 1);
    }
}
