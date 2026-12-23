//! Runtime-owned Logical Index lifecycle over typed storage operations.
//!
//! Create, open, and drop compose the storage module's typed transactions into
//! idempotent persistent state machines. Create reserves one never-reused
//! Logical Index ID and installs the Index Name mapping with an Active Index
//! Manifest. Open validates one named Manifest. Drop atomically range-clears
//! the complete index-owned keyspace (including its Manifest) and deletes the
//! Index Name mapping in a single transaction.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use bytes::Bytes;
use tokio_util::sync::CancellationToken;
use xxhash_rust::xxh3::{xxh3_64, xxh3_128_with_seed};

use crate::api::{
    Error, ErrorKind, IndexConfig, IndexName, LogicalIndexId, OperationOptions, Result,
    RuntimeConfig,
};
use crate::observe::labels::Operation;
use crate::observe::{metrics, trace};
use crate::storage::backend::{Backend, ReadOps, WriteTxn};
use crate::storage::keys;
use crate::storage::values::{
    BuildState, IndexIdAllocator, IndexLifecycle, IndexManifest, IndexNameEntry, KeyAllocator,
};
use crate::storage::{ReadLogicalTxn, WriteLogicalTxn};

use super::OperationContext;
use super::reads::retry_read;

const ROTATION_SEED_DOMAIN: u64 = 0x4b54_414e_4e01_b101;
const ROTATION_SEED_SECOND_DOMAIN: u64 = 0x4b54_414e_4e01_b102;

/// Attempts and backoff range of one fenced Build Unit transaction: about five minutes of
/// full-jittered waiting when the backend rejects every attempt at once, as FoundationDB does
/// with batch-priority transactions while its storage queues drain, and longer when attempts
/// fail slowly. The cap keeps the waiting lanes' load on the backend negligible.
const BUILD_UNIT_ATTEMPTS: u32 = 600;
const BUILD_UNIT_INITIAL_BACKOFF: Duration = Duration::from_millis(10);
const BUILD_UNIT_MAX_BACKOFF: Duration = Duration::from_secs(1);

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
fn backoff_delay(initial: Duration, max: Duration, attempt: u32) -> Duration {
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

    /// Builds the retry policy of fenced Build Unit transactions, which wait out an
    /// overloaded backend instead of failing the build.
    ///
    /// Waiting never hides a real conflict: a chunk commit protects only its fence, so the
    /// next attempt reads what superseded it and fails with that.
    pub(crate) const fn for_build_units() -> Self {
        Self {
            attempts: BUILD_UNIT_ATTEMPTS,
            initial_backoff: BUILD_UNIT_INITIAL_BACKOFF,
            max_backoff: BUILD_UNIT_MAX_BACKOFF,
        }
    }

    /// Whether one more failed attempt would exhaust the policy.
    pub(crate) fn would_exhaust(self, failed_attempts: u32) -> bool {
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
    /// immediately with `Cancelled` or `DeadlineExceeded` if `cancel` or
    /// `deadline` triggers.
    pub(crate) async fn wait_controlled(
        self,
        failed_attempts: u32,
        cancel: Option<&CancellationToken>,
        deadline: Option<Instant>,
    ) -> Result<()> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(Error::new(ErrorKind::Cancelled));
        }
        if deadline.is_some_and(|d| d <= Instant::now()) {
            return Err(Error::new(ErrorKind::DeadlineExceeded));
        }
        let jittered = backoff_delay(self.initial_backoff, self.max_backoff, failed_attempts);
        if jittered.is_zero() {
            return Ok(());
        }
        if cancel.is_none() && deadline.is_none() {
            tokio::time::sleep(jittered).await;
            return Ok(());
        }
        tokio::select! {
            biased;
            () = super::wait_for_cancellation(cancel) => Err(Error::new(ErrorKind::Cancelled)),
            () = super::wait_for_deadline(deadline) => Err(Error::new(ErrorKind::DeadlineExceeded)),
            () = tokio::time::sleep(jittered) => Ok(()),
        }
    }

    /// Waits the jittered backoff interval while honoring both cancellation
    /// and deadline from `options`.
    pub(crate) async fn wait_options(
        self,
        failed_attempts: u32,
        options: &OperationOptions,
    ) -> Result<()> {
        self.wait_controlled(failed_attempts, options.cancellation(), options.deadline())
            .await
    }

    /// Retries a failed commit without hiding an unknown outcome on exhaustion.
    /// Callers remain responsible for resolving uncertain commits before retrying.
    pub(crate) async fn after_commit_error(
        self,
        operation: Operation,
        failed_attempts: &mut u32,
        error: Error,
        options: &OperationOptions,
    ) -> Result<()> {
        if !matches!(
            error.kind(),
            ErrorKind::RetryableAbort | ErrorKind::CommitOutcomeUnknown
        ) {
            return Err(error);
        }
        self.wait_or_exhaust_options(operation, failed_attempts, options)
            .await
            .map_err(|wait_err| {
                if error.kind() == ErrorKind::CommitOutcomeUnknown
                    && wait_err.kind() == ErrorKind::ContentionExhausted
                {
                    error
                } else {
                    wait_err
                }
            })
    }

    /// The shared tail of every whole-retry loop: observes the retry, waits
    /// out one failed attempt under the bounded policy, or returns
    /// `ContentionExhausted` when one more failure would exhaust it. The retry
    /// is observed only when it actually proceeds.
    #[cfg(test)]
    pub(crate) async fn wait_or_exhaust(
        self,
        operation: Operation,
        failed_attempts: &mut u32,
    ) -> Result<()> {
        self.wait_or_exhaust_controlled(operation, failed_attempts, None, None)
            .await
    }

    /// Cancellation-aware variant of [`Self::wait_or_exhaust_controlled`] for
    /// maintenance loops that must exit promptly on Runtime shutdown.
    pub(crate) async fn wait_or_exhaust_cancellable(
        self,
        operation: Operation,
        failed_attempts: &mut u32,
        cancel: Option<&CancellationToken>,
    ) -> Result<()> {
        self.wait_or_exhaust_controlled(operation, failed_attempts, cancel, None)
            .await
    }

    /// Cancellation- and deadline-aware variant of the whole-retry wait tail
    /// honoring an [`OperationOptions`] value.
    pub(crate) async fn wait_or_exhaust_options(
        self,
        operation: Operation,
        failed_attempts: &mut u32,
        options: &OperationOptions,
    ) -> Result<()> {
        self.wait_or_exhaust_controlled(
            operation,
            failed_attempts,
            options.cancellation(),
            options.deadline(),
        )
        .await
    }

    /// Cancellation- and deadline-aware whole-retry wait tail: observes the
    /// retry, waits out one failed attempt under the bounded policy, or
    /// returns `ContentionExhausted` when one more failure would exhaust it.
    pub(crate) async fn wait_or_exhaust_controlled(
        self,
        operation: Operation,
        failed_attempts: &mut u32,
        cancel: Option<&CancellationToken>,
        deadline: Option<Instant>,
    ) -> Result<()> {
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(Error::new(ErrorKind::Cancelled));
        }
        if deadline.is_some_and(|d| d <= Instant::now()) {
            return Err(Error::new(ErrorKind::DeadlineExceeded));
        }
        if self.would_exhaust(*failed_attempts) {
            return Err(Error::new(ErrorKind::ContentionExhausted));
        }
        metrics::write_retried(operation);
        trace::write_retrying(operation, failed_attempts.saturating_add(1));
        self.wait_controlled(*failed_attempts, cancel, deadline)
            .await?;
        *failed_attempts += 1;
        Ok(())
    }
}

/// Result of [`reserve_index`], distinguishing a brand-new empty index
/// committed by this call from an idempotent reopen or recovery.
pub(crate) struct CreateOutcome {
    pub(crate) manifest: IndexManifest,
    pub(crate) freshly_created: bool,
}

/// Atomically allocates identity, reserves the name, and writes lifecycle metadata.
///
/// `IndexLifecycle::Building` creates a hidden Bulk Build reservation; `Active`
/// creates a normal serving index. A definite transaction abort restarts the
/// complete attempt from a fresh snapshot. A commit of unknown outcome is never
/// retried blindly: recovery reads the Index Name once from a fresh snapshot and
/// either returns the matching index, reports a conflicting or Building state,
/// or returns `CommitOutcomeUnknown` without reserving another ID.
pub(crate) async fn reserve_index<B: Backend>(
    context: &mut OperationContext<B>,
    name: IndexName,
    config: IndexConfig,
    lifecycle: IndexLifecycle,
    retry: RetryPolicy,
) -> Result<CreateOutcome> {
    let is_building = lifecycle == IndexLifecycle::Building;
    let mut failed_attempts = 0_u32;
    loop {
        context.checkpoint()?;
        let backend = context.backend();
        let attempted = async {
            let hard_limits = backend.hard_limits();
            let budget = backend.admission_budget();
            let raw = backend.begin_write().await?;
            let mut txn = WriteLogicalTxn::bootstrap(raw, hard_limits, budget);

            let allocator = match txn
                .get_raw_for_update(Bytes::from(keys::index_id_allocator_key()))
                .await?
            {
                None => IndexIdAllocator::new(0),
                Some(raw) => IndexIdAllocator::decode(raw)?,
            };
            let name_key = Bytes::from(keys::name_directory_key(&name));
            let existing = txn.get_raw_for_update(name_key.clone()).await?;
            if let Some(existing) = existing {
                let entry = IndexNameEntry::decode(existing)?;
                let manifest = read_manifest_for_update(&mut txn, entry.logical_index_id()).await?;
                if is_building {
                    let stored = txn
                        .get_raw_for_update(Bytes::from(keys::build_state_key(
                            entry.logical_index_id(),
                        )))
                        .await?;
                    txn.rollback().await;
                    return classify_build(manifest, &config, stored).map(|manifest| {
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
                lifecycle,
                logical_index_id,
                config.clone(),
                derive_rotation_seed(logical_index_id),
            )?;

            let mut mutations = txn.mutations();
            mutations.put_bytes(name_key, IndexNameEntry::new(logical_index_id).encode())?;
            mutations.put_bytes(
                keys::index_id_allocator_key(),
                IndexIdAllocator::new(next_high_water).encode(),
            )?;
            mutations.put_bytes(keys::manifest_key(logical_index_id), manifest.encode()?)?;
            if is_building {
                mutations.put_bytes(
                    keys::build_state_key(logical_index_id),
                    BuildState::reserved().encode()?,
                )?;
            } else {
                mutations.put_bytes(
                    keys::key_allocator_key(logical_index_id),
                    KeyAllocator::INITIAL.encode(),
                )?;
            }
            txn.apply_final(mutations).await?;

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
                    &context.options,
                    retry,
                    &name,
                    &config,
                    is_building.then_some(id),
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
            .wait_or_exhaust_options(
                if is_building {
                    Operation::StartBulkBuild
                } else {
                    Operation::CreateIndex
                },
                &mut failed_attempts,
                &context.options,
            )
            .await?;
    }
}

/// A reservation is complete, or its uncertain commit needs identity-bound recovery.
enum ReservationAttempt {
    Complete(CreateOutcome),
    Recover(LogicalIndexId),
}

/// Reads the Manifest that `name` maps to; an absent name is `missing_kind`.
async fn read_named_manifest<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    name: &IndexName,
    missing_kind: ErrorKind,
) -> Result<IndexManifest> {
    let raw = txn
        .get_raw(Bytes::from(keys::name_directory_key(name)))
        .await?
        .ok_or_else(|| Error::new(missing_kind))?;
    let entry = IndexNameEntry::decode(raw)?;
    read_manifest(txn, entry.logical_index_id()).await
}

/// Resolves an uncertain reservation from a fresh snapshot. A matching Bulk
/// Build reservation must also carry the attempted ID, so name reuse cannot
/// retarget the job to another caller's reservation.
async fn recover_create<B: Backend>(
    backend: &B,
    options: &OperationOptions,
    retry: RetryPolicy,
    name: &IndexName,
    config: &IndexConfig,
    build_id: Option<LogicalIndexId>,
) -> Result<IndexManifest> {
    retry_read(options, retry, || async move {
        let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
        let manifest = read_named_manifest(&mut txn, name, ErrorKind::CommitOutcomeUnknown).await?;
        if let Some(attempted) = build_id {
            let found = manifest.logical_index_id();
            let stored = txn
                .get_raw(Bytes::from(keys::build_state_key(found)))
                .await?;
            let manifest = classify_build(manifest, config, stored)?;
            if found != attempted {
                return Err(Error::new(ErrorKind::CommitOutcomeUnknown));
            }
            return Ok(manifest);
        }
        classify_existing(manifest, config)
    })
    .await
}

/// Reopens only a matching `Building` reservation with the same immutable configuration.
fn classify_build(
    manifest: IndexManifest,
    config: &IndexConfig,
    stored: Option<Bytes>,
) -> Result<IndexManifest> {
    match manifest.lifecycle() {
        IndexLifecycle::Active => Err(Error::new(ErrorKind::IndexAlreadyExists)),
        IndexLifecycle::Building => {
            let raw = stored.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            let _ = BuildState::decode(raw)?;
            if manifest.config() == config {
                Ok(manifest)
            } else {
                Err(Error::new(ErrorKind::IndexAlreadyExists))
            }
        }
    }
}

fn classify_existing(manifest: IndexManifest, config: &IndexConfig) -> Result<IndexManifest> {
    match manifest.lifecycle() {
        IndexLifecycle::Building => Err(Error::new(ErrorKind::IndexBuilding)),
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
        let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
        let manifest = read_named_manifest(&mut txn, name, ErrorKind::IndexNotFound).await?;
        match manifest.lifecycle() {
            IndexLifecycle::Active => Ok(manifest),
            IndexLifecycle::Building => Err(Error::new(ErrorKind::IndexBuilding)),
        }
    })
    .await
}

/// Drops one Logical Index idempotently in a single atomic transaction.
///
/// The initially resolved Logical Index ID remains the target across retries
/// and recovery; removal or replacement of its name mapping completes the drop.
/// One write transaction atomically range-clears the complete index-owned
/// range (including its Manifest) and deletes the Index Name mapping. After a
/// commit of unknown outcome the next attempt starts from a fresh snapshot.
/// When `build_id` is `Some`, only that unpublished `Building` identity may be
/// removed (for `BulkBuildJob::abort`); an `Active` index fails with
/// `InvalidArgument`.
pub(crate) async fn drop_index_bound<B: Backend>(
    context: &mut OperationContext<B>,
    name: IndexName,
    retry: RetryPolicy,
    build_id: Option<LogicalIndexId>,
    operation: Operation,
) -> Result<Option<LogicalIndexId>> {
    let name_key = Bytes::from(keys::name_directory_key(&name));
    let mut failed_attempts = 0_u32;
    // Bind before the first commit attempt, including attempts that abort or
    // have unknown outcomes. Only build aborts also forbid an Active target.
    let mut target_id = build_id;

    loop {
        context.checkpoint()?;
        let backend = context.backend();
        let attempted = async {
            let hard_limits = backend.hard_limits();
            let budget = backend.admission_budget();

            let raw = backend.begin_write().await?;
            let mut txn = WriteLogicalTxn::bootstrap(raw, hard_limits, budget);
            let Some(existing) = txn.get_raw_for_update(name_key.clone()).await? else {
                txn.rollback().await;
                return Ok(DropAttempt::Complete);
            };
            let entry = IndexNameEntry::decode(existing)?;
            let id = *target_id.get_or_insert(entry.logical_index_id());
            if id != entry.logical_index_id() {
                txn.rollback().await;
                return Ok(DropAttempt::Complete);
            }
            let manifest = read_manifest_for_update(&mut txn, id).await?;
            if build_id.is_some() && manifest.lifecycle() == IndexLifecycle::Active {
                return Err(Error::invalid_argument());
            }
            let mut txn = txn.rebind_for_drop(&manifest);
            txn.clear_range(&keys::index_range(id)).await?;
            txn.delete_bytes(name_key.clone()).await?;
            match context.commit(move |start| txn.commit_with(start)).await {
                Ok(()) => Ok(DropAttempt::Complete),
                Err(error) if error.kind() == ErrorKind::CommitOutcomeUnknown => {
                    Ok(DropAttempt::Recover(id))
                }
                Err(error) => Err(error),
            }
        }
        .await;
        match attempted {
            Ok(DropAttempt::Complete) => return Ok(target_id),
            Err(error) if error.kind() == ErrorKind::RetryableAbort => {
                retry
                    .wait_or_exhaust_options(operation, &mut failed_attempts, &context.options)
                    .await?;
            }
            Ok(DropAttempt::Recover(id)) => {
                if retry.would_exhaust(failed_attempts) {
                    recover_drop_after_unknown(
                        backend.as_ref(),
                        &context.options,
                        retry,
                        &name_key,
                        id,
                    )
                    .await?;
                    return Ok(Some(id));
                }
                retry
                    .wait_or_exhaust_options(operation, &mut failed_attempts, &context.options)
                    .await?;
            }
            Err(error) => return Err(error),
        }
    }
}

/// Result of one drop attempt, retaining the target for uncertain-commit recovery.
enum DropAttempt {
    Complete,
    Recover(LogicalIndexId),
}

/// Resolves an unknown drop outcome against its original Logical Index ID.
/// A missing or replaced name proves completion because IDs are never reused.
async fn recover_drop_after_unknown<B: Backend>(
    backend: &B,
    options: &OperationOptions,
    retry: RetryPolicy,
    name_key: &Bytes,
    target_id: LogicalIndexId,
) -> Result<()> {
    retry_read(options, retry, || async move {
        let raw = backend.begin_read().await?;
        let mut txn = ReadLogicalTxn::bootstrap(raw);
        let Some(existing) = txn.get_raw(name_key.clone()).await? else {
            return Ok(());
        };
        let entry = IndexNameEntry::decode(existing)?;
        if target_id != entry.logical_index_id() {
            return Ok(());
        }
        let _ = read_manifest(&mut txn, entry.logical_index_id()).await?;
        Err(Error::new(ErrorKind::CommitOutcomeUnknown))
    })
    .await
}

async fn read_manifest<T: crate::storage::backend::ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    logical_index_id: LogicalIndexId,
) -> Result<IndexManifest> {
    let raw = txn
        .get_raw(Bytes::from(keys::manifest_key(logical_index_id)))
        .await?
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    IndexManifest::decode_for_id(logical_index_id, raw)
}

async fn read_manifest_for_update<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    logical_index_id: LogicalIndexId,
) -> Result<IndexManifest> {
    let raw = txn
        .get_raw_for_update(Bytes::from(keys::manifest_key(logical_index_id)))
        .await?
        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    IndexManifest::decode_for_id(logical_index_id, raw)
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

/// Reopens durable `Building` identity without source I/O.
pub(crate) async fn open_build<B: Backend>(
    backend: &B,
    options: &OperationOptions,
    name: &IndexName,
    retry: RetryPolicy,
) -> Result<IndexManifest> {
    retry_read(options, retry, || async move {
        let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
        let manifest = read_named_manifest(&mut txn, name, ErrorKind::IndexNotFound).await?;
        match manifest.lifecycle() {
            IndexLifecycle::Active => return Err(Error::invalid_argument()),
            IndexLifecycle::Building => {}
        }
        let raw = txn
            .get_raw(Bytes::from(keys::build_state_key(
                manifest.logical_index_id(),
            )))
            .await?
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let _ = BuildState::decode(raw)?;
        Ok(manifest)
    })
    .await
}

/// Reads only the original identity; a reused name cannot retarget a job.
pub(crate) async fn build_status<B: Backend>(
    backend: &B,
    options: &OperationOptions,
    expected: &IndexManifest,
    retry: RetryPolicy,
) -> Result<crate::api::BulkBuildStatus> {
    use crate::api::BulkBuildStatus;
    retry_read(options, retry, || async move {
        let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
        let id = expected.logical_index_id();
        let Some(raw) = txn.get_raw(Bytes::from(keys::manifest_key(id))).await? else {
            return Ok(BulkBuildStatus::Aborted);
        };
        let manifest = IndexManifest::decode_for_id(id, raw)?;
        if !manifest.has_same_immutable_identity(expected) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        match manifest.lifecycle() {
            IndexLifecycle::Active => return Ok(BulkBuildStatus::Published),
            IndexLifecycle::Building => {}
        }
        let raw = txn
            .get_raw(Bytes::from(keys::build_state_key(id)))
            .await?
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let _ = BuildState::decode(raw)?;
        Ok(BulkBuildStatus::Building)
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

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wait_or_exhaust_options_aborts_long_backoff_on_deadline() {
        let retry = policy(4, Duration::from_secs(60), Duration::from_secs(60));
        let options =
            OperationOptions::default().with_deadline(Instant::now() + Duration::from_millis(20));
        let mut failed_attempts = 0_u32;
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            retry.wait_or_exhaust_options(Operation::DropIndex, &mut failed_attempts, &options),
        )
        .await
        .expect("deadline wait exits promptly");
        assert_eq!(result.unwrap_err().kind(), ErrorKind::DeadlineExceeded);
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
