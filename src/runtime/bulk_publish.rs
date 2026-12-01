//! Parallel slice validation of frozen backend bytes and atomic `Active` publication.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;

use crate::api::{BulkWorkerOptions, Error, ErrorKind, Result};
use crate::bulk::LtHash;
use crate::observe::labels::Operation;
use crate::storage::backend::{Backend, ReadTxn, ScanLimits};
use crate::storage::keys::{self, LogicalKey};
use crate::storage::values::{
    BuildDescriptor, BuildPhase, BuildState, BuildUnit, BuildWorkspace, IndexLifecycle,
    IndexManifest, PersistentValue,
};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn};

use super::bulk_worker::{
    self, BulkContext, StageFence, UnknownCommit,
    bulk_pipeline::{StageEnv, UnitOutput, drive_stage},
    check_txn_fence, corrupt, effective_budget, open_fenced_read, retry_ctx_write, retry_read,
    validate_split_keys_in_index,
};
#[cfg(any(test, feature = "test-support"))]
use super::{OperationContext, lifecycle::RetryPolicy};

pub(crate) const STAGE_VALIDATE: u8 = 40;
const READ_SNAPSHOT_ROTATE_INTERVAL: Duration = Duration::from_secs(2);
const VALIDATION_BATCH_BYTES: usize = 4 * 1024 * 1024;

#[cfg(any(test, feature = "test-support"))]
pub(crate) async fn publish<B: Backend>(
    context: &mut OperationContext<B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    options: Option<&BulkWorkerOptions>,
    retry: RetryPolicy,
) -> Result<IndexManifest> {
    let mut bulk = BulkContext::new(context, retry);
    publish_with_bulk(&mut bulk, index, descriptor, options).await
}

pub(crate) async fn publish_with_bulk<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    options: Option<&BulkWorkerOptions>,
) -> Result<IndexManifest> {
    let result = publish_inner(bulk, index.clone(), descriptor, options).await;
    if result.is_err()
        && let Ok(Some(active)) = already_active_retry(bulk, &index).await
    {
        return Ok(active);
    }
    result
}

async fn publish_inner<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    options: Option<&BulkWorkerOptions>,
) -> Result<IndexManifest> {
    bulk.checkpoint()?;
    let id = index.logical_index_id();
    let backend = bulk.backend();
    let initial = retry_read(
        bulk.options(),
        Operation::PublishBulkBuild,
        bulk.retry(),
        || {
            let backend = Arc::clone(&backend);
            let expected = &index;
            let expected_desc = &descriptor;
            async move {
                let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
                if let Some(active) = read_active(&mut txn, expected).await? {
                    return Ok((Some(active), None, None));
                }
                let state = match txn.get(LogicalKey::BuildState(id)).await? {
                    Some(PersistentValue::BuildState(s)) if &s.descriptor == expected_desc => s,
                    _ => return Err(corrupt()),
                };
                if state.epoch == 0 {
                    return Err(Error::new(ErrorKind::BulkBuildBusy));
                }
                let ws = match txn.get(LogicalKey::BuildWorkspace(id)).await? {
                    Some(PersistentValue::BuildWorkspace(w)) => Some(w),
                    None => None,
                    _ => return Err(corrupt()),
                };
                Ok((None, Some(state), ws))
            }
        },
    )
    .await?;

    let (initial_state, ws_opt) = match initial {
        (Some(active), _, _) => return Ok(active),
        (None, Some(state), ws) => (state, ws),
        (None, None, _) => return Err(corrupt()),
    };
    if let Some(kind) = initial_state.failure {
        return Err(Error::new(kind));
    }
    let initial_epoch = initial_state.epoch;
    let wants_validation = options.is_some_and(|o| o.validate_before_activate)
        || initial_state.phase == BuildPhase::Validating;

    let result = async {
        if !wants_validation {
            match activate_direct(bulk, &index, &descriptor, initial_epoch).await? {
                DirectActivateOutcome::Activated(active) => return Ok(active),
                DirectActivateOutcome::EnteredValidating(state) => {
                    validate_all_slices(bulk, &index, options, ws_opt.as_ref(), &state).await?;
                    return activate(bulk, &index, &descriptor, options, ws_opt.as_ref(), &state)
                        .await;
                }
            }
        }
        let state = begin_validation(bulk, &index, &descriptor, initial_epoch).await?;
        validate_all_slices(bulk, &index, options, ws_opt.as_ref(), &state).await?;
        activate(bulk, &index, &descriptor, options, ws_opt.as_ref(), &state).await
    }
    .await;
    if let Err(e) = &result
        && e.kind() != ErrorKind::InvalidArgument
    {
        bulk_worker::record_failure(bulk, &index, initial_epoch, None, e.kind()).await?;
    }
    result
}

enum DirectActivateOutcome {
    Activated(IndexManifest),
    EnteredValidating(BuildState),
}

/// Atomically transitions a `Loaded` index directly to `Active` when opt-in
/// pre-activation validation is disabled, deleting `BuildState` and reclaiming
/// `BuildUnit`s when range-clear is supported. If a concurrent publisher already
/// froze the build into `Validating`, returns `EnteredValidating` so the caller
/// completes the frozen validation path cleanly.
async fn activate_direct<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    initial_epoch: u64,
) -> Result<DirectActivateOutcome> {
    let active = index.clone().with_lifecycle(IndexLifecycle::Active);
    let active_ref = &active;
    let id = index.logical_index_id();
    let backend = bulk.backend();
    let capabilities = backend.capabilities();
    let budget = backend.admission_budget();

    retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::PublishBulkBuild,
        UnknownCommit::Retry,
        |mut txn| async move {
            let warm = vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)];
            txn.warm_for_update(warm).await?;

            let current = bulk_worker::manifest(&mut txn, index).await?;
            match current.lifecycle() {
                IndexLifecycle::Active => {
                    txn.rollback().await;
                    return Ok((None, DirectActivateOutcome::Activated(current)));
                }
                IndexLifecycle::Dropping => return Err(Error::new(ErrorKind::IndexDropping)),
                IndexLifecycle::Building => {}
            }

            let cur_state = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor => s,
                _ => return Err(corrupt()),
            };
            if let Some(kind) = cur_state.failure {
                return Err(Error::new(kind));
            }
            if cur_state.epoch == 0 {
                return Err(Error::new(ErrorKind::BulkBuildBusy));
            }
            if cur_state.epoch != initial_epoch {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
            if cur_state.total_records != descriptor.input().items() {
                return Err(corrupt());
            }
            validate_split_keys_in_index(id, &cur_state.validation_split_keys)?;

            match cur_state.phase {
                BuildPhase::Preparing | BuildPhase::Loading => {
                    return Err(Error::new(ErrorKind::BulkBuildBusy));
                }
                BuildPhase::Validating => {
                    if cur_state.writer_token != [0; 32] {
                        return Err(corrupt());
                    }
                    txn.rollback().await;
                    return Ok((None, DirectActivateOutcome::EnteredValidating(cur_state)));
                }
                BuildPhase::Loaded => {}
            }

            txn.delete(LogicalKey::BuildState(id)).await?;
            txn.put(
                LogicalKey::Manifest(id),
                PersistentValue::IndexManifest(active_ref.clone()),
            )
            .await?;
            if capabilities.transactional_clear_range {
                match txn.clear_range(&LogicalRange::build_units_all(id)).await {
                    Ok(()) => {}
                    Err(e) if e.kind() == ErrorKind::LimitExceeded => {}
                    Err(e) => return Err(e),
                }
            }
            Ok((
                Some(txn),
                DirectActivateOutcome::Activated(active_ref.clone()),
            ))
        },
    )
    .await
}

/// Recognizes publication for the handle's immutable identity across transient read aborts.
pub(super) async fn already_active_retry<B: Backend>(
    bulk: &BulkContext<'_, B>,
    expected: &IndexManifest,
) -> Result<Option<IndexManifest>> {
    let backend = bulk.backend();
    retry_read(
        bulk.options(),
        Operation::PublishBulkBuild,
        bulk.retry(),
        || {
            let backend = Arc::clone(&backend);
            async move {
                let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
                read_active(&mut txn, expected).await
            }
        },
    )
    .await
}

async fn read_active<T: ReadTxn>(
    txn: &mut ReadLogicalTxn<'_, T>,
    expected: &IndexManifest,
) -> Result<Option<IndexManifest>> {
    match txn
        .get(LogicalKey::Manifest(expected.logical_index_id()))
        .await?
    {
        Some(PersistentValue::IndexManifest(m)) if m.has_same_immutable_identity(expected) => {
            match m.lifecycle() {
                IndexLifecycle::Active => Ok(Some(m)),
                IndexLifecycle::Building => Ok(None),
                IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
            }
        }
        None => Err(Error::new(ErrorKind::IndexNotFound)),
        _ => Err(corrupt()),
    }
}

/// Atomically clears `BuildState.writer_token` and flips `BuildState` to `Validating`.
async fn begin_validation<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    initial_epoch: u64,
) -> Result<BuildState> {
    let id = index.logical_index_id();
    let backend = bulk.backend();
    let budget = backend.admission_budget();

    retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::PublishBulkBuild,
        UnknownCommit::Retry,
        |mut txn| async move {
            bulk_worker::building_in_flight(&mut txn, index).await?;
            let state = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor => s,
                _ => return Err(corrupt()),
            };
            if let Some(kind) = state.failure {
                return Err(Error::new(kind));
            }
            if state.epoch == 0 {
                return Err(Error::new(ErrorKind::BulkBuildBusy));
            }
            validate_split_keys_in_index(id, &state.validation_split_keys)?;
            if state.total_records != descriptor.input().items() {
                return Err(corrupt());
            }
            if state.epoch != initial_epoch {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
            match state.phase {
                BuildPhase::Preparing | BuildPhase::Loading => {
                    return Err(Error::new(ErrorKind::BulkBuildBusy));
                }
                BuildPhase::Validating => {
                    if state.writer_token != [0; 32] {
                        return Err(corrupt());
                    }
                    txn.rollback().await;
                    return Ok((None, state));
                }
                BuildPhase::Loaded => {
                    if state.expected_kv_lthash.is_none() {
                        return Err(Error::invalid_argument());
                    }
                }
            }

            let next = BuildState {
                phase: BuildPhase::Validating,
                writer_token: [0; 32],
                ..state
            };
            txn.put(
                LogicalKey::BuildState(id),
                PersistentValue::BuildState(next.clone()),
            )
            .await?;
            Ok((Some(txn), next))
        },
    )
    .await
}

fn slice_logical_range(
    manifest: &IndexManifest,
    split_keys: &[Bytes],
    slice: u32,
) -> Result<LogicalRange> {
    let id = manifest.logical_index_id();
    validate_split_keys_in_index(id, split_keys)?;
    let full = keys::serving_data_range(id);
    let idx = slice as usize;
    if idx > split_keys.len() {
        return Err(corrupt());
    }
    let start = if idx == 0 {
        full.start().to_vec()
    } else {
        split_keys[idx - 1].to_vec()
    };
    let end = if idx < split_keys.len() {
        split_keys[idx].to_vec()
    } else {
        full.end().to_vec()
    };
    LogicalRange::validation_slice(manifest, start, end)
}

async fn validate_all_slices<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    options: Option<&BulkWorkerOptions>,
    ws_opt: Option<&BuildWorkspace>,
    state: &BuildState,
) -> Result<()> {
    let slices = state.validation_slices();
    let (distributed_workers, parallelism, unit_lease, max_mutations, max_bytes) = match options {
        Some(opts) => (
            opts.distributed_workers,
            opts.parallelism,
            opts.unit_lease,
            opts.max_txn_mutations,
            opts.max_txn_bytes,
        ),
        None => {
            let defaults = BulkWorkerOptions::new();
            (
                if ws_opt.is_some_and(|w| w.collaborative) {
                    2
                } else {
                    1
                },
                defaults.parallelism.clamp(1, 16),
                defaults.unit_lease,
                defaults.max_txn_mutations,
                defaults.max_txn_bytes,
            )
        }
    };
    let budget = effective_budget(bulk.backend().admission_budget(), max_mutations, max_bytes)?;
    let concurrency = parallelism.clamp(1, 16).min(slices as usize);
    let split_keys = Arc::new(state.validation_split_keys.clone());

    let env = StageEnv {
        backend: bulk.backend(),
        control: bulk.options().clone(),
        distributed_workers,
        writer_lanes: 1,
        commit_sem: Arc::new(tokio::sync::Semaphore::new(1)),
        admission: bulk.cpu_admission(),
        manifest: index.clone(),
        fence: StageFence::Validate { epoch: state.epoch },
        unit_lease,
        budget,
        retry: bulk.retry(),
    };

    drive_stage(&env, STAGE_VALIDATE, slices, concurrency, {
        let env = env.clone();
        move |slice, _lease| {
            let env_c = env.clone();
            let splits = Arc::clone(&split_keys);
            async move { scan_validation_slice(&env_c, &splits, slice).await }
        }
    })
    .await?;
    Ok(())
}

/// Scans `[slice_start, slice_end)` inside `serving_data_range(id)` across short-lived
/// frozen snapshots via `scan_raw_validated`, dropping each `ReadLogicalTxn` before CPU
/// key-validation and `LtHash` accumulation so blocking adapter pools are never pinned
/// across CPU work. Value decoding is omitted because `LtHash::from_kv` proves byte-exact
/// equality with the canonical encoded bytes emitted during `STAGE_EMIT_*`, while any
/// malformed or unexpected non-serving key fails closed with `Corruption`.
async fn scan_validation_slice<B: Backend>(
    env: &StageEnv<B>,
    split_keys: &[Bytes],
    slice: u32,
) -> Result<UnitOutput> {
    let range = slice_logical_range(&env.manifest, split_keys, slice)?;
    let epoch = env.fence.epoch();
    let page_items = env.budget.max_mutations.max(1);
    let page_bytes = env.budget.max_mutation_bytes.max(1);
    let mut cursor: Option<LogicalScanCursor> = None;
    let mut slice_count = 0_u64;
    let mut slice_lt = LtHash::ZERO;

    loop {
        super::check_control(&env.control)?;
        let mut page_attempts = 0;
        let (raw_items, next_cursor) = loop {
            super::check_control(&env.control)?;
            let opened = Instant::now();
            let mut active_rtxn =
                match open_frozen_validation_snapshot(env.backend.as_ref(), &env.manifest, epoch)
                    .await
                {
                    Ok(fresh) => fresh,
                    Err(e) if e.kind() == ErrorKind::RetryableAbort => {
                        env.retry
                            .wait_or_exhaust(Operation::PublishBulkBuild, &mut page_attempts)
                            .await?;
                        continue;
                    }
                    Err(e) => return Err(e),
                };

            let mut gathered = Vec::new();
            let mut gathered_bytes = 0_usize;
            let mut cur_cursor = cursor.clone();
            let scan_res: Result<Option<LogicalScanCursor>> = async {
                loop {
                    let (mut items, nc) = active_rtxn
                        .scan_raw_validated(
                            &range,
                            cur_cursor.as_ref(),
                            ScanLimits {
                                item_limit: page_items,
                                byte_limit: page_bytes,
                            },
                        )
                        .await?;
                    for (k, v) in &items {
                        gathered_bytes = gathered_bytes.saturating_add(k.len() + v.len());
                    }
                    gathered.append(&mut items);
                    if nc.is_none()
                        || gathered_bytes >= VALIDATION_BATCH_BYTES
                        || opened.elapsed() >= READ_SNAPSHOT_ROTATE_INTERVAL
                    {
                        return Ok(nc);
                    }
                    cur_cursor = nc;
                }
            }
            .await;
            drop(active_rtxn);

            match scan_res {
                Ok(nc) => break (gathered, nc),
                Err(e) if e.kind() == ErrorKind::RetryableAbort => {
                    env.retry
                        .wait_or_exhaust(Operation::PublishBulkBuild, &mut page_attempts)
                        .await?;
                }
                Err(e) => return Err(e),
            }
        };

        if !raw_items.is_empty() {
            let manifest_c = env.manifest.clone();
            let (c_delta, lt_delta) = env
                .spawn_cpu(move |ctrl| {
                    let (types, tcount) = manifest_c.tree_key_types();
                    let mut count = 0_u64;
                    let mut lt = LtHash::ZERO;
                    for (i, (k, v)) in raw_items.into_iter().enumerate() {
                        if i.is_multiple_of(256) {
                            super::check_control(ctrl)?;
                        }
                        let lk = keys::decode_key(&types[..tcount], &k)?;
                        if lk.index() != Some(manifest_c.logical_index_id()) {
                            return Err(corrupt());
                        }
                        match lk {
                            LogicalKey::Record { .. }
                            | LogicalKey::Location { .. }
                            | LogicalKey::Payload { .. }
                            | LogicalKey::TreeManifest { .. }
                            | LogicalKey::Header { .. }
                            | LogicalKey::Synopsis { .. }
                            | LogicalKey::State { .. }
                            | LogicalKey::Centroid { .. }
                            | LogicalKey::LeafEntry { .. }
                            | LogicalKey::ChildEntry { .. }
                            | LogicalKey::GraphDescriptor { .. }
                            | LogicalKey::GraphChunk { .. } => {
                                count = count.checked_add(1).ok_or_else(corrupt)?;
                                lt.add_assign(LtHash::from_kv(&k, &v));
                            }
                            _ => return Err(corrupt()),
                        }
                    }
                    Ok((count, lt))
                })
                .await?;
            slice_count = slice_count.checked_add(c_delta).ok_or_else(corrupt)?;
            slice_lt.add_assign(lt_delta);
        }

        match next_cursor {
            Some(nc) => cursor = Some(nc),
            None => break,
        }
    }
    Ok(UnitOutput {
        kv_count: slice_count,
        kv_lthash: slice_lt,
        ..UnitOutput::default()
    })
}

/// Opens a fresh `ReadLogicalTxn` bound to `expected_manifest` after verifying in the same
/// snapshot that `Manifest` and `BuildState` remain frozen in
/// `(Building, Validating, expected_epoch)` with writers revoked.
async fn open_frozen_validation_snapshot<'a, B: Backend>(
    backend: &'a B,
    expected_manifest: &'a IndexManifest,
    expected_epoch: u64,
) -> Result<ReadLogicalTxn<'a, B::ReadTxn<'a>>> {
    let boot = open_fenced_read(
        backend,
        expected_manifest,
        StageFence::Validate {
            epoch: expected_epoch,
        },
    )
    .await?;
    Ok(ReadLogicalTxn::for_index(
        boot.into_raw(),
        expected_manifest,
    ))
}

/// Verifies the complete slice inventory sum against `BuildState`, reclaims transient build
/// metadata (`BuildState` and `BuildUnit`s when atomic clear or inline deletion fits), and
/// atomically activates the `IndexManifest`.
async fn activate<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: Option<&BulkWorkerOptions>,
    ws_opt: Option<&BuildWorkspace>,
    state: &BuildState,
) -> Result<IndexManifest> {
    let active = index.clone().with_lifecycle(IndexLifecycle::Active);
    let id = index.logical_index_id();
    let slices = state.validation_slices();
    let single_worker = options.map_or_else(
        || !ws_opt.is_some_and(|w| w.collaborative),
        |o| o.distributed_workers == 1,
    );
    let unit_range = LogicalRange::build_units(id, STAGE_VALIDATE);
    let unit_range_ref = &unit_range;
    let active_ref = &active;
    let backend = bulk.backend();
    let capabilities = backend.capabilities();
    let budget = backend.admission_budget();

    retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::PublishBulkBuild,
        UnknownCommit::Retry,
        |mut txn| async move {
            let warm = vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)];
            txn.warm_for_update(warm).await?;

            let current = bulk_worker::manifest(&mut txn, index).await?;
            if current.lifecycle() == IndexLifecycle::Active {
                txn.rollback().await;
                return Ok((None, current));
            }
            let cur_state =
                check_txn_fence(&mut txn, index, StageFence::Validate { epoch: state.epoch })
                    .await?;
            if cur_state.descriptor != *descriptor
                || cur_state.total_records != descriptor.input().items()
                || cur_state.validation_slices() != slices
            {
                return Err(corrupt());
            }

            let mut cursor = None;
            let mut seen_slices = 0_u32;
            let mut total_verified = 0_u64;
            let mut total_lt = LtHash::ZERO;
            loop {
                let page = txn
                    .scan(
                        unit_range_ref,
                        cursor.as_ref(),
                        ScanLimits {
                            item_limit: 260,
                            byte_limit: 512 * 1024,
                        },
                    )
                    .await?;
                for item in page.items() {
                    let PersistentValue::BuildUnit(u) = item.value() else {
                        return Err(corrupt());
                    };
                    let BuildUnit::Complete {
                        epoch,
                        kv_count,
                        kv_lthash,
                        ..
                    } = *u
                    else {
                        return Err(Error::new(ErrorKind::BulkBuildBusy));
                    };
                    if epoch != cur_state.epoch {
                        return Err(Error::new(ErrorKind::BulkBuildBusy));
                    }
                    seen_slices += 1;
                    total_verified = total_verified.checked_add(kv_count).ok_or_else(corrupt)?;
                    total_lt.add_assign(kv_lthash);
                }
                cursor = page.into_next_cursor();
                if cursor.is_none() {
                    break;
                }
            }
            if seen_slices != slices {
                return Err(Error::new(ErrorKind::BulkBuildBusy));
            }
            let expected_kv_lthash = cur_state.expected_kv_lthash.ok_or_else(corrupt)?;
            if total_verified != cur_state.total_entries || total_lt != expected_kv_lthash {
                return Err(corrupt());
            }

            txn.delete(LogicalKey::BuildState(id)).await?;
            txn.put(
                LogicalKey::Manifest(id),
                PersistentValue::IndexManifest(active_ref.clone()),
            )
            .await?;
            if capabilities.transactional_clear_range {
                match txn.clear_range(&LogicalRange::build_units_all(id)).await {
                    Ok(()) => {}
                    Err(e) if e.kind() == ErrorKind::LimitExceeded => {}
                    Err(e) => return Err(e),
                }
            } else if single_worker {
                let mut unit_deletes = txn.mutations();
                let mut fits = true;
                for unit in 0..slices {
                    match unit_deletes.delete(LogicalKey::BuildUnit {
                        index: id,
                        stage: STAGE_VALIDATE,
                        unit,
                    }) {
                        Ok(()) => {}
                        Err(e) if e.kind() == ErrorKind::LimitExceeded => {
                            fits = false;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                if fits {
                    match txn.apply(unit_deletes).await {
                        Ok(()) => {}
                        Err(e) if e.kind() == ErrorKind::LimitExceeded => {}
                        Err(e) => return Err(e),
                    }
                }
            }
            Ok((Some(txn), active_ref.clone()))
        },
    )
    .await
}
