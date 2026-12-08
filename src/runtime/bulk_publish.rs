//! Parallel slice validation of frozen backend bytes and atomic `Active` publication.
//!
//! Drives direct `Loaded -> Active` activation by default, or opt-in
//! `Validating` (`STAGE_VALIDATE`) collaborative scans over
//! `serving_data_range(id)` using short-lived rotating read snapshots (`4 MiB`
//! / `2 s`) to verify exact entry counts and cryptographic SHA-512
//! `LtHash::from_kv` digests before deleting `BuildState` and flipping the
//! `IndexManifest` atomically.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;

use crate::api::{BulkWorkerOptions, Error, ErrorKind, Result};
use crate::bulk::LtHash;
use crate::observe::labels::Operation;
use crate::storage::backend::{Backend, ReadTxn, ScanLimits, WriteTxn};
use crate::storage::keys::{self, LogicalKey};
use crate::storage::values::{
    BuildDescriptor, BuildPhase, BuildState, BuildUnit, BuildWorkspace, IndexLifecycle,
    IndexManifest, PersistentValue,
};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn, WriteLogicalTxn};

use super::bulk_worker::{
    self, BulkContext, StageFence, UnknownCommit,
    bulk_pipeline::{StageEnv, UnitOutput, drive_leased_stage, drive_recorded_local_stage},
    corrupt, effective_budget, open_fenced_read, retry_ctx_write, retry_read,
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
    let initial = retry_read(bulk.options(), bulk.retry(), || {
        let backend = Arc::clone(&backend);
        let expected = &index;
        let expected_desc = &descriptor;
        async move {
            let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
            if let Some(active) = read_active(&mut txn, expected).await? {
                return Ok((Some(active), None, None));
            }
            let state = match txn.get(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if &s.descriptor == expected_desc => *s,
                _ => return Err(corrupt()),
            };
            if state.epoch == 0 {
                return Err(Error::new(ErrorKind::BulkBuildBusy));
            }
            let ws = bulk_worker::expect_workspace(txn.get(LogicalKey::BuildWorkspace(id)).await?)?;
            Ok((None, Some(state), ws))
        }
    })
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
        let state = if !wants_validation {
            match activate_index(
                bulk,
                &index,
                &descriptor,
                options,
                ws_opt.as_ref(),
                initial_epoch,
                None,
            )
            .await?
            {
                ActivateOutcome::Activated(active) => return Ok(active),
                ActivateOutcome::EnteredValidating(state) => state,
            }
        } else {
            begin_validation(bulk, &index, &descriptor, initial_epoch).await?
        };
        let collaborative = options.map_or_else(
            || ws_opt.as_ref().is_some_and(|w| w.collaborative),
            |o| o.distributed_workers > 1,
        );
        validate_all_slices(bulk, &index, options, collaborative, &state).await?;
        match activate_index(
            bulk,
            &index,
            &descriptor,
            options,
            ws_opt.as_ref(),
            state.epoch,
            Some(state.validation_slices()),
        )
        .await?
        {
            ActivateOutcome::Activated(active) => Ok(active),
            ActivateOutcome::EnteredValidating(_) => Err(corrupt()),
        }
    }
    .await;
    if let Err(e) = &result
        && e.kind() != ErrorKind::InvalidArgument
    {
        bulk_worker::record_failure(bulk, &index, initial_epoch, None, e.kind()).await?;
    }
    result
}

enum ActivateOutcome {
    Activated(IndexManifest),
    EnteredValidating(BuildState),
}

async fn read_publishable_state<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    id: crate::api::LogicalIndexId,
    descriptor: &BuildDescriptor,
    expected_epoch: u64,
) -> Result<BuildState> {
    let state = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
        Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor => *s,
        _ => return Err(corrupt()),
    };
    if let Some(kind) = state.failure {
        return Err(Error::new(kind));
    }
    if state.epoch == 0 {
        return Err(Error::new(ErrorKind::BulkBuildBusy));
    }
    if state.epoch != expected_epoch {
        return Err(Error::new(ErrorKind::BulkBuildSuperseded));
    }
    if state.total_records != descriptor.input().items() {
        return Err(corrupt());
    }
    validate_split_keys_in_index(id, &state.validation_split_keys)?;
    Ok(state)
}

/// Atomically transitions a `Loaded` (direct) or `Validating` (`validated_slices = Some(n)`)
/// index to `Active`, deleting `BuildState` and reclaiming `BuildUnit`s where supported.
/// When `validated_slices` is `None` and a concurrent publisher already froze the build into
/// `Validating`, returns `EnteredValidating` so the caller finishes frozen validation.
async fn activate_index<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    options: Option<&BulkWorkerOptions>,
    ws_opt: Option<&BuildWorkspace>,
    expected_epoch: u64,
    validated_slices: Option<u32>,
) -> Result<ActivateOutcome> {
    let active = index.clone().with_lifecycle(IndexLifecycle::Active);
    let active_ref = &active;
    let id = index.logical_index_id();
    let single_worker = options.map_or_else(
        || !ws_opt.is_some_and(|w| w.collaborative),
        |o| o.distributed_workers == 1,
    );
    let unit_range = LogicalRange::build_units(id, STAGE_VALIDATE);
    let unit_range_ref = &unit_range;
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
            txn.warm_for_update(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
                .await?;
            let current = bulk_worker::manifest(&mut txn, index).await?;
            match current.lifecycle() {
                IndexLifecycle::Active => {
                    txn.rollback().await;
                    return Ok((None, ActivateOutcome::Activated(current)));
                }
                IndexLifecycle::Dropping => return Err(Error::new(ErrorKind::IndexDropping)),
                IndexLifecycle::Building => {}
            }

            let cur_state =
                read_publishable_state(&mut txn, id, descriptor, expected_epoch).await?;
            if let Some(slices) = validated_slices {
                if cur_state.phase != BuildPhase::Validating || cur_state.writer_token != [0; 32] {
                    return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                }
                if cur_state.validation_slices() != slices {
                    return Err(corrupt());
                }
                verify_validation_units(&mut txn, unit_range_ref, &cur_state, slices).await?;
            } else {
                match cur_state.phase {
                    BuildPhase::Preparing | BuildPhase::Loading => {
                        return Err(Error::new(ErrorKind::BulkBuildBusy));
                    }
                    BuildPhase::Validating => {
                        if cur_state.writer_token != [0; 32] {
                            return Err(corrupt());
                        }
                        txn.rollback().await;
                        return Ok((None, ActivateOutcome::EnteredValidating(cur_state)));
                    }
                    BuildPhase::Loaded => {}
                }
            }

            txn.delete(LogicalKey::BuildState(id)).await?;
            txn.put(
                LogicalKey::Manifest(id),
                PersistentValue::IndexManifest(Box::new(active_ref.clone())),
            )
            .await?;
            if capabilities.transactional_clear_range {
                ignore_limit(txn.clear_range(&LogicalRange::build_units_all(id)).await)?;
            } else if let Some(slices) = validated_slices
                && single_worker
            {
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
                    ignore_limit(txn.apply(unit_deletes).await)?;
                }
            }
            Ok((Some(txn), ActivateOutcome::Activated(active_ref.clone())))
        },
    )
    .await
}

fn ignore_limit(res: Result<()>) -> Result<()> {
    match res {
        Err(e) if e.kind() == ErrorKind::LimitExceeded => Ok(()),
        other => other,
    }
}

async fn verify_validation_units<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    unit_range: &LogicalRange,
    state: &BuildState,
    slices: u32,
) -> Result<()> {
    let mut cursor = None;
    let mut seen_slices = 0_u32;
    let mut total_verified = 0_u64;
    let mut total_lt = LtHash::ZERO;
    loop {
        let page = txn
            .scan(
                unit_range,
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
            } = u.as_ref()
            else {
                return Err(Error::new(ErrorKind::BulkBuildBusy));
            };
            if *epoch != state.epoch {
                return Err(Error::new(ErrorKind::BulkBuildBusy));
            }
            seen_slices += 1;
            total_verified = total_verified.checked_add(*kv_count).ok_or_else(corrupt)?;
            total_lt.add_assign(*kv_lthash);
        }
        cursor = page.into_next_cursor();
        if cursor.is_none() {
            break;
        }
    }
    if seen_slices != slices {
        return Err(Error::new(ErrorKind::BulkBuildBusy));
    }
    let expected_kv_lthash = state.expected_kv_lthash.ok_or_else(corrupt)?;
    if total_verified != state.total_entries || total_lt != expected_kv_lthash {
        return Err(corrupt());
    }
    Ok(())
}

/// Recognizes publication for the handle's immutable identity across transient read aborts.
pub(super) async fn already_active_retry<B: Backend>(
    bulk: &BulkContext<'_, B>,
    expected: &IndexManifest,
) -> Result<Option<IndexManifest>> {
    let backend = bulk.backend();
    retry_read(bulk.options(), bulk.retry(), || {
        let backend = Arc::clone(&backend);
        async move {
            let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
            read_active(&mut txn, expected).await
        }
    })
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
                IndexLifecycle::Active => Ok(Some(*m)),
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
            let state = read_publishable_state(&mut txn, id, descriptor, initial_epoch).await?;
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
                BuildPhase::Loaded if state.expected_kv_lthash.is_none() => {
                    return Err(Error::invalid_argument());
                }
                BuildPhase::Loaded => {}
            }

            let next = BuildState {
                phase: BuildPhase::Validating,
                writer_token: [0; 32],
                ..state
            };
            txn.put(
                LogicalKey::BuildState(id),
                PersistentValue::BuildState(Box::new(next.clone())),
            )
            .await?;
            Ok((Some(txn), next))
        },
    )
    .await
}

/// Returns validation slice `slice` bounded by `split_keys`, which `read_publishable_state`
/// has already checked to be strictly ascending inside the serving data range.
fn slice_logical_range(
    manifest: &IndexManifest,
    split_keys: &[Bytes],
    slice: u32,
) -> Result<LogicalRange> {
    let full = keys::serving_data_range(manifest.logical_index_id());
    let idx = slice as usize;
    if idx > split_keys.len() {
        return Err(corrupt());
    }
    let start = if idx == 0 {
        full.start()
    } else {
        split_keys[idx - 1].as_ref()
    };
    let end = if idx < split_keys.len() {
        split_keys[idx].as_ref()
    } else {
        full.end()
    };
    LogicalRange::validation_slice(manifest, start.to_vec(), end.to_vec())
}

async fn validate_all_slices<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    options: Option<&BulkWorkerOptions>,
    collaborative: bool,
    state: &BuildState,
) -> Result<()> {
    let slices = state.validation_slices();
    let defaults = BulkWorkerOptions::new();
    let opts = options.unwrap_or(&defaults);
    let budget = effective_budget(
        bulk.backend().admission_budget(),
        opts.max_txn_mutations,
        opts.max_txn_bytes,
    )?;
    let concurrency = opts.parallelism.clamp(1, 16).min(slices as usize);
    let split_keys = Arc::new(state.validation_split_keys.clone());

    let env = StageEnv {
        backend: bulk.backend(),
        control: bulk.options().clone(),
        writer_lanes: 1,
        commit_sem: Arc::new(tokio::sync::Semaphore::new(1)),
        admission: bulk.cpu_admission(),
        manifest: index.clone(),
        fence: StageFence::Validate { epoch: state.epoch },
        unit_lease: opts.unit_lease,
        budget,
        retry: bulk.retry(),
    };

    let scan_env = env.clone();
    let scan = move |slice| {
        let (env, splits) = (scan_env.clone(), Arc::clone(&split_keys));
        async move { scan_validation_slice(&env, &splits, slice).await }
    };
    if collaborative {
        drive_leased_stage(
            &env,
            STAGE_VALIDATE,
            slices,
            concurrency,
            move |slice, _| scan(slice),
        )
        .await?;
    } else {
        drive_recorded_local_stage(&env, STAGE_VALIDATE, slices, concurrency, scan).await?;
    }
    Ok(())
}

/// Scans `[slice_start, slice_end)` inside `serving_data_range(id)` across short-lived
/// frozen snapshots via `scan_raw_validated`, dropping each `ReadLogicalTxn` before CPU
/// key-validation and `LtHash` accumulation so blocking adapter pools are never pinned.
async fn scan_validation_slice<B: Backend>(
    env: &StageEnv<B>,
    split_keys: &[Bytes],
    slice: u32,
) -> Result<UnitOutput> {
    let range = slice_logical_range(&env.manifest, split_keys, slice)?;
    let fence = StageFence::Validate {
        epoch: env.fence.epoch(),
    };
    let page_limits = ScanLimits {
        item_limit: env.budget.max_mutations.max(1),
        byte_limit: env.budget.max_mutation_bytes.max(1),
    };
    let mut cursor: Option<LogicalScanCursor> = None;
    let mut slice_count = 0_u64;
    let mut slice_lt = LtHash::ZERO;

    loop {
        let start_cursor = cursor.as_ref();
        let (raw_items, next_cursor) = retry_read(&env.control, env.retry, || async {
            let opened = Instant::now();
            let boot = open_fenced_read(env.backend.as_ref(), &env.manifest, fence).await?;
            let mut active_rtxn = ReadLogicalTxn::for_index(boot.into_raw(), &env.manifest);
            let (mut gathered, mut gathered_bytes) = (Vec::new(), 0_usize);
            let mut cur_cursor = start_cursor.cloned();
            loop {
                let (mut items, nc) = active_rtxn
                    .scan_raw_validated(&range, cur_cursor.as_ref(), page_limits)
                    .await?;
                gathered_bytes = items.iter().fold(gathered_bytes, |acc, (k, v)| {
                    acc.saturating_add(k.len() + v.len())
                });
                gathered.append(&mut items);
                if nc.is_none()
                    || gathered_bytes >= VALIDATION_BATCH_BYTES
                    || opened.elapsed() >= READ_SNAPSHOT_ROTATE_INTERVAL
                {
                    return Ok((gathered, nc));
                }
                cur_cursor = nc;
            }
        })
        .await?;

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
                            LogicalKey::Synopsis { .. } if !manifest_c.has_synopsis() => {
                                return Err(corrupt());
                            }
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
