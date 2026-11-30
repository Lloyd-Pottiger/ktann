//! Parallel slice validation of frozen backend bytes and atomic `Active` publication.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;

use crate::api::{BulkLoadOptions, Error, ErrorKind, Result};
use crate::bulk::LtHash;
use crate::observe::labels::Operation;
use crate::storage::backend::{Backend, ReadTxn, ScanLimits};
use crate::storage::keys::{self, LogicalKey};
use crate::storage::values::{
    BuildDescriptor, BuildPhase, BuildProgress, BuildWorkspace, IndexLifecycle, IndexManifest,
    PersistentValue, ValueCodec,
};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn, WriteLogicalTxn};

use super::{
    OperationContext,
    bulk_worker::{
        self, CommitStep,
        bulk_pipeline::{StageEnv, StageFence, UnitOutput, drive_stage, fence_validation},
        corrupt, effective_budget, retry_ctx_write, retry_read, validate_split_keys_in_index,
    },
    lifecycle::RetryPolicy,
};

pub(crate) const STAGE_VALIDATE: u8 = 40;
const READ_SNAPSHOT_ROTATE_INTERVAL: Duration = Duration::from_secs(2);

pub(crate) async fn publish<B: Backend>(
    context: &mut OperationContext<B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    retry: RetryPolicy,
) -> Result<IndexManifest> {
    let result = publish_inner(context, index.clone(), descriptor, retry).await;
    if result.is_err()
        && let Ok(Some(active)) = already_active_retry(context, &index, retry).await
    {
        return Ok(active);
    }
    result
}

async fn publish_inner<B: Backend>(
    context: &mut OperationContext<B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    retry: RetryPolicy,
) -> Result<IndexManifest> {
    context.checkpoint()?;
    let id = index.logical_index_id();
    let backend = context.backend();
    let initial = retry_read(&context.options, Operation::PublishBulkBuild, retry, || {
        let backend = Arc::clone(&backend);
        let expected = &index;
        async move {
            let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
            if let Some(active) = read_active(&mut txn, expected).await? {
                return Ok((Some(active), None, None));
            }
            let progress = match txn.get(LogicalKey::BuildProgress(id)).await? {
                Some(PersistentValue::BuildProgress(p)) => p,
                None => return Err(Error::new(ErrorKind::BulkBuildBusy)),
                _ => return Err(corrupt()),
            };
            let ws = match txn.get(LogicalKey::BuildWorkspace(id)).await? {
                Some(PersistentValue::BuildWorkspace(w)) => Some(w),
                None => None,
                _ => return Err(corrupt()),
            };
            Ok((None, Some(progress), ws))
        }
    })
    .await?;

    let (initial_progress, ws_opt) = match initial {
        (Some(active), _, _) => return Ok(active),
        (None, Some(progress), ws) => (progress, ws),
        (None, None, _) => return Err(corrupt()),
    };
    if let Some(kind) = initial_progress.failure {
        return Err(Error::new(kind));
    }
    let initial_epoch = initial_progress.epoch;

    let result = async {
        let progress = begin_validation(context, &index, &descriptor, initial_epoch, retry).await?;
        validate_all_slices(context, &index, ws_opt.as_ref(), &progress, retry).await?;
        activate(
            context,
            &index,
            &descriptor,
            ws_opt.as_ref(),
            &progress,
            retry,
        )
        .await
    }
    .await;
    if let Err(e) = &result {
        bulk_worker::record_failure(context, &index, initial_epoch, None, e.kind(), retry).await?;
    }
    result
}

/// Recognizes publication for the handle's immutable identity across transient read aborts.
pub(super) async fn already_active_retry<B: Backend>(
    context: &OperationContext<B>,
    expected: &IndexManifest,
    retry: RetryPolicy,
) -> Result<Option<IndexManifest>> {
    let backend = context.backend();
    retry_read(&context.options, Operation::PublishBulkBuild, retry, || {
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
                IndexLifecycle::Active => Ok(Some(m)),
                IndexLifecycle::Building => Ok(None),
                IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
            }
        }
        None => Err(Error::new(ErrorKind::IndexNotFound)),
        _ => Err(corrupt()),
    }
}

/// Atomically clears `BuildProgress.writer_token` and flips `BuildProgress` to `Validating`.
async fn begin_validation<B: Backend>(
    context: &mut OperationContext<B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    initial_epoch: u64,
    retry: RetryPolicy,
) -> Result<BuildProgress> {
    let id = index.logical_index_id();
    let backend = context.backend();
    let budget = backend.admission_budget();

    retry_ctx_write(
        context,
        backend.as_ref(),
        budget,
        Operation::PublishBulkBuild,
        retry,
        |mut txn| async move {
            bulk_worker::building_in_flight(&mut txn, index).await?;
            match txn.get(LogicalKey::BuildDescriptor(id)).await? {
                Some(PersistentValue::BuildDescriptor(d)) if d == *descriptor => {}
                _ => return Err(corrupt()),
            }
            let progress = match txn.get_for_update(LogicalKey::BuildProgress(id)).await? {
                None => return Err(Error::new(ErrorKind::BulkBuildBusy)),
                Some(PersistentValue::BuildProgress(p)) => p,
                _ => return Err(corrupt()),
            };
            if let Some(kind) = progress.failure {
                return Err(Error::new(kind));
            }
            validate_split_keys_in_index(id, &progress.validation_split_keys)?;
            if progress.total_records != descriptor.input().items() {
                return Err(corrupt());
            }
            if progress.epoch != initial_epoch {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
            match progress.phase {
                BuildPhase::Preparing | BuildPhase::Loading => {
                    return Err(Error::new(ErrorKind::BulkBuildBusy));
                }
                BuildPhase::Validating => {
                    if progress.writer_token != [0; 32] {
                        return Err(corrupt());
                    }
                    txn.rollback().await;
                    return Ok((None, progress));
                }
                BuildPhase::Loaded => {}
            }

            let next = BuildProgress {
                phase: BuildPhase::Validating,
                writer_token: [0; 32],
                ..progress
            };
            txn.put(
                LogicalKey::BuildProgress(id),
                PersistentValue::BuildProgress(next.clone()),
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
    let full = keys::index_range(id);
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
    context: &mut OperationContext<B>,
    index: &IndexManifest,
    ws_opt: Option<&BuildWorkspace>,
    progress: &BuildProgress,
    retry: RetryPolicy,
) -> Result<()> {
    let slices = progress.validation_slices();
    let (distributed_workers, parallelism, unit_lease, load) = match ws_opt {
        Some(ws) => (
            ws.options.distributed_workers,
            ws.options.parallelism,
            ws.options.unit_lease,
            ws.options.load,
        ),
        None => (
            1,
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .clamp(1, 16),
            Duration::from_secs(30),
            BulkLoadOptions::default(),
        ),
    };
    let budget = effective_budget(context.backend().admission_budget(), load)?;
    let concurrency = parallelism.clamp(1, 16).min(slices as usize);
    let split_keys = Arc::new(progress.validation_split_keys.clone());

    let env = StageEnv {
        backend: context.backend(),
        control: context.options.clone(),
        distributed_workers,
        writer_lanes: 1,
        commit_sem: Arc::new(tokio::sync::Semaphore::new(1)),
        admission: context.cpu_keep_alive(),
        manifest: index.clone(),
        fence: StageFence::Validate {
            epoch: progress.epoch,
        },
        unit_lease,
        budget,
        retry,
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

/// Scans `[slice_start, slice_end)` across short-lived frozen snapshots via `scan_raw_validated`,
/// dropping each `ReadLogicalTxn` before CPU decoding/hashing so blocking adapter pools are never
/// pinned across CPU work, and decoding every key/value in `index_range` fail-closed.
async fn scan_validation_slice<B: Backend>(
    env: &StageEnv<B>,
    split_keys: &[Bytes],
    slice: u32,
) -> Result<UnitOutput> {
    let range = slice_logical_range(&env.manifest, split_keys, slice)?;
    let epoch = env.fence.epoch();
    let page_items = env.budget.max_mutations.max(1);
    let page_bytes = env.budget.max_mutation_bytes.max(1);
    let batch_byte_cap = page_bytes.clamp(256 * 1024, 4 * 1024 * 1024);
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
            let mut pages_read = 0_usize;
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
                    pages_read += 1;
                    if nc.is_none()
                        || pages_read >= 8
                        || gathered_bytes >= batch_byte_cap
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
                    let codec = ValueCodec::for_index(&manifest_c);
                    let mut count = 0_u64;
                    let mut lt = LtHash::ZERO;
                    for (i, (k, v)) in raw_items.into_iter().enumerate() {
                        if i.is_multiple_of(256) {
                            super::check_control(&ctrl)?;
                        }
                        let lk = keys::decode_key(&types[..tcount], &k)?;
                        if lk.index() != Some(manifest_c.logical_index_id()) {
                            return Err(corrupt());
                        }
                        codec.decode(&lk, v.clone())?;
                        match lk {
                            LogicalKey::Manifest(_)
                            | LogicalKey::BuildDescriptor(_)
                            | LogicalKey::BuildProgress(_)
                            | LogicalKey::BuildUnit { .. } => {}
                            LogicalKey::DrainHeader { .. } | LogicalKey::DrainSynopsis { .. } => {
                                return Err(corrupt());
                            }
                            _ => {
                                count = count.checked_add(1).ok_or_else(corrupt)?;
                                lt.add_assign(LtHash::from_kv(&k, &v));
                            }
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
/// snapshot that `Manifest` and `BuildProgress` remain frozen in
/// `(Building, Validating, expected_epoch)` with writers revoked.
async fn open_frozen_validation_snapshot<'a, B: Backend>(
    backend: &'a B,
    expected_manifest: &'a IndexManifest,
    expected_epoch: u64,
) -> Result<ReadLogicalTxn<'a, B::ReadTxn<'a>>> {
    let id = expected_manifest.logical_index_id();
    let mut boot = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
    let fetched = boot
        .batch_get(vec![
            LogicalKey::Manifest(id),
            LogicalKey::BuildProgress(id),
        ])
        .await?;
    if fetched.len() != 2 {
        return Err(Error::new(ErrorKind::Backend));
    }
    bulk_worker::check_manifest_building_in_flight(fetched[0].as_ref(), expected_manifest)?;
    match &fetched[1] {
        Some(PersistentValue::BuildProgress(p)) => {
            if let Some(kind) = p.failure {
                return Err(Error::new(kind));
            }
            if p.phase != BuildPhase::Validating
                || p.epoch != expected_epoch
                || p.writer_token != [0; 32]
            {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
        }
        None => return Err(Error::new(ErrorKind::BulkBuildSuperseded)),
        _ => return Err(corrupt()),
    }
    Ok(ReadLogicalTxn::for_index(
        boot.into_raw(),
        expected_manifest,
    ))
}

/// Verifies the complete slice inventory sum against `BuildProgress` and `BuildDescriptor`,
/// reclaims transient build metadata (`BuildDescriptor`, `BuildProgress`, and `BuildUnit`s when
/// atomic clear or inline deletion fits), and atomically activates the `IndexManifest`.
async fn activate<B: Backend>(
    context: &mut OperationContext<B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    ws_opt: Option<&BuildWorkspace>,
    progress: &BuildProgress,
    retry: RetryPolicy,
) -> Result<IndexManifest> {
    let active = index.clone().with_lifecycle(IndexLifecycle::Active);
    let id = index.logical_index_id();
    let slices = progress.validation_slices();
    let single_worker = ws_opt.is_none_or(|w| w.options.distributed_workers == 1);
    let unit_range = LogicalRange::build_units(id, STAGE_VALIDATE);
    let mut attempts = 0;

    loop {
        let step = {
            context.checkpoint()?;
            let backend = context.backend();
            let prepared = async {
                let mut txn = WriteLogicalTxn::bootstrap(
                    backend.begin_write().await?,
                    backend.hard_limits(),
                    backend.admission_budget(),
                );

                let warm = vec![LogicalKey::Manifest(id), LogicalKey::BuildProgress(id)];
                txn.warm_for_update(warm).await?;

                let current = bulk_worker::manifest(&mut txn, index).await?;
                if current.lifecycle() == IndexLifecycle::Active {
                    txn.rollback().await;
                    return Ok((None, current));
                }
                let cur_prog = fence_validation(&mut txn, index, progress.epoch).await?;
                match txn.get(LogicalKey::BuildDescriptor(id)).await? {
                    Some(PersistentValue::BuildDescriptor(d)) if d == *descriptor => {}
                    _ => return Err(corrupt()),
                }
                if cur_prog.total_records != descriptor.input().items()
                    || cur_prog.validation_slices() != slices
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
                            &unit_range,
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
                        if !u.complete || u.epoch != cur_prog.epoch {
                            return Err(Error::new(ErrorKind::BulkBuildBusy));
                        }
                        seen_slices += 1;
                        total_verified =
                            total_verified.checked_add(u.kv_count).ok_or_else(corrupt)?;
                        total_lt.add_assign(u.kv_lthash);
                    }
                    cursor = page.into_next_cursor();
                    if cursor.is_none() {
                        break;
                    }
                }
                if seen_slices != slices {
                    return Err(Error::new(ErrorKind::BulkBuildBusy));
                }
                if total_verified != cur_prog.total_entries
                    || total_lt != cur_prog.expected_kv_lthash
                {
                    return Err(corrupt());
                }

                txn.delete(LogicalKey::BuildDescriptor(id)).await?;
                txn.delete(LogicalKey::BuildProgress(id)).await?;
                txn.put(
                    LogicalKey::Manifest(id),
                    PersistentValue::IndexManifest(active.clone()),
                )
                .await?;
                if backend.capabilities().transactional_clear_range {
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
                Ok((Some(txn), active.clone()))
            }
            .await;
            context.commit_prepared(prepared).await
        };

        match step {
            CommitStep::Done(published) => return Ok(published),
            CommitStep::PrepareAbort => {
                retry
                    .wait_or_exhaust(Operation::PublishBulkBuild, &mut attempts)
                    .await?;
            }
            CommitStep::CommitFailed(e) if e.kind() == ErrorKind::CommitOutcomeUnknown => {
                if let Some(active_now) = already_active_retry(context, index, retry).await? {
                    return Ok(active_now);
                }
                if retry
                    .wait_or_exhaust(Operation::PublishBulkBuild, &mut attempts)
                    .await
                    .is_err()
                {
                    return Err(e);
                }
            }
            CommitStep::CommitFailed(e) if e.kind() == ErrorKind::RetryableAbort => {
                retry
                    .wait_or_exhaust(Operation::PublishBulkBuild, &mut attempts)
                    .await?;
            }
            CommitStep::CommitFailed(e) | CommitStep::Fatal(e) => return Err(e),
        }
    }
}
