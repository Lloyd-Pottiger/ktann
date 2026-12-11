//! Atomic `Loaded -> Active` publication of a completed Bulk Build.
//!
//! Publication trusts the transactional durability of the serving KVs the claimed epoch
//! committed, exactly like online mutations: Bulk Build already proved exact record
//! inventory, leaf membership, and tree closure before sealing `Loaded`, and offline
//! [`Index::verify`](crate::api::Index::verify) audits persistent invariants on demand.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::api::{Error, ErrorKind, Result};
use crate::observe::labels::Operation;
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{Backend, ReadTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{
    BuildDescriptor, BuildPhase, IndexLifecycle, IndexManifest, PersistentValue,
};

use super::bulk_worker::{self, BulkContext, UnknownCommit, corrupt, retry_ctx_write, retry_read};
#[cfg(any(test, feature = "test-support"))]
use super::{OperationContext, lifecycle::RetryPolicy};

#[cfg(any(test, feature = "test-support"))]
pub(crate) async fn publish<B: Backend>(
    context: &mut OperationContext<B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
    retry: RetryPolicy,
) -> Result<IndexManifest> {
    let mut bulk = BulkContext::new(context, retry);
    publish_with_bulk(&mut bulk, index, descriptor).await
}

/// Atomically deletes a `Loaded` build's `BuildState` and flips its Index Manifest to
/// `Active`, returning the already-`Active` manifest when another caller published first.
pub(crate) async fn publish_with_bulk<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: IndexManifest,
    descriptor: BuildDescriptor,
) -> Result<IndexManifest> {
    bulk.checkpoint()?;
    let id = index.logical_index_id();
    let active = index.clone().with_lifecycle(IndexLifecycle::Active);
    let (index_ref, descriptor_ref, active_ref) = (&index, &descriptor, &active);
    let backend = bulk.backend();
    let budget = backend.admission_budget();
    // The epoch read by the last attempt (`0` = none), so a terminal failure is stamped on
    // that epoch only.
    let epoch = AtomicU64::new(0);
    let epoch_ref = &epoch;
    let result = retry_ctx_write(
        bulk,
        backend.as_ref(),
        budget,
        Operation::PublishBulkBuild,
        UnknownCommit::Retry,
        |mut txn| async move {
            txn.warm_for_update(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
                .await?;
            let current = bulk_worker::manifest(&mut txn, index_ref).await?;
            match current.lifecycle() {
                IndexLifecycle::Active => {
                    txn.rollback().await;
                    return Ok((None, current));
                }
                IndexLifecycle::Dropping => return Err(Error::new(ErrorKind::IndexDropping)),
                IndexLifecycle::Building => {}
            }
            let state = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor_ref => *s,
                _ => return Err(corrupt()),
            };
            if let Some(kind) = state.failure {
                return Err(Error::new(kind));
            }
            epoch_ref.store(state.epoch, Ordering::Relaxed);
            if state.phase != BuildPhase::Loaded {
                return Err(Error::new(ErrorKind::BulkBuildBusy));
            }
            if state.total_records != descriptor_ref.input().items() {
                return Err(corrupt());
            }
            txn.delete(LogicalKey::BuildState(id)).await?;
            txn.put(
                LogicalKey::Manifest(id),
                PersistentValue::IndexManifest(Box::new(active_ref.clone())),
            )
            .await?;
            Ok((Some(txn), active_ref.clone()))
        },
    )
    .await;
    let epoch = epoch.into_inner();
    if let Err(e) = &result
        && epoch > 0
    {
        bulk_worker::record_failure(bulk, &index, epoch, None, e.kind()).await?;
    }
    result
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
