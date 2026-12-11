//! Receipt-verified atomic `Building -> Active` publication of a Bulk Build.
//!
//! Publication trusts the transactional durability of the serving KVs the claimed epoch
//! committed, exactly like online mutations. It verifies the epoch's complete Unit Receipt
//! set in memory, then one transaction re-checks the epoch and Unit Plan, deletes
//! `BuildState`, and flips the Index Manifest to `Active`. Offline
//! [`Index::verify`](crate::api::Index::verify) audits persistent invariants on demand.

use std::sync::Arc;

use crate::api::{Error, ErrorKind, Result};
use crate::bulk::UnitReceipt;
use crate::bulk::receipt::{ReceiptBinding, ReceiptTotals, verify_receipts};
use crate::observe::labels::Operation;
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::{Backend, ReadTxn};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{BuildDescriptor, IndexLifecycle, IndexManifest, PersistentValue};

use super::bulk_worker::{self, BulkContext, UnknownCommit, corrupt, retry_ctx_write, retry_read};

/// Verifies `receipts` against the claimed epoch and atomically publishes the index,
/// returning the already-`Active` manifest (with zero totals) when another caller published
/// first. Verification failures are returned without being persisted.
pub(crate) async fn publish_receipts<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    descriptor: &BuildDescriptor,
    receipts: Vec<UnitReceipt>,
) -> Result<(IndexManifest, ReceiptTotals)> {
    bulk.checkpoint()?;
    let id = index.logical_index_id();
    let backend = bulk.backend();
    let snapshot = retry_read(bulk.options(), bulk.retry(), || {
        let backend = Arc::clone(&backend);
        async move {
            let mut txn = ReadLogicalTxn::bootstrap(backend.begin_read().await?);
            let fetched = txn
                .batch_get(vec![LogicalKey::Manifest(id), LogicalKey::BuildState(id)])
                .await?;
            Ok(fetched)
        }
    })
    .await?;
    let mut fetched = snapshot.into_iter();
    let (manifest, state) = (fetched.next().flatten(), fetched.next().flatten());
    match manifest {
        Some(PersistentValue::IndexManifest(m)) if m.has_same_immutable_identity(index) => {
            match m.lifecycle() {
                IndexLifecycle::Active => return Ok((*m, ReceiptTotals::default())),
                IndexLifecycle::Dropping => return Err(Error::new(ErrorKind::IndexDropping)),
                IndexLifecycle::Building => {}
            }
        }
        None => return Err(Error::new(ErrorKind::IndexNotFound)),
        _ => return Err(corrupt()),
    }
    let state = match state {
        Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor => *s,
        _ => return Err(corrupt()),
    };
    if let Some(kind) = state.failure {
        return Err(Error::new(kind));
    }
    if state.epoch == 0 {
        return Err(Error::new(ErrorKind::BulkBuildBusy));
    }
    let binding = ReceiptBinding {
        epoch: state.epoch,
        unit_plan: state.unit_plan,
        units: state.units,
        items: descriptor.input().items(),
    };
    let totals = bulk
        .blocking(move || verify_receipts(binding, receipts))
        .await?;

    let active = index.clone().with_lifecycle(IndexLifecycle::Active);
    let (index_ref, descriptor_ref, active_ref) = (index, descriptor, &active);
    let budget = backend.admission_budget();
    let published = retry_ctx_write(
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
            let current = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if s.descriptor == *descriptor_ref => *s,
                _ => return Err(corrupt()),
            };
            if let Some(kind) = current.failure {
                return Err(Error::new(kind));
            }
            if current.epoch != binding.epoch || current.unit_plan != binding.unit_plan {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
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
    .await?;
    Ok((published, totals))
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
