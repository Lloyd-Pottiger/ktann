//! Receipt-verified atomic `Building -> Active` publication of a Bulk Build.
//!
//! Publication trusts the transactional durability of the serving KVs the claimed epoch
//! committed, exactly like online mutations. It verifies the epoch's complete Unit Receipt
//! set in memory, then one transaction re-checks the epoch and Shard Map, deletes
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
use crate::storage::values::{
    BuildRequest, IndexLifecycle, IndexManifest, KeyAllocator, PersistentValue,
};

use super::bulk_worker::{
    self, BuildView, BulkContext, UnknownCommit, corrupt, retry_ctx_write, retry_read,
};

/// Verifies `receipts` against the claimed epoch and atomically publishes the index,
/// returning the already-`Active` manifest (with zero totals) when another caller published
/// first. Verification failures are returned without being persisted.
pub(crate) async fn publish_receipts<B: Backend>(
    bulk: &mut BulkContext<'_, B>,
    index: &IndexManifest,
    request: BuildRequest,
    receipts: Vec<UnitReceipt>,
) -> Result<(IndexManifest, ReceiptTotals)> {
    bulk.checkpoint()?;
    let state = match bulk_worker::read_build_view(bulk, index, request).await? {
        BuildView::Active(m) => return Ok((m, ReceiptTotals::default())),
        BuildView::Building(state) => state,
    };
    // An unclaimed epoch or a Shard Map not yet bound has units still to run.
    if state.epoch == 0 || state.shard_map == [0; 32] {
        return Err(Error::new(ErrorKind::BulkBuildBusy));
    }
    let binding = ReceiptBinding {
        epoch: state.epoch,
        plan: state.plan,
        shard_map: state.shard_map,
        units: state.units,
        items: request.expected_items(),
        zero_tree_key: index.config().tree_key_fields().is_empty(),
    };
    let totals = bulk
        .blocking(move || verify_receipts(binding, receipts))
        .await?;

    let id = index.logical_index_id();
    let backend = bulk.backend();
    let active = index.clone().with_lifecycle(IndexLifecycle::Active);
    let (index_ref, active_ref) = (index, &active);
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
                IndexLifecycle::Building => {}
            }
            let current = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) if s.request == request => *s,
                _ => return Err(corrupt()),
            };
            if current.epoch != binding.epoch || current.shard_map != binding.shard_map {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
            txn.delete(LogicalKey::BuildState(id)).await?;
            txn.put(
                LogicalKey::KeyAllocator(id),
                PersistentValue::KeyAllocator(KeyAllocator::new(totals.max_key_id.get())?),
            )
            .await?;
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
            }
        }
        None => Err(Error::new(ErrorKind::IndexNotFound)),
        _ => Err(corrupt()),
    }
}
