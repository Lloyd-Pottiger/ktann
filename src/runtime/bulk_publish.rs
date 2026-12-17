//! Receipt-verified atomic `Building -> Active` publication of a Bulk Build.
//!
//! Publication trusts the transactional durability of the serving KVs the claimed
//! `map_epoch` committed, exactly like online mutations. It verifies the `map_epoch`'s
//! complete Unit Receipt set in memory, then one transaction re-checks `map_epoch` and
//! Shard Map, range-protects and scans `0x09` `UnitAttempt` keys to verify exact
//! `0..units` attempt agreement (preventing publication across a concurrent unit retry or
//! slice clear), deletes `BuildState`, range-clears `UnitAttempt`, initializes
//! `KeyAllocator`, and flips the Index Manifest to `Active`. Offline
//! [`Index::verify`](crate::api::Index::verify) audits persistent invariants on demand.

use std::cmp::Ordering;
use std::sync::Arc;

use crate::api::{Error, ErrorKind, Result};
use crate::bulk::UnitReceipt;
use crate::bulk::receipt::{ReceiptBinding, ReceiptTotals, verify_receipts};
use crate::observe::labels::Operation;
use crate::storage::backend::{Backend, ReadTxn, ScanLimits};
use crate::storage::keys::LogicalKey;
use crate::storage::values::{
    BuildRequest, IndexLifecycle, IndexManifest, KeyAllocator, PersistentValue,
};
use crate::storage::{LogicalRange, ReadLogicalTxn};

use super::bulk_worker::{
    self, BuildView, BulkContext, UnknownCommit, corrupt, retry_ctx_write, retry_read,
};

/// Bounded scan page for the `0x09` `UnitAttempt` verification sweep inside publication.
const UNIT_ATTEMPT_SCAN_LIMITS: ScanLimits = ScanLimits {
    item_limit: 4_096,
    byte_limit: 4 << 20,
};

/// Verifies `receipts` against the active `map_epoch` and atomically publishes the index,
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
    if state.epoch == 0 {
        return Err(Error::new(ErrorKind::BulkBuildBusy));
    }
    let binding = ReceiptBinding {
        map_epoch: state.map_epoch,
        shard_map: state.shard_map,
        units: state.units,
        items: request.expected_items(),
        tree_key_types: index.tree_key_types(),
    };
    let (totals, expected_attempts) = bulk
        .blocking(move || verify_receipts(binding, receipts))
        .await?;

    let id = index.logical_index_id();
    let backend = bulk.backend();
    let active = index.clone().with_lifecycle(IndexLifecycle::Active);
    let attempts_range = LogicalRange::unit_attempts(index);
    let (index_ref, active_ref, attempts_range_ref, expected_ref) = (
        index,
        &active,
        &attempts_range,
        expected_attempts.as_slice(),
    );
    let budget = backend.admission_budget();
    let published = retry_ctx_write(
        bulk,
        backend.as_ref(),
        index,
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
            if current.map_epoch != binding.map_epoch
                || current.shard_map != binding.shard_map
                || current.units != binding.units
            {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
            // Protect the entire `0x09` `UnitAttempt` family so any concurrent attempt
            // bump (which clears that unit's slice) aborts publication via write-skew
            // detection instead of activating half-cleared serving data.
            txn.protect_range(attempts_range_ref)?;
            let mut expected_unit = 0_u32;
            let mut cursor = None;
            loop {
                let page = txn
                    .scan(
                        attempts_range_ref,
                        cursor.as_ref(),
                        UNIT_ATTEMPT_SCAN_LIMITS,
                    )
                    .await?;
                for item in page.items() {
                    let (
                        LogicalKey::UnitAttempt { unit, .. },
                        PersistentValue::UnitAttempt(actual),
                    ) = (item.key(), item.value())
                    else {
                        return Err(corrupt());
                    };
                    if *unit >= binding.units || *unit < expected_unit {
                        return Err(corrupt());
                    }
                    if *unit > expected_unit {
                        return Err(Error::invalid_argument());
                    }
                    match actual.get().cmp(&expected_ref[*unit as usize]) {
                        Ordering::Equal => {}
                        Ordering::Greater => {
                            return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                        }
                        Ordering::Less => return Err(Error::invalid_argument()),
                    }
                    expected_unit = expected_unit.checked_add(1).ok_or_else(corrupt)?;
                }
                match page.into_next_cursor() {
                    Some(next) => cursor = Some(next),
                    None => break,
                }
            }
            if expected_unit != binding.units {
                return Err(Error::invalid_argument());
            }

            txn.delete(LogicalKey::BuildState(id)).await?;
            txn.clear_range(attempts_range_ref).await?;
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
