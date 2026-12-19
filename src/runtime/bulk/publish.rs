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

use crate::api::{Error, ErrorKind, Result};
use crate::bulk::UnitReceipt;
use crate::bulk::receipt::{ReceiptBinding, ReceiptTotals, verify_receipts};
use crate::observe::labels::Operation;
use crate::storage::LogicalRange;
use crate::storage::backend::{Backend, ScanLimits};
use crate::storage::keys::{self, LogicalKey};
use crate::storage::values::{
    IndexLifecycle, IndexManifest, KeyAllocator, PersistentValue, ValueCodec,
};

use super::{BuildView, BulkContext, UnknownCommit, manifest, read_build_view, retry_ctx_write};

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
    receipts: Vec<UnitReceipt>,
) -> Result<(IndexManifest, ReceiptTotals)> {
    bulk.checkpoint()?;
    let state = match read_build_view(bulk, index).await? {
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
        items: state.total_items,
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
            let current = manifest(&mut txn, index_ref).await?;
            match current.lifecycle() {
                IndexLifecycle::Active => {
                    txn.rollback().await;
                    return Ok((None, current));
                }
                IndexLifecycle::Building => {}
            }
            let current = match txn.get_for_update(LogicalKey::BuildState(id)).await? {
                Some(PersistentValue::BuildState(s)) => *s,
                _ => return Err(Error::corruption()),
            };
            if current.map_epoch != binding.map_epoch || current.shard_map != binding.shard_map {
                return Err(Error::new(ErrorKind::BulkBuildSuperseded));
            }
            if current.units != binding.units || current.total_items != binding.items {
                return Err(Error::corruption());
            }
            // Protect the entire `0x09` `UnitAttempt` family so any concurrent attempt
            // bump (which clears that unit's slice) aborts publication via write-skew
            // detection instead of activating half-cleared serving data.
            txn.protect_range(attempts_range_ref)?;
            let mut expected_unit = 0_u32;
            let mut cursor = None;
            let codec = ValueCodec::bootstrap();
            loop {
                let Some((items, next_cursor)) = txn
                    .batch_scan_raw_validated(
                        &[(attempts_range_ref, cursor.as_ref())],
                        UNIT_ATTEMPT_SCAN_LIMITS,
                    )
                    .await?
                    .pop()
                else {
                    return Err(Error::new(ErrorKind::Backend));
                };
                for (raw_key, raw_value) in items {
                    let key = keys::decode_key(&[], &raw_key)?;
                    let value = codec.decode(&key, raw_value)?;
                    let (
                        LogicalKey::UnitAttempt { unit, .. },
                        PersistentValue::UnitAttempt(actual),
                    ) = (key, value)
                    else {
                        return Err(Error::corruption());
                    };
                    if unit >= binding.units || unit < expected_unit {
                        return Err(Error::corruption());
                    }
                    if unit > expected_unit {
                        return Err(Error::invalid_argument());
                    }
                    match actual.cmp(&expected_ref[unit as usize]) {
                        Ordering::Equal => {}
                        Ordering::Greater => {
                            return Err(Error::new(ErrorKind::BulkBuildSuperseded));
                        }
                        Ordering::Less => return Err(Error::invalid_argument()),
                    }
                    expected_unit = expected_unit.checked_add(1).ok_or_else(Error::corruption)?;
                }
                match next_cursor {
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
