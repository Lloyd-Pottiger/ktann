//! Runtime-owned validated reads: point and batch Vector Record reads, plus
//! the shared Structure Maintenance authority preflight.
//!
//! `get` and `batch_get` validate the persisted Index Manifest and read every
//! requested Record Group from one consistent backend snapshot. Manifest
//! validation fails closed: a missing Manifest is `IndexNotFound`, a Building
//! Manifest is `IndexBuilding`, and a Manifest whose immutable identity does
//! not match the opened handle is `Corruption`. The storage layer's typed
//! Record Group read detects a partial Record/Location pair or a dangling
//! Opaque Payload as `Corruption`.
//!
//! Transient `ErrorKind::RetryableAbort` failures discard the aborted snapshot
//! and replay the complete read on a fresh snapshot under the configured
//! bounded [`RetryPolicy`], returning `ContentionExhausted` when retries are
//! exhausted. Non-retryable errors — including `ErrorKind::Backend` (such as
//! FoundationDB `1007 transaction_too_old`) — propagate immediately without
//! retrying.

use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;

use crate::api::{
    Error, ErrorKind, OperationOptions, PartitionKey, PayloadProjection, Result, StoredRecord,
    TreeId,
};
use crate::storage::backend::{Backend, ReadOps, ScanLimits, TxnPriority};
use crate::storage::keys::{self, LogicalKey};
use crate::storage::maintenance_hints::{self, HintedPartitions};
use crate::storage::values::{
    IndexLifecycle, IndexManifest, LeafCounter, PartitionHeader, PersistentValue, StoredHeader,
    ValueCodec,
};
use crate::storage::{
    LogicalRange, LogicalScanCursor, ReadLogicalTxn, RecordGroupRead, decode_record_groups,
    encode_record_group_keys,
};

use super::lifecycle::RetryPolicy;

/// Runs one read-only operation as bounded whole-snapshot attempts.
///
/// Each attempt checks caller cancellation and deadline first. A definite
/// [`ErrorKind::RetryableAbort`] discards the attempt's snapshot, rechecks
/// caller control before waiting, and replays under `retry`, returning
/// [`ErrorKind::ContentionExhausted`] when retries are exhausted. Every other
/// error — including [`ErrorKind::Backend`] (such as FoundationDB `1007
/// transaction_too_old`), [`ErrorKind::Corruption`], and lifecycle or control
/// errors — propagates immediately without retrying.
pub(crate) async fn retry_read<T, F, Fut>(
    control: &OperationOptions,
    retry: RetryPolicy,
    mut attempt: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut failed_attempts = 0_u32;
    loop {
        super::check_control(control)?;
        match attempt().await {
            Ok(value) => return Ok(value),
            Err(error) if error.kind() == ErrorKind::RetryableAbort => {
                super::check_control(control)?;
                if retry.would_exhaust(failed_attempts) {
                    return Err(Error::new(ErrorKind::ContentionExhausted));
                }
                retry.wait(failed_attempts).await;
                failed_attempts += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

/// Reads one Vector Record as a public projection, coalescing Manifest
/// validation and the Record Group point reads into one snapshot `batch_get`.
pub(crate) async fn get_record<B: Backend>(
    backend: &B,
    options: &OperationOptions,
    handle_manifest: &IndexManifest,
    id: Bytes,
    include_payload: bool,
    retry: RetryPolicy,
) -> Result<Option<StoredRecord>> {
    let id = &id;
    retry_read(options, retry, || async move {
        let mut groups = read_coalesced_record_groups(
            backend,
            handle_manifest,
            std::slice::from_ref(id),
            include_payload,
        )
        .await?;
        let group = groups.pop().ok_or_else(|| Error::new(ErrorKind::Backend))?;
        super::check_control(options)?;
        Ok(group.map(|group| stored_record(id.clone(), include_payload, group)))
    })
    .await
}

/// Reads Vector Records in input order while preserving duplicates and gaps,
/// coalescing Manifest validation and every Record Group read into one
/// snapshot `batch_get`.
pub(crate) async fn batch_get_records<B: Backend>(
    backend: &B,
    options: &OperationOptions,
    handle_manifest: &IndexManifest,
    ids: Vec<Bytes>,
    include_payload: bool,
    retry: RetryPolicy,
) -> Result<Vec<Option<StoredRecord>>> {
    let ids = &ids;
    retry_read(options, retry, || async move {
        let groups =
            read_coalesced_record_groups(backend, handle_manifest, ids, include_payload).await?;
        super::check_control(options)?;
        Ok(ids
            .iter()
            .zip(groups)
            .map(|(id, group)| group.map(|group| stored_record(id.clone(), include_payload, group)))
            .collect())
    })
    .await
}

/// Coalesces Active Manifest validation with the Record Group point reads of
/// `ids` in one snapshot round trip, always validating the Manifest before
/// decoding any record key.
async fn read_coalesced_record_groups<B: Backend>(
    backend: &B,
    handle_manifest: &IndexManifest,
    ids: &[Bytes],
    include_payload: bool,
) -> Result<Vec<Option<RecordGroupRead>>> {
    if ids.is_empty() {
        let _ = open_validated_read(backend, handle_manifest).await?;
        return Ok(Vec::new());
    }
    let (keys, encoded) = encode_record_group_keys(handle_manifest, ids, include_payload)?;
    let manifest_key = handle_manifest.manifest_key();
    let mut all_keys = Vec::with_capacity(1 + encoded.len());
    all_keys.push(manifest_key);
    all_keys.extend(encoded);
    let expected_len = all_keys.len();

    let mut raw = backend.begin_read().await?;
    let mut values = raw.batch_get(all_keys).await?;
    if values.len() != expected_len {
        return Err(Error::new(ErrorKind::Backend));
    }
    let manifest_raw = values.remove(0);
    validate_raw_active_manifest(manifest_raw, handle_manifest)?;
    decode_record_groups(handle_manifest, &keys, values, ids.len(), include_payload)
}

/// Validates raw persisted Manifest bytes against the opened Active handle.
///
/// The fast path compares canonical bytes via `memcmp` with zero allocations.
/// Any mismatch falls back to full bootstrap decoding so lifecycle transitions
/// (`IndexNotFound`, `IndexBuilding`), unsupported format
/// versions (`UnsupportedFormat`), and identity or wire mismatches
/// (`Corruption`) remain classified identically.
pub(crate) fn validate_raw_active_manifest(
    raw: Option<Bytes>,
    handle: &IndexManifest,
) -> Result<()> {
    if let Some(bytes) = &raw
        && bytes.as_ref() == handle.expected_active_manifest_bytes()
    {
        return Ok(());
    }
    let value = raw
        .map(|bytes| {
            ValueCodec::bootstrap().decode(&LogicalKey::Manifest(handle.logical_index_id()), bytes)
        })
        .transpose()?;
    opened_manifest(value, handle)?;
    Ok(())
}

/// Opens one read transaction bound to the Logical Index, validating the
/// persisted Active Manifest of the opened handle first.
///
/// A dropped Logical Index reports `IndexNotFound` instead of
/// a misleading Corruption from missing data keys. Validation proves the
/// persisted Manifest carries the handle's exact immutable identity, so
/// binding the handle manifest is equivalent to binding the persisted one.
pub(crate) async fn open_validated_read<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
) -> Result<ReadLogicalTxn<'m, B::ReadTxn<'b>>> {
    let mut raw = backend.begin_read().await?;
    let bytes = raw.get(handle_manifest.manifest_key()).await?;
    validate_raw_active_manifest(bytes, handle_manifest)?;
    Ok(ReadLogicalTxn::for_index(raw, handle_manifest))
}

/// One validated partition authority Header and the snapshot that owns it.
///
/// Maintenance keeps this snapshot through candidate discovery, then drops it
/// before opening the write transaction that revalidates the proposed movement.
pub(crate) struct PartitionRead<'m, T> {
    pub(crate) txn: ReadLogicalTxn<'m, T>,
    pub(crate) header: PartitionHeader,
}

/// Opens one validated snapshot and reads a partition's authoritative Header
/// in a single coalesced `batch_get` round trip.
///
/// An absent Header means the partition was removed or never existed.
pub(crate) async fn open_authority_read<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<Option<PartitionRead<'m, B::ReadTxn<'b>>>> {
    let (read, _) =
        open_authority_read_inner(backend, handle_manifest, tree_id, partition, false).await?;
    Ok(read)
}

/// Opens one validated snapshot and reads a partition's authoritative Header
/// together with its raw `MaintenanceHint` bytes in one coalesced `batch_get`.
///
/// Callers validate the optional raw hint bytes only when classifying a stale
/// partition, avoiding extra round trips without changing fail-closed behavior.
pub(crate) async fn open_authority_read_with_hint<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
) -> Result<(Option<PartitionRead<'m, B::ReadTxn<'b>>>, Option<Bytes>)> {
    open_authority_read_inner(backend, handle_manifest, tree_id, partition, true).await
}

async fn open_authority_read_inner<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    tree_id: TreeId,
    partition: PartitionKey,
    include_hint: bool,
) -> Result<(Option<PartitionRead<'m, B::ReadTxn<'b>>>, Option<Bytes>)> {
    if !handle_manifest.allows_tree_id(tree_id) {
        return Err(Error::invalid_argument());
    }
    let index = handle_manifest.logical_index_id();
    let mut batch = Vec::with_capacity(if include_hint { 4 } else { 3 });
    batch.push(handle_manifest.manifest_key());
    batch.push(keys::header_key(index, tree_id, partition).into());
    batch.push(keys::leaf_counter_key(index, tree_id, partition).into());
    if include_hint {
        batch.push(keys::maintenance_hint_key(index, tree_id, partition).into());
    }
    let expected = batch.len();

    let mut raw = backend.begin_read_with(TxnPriority::Background).await?;
    let values = raw.batch_get(batch).await?;
    if values.len() != expected {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    validate_raw_active_manifest(values.next().flatten(), handle_manifest)?;
    let raw_header = values.next().flatten();
    let raw_counter = values.next().flatten();
    let raw_hint = if include_hint {
        values.next().flatten()
    } else {
        None
    };

    let header = decode_partition_view(partition, raw_header, raw_counter)?;
    let txn = ReadLogicalTxn::for_index(raw, handle_manifest);
    Ok((header.map(|header| PartitionRead { txn, header }), raw_hint))
}

/// Decodes raw `(Header, LeafCounter)` bytes for `partition` into its complete
/// [`PartitionHeader`] view, failing closed on missing-pair or noncanonical
/// bytes.
fn decode_partition_view(
    partition: PartitionKey,
    raw_header: Option<Bytes>,
    raw_counter: Option<Bytes>,
) -> Result<Option<PartitionHeader>> {
    let counter = raw_counter.map(LeafCounter::decode_raw).transpose()?;
    match raw_header {
        Some(bytes) => Ok(Some(
            StoredHeader::decode_raw_for_partition(partition, bytes)?.with_counter(counter)?,
        )),
        None if counter.is_none() => Ok(None),
        None => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Opens one validated snapshot and scans one bounded `MaintenanceHint` range
/// page in a single pipelined `batch_get_and_scan` round trip.
///
/// Validates the persisted Active Manifest before decoding any hint key so a
/// dropped index reports `IndexNotFound` instead of `Corruption`.
pub(crate) async fn open_validated_hint_scan_page<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    range: &LogicalRange,
    cursor: Option<&LogicalScanCursor>,
    limits: ScanLimits,
) -> Result<(
    ReadLogicalTxn<'m, B::ReadTxn<'b>>,
    Vec<(TreeId, PartitionKey)>,
    Option<LogicalScanCursor>,
)> {
    let raw_range = range.raw_with_cursor_for(handle_manifest, cursor)?;
    let mut raw = backend.begin_read_with(TxnPriority::Background).await?;
    let (mut manifest_values, mut raw_pages) = raw
        .batch_get_and_scan(
            vec![handle_manifest.manifest_key()],
            std::slice::from_ref(&raw_range),
            limits,
        )
        .await?;
    if manifest_values.len() != 1 || raw_pages.len() != 1 {
        return Err(Error::new(ErrorKind::Backend));
    }
    validate_raw_active_manifest(manifest_values.remove(0), handle_manifest)?;
    let (hints, next_cursor) = maintenance_hints::decode_raw_hint_page(
        handle_manifest,
        range,
        &raw_range,
        raw_pages.remove(0),
    )?;
    Ok((
        ReadLogicalTxn::for_index(raw, handle_manifest),
        hints,
        next_cursor,
    ))
}

/// Confirms a bounded batch of locally marked partitions in one coalesced
/// `batch_get` round trip (`Manifest` plus `[Header, LeafCounter,
/// MaintenanceHint]` per candidate), with zero hint-prefix range scans.
///
/// Partitions whose snapshot view is actionable go into
/// [`HintedPartitions::actionable`]; non-actionable or absent partitions enter
/// [`HintedPartitions::stale`] only when their persistent `MaintenanceHint` is
/// still present, avoiding redundant cleanup writes when a peer or worker
/// already cleared the hint.
pub(crate) async fn confirm_hint_batch<B: Backend>(
    backend: &B,
    handle_manifest: &IndexManifest,
    candidates: &[(TreeId, PartitionKey)],
) -> Result<HintedPartitions> {
    let mut partitioned = HintedPartitions::default();
    if candidates.is_empty() {
        return Ok(partitioned);
    }
    let index = handle_manifest.logical_index_id();
    let mut batch = Vec::with_capacity(1 + candidates.len() * 3);
    batch.push(handle_manifest.manifest_key());
    for &(tree_id, partition) in candidates {
        if !handle_manifest.allows_tree_id(tree_id) {
            return Err(Error::invalid_argument());
        }
        batch.push(keys::header_key(index, tree_id, partition).into());
        batch.push(keys::leaf_counter_key(index, tree_id, partition).into());
        batch.push(keys::maintenance_hint_key(index, tree_id, partition).into());
    }
    let expected = batch.len();

    let mut raw = backend.begin_read_with(TxnPriority::Background).await?;
    let values = raw.batch_get(batch).await?;
    if values.len() != expected {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut values = values.into_iter();
    validate_raw_active_manifest(values.next().flatten(), handle_manifest)?;

    for &(tree_id, partition) in candidates {
        let raw_header = values.next().flatten();
        let raw_counter = values.next().flatten();
        let raw_hint = values.next().flatten();
        let view = decode_partition_view(partition, raw_header, raw_counter)?;
        let hint_present =
            maintenance_hints::decode_raw_present(handle_manifest, tree_id, partition, raw_hint)?;
        if let Some(view) = view
            && maintenance_hints::is_actionable(handle_manifest.config(), view)
        {
            partitioned.actionable.push((tree_id, partition, view));
        } else if hint_present {
            partitioned.stale.push((tree_id, partition, view));
        }
    }
    Ok(partitioned)
}

/// Classifies the persisted Manifest of the opened handle in one snapshot.
///
/// The handle never retargets to a newer Logical Index, so the persisted
/// Manifest must be Active and carry the handle's exact immutable identity.
/// An absent Manifest means the Logical Index no longer exists.
fn opened_manifest(
    value: Option<PersistentValue>,
    handle: &IndexManifest,
) -> Result<IndexManifest> {
    match value {
        Some(PersistentValue::IndexManifest(current)) => match current.lifecycle() {
            IndexLifecycle::Active if current.has_same_immutable_identity(handle) => Ok(*current),
            IndexLifecycle::Active => Err(Error::new(ErrorKind::Corruption)),
            IndexLifecycle::Building => Err(Error::new(ErrorKind::IndexBuilding)),
        },
        Some(_) => Err(Error::new(ErrorKind::Corruption)),
        None => Err(Error::new(ErrorKind::IndexNotFound)),
    }
}

/// Projects one validated Record Group into the public point-read shape.
///
/// The Record Location is validated but never exposed. The Opaque Payload
/// projection is closed by the request: `NotLoaded` when the payload was not
/// requested, `Absent` for a requested but missing payload, and `Present` for
/// the decoded bytes.
pub(crate) fn stored_record(
    id: Bytes,
    include_payload: bool,
    group: RecordGroupRead,
) -> StoredRecord {
    let (record, _location, payload) = group.into_parts();
    let (vector, fields) = record.into_parts();
    let payload = match (include_payload, payload) {
        (true, Some(payload)) => PayloadProjection::Present(payload.into_bytes()),
        (true, None) => PayloadProjection::Absent,
        (false, _) => PayloadProjection::NotLoaded,
    };
    StoredRecord::new(id, Arc::from(vector), fields, payload)
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::validate_raw_active_manifest;
    use crate::api::{ErrorKind, IndexConfig, LogicalIndexId, Metric};
    use crate::storage::values::{IndexLifecycle, IndexManifest, PersistentValue, ValueCodec};

    fn test_manifest(
        lifecycle: IndexLifecycle,
        index_id: u64,
        dimension: usize,
        seed: [u8; 32],
    ) -> IndexManifest {
        IndexManifest::new(
            lifecycle,
            LogicalIndexId::new(index_id).expect("nonzero id"),
            IndexConfig::new(dimension, Metric::L2).expect("valid config"),
            seed,
        )
        .expect("valid manifest")
    }

    #[test]
    fn validate_raw_active_manifest_fast_path_and_error_classification() {
        let handle = test_manifest(IndexLifecycle::Active, 7, 4, [1; 32]);
        let codec = ValueCodec::bootstrap();

        // Fast path: exact canonical bytes pass via memcmp.
        let canonical = Bytes::copy_from_slice(handle.expected_active_manifest_bytes());
        assert!(validate_raw_active_manifest(Some(canonical.clone()), &handle).is_ok());

        // Absent manifest -> IndexNotFound.
        assert_eq!(
            validate_raw_active_manifest(None, &handle)
                .unwrap_err()
                .kind(),
            ErrorKind::IndexNotFound
        );

        // Building lifecycle classifies distinctly on mismatch fallback.
        let building = test_manifest(IndexLifecycle::Building, 7, 4, [1; 32]);
        let building_bytes = Bytes::from(
            codec
                .encode(&PersistentValue::IndexManifest(Box::new(building)))
                .expect("encode building"),
        );
        assert_eq!(
            validate_raw_active_manifest(Some(building_bytes), &handle)
                .unwrap_err()
                .kind(),
            ErrorKind::IndexBuilding
        );

        // Different immutable identity -> Corruption.
        let wrong_seed = test_manifest(IndexLifecycle::Active, 7, 4, [2; 32]);
        let wrong_seed_bytes = Bytes::from(
            codec
                .encode(&PersistentValue::IndexManifest(Box::new(wrong_seed)))
                .expect("encode wrong seed"),
        );
        assert_eq!(
            validate_raw_active_manifest(Some(wrong_seed_bytes), &handle)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Unsupported format version bytes (after 1-byte ValueKind tag) -> UnsupportedFormat.
        let mut future_version = canonical.to_vec();
        future_version[1] = 0x7f;
        assert_eq!(
            validate_raw_active_manifest(Some(Bytes::from(future_version)), &handle)
                .unwrap_err()
                .kind(),
            ErrorKind::UnsupportedFormat
        );

        // Truncated wire bytes -> Corruption.
        let truncated = canonical.slice(..canonical.len() - 1);
        assert_eq!(
            validate_raw_active_manifest(Some(truncated), &handle)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
