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
use crate::storage::keys::{self, KeyRange};
use crate::storage::maintenance_hints::{self, HintedPartitions, ScannedHint};
use crate::storage::values::{IndexLifecycle, IndexManifest, PartitionHeader};
use crate::storage::{
    ReadLogicalTxn, RecordGroupRead, decode_record_groups, encode_record_group_keys, topology,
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
    let encoded = encode_record_group_keys(handle_manifest, ids, include_payload)?;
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
    decode_record_groups(handle_manifest, values, ids.len(), include_payload)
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
    let Some(bytes) = raw else {
        return Err(Error::new(ErrorKind::IndexNotFound));
    };
    let current = IndexManifest::decode_for_id(handle.logical_index_id(), bytes)?;
    match current.lifecycle() {
        IndexLifecycle::Active if current.has_same_immutable_identity(handle) => Ok(()),
        IndexLifecycle::Active => Err(Error::new(ErrorKind::Corruption)),
        IndexLifecycle::Building => Err(Error::new(ErrorKind::IndexBuilding)),
    }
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

    let header = topology::compose_header(partition, raw_header, raw_counter)?;
    let txn = ReadLogicalTxn::for_index(raw, handle_manifest);
    Ok((header.map(|header| PartitionRead { txn, header }), raw_hint))
}

/// Opens one validated snapshot and scans one bounded `MaintenanceHint` range
/// page in a single pipelined `batch_get_and_scan` round trip.
///
/// Validates the persisted Active Manifest before decoding any hint key so a
/// dropped index reports `IndexNotFound` instead of `Corruption`.
pub(crate) async fn open_validated_hint_scan_page<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    range: &KeyRange,
    cursor: Option<&Bytes>,
    limits: ScanLimits,
) -> Result<(
    ReadLogicalTxn<'m, B::ReadTxn<'b>>,
    Vec<ScannedHint>,
    Option<Bytes>,
)> {
    let raw_range = match cursor {
        Some(next_start) => {
            if next_start.as_ref() < range.start() || next_start.as_ref() >= range.end() {
                return Err(Error::invalid_argument());
            }
            KeyRange::new(next_start.to_vec(), range.end().to_vec())
        }
        None => range.clone(),
    };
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
    let (hints, next_cursor) =
        maintenance_hints::decode_raw_hint_page(handle_manifest, &raw_range, raw_pages.remove(0))?;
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
/// already cleared the hint. A candidate whose view or hint does not decode
/// enters [`HintedPartitions::corrupt`] without failing the batch.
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
        let view = topology::compose_header(partition, raw_header, raw_counter);
        partitioned.push(handle_manifest.config(), tree_id, partition, view, raw_hint);
    }
    Ok(partitioned)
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

    use super::{confirm_hint_batch, open_validated_hint_scan_page, validate_raw_active_manifest};
    use crate::api::{ErrorKind, IndexConfig, LogicalIndexId, Metric};
    use crate::storage::backend::ScanLimits;
    use crate::storage::keys;
    use crate::storage::maintenance_hints::partition_hinted;
    use crate::storage::test_support::{MockBackend, TopologyFixture, pk, tid};
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, PartitionHeader, PartitionTransition,
    };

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

    /// A hint page and a confirmation batch classify each partition on its own:
    /// a corrupt `Header`, `LeafCounter`, or hint value sets aside only its
    /// partition, while a hint key outside the index's trees or a corrupt
    /// Manifest fails the whole read.
    #[tokio::test]
    async fn hint_batches_set_aside_only_corrupt_partitions() {
        let manifest = test_manifest(IndexLifecycle::Active, 7, 4, [1; 32]);
        let index = manifest.logical_index_id();
        let tree = tid(1);
        let draining = PartitionTransition::DrainingSplit {
            left: pk(20),
            right: pk(21),
        };
        let actionable =
            PartitionHeader::new(1, 5, 0, Some(pk(1)), draining).expect("draining leaf");
        let healthy = PartitionHeader::new(1, 5, 0, None, PartitionTransition::Ready)
            .expect("healthy root leaf");
        let [bad_header, bad_counter, bad_hint] = [pk(2), pk(3), pk(4)];

        let mut rows = TopologyFixture::new(&manifest, tree);
        rows.index_manifest().header(pk(1), healthy).hint(pk(1));
        for leaf in [bad_header, bad_counter, bad_hint, pk(5)] {
            rows.header(leaf, actionable).hint(leaf);
        }
        rows.insert(keys::header_key(index, tree, bad_header), *b"junk")
            .insert(keys::leaf_counter_key(index, tree, bad_counter), *b"junk")
            .insert(keys::maintenance_hint_key(index, tree, bad_hint), *b"junk");
        let corrupt = [bad_header, bad_counter, bad_hint].map(|pk| (tree, pk));

        let limits = ScanLimits {
            item_limit: 64,
            byte_limit: 1 << 16,
        };
        let range = keys::maintenance_hint_range(index);
        let backend = MockBackend::new().with_items(rows.rows());
        let (mut txn, hints, _) =
            open_validated_hint_scan_page(&backend, &manifest, &range, None, limits)
                .await
                .expect("hint page");
        let mut page = partition_hinted(&mut txn, &manifest, hints)
            .await
            .expect("page classifies");
        page.corrupt.sort();
        assert_eq!(page.actionable, [(tree, pk(5), actionable)]);
        assert_eq!(page.stale, [(tree, pk(1), Some(healthy))]);
        assert_eq!(page.corrupt, corrupt);

        let candidates = [bad_header, pk(1), bad_counter, bad_hint, pk(5)].map(|pk| (tree, pk));
        let batch = confirm_hint_batch(&backend, &manifest, &candidates)
            .await
            .expect("batch confirms");
        assert_eq!(batch.actionable, [(tree, pk(5), actionable)]);
        assert_eq!(batch.stale, [(tree, pk(1), Some(healthy))]);
        assert_eq!(batch.corrupt, corrupt);

        // An index without Tree Key fields has only Tree ID 1.
        rows.insert(keys::maintenance_hint_key(index, tid(2), pk(1)), *b"");
        let backend = MockBackend::new().with_items(rows.rows());
        assert_eq!(
            open_validated_hint_scan_page(&backend, &manifest, &range, None, limits)
                .await
                .map(|_| ())
                .expect_err("foreign hint key")
                .kind(),
            ErrorKind::Corruption
        );

        rows.insert(keys::manifest_key(index), *b"junk");
        let backend = MockBackend::new().with_items(rows.rows());
        assert_eq!(
            confirm_hint_batch(&backend, &manifest, &candidates)
                .await
                .expect_err("corrupt Manifest")
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn validate_raw_active_manifest_fast_path_and_error_classification() {
        let handle = test_manifest(IndexLifecycle::Active, 7, 4, [1; 32]);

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
        let building_bytes = Bytes::from(building.encode().unwrap());
        assert_eq!(
            validate_raw_active_manifest(Some(building_bytes), &handle)
                .unwrap_err()
                .kind(),
            ErrorKind::IndexBuilding
        );

        // Different immutable identity -> Corruption.
        let wrong_seed = test_manifest(IndexLifecycle::Active, 7, 4, [2; 32]);
        let wrong_seed_bytes = Bytes::from(wrong_seed.encode().unwrap());
        assert_eq!(
            validate_raw_active_manifest(Some(wrong_seed_bytes), &handle)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Unsupported format version bytes (after 1-byte value type tag) -> UnsupportedFormat.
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
