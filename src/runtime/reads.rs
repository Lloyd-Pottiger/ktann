//! Runtime-owned validated reads: point and batch Vector Record reads, plus
//! the shared Structure Maintenance authority preflight.
//!
//! `get` and `batch_get` validate the persisted Index Manifest and read every
//! requested Record Group from one consistent backend snapshot. Manifest
//! validation fails closed: a missing Manifest is `IndexNotFound`, a Dropping
//! Manifest is `IndexDropping`, and a Manifest whose immutable identity does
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

use crate::api::{Error, ErrorKind, PartitionKey, PayloadProjection, Result, StoredRecord};
use crate::storage::backend::{Backend, ReadOps, WriteTxn};
use crate::storage::keys::{self, LogicalKey, TreeKey};
use crate::storage::values::{
    IndexLifecycle, IndexManifest, PartitionHeader, PartitionTransition, PersistentValue,
    ValueCodec,
};
use crate::storage::{ReadLogicalTxn, RecordGroupRead, WriteLogicalTxn, topology};

use super::OperationContext;
use super::lifecycle::RetryPolicy;

/// Runs one foreground read operation as bounded whole-snapshot attempts.
///
/// Each attempt checks caller cancellation and deadline first. A definite
/// [`ErrorKind::RetryableAbort`] discards the attempt's snapshot, rechecks
/// caller control before waiting, and replays under `retry`, returning
/// [`ErrorKind::ContentionExhausted`] when retries are exhausted. Every other
/// error — including [`ErrorKind::Backend`] (such as FoundationDB `1007
/// transaction_too_old`), [`ErrorKind::Corruption`], and lifecycle or control
/// errors — propagates immediately without retrying.
pub(crate) async fn retry_read<B, T, F, Fut>(
    context: &OperationContext<B>,
    retry: RetryPolicy,
    mut attempt: F,
) -> Result<T>
where
    B: Backend,
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut failed_attempts = 0_u32;
    loop {
        context.checkpoint()?;
        match attempt().await {
            Ok(value) => return Ok(value),
            Err(error) if error.kind() == ErrorKind::RetryableAbort => {
                context.checkpoint()?;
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

/// Reads one Vector Record as a public projection.
pub(crate) async fn get_record<B: Backend>(
    context: &OperationContext<B>,
    handle_manifest: &IndexManifest,
    id: Bytes,
    include_payload: bool,
    retry: RetryPolicy,
) -> Result<Option<StoredRecord>> {
    let backend = context.backend();
    let backend = backend.as_ref();
    let id = &id;
    retry_read(context, retry, || async move {
        let mut txn = open_validated_read(backend, handle_manifest).await?;
        let group = txn.read_record_group(id.clone(), include_payload).await?;
        context.checkpoint()?;
        Ok(group.map(|group| stored_record(include_payload, group)))
    })
    .await
}

/// Reads Vector Records in input order while preserving duplicates and gaps.
pub(crate) async fn batch_get_records<B: Backend>(
    context: &OperationContext<B>,
    handle_manifest: &IndexManifest,
    ids: Vec<Bytes>,
    include_payload: bool,
    retry: RetryPolicy,
) -> Result<Vec<Option<StoredRecord>>> {
    let backend = context.backend();
    let backend = backend.as_ref();
    let ids = &ids;
    retry_read(context, retry, || async move {
        let mut txn = open_validated_read(backend, handle_manifest).await?;
        let groups = txn.read_record_groups(ids.clone(), include_payload).await?;
        context.checkpoint()?;
        Ok(groups
            .into_iter()
            .map(|group| group.map(|group| stored_record(include_payload, group)))
            .collect())
    })
    .await
}

/// Validates raw persisted Manifest bytes against the opened Active handle.
///
/// The fast path compares canonical bytes via `memcmp` with zero allocations.
/// Any mismatch falls back to full bootstrap decoding so lifecycle transitions
/// (`IndexNotFound`, `IndexDropping`, `IndexBuilding`), unsupported format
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
/// A dropped Logical Index reports `IndexNotFound`/`IndexDropping` instead of
/// a misleading Corruption from missing data keys. Validation proves the
/// persisted Manifest carries the handle's exact immutable identity, so
/// binding the handle manifest is equivalent to binding the persisted one.
pub(crate) async fn open_validated_read<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
) -> Result<ReadLogicalTxn<'m, B::ReadTxn<'b>>> {
    let mut raw = backend.begin_read().await?;
    let key = keys::manifest_key(handle_manifest.logical_index_id());
    let bytes = raw.get(key.into()).await?;
    validate_raw_active_manifest(bytes, handle_manifest)?;
    Ok(ReadLogicalTxn::for_index(raw, handle_manifest))
}

/// One validated partition authority pair and the snapshot that owns it.
///
/// Maintenance keeps this snapshot through candidate discovery, then drops it
/// before opening the write transaction that revalidates the proposed movement.
pub(crate) struct PartitionRead<'m, T> {
    pub(crate) txn: ReadLogicalTxn<'m, T>,
    pub(crate) header: PartitionHeader,
    pub(crate) state: PartitionTransition,
}

/// Opens one validated snapshot and reads a partition's Header and State.
///
/// Both values must agree. An absent pair means the partition was removed or
/// never existed; a partial pair is Corruption.
pub(crate) async fn open_authority_read<'b, 'm, B: Backend>(
    backend: &'b B,
    handle_manifest: &'m IndexManifest,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<Option<PartitionRead<'m, B::ReadTxn<'b>>>> {
    let mut txn = open_validated_read(backend, handle_manifest).await?;
    let pair = topology::read_authority_pair(
        &mut txn,
        handle_manifest.logical_index_id(),
        tree_key,
        partition,
    )
    .await?;
    Ok(pair.map(|(header, state)| PartitionRead { txn, header, state }))
}

/// Validates the persisted Manifest of the opened handle, with update
/// protection on the Manifest key.
///
/// The conflict aborts the transaction if a concurrent drop transition
/// commits, so neither a Foreground Mutation nor a Structure Maintenance step
/// commits into a Logical Index whose deletion has begun.
pub(crate) async fn validated_active_manifest<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    handle: &IndexManifest,
) -> Result<IndexManifest> {
    opened_manifest(
        txn.get_for_update(LogicalKey::Manifest(handle.logical_index_id()))
            .await?,
        handle,
    )
}

/// Classifies the persisted Manifest of the opened handle in one snapshot.
///
/// The handle never retargets to a newer Logical Index, so the persisted
/// Manifest must be Active and carry the handle's exact immutable identity.
/// A supported but Dropping Manifest fails with `IndexDropping`; an absent
/// Manifest means the Logical Index no longer exists.
pub(crate) fn opened_manifest(
    value: Option<PersistentValue>,
    handle: &IndexManifest,
) -> Result<IndexManifest> {
    match value {
        Some(PersistentValue::IndexManifest(current)) => match current.lifecycle() {
            IndexLifecycle::Active if current.has_same_immutable_identity(handle) => Ok(*current),
            IndexLifecycle::Active => Err(Error::new(ErrorKind::Corruption)),
            IndexLifecycle::Building => Err(Error::new(ErrorKind::IndexBuilding)),
            IndexLifecycle::Dropping => Err(Error::new(ErrorKind::IndexDropping)),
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
fn stored_record(include_payload: bool, group: RecordGroupRead) -> StoredRecord {
    let (record, _location, payload) = group.into_parts();
    let (id, vector, fields) = record.into_parts();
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

        // Dropping and Building lifecycles classify distinctly on mismatch fallback.
        let dropping = test_manifest(IndexLifecycle::Dropping, 7, 4, [1; 32]);
        let dropping_bytes = Bytes::from(
            codec
                .encode(&PersistentValue::IndexManifest(Box::new(dropping)))
                .expect("encode dropping"),
        );
        assert_eq!(
            validate_raw_active_manifest(Some(dropping_bytes), &handle)
                .unwrap_err()
                .kind(),
            ErrorKind::IndexDropping
        );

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
