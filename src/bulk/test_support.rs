//! Shared fixtures for Bulk Build unit tests.

use bytes::Bytes;

use crate::api::IndexConfig;
use crate::bulk::sharded::CompactMeta;
use crate::storage::keys::TreeKey;
use crate::storage::values::{IndexLifecycle, IndexManifest};

/// Compile-time check that `T` can cross Bulk Build worker threads.
pub(crate) fn assert_send_sync<T: Send + Sync>() {}

/// A `Building` manifest for Logical Index ID `1` with rotation seed `[seed; 32]`.
pub(crate) fn building_manifest(config: IndexConfig, seed: u8) -> IndexManifest {
    crate::storage::test_support::test_manifest(1, config, [seed; 32])
        .with_lifecycle(IndexLifecycle::Building)
}

/// Metadata of one field-less row with Record ID and fingerprint `id`.
pub(crate) fn row_meta(tree_key: &TreeKey, id: u32) -> CompactMeta {
    CompactMeta {
        tree_key: tree_key.clone(),
        id: Bytes::copy_from_slice(&id.to_be_bytes()),
        fields: Bytes::new(),
        record_fp: u64::from(id),
    }
}
