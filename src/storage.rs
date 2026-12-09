//! Backend transaction contract and ordered key-range types.
//!
//! Publicly, this module exposes the backend-neutral transactional KV seam
//! ([`backend`], [`TransactionSize`], and [`keys::KeyRange`]) implemented by
//! storage adapters. Logical key/value codecs, typed storage operations, and
//! partition transition primitives remain internal to the crate.

pub mod backend;
#[cfg(test)]
mod keys_tests;
#[path = "storage/keys.rs"]
mod logical_keys;
pub(crate) mod maintenance_hints;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod membership;
#[cfg(not(feature = "test-support"))]
pub(crate) mod membership;
#[cfg_attr(
    not(feature = "test-support"),
    expect(
        dead_code,
        reason = "typed transaction helpers are exposed for integration tests under feature = \"test-support\""
    )
)]
mod operations;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod topology;
#[cfg(not(feature = "test-support"))]
#[expect(
    dead_code,
    unused_imports,
    reason = "topology transition helpers are exposed for integration tests under feature = \"test-support\""
)]
pub(crate) mod topology;
#[cfg_attr(
    not(any(test, feature = "test-support")),
    expect(
        dead_code,
        reason = "TreeKey::values is exposed for integration tests under feature = \"test-support\""
    )
)]
mod tree_key;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod tree_manifest;
#[cfg(not(feature = "test-support"))]
pub(crate) mod tree_manifest;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod values;
#[cfg(not(feature = "test-support"))]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "persistent value accessors and test constructors are exposed under feature = \"test-support\""
    )
)]
pub(crate) mod values;

/// Ordered logical key ranges for backend scans.
pub mod keys {
    pub use super::logical_keys::KeyRange;

    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub use super::logical_keys::{
        LOGICAL_INDEX_ID_BYTES, LogicalKey, MAX_RECORD_ID_BYTES, MAX_STRING_BYTES,
        MAX_TREE_KEY_BYTES, PARTITION_KEY_BYTES, TreeKey, build_state_key, build_unit_key,
        build_workspace_key, centroid_key, child_delta_key, child_delta_range, child_entry_key,
        decode_key, drain_header_key, drain_synopsis_key, graph_chunk_key, graph_chunk_range,
        graph_descriptor_key, header_key, index_id_allocator_key, index_range, leaf_entry_key,
        location_key, maintenance_hint_bucket, maintenance_hint_bucket_range, maintenance_hint_key,
        maintenance_hint_range, manifest_key, name_directory_key, partition_range, payload_key,
        record_key, synopsis_key, tree_manifest_key, tree_manifest_range,
    };

    #[cfg(not(feature = "test-support"))]
    pub(crate) use super::logical_keys::{
        LogicalKey, MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey, child_delta_range,
        decode_key, graph_chunk_range, header_key, index_id_allocator_key, index_range,
        maintenance_hint_bucket_range, maintenance_hint_range, manifest_key, partition_range,
        payload_key, record_key, tree_manifest_key, tree_manifest_range,
    };

    #[cfg(all(not(feature = "test-support"), any(test, feature = "benchmark")))]
    pub(crate) use super::logical_keys::location_key;

    #[cfg(all(not(feature = "test-support"), test))]
    pub(crate) use super::logical_keys::{
        build_unit_stage_range, centroid_key, child_delta_key, child_entry_key,
        decode_escaped_terminated, leaf_entry_key, maintenance_hint_bucket,
        push_escaped_terminated, scan_escaped_terminated,
    };

    pub(crate) use super::logical_keys::{
        MANIFEST_KEY_LEN, PartitionMetaKey, PartitionMetaKind, build_metadata_range,
        build_unit_stage_range_from, build_workspace_range, child_delta_epoch_range,
        child_delta_prefix, child_entry_key_len, child_entry_range, encode_key,
        encode_partition_meta_key, encode_partition_meta_keys_slab, encode_record_keys,
        leaf_entry_range, location_key_len, maintenance_hint_key_len, maximum_leaf_entry_key_len,
        maximum_location_key_len, parse_raw_child_delta_key, parse_raw_graph_chunk_key,
        partition_metadata_key_len, serving_data_range, successor, transient_build_unit_range,
        tree_key_hash, tree_manifest_key_len, tree_manifest_plan_range,
    };
}

pub use backend::TransactionSize;
pub(crate) use keys::{PartitionMetaKey, PartitionMetaKind};
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub use operations::{
    LogicalRange, LogicalScanCursor, LogicalScanItem, LogicalScanPage, MutationBuilder,
    ReadLogicalTxn, RecordGroupRead, WriteLogicalTxn,
};
#[cfg(not(feature = "test-support"))]
pub(crate) use operations::{
    LogicalRange, LogicalScanCursor, MutationBuilder, ReadLogicalTxn, RecordGroupRead,
    WriteLogicalTxn,
};
pub(crate) use operations::{
    LogicalReader, MAX_TXN_AFFECTED_BYTES, clear_range_affected_bytes, mutation_affected_bytes,
    read_conflict_affected_bytes,
};

/// Shared format of index storage and bulk artifacts emitted and accepted by this build.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub const FORMAT_VERSION: u16 = 1;
#[cfg(not(feature = "test-support"))]
pub(crate) const FORMAT_VERSION: u16 = 1;
