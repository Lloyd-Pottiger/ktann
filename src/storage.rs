//! Backend transaction contract and ordered key-range types.
//!
//! Publicly, this module exposes the backend-neutral transactional KV seam
//! ([`backend`], [`TransactionSize`], and [`keys::KeyRange`]) implemented by
//! storage adapters. Logical key/value codecs, typed storage operations, and
//! partition transition primitives remain internal to the crate.

pub mod backend;
pub(crate) mod bulk_emit;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod digest;
#[cfg(not(feature = "test-support"))]
pub(crate) mod digest;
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
mod operations;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod topology;
#[cfg(not(feature = "test-support"))]
pub(crate) mod topology;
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
pub(crate) mod values;

/// Ordered logical key ranges for backend scans.
pub mod keys {
    pub use super::logical_keys::KeyRange;

    #[cfg(feature = "test-support")]
    #[doc(hidden)]
    pub use super::logical_keys::{
        LOGICAL_INDEX_ID_BYTES, MAX_RECORD_ID_BYTES, MAX_STRING_BYTES, MAX_TREE_KEY_BYTES,
        PARTITION_KEY_BYTES, TREE_ID_BYTES, TreeKey, VerifyKey, build_state_key, child_delta_key,
        child_entry_key, child_entry_range, decode_for_verify, header_key, index_id_allocator_key,
        index_range, key_allocator_key, leaf_center_key, leaf_counter_key, leaf_counter_range,
        leaf_entry_key, leaf_entry_range, location_key, maintenance_hint_bucket,
        maintenance_hint_bucket_range, maintenance_hint_key, maintenance_hint_range, manifest_key,
        name_directory_key, parse_maintenance_hint_key, parse_raw_child_delta_key,
        parse_raw_child_key, parse_raw_leaf_entry_id, parse_tree_manifest_key,
        parse_tree_reverse_key, parse_unit_attempt_key, partition_range, payload_key, record_key,
        tree_manifest_key, tree_manifest_range, tree_reverse_key, unit_attempt_key,
    };

    #[cfg(not(feature = "test-support"))]
    pub(crate) use super::logical_keys::{
        MAX_RECORD_ID_BYTES, MAX_TREE_KEY_BYTES, TreeKey, VerifyKey, build_state_key,
        child_delta_key, child_entry_key, child_entry_range, decode_for_verify, header_key,
        index_id_allocator_key, index_range, key_allocator_key, leaf_center_key, leaf_counter_key,
        leaf_counter_range, leaf_entry_key, leaf_entry_range, location_key,
        maintenance_hint_bucket_range, maintenance_hint_key, manifest_key, name_directory_key,
        parse_maintenance_hint_key, parse_raw_child_delta_key, parse_raw_child_key,
        parse_raw_leaf_entry_id, parse_tree_manifest_key, parse_tree_reverse_key,
        parse_unit_attempt_key, partition_range, payload_key, record_key, tree_manifest_key,
        tree_manifest_range, tree_reverse_key, unit_attempt_key,
    };

    #[cfg(all(not(feature = "test-support"), test))]
    pub(crate) use super::logical_keys::{
        decode_escaped_terminated, maintenance_hint_bucket, maintenance_hint_range,
        push_escaped_terminated, scan_escaped_terminated,
    };

    pub(crate) use super::logical_keys::{
        LEAF_COUNTER_KEY_LEN, MAINTENANCE_HINT_KEY_LEN, MANIFEST_KEY_LEN, MAX_LEAF_ENTRY_KEY_LEN,
        MAX_RECORD_GROUP_KEY_LEN, PARTITION_CHILD_KEY_LEN, PARTITION_METADATA_KEY_LEN,
        PartitionMetaKey, PartitionMetaKind, TREE_REVERSE_KEY_LEN, child_delta_epoch_range,
        child_delta_prefix, key_reaches_partition, leaf_body_range, leaf_counter_pk_slice_range,
        leaf_counter_precedes, location_key_len, partition_pk_slice_range, partition_slice_ranges,
        record_group_slice, serving_data_range, successor, tree_id_leaf_counter_range,
        tree_id_partition_range, tree_id_reverse_range, tree_key_hash, tree_leaf_counter_range,
        tree_manifest_excluded_ranges, tree_manifest_key_len, tree_manifest_plan_range,
        tree_partition_range, tree_reverse_precedes, tree_reverse_range, unit_attempts_range,
        verify_full_segments, verify_metadata_segments,
    };
}

pub use backend::TransactionSize;
pub(crate) use keys::{PartitionMetaKey, PartitionMetaKind};
pub(crate) use operations::{
    LogicalReader, MAX_TXN_AFFECTED_BYTES, decode_record_groups, encode_record_group_keys,
    mutation_affected_bytes, validate_raw_scan_page,
};
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub use operations::{
    MutationBuilder, RawScanPage, ReadLogicalTxn, RecordGroupRead, WriteLogicalTxn,
};
#[cfg(not(feature = "test-support"))]
pub(crate) use operations::{
    MutationBuilder, RawScanPage, ReadLogicalTxn, RecordGroupRead, WriteLogicalTxn,
};

/// Shared format of index storage and bulk artifacts emitted and accepted by this build.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub const FORMAT_VERSION: u16 = 1;
#[cfg(not(feature = "test-support"))]
pub(crate) const FORMAT_VERSION: u16 = 1;
