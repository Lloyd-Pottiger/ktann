//! Shared fixtures and verification helpers for Bulk Build integration tests.

use std::num::NonZeroU32;

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, DataType, FieldId, FieldSchema, Index, IndexConfig, Metric, Record,
    RuntimeConfig, SynopsisConfig, Value, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;
use ktann_memory::MemoryBackend;

pub(crate) fn config(metric: Metric, keyed: bool) -> IndexConfig {
    let bloom = SynopsisConfig::MinMaxBloom {
        expected_distinct: NonZeroU32::new(8).unwrap(),
        false_positive_rate: 0.01,
    };
    let bucket = FieldSchema::new("bucket", DataType::I64).unwrap();
    let name = FieldSchema::new("name", DataType::String).unwrap();
    // Tree Key fields are exact-partitioned and forbid MinMaxBloom, so keyed
    // configs exercise Tree-Key-only (zero-synopsis) Bulk Build while unkeyed
    // configs exercise multi-probe Bloom synopses.
    let fields = if keyed {
        vec![bucket, name]
    } else {
        vec![
            bucket.with_synopsis(bloom.clone()).unwrap(),
            name.with_synopsis(bloom).unwrap(),
        ]
    };
    let config = IndexConfig::new(3, metric)
        .unwrap()
        .with_leaf_partition_entries(2, 4)
        .and_then(|config| config.with_internal_partition_entries(2, 4))
        .unwrap()
        .with_fields(fields)
        .unwrap();
    if keyed {
        config
            .with_tree_key_fields(vec![FieldId(1), FieldId(0)])
            .unwrap()
    } else {
        config
    }
}

pub(crate) fn record(id: u64) -> Record {
    let record = Record::new(
        Bytes::copy_from_slice(&id.to_be_bytes()),
        vec![
            id as f32 + 1.0,
            (id % 7) as f32 + 1.0,
            (id % 11) as f32 + 1.0,
        ],
        vec![
            Value::I64((id % 3) as i64),
            Value::string(if id.is_multiple_of(2) { "a\0b" } else { "a" }).unwrap(),
        ],
    )
    .unwrap();
    match id % 3 {
        0 => record,
        1 => record.with_payload(Bytes::new()).unwrap(),
        _ => record.with_payload(Bytes::from_static(b"payload")).unwrap(),
    }
}

pub(crate) fn construction_options() -> BulkBuildOptions {
    BulkBuildOptions::new().with_sample_items(8).unwrap()
}

pub(crate) fn runtime(backend: MemoryBackend) -> Runtime<MemoryBackend> {
    Runtime::new(
        backend,
        RuntimeConfig::default().with_maintenance(0, 1).unwrap(),
    )
    .unwrap()
}

pub(crate) async fn assert_verified<B: Backend>(index: &Index<B>, expected_records: Option<u64>) {
    let report = index.verify(VerifyOptions::default()).await.unwrap();
    assert!(
        report.complete && report.issues.is_empty(),
        "{:?}",
        report.issues
    );
    if let Some(count) = expected_records {
        assert_eq!(report.objects.vector_records, count);
    }
}
