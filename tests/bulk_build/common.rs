//! Shared fixtures and verification helpers for Bulk Build integration tests.

use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, DataType, FieldId, FieldSchema, Index, IndexConfig, Metric, Record, Result,
    RuntimeConfig, Value, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;
use ktann_memory::MemoryBackend;

pub(crate) fn config(metric: Metric, keyed: bool) -> IndexConfig {
    let bucket = FieldSchema::new("bucket", DataType::I64).unwrap();
    let name = FieldSchema::new("name", DataType::String).unwrap();
    // Keyed configs put all fields in the Tree Key (0 non-Tree-Key leaf fields),
    // while unkeyed configs project both fields into LeafEntry columns.
    let fields = vec![bucket, name];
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

/// `record` with `vector` and `fields` replaced, keeping its Record ID and payload.
pub(crate) fn with_contents(record: &Record, vector: Vec<f32>, fields: Vec<Value>) -> Record {
    let rebuilt = Record::new(record.id().clone(), vector, fields).unwrap();
    match record.payload() {
        Some(payload) => rebuilt.with_payload(payload.clone()).unwrap(),
        None => rebuilt,
    }
}

pub(crate) fn record_stream(
    records: Arc<Vec<Record>>,
) -> impl Fn() -> Box<dyn Iterator<Item = Result<Record>>> + Send + Sync + 'static {
    move || {
        let recs = Arc::clone(&records);
        Box::new((0..recs.len()).map(move |i| Ok(recs[i].clone())))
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
