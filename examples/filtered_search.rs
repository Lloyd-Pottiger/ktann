//! Tree-Key sharding, typed SQL filtering, atomic batches, and snapshot payload reads.

use bytes::Bytes;
use ktann::api::{
    DataType, FieldId, FieldSchema, GetOptions, IndexConfig, Metric, Mutation, PayloadProjection,
    Predicate, Record, RuntimeConfig, SearchOptions, SearchRequest, Value, VectorPrecision,
};
use ktann::runtime::Runtime;
use ktann_memory::MemoryBackend;

#[tokio::main]
async fn main() -> ktann::api::Result<()> {
    let runtime = Runtime::new(MemoryBackend::new(), RuntimeConfig::default())?;

    // Field 0 ("tenant") is a Tree Key, so each tenant gets its own disjoint tree.
    let tenant = FieldId(0);
    let score = FieldId(1);
    let archived = FieldId(2);

    let config = IndexConfig::new(4, Metric::Cosine)?
        .with_vector_precision(VectorPrecision::F16)
        .with_fields(vec![
            FieldSchema::new("tenant", DataType::String)?,
            FieldSchema::new("score", DataType::I64)?,
            FieldSchema::new("archived", DataType::Bool)?.nullable(),
        ])?
        .with_tree_key_fields(vec![tenant])?;

    let index = runtime.create_index("articles", config).await?;

    let records = vec![
        Record::new(
            Bytes::from_static(b"doc-1"),
            vec![1.0, 0.0, 0.0, 0.0],
            vec![Value::string("acme")?, Value::I64(95), Value::Null],
        )?
        .with_payload(Bytes::from_static(b"Rust indexing guide"))?,
        Record::new(
            Bytes::from_static(b"doc-2"),
            vec![0.95, 0.3, 0.0, 0.0],
            vec![Value::string("acme")?, Value::I64(60), Value::Bool(false)],
        )?
        .with_payload(Bytes::from_static(b"Low-score draft"))?,
        Record::new(
            Bytes::from_static(b"doc-3"),
            vec![0.9, 0.4, 0.0, 0.0],
            vec![Value::string("acme")?, Value::I64(88), Value::Bool(false)],
        )?
        .with_payload(Bytes::from_static(b"Distributed KV design"))?,
        Record::new(
            Bytes::from_static(b"doc-4"),
            vec![1.0, 0.0, 0.0, 0.0],
            vec![Value::string("globex")?, Value::I64(99), Value::Null],
        )?
        .with_payload(Bytes::from_static(b"Other tenant record"))?,
    ];

    let mutations = records.into_iter().map(Mutation::Insert).collect();
    let outcomes = index.batch_mutate(mutations).await?;
    println!("Committed {} mutations atomically.", outcomes.len());

    // Filter with SQL three-valued logic:
    //   tenant = 'acme' AND score >= 80 AND (archived IS NULL OR archived = false)
    let predicate = Predicate::eq(tenant, Value::string("acme")?)
        .and(Predicate::ge(score, Value::I64(80)))
        .and(Predicate::is_null(archived).or(Predicate::eq(archived, Value::Bool(false))));

    let request = SearchRequest::new(vec![1.0, 0.1, 0.0, 0.0], 5)?
        .with_predicate(predicate)
        .with_options(SearchOptions::default().with_records(GetOptions::default().with_payload()));

    let outcome = index.search(request).await?;
    println!(
        "Matched {} hits (scanned {} tree key, visited {} partition(s)):",
        outcome.hits.len(),
        outcome.usage.scanned_tree_keys,
        outcome.usage.visited_partitions,
    );

    for hit in &outcome.hits {
        let id = String::from_utf8_lossy(hit.id());
        let payload = hit
            .record()
            .map(|record| match record.payload() {
                PayloadProjection::Present(bytes) => String::from_utf8_lossy(bytes).into_owned(),
                PayloadProjection::Absent => "<absent>".to_owned(),
                PayloadProjection::NotLoaded => "<not loaded>".to_owned(),
                _ => "<unknown>".to_owned(),
            })
            .unwrap_or_default();
        println!(
            "  id={id} distance={:.4} payload={payload:?}",
            hit.distance()
        );
    }

    runtime.shutdown().await?;
    Ok(())
}
