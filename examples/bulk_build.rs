//! Resumable Bulk Build with atomic publication, filtered search, and read-only verification.

use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkWorkerOptions, DataType, FieldId, FieldSchema, IndexConfig, Metric,
    Predicate, Record, RuntimeConfig, SearchRequest, Value, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann_memory::MemoryBackend;

fn synthetic_dataset(count: usize) -> ktann::api::Result<Arc<[Record]>> {
    let mut records = Vec::with_capacity(count);
    for idx in 0..count {
        let category = if idx % 2 == 0 { "books" } else { "music" };
        let angle = (idx as f32) * 0.05;
        let vector = vec![
            angle.cos(),
            angle.sin(),
            ((idx % 10) as f32) * 0.1,
            ((idx / 10) as f32) * 0.05,
        ];
        let record = Record::new(
            Bytes::from(format!("item-{idx:04}")),
            vector,
            vec![Value::string(category)?, Value::I64(idx as i64)],
        )?;
        records.push(record);
    }
    Ok(Arc::from(records))
}

#[tokio::main]
async fn main() -> ktann::api::Result<()> {
    let runtime = Runtime::new(MemoryBackend::new(), RuntimeConfig::default())?;

    let category = FieldId(0);
    let config = IndexConfig::new(4, Metric::L2)?
        .with_fields(vec![
            FieldSchema::new("category", DataType::String)?,
            FieldSchema::new("rank", DataType::I64)?,
        ])?
        .with_tree_key_fields(vec![category])?;

    // Reserve a hidden Building index, then stream a re-iterable source into Bulk Build.
    let job = runtime.start_bulk_build("catalog", config).await?;
    let dataset = synthetic_dataset(200)?;

    let source = {
        let dataset = Arc::clone(&dataset);
        move || {
            let dataset = Arc::clone(&dataset);
            (0..dataset.len()).map(move |idx| Ok(dataset[idx].clone()))
        }
    };

    let build_options = BulkBuildOptions::new().with_refinement_rounds(2)?;
    let worker_options = BulkWorkerOptions::new();

    let (index, report) = job
        .complete_with_report(source, build_options, worker_options)
        .await?;
    println!(
        "Published {} records across {} trees and {} partitions (in_memory_mode={}).",
        report.records, report.trees, report.partitions, report.in_memory_mode,
    );

    let search = SearchRequest::new(vec![1.0, 0.0, 0.0, 0.0], 3)?
        .with_predicate(Predicate::eq(category, Value::string("books")?));
    let outcome = index.search(search).await?;
    for hit in &outcome.hits {
        println!(
            "  hit={} distance={:.4}",
            String::from_utf8_lossy(hit.id()),
            hit.distance(),
        );
    }

    let audit = index.verify(VerifyOptions::default()).await?;
    assert!(audit.complete, "expected complete verification audit");
    assert!(audit.issues.is_empty(), "unexpected verification issues");
    println!("Verify passed with 0 issues.");

    runtime.shutdown().await?;
    Ok(())
}
