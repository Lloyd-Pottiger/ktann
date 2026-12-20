//! Persistent RocksDB index lifecycle: create, write, shut down, reopen, search, and verify.

use std::error::Error;

use bytes::Bytes;
use ktann::api::{
    IndexConfig, Metric, Mutation, Record, RuntimeConfig, SearchRequest, VerifyOptions,
};
use ktann::runtime::Runtime;
use ktann_rocksdb::{BackendNamespace, RocksDbBackend};
use rocksdb::Options;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let dir = tempfile::tempdir()?;
    let namespace = BackendNamespace::new("demo")?;

    // Phase 1: create an index on RocksDB, commit records, and shut down cleanly.
    {
        let mut options = Options::default();
        options.create_if_missing(true);
        let db = ktann_rocksdb::open_database(&options, dir.path())?;
        let backend = RocksDbBackend::new(db, namespace.clone());
        let runtime = Runtime::new(backend, RuntimeConfig::default())?;

        let index = runtime
            .create_index("documents", IndexConfig::new(4, Metric::Cosine)?)
            .await?;

        let mutations = vec![
            Mutation::Insert(Record::new(
                Bytes::from_static(b"alpha"),
                vec![1.0, 0.0, 0.0, 0.0],
                vec![],
            )?),
            Mutation::Insert(Record::new(
                Bytes::from_static(b"beta"),
                vec![0.0, 1.0, 0.0, 0.0],
                vec![],
            )?),
            Mutation::Insert(Record::new(
                Bytes::from_static(b"gamma"),
                vec![0.8, 0.6, 0.0, 0.0],
                vec![],
            )?),
        ];
        index.batch_mutate(mutations).await?;

        let first_pass = index
            .search(SearchRequest::new(vec![0.9, 0.4, 0.0, 0.0], 2)?)
            .await?;
        println!("Before reopen: {} hits", first_pass.hits.len());

        runtime.shutdown().await?;
    }

    // Phase 2: reopen the same RocksDB directory and query the persisted index.
    {
        let options = Options::default();
        let db = ktann_rocksdb::open_database(&options, dir.path())?;
        let backend = RocksDbBackend::new(db, namespace);
        let runtime = Runtime::new(backend, RuntimeConfig::default())?;

        let index = runtime.open_index("documents").await?;
        let reopened = index
            .search(SearchRequest::new(vec![0.9, 0.4, 0.0, 0.0], 2)?)
            .await?;
        println!("After reopen: {} hits", reopened.hits.len());
        for hit in &reopened.hits {
            println!(
                "  id={} distance={:.4}",
                String::from_utf8_lossy(hit.id()),
                hit.distance(),
            );
        }

        let audit = index.verify(VerifyOptions::default()).await?;
        assert!(audit.complete && audit.issues.is_empty());
        println!("Persistent index verified cleanly.");

        runtime.shutdown().await?;
    }

    Ok(())
}
