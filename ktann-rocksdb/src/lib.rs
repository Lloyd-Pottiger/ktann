//! RocksDB storage adapter for KTANN.
//!
//! This crate owns RocksDB transaction mechanics, physical key prefixes,
//! backend limits, and error classification. Logical index
//! algorithms and persistent values remain in [`ktann`].
//!
//! # Ownership and lifecycle
//!
//! The caller configures `rocksdb::Options`, opens the database with
//! [`open_database`], and passes the resulting [`RocksDbDatabase`] (which
//! clones cheaply via `Arc`) to [`RocksDbBackend::new`] with a
//! [`BackendNamespace`]. Both [`RocksDbReadTxn`] and [`RocksDbWriteTxn`] own
//! immutable native snapshots directly without pinning a worker thread or
//! blocking permit across `.await`. Point reads of at most 1,024 keys run
//! inline while the memtable or block cache serves them, up to the first miss;
//! each native read that may block on storage (point-read and scan fallbacks,
//! and write-overlay scans) acquires one short-lived permit bounded by
//! [`RocksDbConfig::blocking_resource_limit`]. Group commits and Bulk Build SST
//! ingestions run beside that limit, one at a time.
//! Call `Runtime::shutdown` (or [`RocksDbBackend::shutdown`] when driving the
//! adapter directly) to await in-flight native calls before reopening or
//! destroying the database.
//!
//! # Example
//!
//! ```no_run
//! use bytes::Bytes;
//! use ktann::api::{IndexConfig, Metric, Record, RuntimeConfig, SearchRequest};
//! use ktann::runtime::Runtime;
//! use ktann_rocksdb::{BackendNamespace, RocksDbBackend};
//! use rocksdb::Options;
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let mut options = Options::default();
//! options.create_if_missing(true);
//! let db = ktann_rocksdb::open_database(&options, dir.path())?;
//! let backend = RocksDbBackend::new(db, BackendNamespace::new("app")?);
//! let runtime = Runtime::new(backend, RuntimeConfig::default())?;
//!
//! let index = runtime
//!     .create_index("vectors", IndexConfig::new(3, Metric::L2)?)
//!     .await?;
//! index
//!     .insert(Record::new(
//!         Bytes::from_static(b"first"),
//!         vec![1.0, 0.0, 0.0],
//!         vec![],
//!     )?)
//!     .await?;
//! let outcome = index
//!     .search(SearchRequest::new(vec![1.0, 0.0, 0.0], 1)?)
//!     .await?;
//! assert_eq!(outcome.hits.len(), 1);
//!
//! runtime.shutdown().await?;
//! # Ok(())
//! # }
//! ```

mod backend;
mod blocking;
mod bulk_ingest;
mod config;
mod conflicts;
mod observe;

pub use backend::{
    BackendNamespace, RocksDbBackend, RocksDbDatabase, RocksDbReadTxn, RocksDbWriteTxn,
    open_database,
};
pub use bulk_ingest::{RocksDbBulkRun, RocksDbBulkRunWriter};
pub use config::RocksDbConfig;
