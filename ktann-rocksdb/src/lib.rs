//! RocksDB storage adapter for KTANN.
//!
//! This crate owns RocksDB transaction mechanics, physical key prefixes,
//! backend limits, error classification, and capabilities. Logical index
//! algorithms and persistent values remain in [`ktann`].
//!
//! # Ownership and lifecycle
//!
//! The caller configures `rocksdb::Options`, opens the database with
//! [`open_database`], then passes it (or an `Arc<OptimisticTransactionDB>`) to [`RocksDbBackend::new`] with a
//! [`BackendNamespace`]. [`RocksDbReadTxn`] owns its immutable native
//! snapshot directly without pinning a worker thread across `.await`, while
//! [`RocksDbWriteTxn`] runs on a lazily spawned reusable native actor bound by
//! [`RocksDbConfig::blocking_resource_limit`]. Call `Runtime::shutdown` (or
//! [`RocksDbBackend::shutdown`] when driving the adapter directly) to await
//! native cleanup before reopening or destroying the database.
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
//! let backend = RocksDbBackend::new(db, BackendNamespace::new("app")?)?;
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

#![forbid(unsafe_code)]

mod backend;
mod blocking;
mod config;
mod conflicts;
mod observe;

pub use backend::{
    BackendNamespace, RocksDbBackend, RocksDbReadTxn, RocksDbWriteTxn, open_database,
};
pub use config::RocksDbConfig;
