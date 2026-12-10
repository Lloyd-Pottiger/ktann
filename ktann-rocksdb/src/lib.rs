//! RocksDB storage adapter for KTANN.
//!
//! This crate owns RocksDB transaction mechanics, physical key prefixes,
//! backend limits, error classification, and capabilities. Logical index
//! algorithms and persistent values remain in [`ktann`].
//!
//! # Ownership and lifecycle
//!
//! The caller opens and configures `rocksdb::OptimisticTransactionDB` with an
//! explicit default column family whose options carry the add merge operator
//! from [`configure_column_family`] (see [`RocksDbBackend::new`]), then passes it
//! (or an `Arc<OptimisticTransactionDB>`) to [`RocksDbBackend::new`] with a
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
//! use rocksdb::{ColumnFamilyDescriptor, DEFAULT_COLUMN_FAMILY_NAME, OptimisticTransactionDB, Options};
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let mut options = Options::default();
//! options.create_if_missing(true);
//! ktann_rocksdb::configure_column_family(&mut options);
//! // Column-family settings (block cache, memtable, merge operator) come from
//! // the descriptor.
//! let default_cf = ColumnFamilyDescriptor::new(DEFAULT_COLUMN_FAMILY_NAME, options.clone());
//! let db = OptimisticTransactionDB::open_cf_descriptors(&options, dir.path(), [default_cf])?;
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
    BackendNamespace, RocksDbBackend, RocksDbReadTxn, RocksDbWriteTxn, configure_column_family,
};
pub use config::RocksDbConfig;
