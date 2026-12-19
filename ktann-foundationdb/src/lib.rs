//! FoundationDB storage adapter for KTANN.
//!
//! This crate owns FoundationDB transaction mechanics, physical key prefixes,
//! backend limits, and error classification. Logical index
//! algorithms and persistent values remain in [`ktann`].
//!
//! # Ownership and lifecycle
//!
//! The embedding process owns the FoundationDB network lifecycle, must start it
//! once before creating a `foundationdb::Database`, and must keep the network
//! guard alive longer than every [`FoundationDbBackend`] and open `Runtime`.
//! Call `Runtime::shutdown` before dropping the FoundationDB database and
//! network guard.
//!
//! # Example
//!
//! ```no_run
//! use bytes::Bytes;
//! use foundationdb::Database;
//! use ktann::api::{IndexConfig, Metric, Record, RuntimeConfig, SearchRequest};
//! use ktann::runtime::Runtime;
//! use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};
//!
//! async fn run(database: Database) -> ktann::api::Result<()> {
//!     let namespace = BackendNamespace::new("app")?;
//!     let backend = FoundationDbBackend::new(database, namespace);
//!     let runtime = Runtime::new(backend, RuntimeConfig::default())?;
//!
//!     let index = runtime
//!         .create_index("vectors", IndexConfig::new(3, Metric::L2)?)
//!         .await?;
//!     index
//!         .insert(Record::new(
//!             Bytes::from_static(b"first"),
//!             vec![1.0, 0.0, 0.0],
//!             vec![],
//!         )?)
//!         .await?;
//!     let outcome = index
//!         .search(SearchRequest::new(vec![1.0, 0.0, 0.0], 1)?)
//!         .await?;
//!     assert_eq!(outcome.hits.len(), 1);
//!
//!     runtime.shutdown().await?;
//!     Ok(())
//! }
//! ```

#![forbid(unsafe_code)]

mod backend;
mod observe;

pub use backend::{
    BackendNamespace, FoundationDbBackend, FoundationDbConfig, FoundationDbReadTxn,
    FoundationDbWriteTxn,
};
