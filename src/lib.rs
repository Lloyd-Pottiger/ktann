//! K-means Tree Approximate Nearest Neighbor.
//!
//! KTANN is an embeddable vector-index library backed by transactional
//! key-value storage. The crate owns the backend-neutral API, algorithms,
//! logical storage, and persistent codecs.
//!
//! # Public modules and handle lifecycle
//!
//! - [`api`]: configuration, record/schema/predicate types, errors, and
//!   [`Index`](api::Index) / [`BulkBuildJob`](api::BulkBuildJob) handles.
//! - [`runtime`]: process-local [`Runtime`](runtime::Runtime) admission,
//!   lifecycle, maintenance scheduling, and orderly shutdown.
//! - [`bulk`]: caller-owned segmented [`InputSnapshot`](bulk::InputSnapshot)
//!   capture and Bulk Build verification helpers.
//! - [`storage`]: the backend-neutral transactional KV seam
//!   ([`storage::backend`], [`storage::TransactionSize`], and
//!   [`storage::keys::KeyRange`]) implemented by storage adapters.
//!
//! Applications construct a [`Runtime`](runtime::Runtime) over a storage
//! adapter, create or open [`Index`](api::Index) handles (which retain runtime
//! ownership until dropped), and call [`Runtime::shutdown`](runtime::Runtime::shutdown)
//! before tearing down the underlying backend.
//!
//! Public request values validate independently from storage and Search:
//!
//! ```
//! use std::sync::Arc;
//!
//! use bytes::Bytes;
//! use ktann::api::{
//!     DataType, FieldSchema, IndexConfig, Metric, Record, SearchRequest, Value,
//! };
//!
//! let config = IndexConfig::new(3, Metric::Cosine)?
//!     .with_fields(vec![FieldSchema::new("published", DataType::Bool)?])?;
//! let mut record = Record::new(
//!     Bytes::from_static(b"article-1"),
//!     Arc::from([1.0_f32, 0.0, 0.0]),
//!     vec![Value::Bool(true)],
//! )?;
//! record.validate(config.dimension(), config.fields())?;
//!
//! let search = SearchRequest::new(vec![1.0_f32, 0.0, 0.0], 10)?;
//! search.validate(&config, Default::default())?;
//! # Ok::<(), ktann::api::Error>(())
//! ```

pub mod api;
#[cfg(feature = "benchmark")]
pub mod benchmark;
pub mod bulk;
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod maintenance;
#[cfg(not(feature = "test-support"))]
pub(crate) mod maintenance;
mod observe;
pub mod runtime;
mod search;
pub mod storage;

/// Internal controls for adapter and fault-injection tests.
#[cfg(feature = "test-support")]
#[doc(hidden)]
pub mod test_support;
