//! Helpers shared by the RocksDB adapter test binaries.
//!
//! Each integration-test file is its own crate and includes this module with
//! `mod support;`, mirroring how the adapter crates share the core crate's
//! `tests/support/` files by path.

// Each test binary uses a subset of these helpers.
#![allow(dead_code)]

use std::path::Path;

use bytes::Bytes;
use ktann::storage::keys::KeyRange;
use rocksdb::{
    ColumnFamilyDescriptor, DEFAULT_COLUMN_FAMILY_NAME, OptimisticTransactionDB, Options,
};

/// Builds a static key or value fixture.
pub fn key(value: &'static [u8]) -> Bytes {
    Bytes::from_static(value)
}

/// Builds the `[start, end)` range fixture.
pub fn range(start: &[u8], end: &[u8]) -> KeyRange {
    KeyRange::new(start.to_vec(), end.to_vec())
}

/// Opens one database at `path`, creating it when missing.
pub fn open_database(path: &Path) -> OptimisticTransactionDB {
    let mut options = Options::default();
    options.create_if_missing(true);
    open_database_with(path, &options)
}

/// Opens one database at `path` with an explicit default column family
/// configured by `options`, as `RocksDbBackend` requires.
pub fn open_database_with(path: &Path, options: &Options) -> OptimisticTransactionDB {
    let mut cf_options = options.clone();
    ktann_rocksdb::configure_column_family(&mut cf_options);
    let default_cf = ColumnFamilyDescriptor::new(DEFAULT_COLUMN_FAMILY_NAME, cf_options);
    OptimisticTransactionDB::open_cf_descriptors(options, path, [default_cf]).expect("open RocksDB")
}
