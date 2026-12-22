//! Process-local configuration and resource limits for [`crate::RocksDbBackend`].

use std::thread;

use ktann::api::{Error, ErrorKind, Result};

/// Process-local resource limits for one RocksDB adapter.
///
/// The blocking resource limit bounds concurrent in-flight native RocksDB reads
/// that may block on storage (snapshot point reads and empty-overlay scans not
/// served inline from the memtable or block cache, and write-overlay scans).
/// Commits run beside them, one group commit or SST ingestion at a time.
/// Neither read nor write transactions hold a blocking permit or worker thread
/// across `.await` points.
///
/// # Examples
///
/// ```
/// use ktann_rocksdb::RocksDbConfig;
///
/// let config = RocksDbConfig::default().with_blocking_resource_limit(4)?;
/// assert_eq!(config.blocking_resource_limit(), 4);
/// # Ok::<(), ktann::api::Error>(())
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct RocksDbConfig {
    blocking_resource_limit: usize,
}

impl Default for RocksDbConfig {
    fn default() -> Self {
        Self {
            blocking_resource_limit: thread::available_parallelism().map_or(1, usize::from),
        }
    }
}

impl RocksDbConfig {
    /// Sets the maximum number of concurrent in-flight native RocksDB reads
    /// that may block on storage.
    ///
    /// Such reads acquire one permit only for the duration of the native RocksDB
    /// call, without pinning a permit or worker thread across `.await` points.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when `limit` is zero.
    pub fn with_blocking_resource_limit(mut self, limit: usize) -> Result<Self> {
        if limit == 0 {
            return Err(Error::new(ErrorKind::InvalidArgument));
        }
        self.blocking_resource_limit = limit;
        Ok(self)
    }

    /// Returns the maximum number of concurrent native blocking slots.
    #[must_use]
    pub const fn blocking_resource_limit(&self) -> usize {
        self.blocking_resource_limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocking_limit_rejects_zero() {
        assert_eq!(
            RocksDbConfig::default()
                .with_blocking_resource_limit(0)
                .expect_err("zero limit")
                .kind(),
            ErrorKind::InvalidArgument,
        );
    }
}
