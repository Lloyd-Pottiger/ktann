//! Process-local configuration and resource limits for [`crate::RocksDbBackend`].

use std::thread;

use ktann::api::{Error, ErrorKind, Result};
use tokio::sync::Semaphore;

/// Process-local resource limits for one RocksDB adapter.
///
/// The blocking resource limit bounds concurrent in-flight native RocksDB calls
/// that may block on storage (snapshot reads not served inline, which probe
/// point batches of at most 1,024 keys in 256-key cooperative chunks from the
/// memtable or block cache up to the first miss; scans; `sync_commits` WAL
/// syncs; active group-commit syncs; and SST ingestions). Neither read nor
/// write transactions hold a blocking permit or worker thread across `.await`
/// points.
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
    /// Sets the maximum number of concurrent in-flight native RocksDB calls
    /// that may block on storage.
    ///
    /// Such snapshot reads and active group-commit leaders acquire one permit only
    /// for the duration of the native RocksDB call, without pinning a permit
    /// or worker thread across `.await` points.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::InvalidArgument`] when `limit` is zero or exceeds
    /// Tokio's semaphore capacity.
    pub fn with_blocking_resource_limit(mut self, limit: usize) -> Result<Self> {
        if limit == 0 || limit > Semaphore::MAX_PERMITS {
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
    fn blocking_limit_rejects_values_outside_the_semaphore_domain() {
        assert_eq!(
            RocksDbConfig::default()
                .with_blocking_resource_limit(0)
                .expect_err("zero limit")
                .kind(),
            ErrorKind::InvalidArgument,
        );
        assert_eq!(
            RocksDbConfig::default()
                .with_blocking_resource_limit(Semaphore::MAX_PERMITS + 1)
                .expect_err("oversized limit")
                .kind(),
            ErrorKind::InvalidArgument,
        );
    }
}
