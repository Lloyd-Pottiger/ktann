//! Complete Bulk Build durability and publication against FoundationDB.
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use foundationdb::Database;
use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};
mod support;
use support::{boot_foundationdb, clear_test_keys};

#[path = "../../tests/support/bulk_load_adapter.rs"]
mod bulk_load_adapter;

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
        std::fs::create_dir(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires a local FoundationDB 7.3 client and cluster"]
async fn foundationdb_fenced_bulk_load_survives_reopen() {
    let _network = boot_foundationdb();
    let cluster_file = std::env::var("FDB_CLUSTER_FILE").ok();
    let backend = || {
        FoundationDbBackend::new(
            Database::new(cluster_file.as_deref()).unwrap(),
            BackendNamespace::new("ktann-bulk-load-verify").unwrap(),
        )
    };
    clear_test_keys(&backend()).await;
    let directory = TempDirGuard::new("ktann-fdb-bulk-load");
    bulk_load_adapter::exercise(backend, directory.path()).await;
    clear_test_keys(&backend()).await;
}
