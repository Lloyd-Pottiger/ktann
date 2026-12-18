//! WAL durability checks spanning a real process boundary.
//!
//! [`bulk_build_crash_boundaries_keep_receipted_and_published_data`] spawns
//! this binary as a crashing child and runs in CI. The two-phase probe below
//! is manual.
//!
//! Restarting an adapter over a reopened database in one process is evidence
//! of visibility, but only a fresh process proves that an acknowledged commit
//! (WAL enabled, `sync=true`) reached disk and is recovered on open. Run the
//! write phase, then run the verify phase from a new process against the same
//! database directory:
//!
//! ```sh
//! KTANN_ROCKSDB_DURABILITY_PHASE=write \
//!   KTANN_ROCKSDB_DURABILITY_PATH=/tmp/ktann-rocksdb-durability \
//!   cargo test -p ktann-rocksdb --test rocksdb_durability -- --ignored
//!
//! KTANN_ROCKSDB_DURABILITY_PHASE=verify \
//!   KTANN_ROCKSDB_DURABILITY_PATH=/tmp/ktann-rocksdb-durability \
//!   cargo test -p ktann-rocksdb --test rocksdb_durability -- --ignored
//! ```
//!
//! The write phase clears any previous database at the path before writing two
//! bounded keys; the verify phase destroys the database directory when it
//! finishes, so repeated runs stay isolated and cleaned up.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use ktann::api::{
    BulkBuildOptions, BulkBuildStatus, BulkWorkerOptions, ErrorKind, IndexConfig, Metric, Record,
    RuntimeConfig, VerifyOptions,
};
use ktann::bulk::UnitReceipt;
use ktann::runtime::Runtime;
use ktann::storage::backend::{Backend, ReadOps, WriteTxn};
use ktann_rocksdb::{BackendNamespace, RocksDbBackend};
use rocksdb::Options;

mod support;

use support::open_database;

const PHASE_ENV: &str = "KTANN_ROCKSDB_DURABILITY_PHASE";
const PATH_ENV: &str = "KTANN_ROCKSDB_DURABILITY_PATH";

/// The committed key/value probes the write phase stores and the verify phase
/// reads back.
const PROBE_ENTRIES: [(&[u8], &[u8]); 2] = [
    (b"committed-a", b"durable-a"),
    (b"committed-b", b"durable-b"),
];

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires write and verify phases in separate processes sharing one database path"]
async fn rocksdb_data_survives_process_restart() {
    let path = PathBuf::from(
        std::env::var(PATH_ENV).expect("KTANN_ROCKSDB_DURABILITY_PATH must name a directory"),
    );
    let namespace = BackendNamespace::new("ktann-issue-34-durability").expect("namespace");

    match std::env::var(PHASE_ENV).as_deref() {
        Ok("write") => {
            // Start from an empty directory so the probe cannot pass on data a
            // previous run left behind.
            if path.exists() {
                fs::remove_dir_all(&path).expect("clear previous durability database");
            }
            let backend = RocksDbBackend::new(open_database(&path), namespace);
            let mut transaction = backend.begin_write().await.expect("begin durable write");
            for (key, value) in PROBE_ENTRIES {
                transaction
                    .put(Bytes::from_static(key), Bytes::from_static(value))
                    .await
                    .expect("stage durable write");
            }
            transaction.commit().await.expect("commit durable write");
            // Crash instead of closing: the memtable is never flushed, so the
            // verify phase's open must recover the acknowledged commit from
            // the synced WAL alone.
            std::process::exit(0);
        }
        Ok("verify") => {
            let backend = RocksDbBackend::new(open_database(&path), namespace);
            let mut transaction = backend.begin_read().await.expect("begin durable read");
            for (key, value) in PROBE_ENTRIES {
                assert_eq!(
                    transaction
                        .get(Bytes::from_static(key))
                        .await
                        .expect("read durable value"),
                    Some(Bytes::from_static(value)),
                );
            }
            drop(transaction);
            // Consumes the adapter and releases the database handle (and its
            // lock) before the files are destroyed.
            backend.shutdown().await;
            // Remove the shared database so the next run starts from the same
            // clean state; destroy handles the RocksDB files and the directory
            // removal covers any leftover marker files.
            rocksdb::DB::destroy(&Options::default(), &path).expect("destroy durability database");
            if path.exists() {
                fs::remove_dir_all(&path).expect("remove durability directory");
            }
        }
        _ => panic!("{PHASE_ENV} must be `write` or `verify`"),
    }
}

#[path = "../../tests/support/bulk_driver.rs"]
mod bulk_driver;

const CRASH_PHASE_ENV: &str = "KTANN_ROCKSDB_BULK_CRASH_PHASE";
const CRASH_PATH_ENV: &str = "KTANN_ROCKSDB_BULK_CRASH_PATH";
const CRASH_INDEX: &str = "crash-boundary";
const CRASH_RECORDS: u64 = 600;
const CRASH_DIMENSION: usize = 8;

/// Opens the crash-boundary database with a process-local WAL buffer, so a
/// process exit loses every write the adapter has not flushed or synced,
/// as a power loss loses unsynced WAL bytes.
fn open_crash_database(path: &Path) -> ktann_rocksdb::RocksDbDatabase {
    let mut options = Options::default();
    options.create_if_missing(true);
    options.set_manual_wal_flush(true);
    support::open_database_with(path, &options)
}

fn crash_runtime(path: &Path) -> (Runtime<RocksDbBackend>, ktann_rocksdb::RocksDbDatabase) {
    let database = open_crash_database(&path.join("database"));
    let backend = RocksDbBackend::new(
        database.clone(),
        BackendNamespace::new("ktann-bulk-crash").expect("namespace"),
    );
    let runtime = Runtime::new(
        backend,
        RuntimeConfig::default()
            .with_maintenance(0, 1)
            .expect("maintenance"),
    )
    .expect("runtime");
    (runtime, database)
}

fn crash_records() -> Arc<Vec<Record>> {
    Arc::new(
        (0..CRASH_RECORDS)
            .map(|id| {
                let vector = (0..CRASH_DIMENSION)
                    .map(|axis| ((id * 31 + axis as u64 * 17) % 101) as f32)
                    .collect::<Vec<_>>();
                Record::new(
                    Bytes::copy_from_slice(&id.to_be_bytes()),
                    vector,
                    Vec::new(),
                )
                .expect("record")
            })
            .collect(),
    )
}

fn crash_worker(path: &Path) -> BulkWorkerOptions {
    let workspace = path.join("worker");
    fs::create_dir_all(&workspace).expect("worker workspace");
    // Small transactions split every unit into many chunk commits.
    BulkWorkerOptions::new()
        .with_workspace(workspace)
        .and_then(|worker| worker.with_txn_limits(64, 16 * 1024))
        .expect("worker options")
}

/// Child half of [`bulk_build_crash_boundaries_keep_receipted_and_published_data`]:
/// runs every Build Unit, persists the receipts the way an external engine
/// would, optionally publishes, and then exits without closing the database.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "child process spawned by bulk_build_crash_boundaries_keep_receipted_and_published_data"]
async fn bulk_build_crash_child() {
    // Only the parent test sets the phase; any other `--ignored` run is a no-op.
    let Ok(phase) = std::env::var(CRASH_PHASE_ENV) else {
        return;
    };
    let path = PathBuf::from(std::env::var(CRASH_PATH_ENV).expect("crash path"));
    let (runtime, _database) = crash_runtime(&path);
    let config = IndexConfig::new(CRASH_DIMENSION, Metric::L2)
        .and_then(|config| config.with_leaf_partition_entries(4, 16))
        .expect("index config");
    let job = runtime
        .start_bulk_build(CRASH_INDEX, config)
        .await
        .expect("start bulk build");
    let receipts = bulk_driver::load(
        &job,
        crash_records(),
        BulkBuildOptions::new(),
        &crash_worker(&path),
    )
    .await
    .expect("run every unit");
    let encoded: Vec<u8> = receipts
        .iter()
        .flat_map(|receipt| {
            let bytes = receipt.to_bytes().expect("encode receipt");
            let mut framed = (bytes.len() as u32).to_le_bytes().to_vec();
            framed.extend_from_slice(&bytes);
            framed
        })
        .collect();
    fs::write(path.join("receipts"), encoded).expect("persist receipts");
    match phase.as_str() {
        "units" => {}
        "published" => {
            job.publish(receipts).await.expect("publish");
        }
        _ => panic!("unknown crash phase"),
    }
    // Crash: unflushed WAL bytes are lost with the process.
    std::process::exit(0);
}

fn read_receipts(path: &Path) -> Vec<UnitReceipt> {
    let bytes = fs::read(path.join("receipts")).expect("read receipts");
    let mut receipts = Vec::new();
    let mut rest = bytes.as_slice();
    while !rest.is_empty() {
        let (len, tail) = rest.split_at(4);
        let len = u32::from_le_bytes(len.try_into().expect("length")) as usize;
        let (receipt, tail) = tail.split_at(len);
        receipts.push(UnitReceipt::from_bytes(receipt).expect("decode receipt"));
        rest = tail;
    }
    receipts
}

/// A crash after Build Units return their receipts loses none of their
/// writes, so the hidden index publishes from those receipts and verifies;
/// a crash after publication loses nothing.
#[tokio::test(flavor = "multi_thread")]
async fn bulk_build_crash_boundaries_keep_receipted_and_published_data() {
    for phase in ["units", "published"] {
        let directory = tempfile::tempdir().expect("crash directory");
        let status = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "bulk_build_crash_child",
                "--ignored",
                "--nocapture",
            ])
            .env(CRASH_PHASE_ENV, phase)
            .env(CRASH_PATH_ENV, directory.path())
            .status()
            .expect("spawn crash child");
        assert!(status.success(), "crash child failed in phase {phase}");

        let (runtime, database) = crash_runtime(directory.path());
        assert!(
            database
                .live_files()
                .expect("live files after crash")
                .iter()
                .any(|file| file.level == 6),
            "phase {phase}: Bulk Build should have ingested SSTs into L6 before the crash"
        );
        let index = if phase == "units" {
            assert_eq!(
                runtime.open_index(CRASH_INDEX).await.unwrap_err().kind(),
                ErrorKind::IndexBuilding,
                "an unpublished build stays hidden"
            );
            let job = runtime
                .open_bulk_build(CRASH_INDEX)
                .await
                .expect("reopen bulk build");
            assert_eq!(
                job.status().await.expect("status"),
                BulkBuildStatus::Building
            );
            job.publish(read_receipts(directory.path()))
                .await
                .expect("publish persisted receipts")
        } else {
            runtime
                .open_index(CRASH_INDEX)
                .await
                .expect("open published index")
        };
        let verified = index
            .verify(VerifyOptions::default())
            .await
            .expect("verify");
        assert!(
            verified.complete && verified.issues.is_empty(),
            "phase {phase}: {:?}",
            verified.issues
        );
        assert_eq!(
            verified.objects.vector_records, CRASH_RECORDS,
            "phase {phase}"
        );
        runtime.shutdown().await.expect("shutdown");
    }
}
