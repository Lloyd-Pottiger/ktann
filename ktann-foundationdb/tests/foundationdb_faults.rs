//! FoundationDB-specific commit-outcome fault checks against a real cluster.

use std::time::{Duration, Instant};

use bytes::Bytes;
use foundationdb::api::{FdbApiBuilder, NetworkAutoStop};
use foundationdb::options::{DatabaseOption, NetworkOption};
use foundationdb::{Database, FdbError};
use ktann::api::ErrorKind;
use ktann::storage::backend::{Backend, ReadOps, WriteTxn};
use ktann_foundationdb::{BackendNamespace, FoundationDbBackend};

mod support;

use support::clear_test_keys;

const MAX_BUGGIFIED_COMMITS: usize = 256;

#[expect(
    unsafe_code,
    reason = "the FoundationDB binding requires one process-global network boot"
)]
fn boot_foundationdb_for_faults() -> NetworkAutoStop {
    let network = FdbApiBuilder::default()
        .build()
        .expect("initialize FoundationDB API")
        .set_option(NetworkOption::ClientBuggifySectionActivatedProbability(100))
        .expect("activate client buggify sections")
        .set_option(NetworkOption::ClientBuggifySectionFiredProbability(25))
        .expect("bound client buggify firing probability");

    // SAFETY: this integration-test binary contains one test, so it starts the
    // process-global network exactly once and retains the guard until every
    // FoundationDB object has been dropped.
    unsafe { network.boot() }.expect("boot FoundationDB network")
}

#[expect(
    unsafe_code,
    reason = "FoundationDB explicitly permits Client Buggify runtime control"
)]
fn set_client_buggify(enabled: bool) {
    let option = if enabled {
        NetworkOption::ClientBuggifyEnable
    } else {
        NetworkOption::ClientBuggifyDisable
    };
    // SAFETY: Client Buggify is the FoundationDB-supported runtime fault-test
    // switch. This process owns the one initialized network and calls no other
    // process-global FoundationDB configuration concurrently.
    unsafe { option.apply() }.expect("set client buggify state");
}

/// Commits unique keys under Client Buggify until one commit that reported
/// `CommitOutcomeUnknown` from `native_code` is found applied within
/// `landing_window` of the report.
///
/// Client Buggify injects the same commit errors as the production client.
/// Attempts are bounded; each key is unique so an unknown result can be
/// classified afterward without retrying or overwriting that mutation.
async fn observe_applied_unknown_commit(
    backend: &FoundationDbBackend,
    native_code: i32,
    landing_window: Duration,
) {
    for attempt in 0..MAX_BUGGIFIED_COMMITS {
        let key = Bytes::from(format!("unknown-{native_code}-{attempt:03}").into_bytes());
        set_client_buggify(true);
        let mut transaction = backend.begin_write().await.expect("begin faulted write");
        transaction
            .put(key.clone(), Bytes::from_static(b"committed"))
            .await
            .expect("stage faulted write");
        let committed = transaction.commit().await;
        set_client_buggify(false);

        let Err(error) = committed else { continue };
        let observed_code = std::error::Error::source(&error)
            .and_then(|source| source.downcast_ref::<FdbError>())
            .map(|source| source.code());
        match error.kind() {
            ErrorKind::RetryableAbort => {}
            ErrorKind::CommitOutcomeUnknown => {
                if observed_code == Some(native_code)
                    && becomes_visible(backend, &key, landing_window).await
                {
                    return;
                }
            }
            kind => panic!(
                "unexpected commit error category: {kind:?} (native FDB code: {observed_code:?})"
            ),
        }
    }
    panic!("no applied {native_code} commit within {MAX_BUGGIFIED_COMMITS} bounded attempts");
}

/// Polls fresh snapshots until `key` exists or `window` elapses.
async fn becomes_visible(backend: &FoundationDbBackend, key: &Bytes, window: Duration) -> bool {
    let deadline = Instant::now() + window;
    loop {
        let mut read = backend.begin_read().await.expect("read unknown outcome");
        let value = read.get(key.clone()).await.expect("get unknown outcome");
        if value.is_some() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a local FoundationDB 7.3 client and cluster"]
async fn foundationdb_maps_applied_unknown_commit_outcomes() {
    let _network = boot_foundationdb_for_faults();
    let cluster_file = std::env::var("FDB_CLUSTER_FILE").ok();
    let database = Database::new(cluster_file.as_deref()).expect("open FoundationDB");
    let timeout_database = Database::new(cluster_file.as_deref()).expect("open FoundationDB");
    // Client Buggify injects `transaction_timed_out` only into transactions
    // that have a timeout; this one is too long to elapse by itself.
    timeout_database
        .set_option(DatabaseOption::TransactionTimeout(60_000))
        .expect("set transaction timeout");
    let namespace = BackendNamespace::new("ktann-issue-20-commit-faults").expect("namespace");
    let backend = FoundationDbBackend::new(database, namespace.clone());
    let timeout_backend = FoundationDbBackend::new(timeout_database, namespace);

    clear_test_keys(&backend).await;
    // commit_unknown_result is reported once the commit is no longer in flight.
    observe_applied_unknown_commit(&backend, 1021, Duration::ZERO).await;
    // transaction_timed_out leaves the commit in flight; the injected fault
    // lands it up to five seconds after the report.
    observe_applied_unknown_commit(&timeout_backend, 1031, Duration::from_secs(8)).await;
    clear_test_keys(&backend).await;
}
