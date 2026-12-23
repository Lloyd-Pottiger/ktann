//! Cache release for Logical Indexes that another Runtime dropped.
//!
//! A read-only Runtime runs no maintenance, so it learns of a remote drop only
//! from the operations and opens its callers make. Each test serves an index
//! from one Runtime while another one sharing the backend drops or rebuilds it.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use ktann::api::{
    Error, ErrorKind, GetOptions, Index, IndexConfig, LogicalIndexId, Metric, Mutation, Record,
    RuntimeConfig, SearchRequest,
};
use ktann::runtime::Runtime;
use ktann::storage::backend::Backend;
use tokio::sync::Semaphore;

use crate::support::MemoryBackend;
use crate::support::hook_backend::{HookBackend, ReadHookEvent};
use crate::support::topology_probe::{backend, rid};

const RECORDS: u8 = 32;

/// A Runtime that builds and drops indexes for another Runtime to serve.
fn writer(backend: &MemoryBackend) -> Runtime<MemoryBackend> {
    let config = RuntimeConfig::default()
        .with_maintenance(0, 0)
        .expect("valid runtime config");
    Runtime::new(backend.clone(), config).expect("writer")
}

fn reader<B: Backend>(backend: B) -> Runtime<B> {
    Runtime::new(backend, RuntimeConfig::read_only()).expect("reader")
}

/// Creates `name` with the same contents every time, so that every build of it
/// caches the same number of bytes.
async fn build(writer: &Runtime<MemoryBackend>, name: &str) -> LogicalIndexId {
    let config = IndexConfig::new(1, Metric::L2).expect("valid config");
    let index = writer.create_index(name, config).await.expect("create");
    let records = (0..RECORDS).map(|id| {
        let record = Record::new(rid(id), Arc::from([f32::from(id)]), vec![]);
        Mutation::Insert(record.expect("valid record"))
    });
    index.batch_mutate(records.collect()).await.expect("insert");
    index.logical_index_id()
}

async fn rebuild(writer: &Runtime<MemoryBackend>, name: &str) -> LogicalIndexId {
    writer.drop_index(name).await.expect("drop");
    build(writer, name).await
}

async fn search<B: Backend>(index: &Index<B>) -> Result<(), Error> {
    let request = SearchRequest::new([3.0_f32], 3).expect("request");
    let outcome = index.search(request).await?;
    assert_eq!(outcome.hits[0].id(), &rid(3));
    Ok(())
}

/// Opens `name`, warms its cache entries, and returns the handle with their size.
async fn serve<B: Backend>(reader: &Runtime<B>, name: &str) -> (Index<B>, u64) {
    let index = reader.open_index(name).await.expect("open");
    search(&index).await.expect("search");
    let bytes = reader.cached_index_bytes(index.logical_index_id());
    assert!(bytes > 0, "a search caches the bodies it reads");
    (index, bytes)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reopening_a_rebuilt_name_releases_the_replaced_index() {
    let backend = backend();
    let writer = writer(&backend);
    let neighbor = build(&writer, "neighbor").await;
    build(&writer, "rebuilt").await;
    // Without a periodic sweep, maintenance does not read an idle index again.
    let maintaining = RuntimeConfig::default()
        .with_background_hint_sweep(None)
        .expect("valid runtime config");

    for (config, keep_old_handle) in [
        (RuntimeConfig::read_only(), true),
        (RuntimeConfig::read_only(), false),
        (maintaining, false),
    ] {
        let reader = Runtime::new(backend.clone(), config).expect("reader");
        let (_neighbor, neighbor_bytes) = serve(&reader, "neighbor").await;
        let (old, bytes) = serve(&reader, "rebuilt").await;
        let old_id = old.logical_index_id();
        let kept = keep_old_handle.then_some(old);
        rebuild(&writer, "rebuilt").await;

        let (new, new_bytes) = serve(&reader, "rebuilt").await;
        assert_ne!(new.logical_index_id(), old_id);
        assert_eq!(new_bytes, bytes);
        assert_eq!(
            reader.cached_index_bytes(old_id),
            0,
            "keep_old_handle: {keep_old_handle}"
        );
        assert_eq!(reader.cached_index_bytes(neighbor), neighbor_bytes);
        drop(kept);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn any_operation_on_a_handle_that_outlived_its_index_releases_it() {
    let backend = backend();
    let (writer, reader) = (writer(&backend), reader(backend));
    let neighbor = build(&writer, "neighbor").await;
    let (_neighbor, neighbor_bytes) = serve(&reader, "neighbor").await;

    for operation in ["search", "get", "delete"] {
        build(&writer, "dropped").await;
        let (index, _) = serve(&reader, "dropped").await;
        writer.drop_index("dropped").await.expect("drop");

        let error = match operation {
            "search" => search(&index).await.expect_err("dropped"),
            "get" => {
                let get = index.get(rid(1), GetOptions::default());
                get.await.expect_err("dropped")
            }
            _ => index.delete(rid(1)).await.expect_err("dropped"),
        };
        assert_eq!(error.kind(), ErrorKind::IndexNotFound, "{operation}");
        let dead = reader.cached_index_bytes(index.logical_index_id());
        assert_eq!(dead, 0, "{operation}");
        assert_eq!(reader.cached_index_bytes(neighbor), neighbor_bytes);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn opening_a_dropped_name_releases_the_index_it_had() {
    let backend = backend();
    let (writer, reader) = (writer(&backend), reader(backend));
    let id = build(&writer, "dropped").await;
    serve(&reader, "dropped").await;
    writer.drop_index("dropped").await.expect("drop");

    let error = reader.open_index("dropped").await.expect_err("dropped");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    assert_eq!(reader.cached_index_bytes(id), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dropping_a_name_releases_what_it_had_whoever_dropped_that() {
    let backend = backend();
    let (writer, reader) = (writer(&backend), reader(backend));
    for remotely_rebuilt in [false, true] {
        let id = build(&writer, "dropped").await;
        serve(&reader, "dropped").await;
        writer.drop_index("dropped").await.expect("remote drop");
        if remotely_rebuilt {
            build(&writer, "dropped").await;
        }
        reader.drop_index("dropped").await.expect("local drop");
        let dead = reader.cached_index_bytes(id);
        assert_eq!(dead, 0, "remotely_rebuilt: {remotely_rebuilt}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_maintenance_sweep_releases_an_index_nobody_uses_again() {
    let backend = backend();
    let writer = writer(&backend);
    let id = build(&writer, "dropped").await;
    let config = RuntimeConfig::default()
        .with_background_hint_sweep(Some(Duration::from_millis(10)))
        .expect("valid runtime config");
    let reader = Runtime::new(backend, config).expect("reader");
    serve(&reader, "dropped").await;
    writer.drop_index("dropped").await.expect("drop");

    tokio::time::timeout(Duration::from_secs(10), async {
        while reader.cached_index_bytes(id) > 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("a sweep notices the drop");
}

/// Failures that do not prove a drop leave the cache alone: a backend error, an
/// exhausted retry, a missing record or other name, and a `Building` index.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_live_index_keeps_its_entries_through_failures_and_reopens() {
    let backend = backend();
    let writer = writer(&backend);
    let fault = Arc::new(Mutex::new(None));
    let reader = reader(HookBackend::new(backend).on_before_read({
        let fault = Arc::clone(&fault);
        move || {
            let fault: Option<ErrorKind> = *fault.lock().expect("fault");
            async move { fault.map_or(Ok(()), |kind| Err(Error::new(kind))) }
        }
    }));
    let id = build(&writer, "live").await;
    let (index, bytes) = serve(&reader, "live").await;

    for kind in [ErrorKind::Backend, ErrorKind::RetryableAbort] {
        *fault.lock().expect("fault") = Some(kind);
        search(&index).await.expect_err("search fault");
        reader.open_index("live").await.expect_err("open fault");
        let get = index.get(rid(1), GetOptions::default());
        get.await.expect_err("get fault");
        assert_eq!(reader.cached_index_bytes(id), bytes, "{kind:?}");
    }
    *fault.lock().expect("fault") = None;

    let missing = reader.open_index("never-created").await;
    assert_eq!(
        missing.expect_err("missing").kind(),
        ErrorKind::IndexNotFound
    );
    let absent = index.get(Bytes::from_static(b"absent"), GetOptions::default());
    assert!(absent.await.expect("get").is_none());
    serve(&reader, "live").await;
    assert_eq!(reader.cached_index_bytes(id), bytes);

    writer.drop_index("live").await.expect("drop");
    let config = IndexConfig::new(1, Metric::L2).expect("valid config");
    let job = writer.start_bulk_build("live", config).await;
    job.expect("reserve");
    let building = reader.open_index("live").await.expect_err("building");
    assert_eq!(building.kind(), ErrorKind::IndexBuilding);
    assert_eq!(reader.cached_index_bytes(id), bytes);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_search_that_outlives_the_release_succeeds_and_its_leftovers_go_next() {
    let backend = backend();
    let writer = writer(&backend);
    let id = build(&writer, "rebuilt").await;
    let scanning = Arc::new(Semaphore::new(0));
    let resume = Arc::new(Semaphore::new(0));
    // The search has validated the Manifest when it scans the leaf body.
    let reader = reader(HookBackend::new(backend).on_read_op({
        let (scanning, resume) = (Arc::clone(&scanning), Arc::clone(&resume));
        move |event| {
            let scans = matches!(event, ReadHookEvent::Scan(_) | ReadHookEvent::BatchScan(_));
            let (scanning, resume) = (Arc::clone(&scanning), Arc::clone(&resume));
            Box::pin(async move {
                if scans {
                    scanning.add_permits(1);
                    resume.acquire().await.expect("open gate").forget();
                }
                Ok(())
            })
        }
    }));
    let old = reader.open_index("rebuilt").await.expect("open");
    let in_flight = tokio::spawn({
        let old = old.clone();
        async move { search(&old).await }
    });
    scanning.acquire().await.expect("scan starts").forget();
    rebuild(&writer, "rebuilt").await;
    reader.open_index("rebuilt").await.expect("reopen");
    assert_eq!(reader.cached_index_bytes(id), 0);

    resume.add_permits(Semaphore::MAX_PERMITS / 2);
    in_flight.await.expect("join").expect("old snapshot search");
    assert!(reader.cached_index_bytes(id) > 0);
    let error = search(&old).await.expect_err("dropped");
    assert_eq!(error.kind(), ErrorKind::IndexNotFound);
    assert_eq!(reader.cached_index_bytes(id), 0);
}
