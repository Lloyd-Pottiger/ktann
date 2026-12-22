//! Bounded maintenance scheduling and persistent `MaintenanceHint` contract tests.
//!
//! The Runtime's process-local Fixup queue drives split and merge work units
//! discovered by Foreground Mutations and by bounded scans of the index-scoped
//! persistent `MaintenanceHint` prefix. Search is strictly read-only and never
//! offers Fixups or writes storage. These tests prove the contract end to end
//! on the deterministic backend:
//!
//! - mutations drive splits and merges to completion with no manual drive;
//! - queue, concurrency, and retry bounds never affect persistent correctness,
//!   including under queue overflow where persisted hints recover dropped work;
//! - losing the queue (crash/shutdown) leaves searchable durable state and
//!   reopening an Active index automatically recovers every actionable and
//!   intermediate state without any search or foreground write;
//! - an unknown commit outcome retires the worker without corruption, and
//!   bounded hint-based recovery resumes the state machine idempotently;
//! - `Index::search` performs zero backend writes and zero Fixup admissions;
//! - `drop_index` clears all `MaintenanceHint` keys;
//! - stale hints are deleted cleanly without disturbing healthy or actionable partitions;
//! - a corrupt hinted partition keeps its hint and never blocks its neighbors' recovery.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    DataType, FieldId, FieldSchema, Index, IndexConfig, LogicalIndexId, Metric, Mutation,
    PartitionKey, Record, RuntimeConfig, SearchRequest, Value,
};
use ktann::maintenance::fixup::{self, FixupKind, StepDriver, StepStatus};
use ktann::maintenance::split;
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::ReadLogicalTxn;
use ktann::storage::backend::{AdmissionBudget, Backend, HardLimits, ReadOps, ScanLimits};
use ktann::storage::keys::{self, KeyRange, TreeKey};
use ktann::storage::values::PartitionState;

use crate::support::builders::raw_put;
use crate::support::hook_backend::{HookBackend, ReadHookEvent};
use crate::support::oracle::{Model, ModelRecord};
use crate::support::topology_probe::{backend, rid};
use crate::support::{CommitFault, MemoryBackend, TestConfig, audit};

/// One-dimensional L2 vectors sharded by one i64 Tree Key field, with tiny
/// partitions so a handful of records exercises splits and merges.
fn index_config(minimum: u32, maximum: u32) -> IndexConfig {
    IndexConfig::new(1, Metric::L2)
        .expect("valid dimension")
        .with_fields(vec![
            FieldSchema::new("bucket", DataType::I64).expect("field"),
        ])
        .expect("valid fields")
        .with_tree_key_fields(vec![FieldId(0)])
        .expect("valid tree key fields")
        .with_leaf_partition_entries(minimum, maximum)
        .and_then(|config| config.with_internal_partition_entries(minimum, maximum))
        .expect("valid partition entries")
}

/// A Runtime configuration with the maintenance knobs under test.
fn runtime_config(workers: usize, capacity: usize, fixup_attempts: u32) -> RuntimeConfig {
    RuntimeConfig::default()
        .with_maintenance(workers, capacity)
        .and_then(|config| config.with_attempts(fixup_attempts, 8))
        .expect("valid runtime config")
}

fn rid_u16(value: u16) -> Bytes {
    let bytes = value.to_be_bytes();
    Bytes::copy_from_slice(&[b'r', bytes[0], bytes[1]])
}

fn record_in_bucket(id: Bytes, x: f32, bucket: i64) -> Record {
    Record::new(id, Arc::from([x]), vec![Value::I64(bucket)]).expect("valid record")
}

fn model_record_in_bucket(x: f32, bucket: i64) -> ModelRecord {
    ModelRecord {
        vector: Arc::from([x]),
        fields: vec![Value::I64(bucket)].into_boxed_slice(),
    }
}

fn record(id: u8, x: f32) -> Record {
    record_in_bucket(rid(id), x, 7)
}

fn model_record(x: f32) -> ModelRecord {
    model_record_in_bucket(x, 7)
}

fn tree_key_for(bucket: i64) -> TreeKey {
    TreeKey::encode(&[DataType::I64], &[Value::I64(bucket)]).expect("canonical tree key")
}

/// Scans all raw key/value pairs in `range` in bounded pages.
async fn scan_raw_range(backend: &MemoryBackend, range: KeyRange) -> Vec<(Bytes, Bytes)> {
    let mut txn = backend.begin_read().await.expect("begin read");
    let mut items = Vec::new();
    let mut current = range;
    let limits = ScanLimits {
        item_limit: 256,
        byte_limit: 1 << 20,
    };
    loop {
        let page = txn.scan(&current, limits).await.expect("raw scan");
        for item in page.items() {
            items.push((item.key().clone(), item.value().clone()));
        }
        let Some(next_start) = page.next_start() else {
            break;
        };
        current = KeyRange::new(next_start.to_vec(), current.end().to_vec());
    }
    items
}

/// Deletes one raw key in its own transaction.
async fn raw_delete(backend: &MemoryBackend, key: Bytes) {
    use ktann::storage::backend::WriteTxn;

    let mut txn = backend.begin_write().await.expect("begin write");
    txn.batch_mutate(vec![ktann::storage::backend::Mutation::Delete { key }])
        .await
        .expect("delete");
    txn.commit().await.expect("commit");
}

/// Counts persisted `MaintenanceHint` keys for one Logical Index.
async fn maintenance_hint_count(backend: &MemoryBackend, index_id: LogicalIndexId) -> usize {
    scan_raw_range(backend, keys::maintenance_hint_range(index_id))
        .await
        .len()
}

/// Polls until every partition is `Ready`, within `[min_entries, max_entries]`
/// for non-roots (`<= max_entries` for roots), and zero `MaintenanceHint` keys
/// remain — using read-only inspection with zero searches or foreground writes.
async fn wait_for_converged_topology(
    backend: &MemoryBackend,
    index: &Index<MemoryBackend>,
    min_entries: u32,
    max_entries: u32,
    context: &str,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let partitions = audit::list_partitions(backend, index.logical_index_id()).await;
        let hints = maintenance_hint_count(backend, index.logical_index_id()).await;
        let ready = partitions.iter().all(|(_, _pk, header)| {
            header.state() == PartitionState::Ready
                && header.entry_count() <= max_entries
                && (header.parent_hint().is_none() || header.entry_count() >= min_entries)
        });
        if ready && hints == 0 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{context}: hints={hints} partitions={partitions:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Polls `format!("{runtime:?}")` until it contains `needle`.
async fn wait_for_runtime_debug(runtime: &Runtime<MemoryBackend>, needle: &str, context: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let rendered = format!("{runtime:?}");
        if rendered.contains(needle) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{context}: expected {needle:?} in {rendered}"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

/// Finds one Record ID currently stored inside `partition` of `bucket`.
async fn first_leaf_record_id(
    backend: &MemoryBackend,
    index_id: LogicalIndexId,
    bucket: i64,
    partition: PartitionKey,
) -> Bytes {
    let manifest = crate::support::read_manifest(backend, index_id).await;
    let tree_id =
        crate::support::builders::tree_id_of(backend, &manifest, &tree_key_for(bucket)).await;
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
    let range = keys::leaf_entry_range(manifest.logical_index_id(), tree_id, partition);
    let items = audit::scan_all_raw(&mut txn, &range)
        .await
        .expect("scan leaf entries");
    let (raw_key, _) = items.first().expect("leaf has at least one entry");
    keys::parse_raw_leaf_entry_id(range.start(), raw_key).expect("leaf entry key")
}

/// Inserts one record through the public API and mirrors it into the model.
async fn insert(index: &Index<MemoryBackend>, model: &mut Model, id: u8, x: f32) {
    index.insert(record(id, x)).await.expect("insert");
    model.insert(rid(id), model_record(x));
}

/// The reachable partitions' states and the total exact leaf entry count.
async fn topology(
    backend: &MemoryBackend,
    index: &Index<MemoryBackend>,
) -> (Vec<PartitionState>, u32) {
    let partitions = audit::list_partitions(backend, index.logical_index_id()).await;
    let states = partitions
        .iter()
        .map(|(_, _, header)| header.state())
        .collect();
    // Only leaf entries count membership; internal entries count children.
    let entries = partitions
        .iter()
        .filter(|(_, _, header)| header.level() == 1)
        .map(|(_, _, header)| header.entry_count())
        .sum();
    (states, entries)
}

/// Waits for one deterministic backend commit without offering more work.
async fn wait_for_commit(backend: &MemoryBackend, previous: usize) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while backend.history().len() <= previous {
        assert!(Instant::now() < deadline, "timed out waiting for commit");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Polls until every partition is `Ready` with at most `max_entries` entries,
/// failing with `context` when one second passes without settling.
async fn wait_for_ready_partitions(
    backend: &MemoryBackend,
    index: &Index<MemoryBackend>,
    max_entries: u32,
    context: &str,
) {
    let deadline = Instant::now() + Duration::from_secs(1);
    loop {
        let partitions = audit::list_partitions(backend, index.logical_index_id()).await;
        if partitions.iter().all(|(_, _, header)| {
            header.state() == PartitionState::Ready && header.entry_count() <= max_entries
        }) {
            return;
        }
        assert!(Instant::now() < deadline, "{context}: {partitions:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Asserts the quiescent end state: every partition Ready, and the full
/// persistent-state audit passes against the model.
async fn assert_converged(backend: &MemoryBackend, index: &Index<MemoryBackend>, model: &Model) {
    let (states, _) = topology(backend, index).await;
    assert!(
        states.iter().all(|state| *state == PartitionState::Ready),
        "all partitions Ready, got {states:?}"
    );
    audit::run(backend, index.logical_index_id(), model)
        .await
        .expect("audit passes");
}

/// Asserts every modeled record reads back through the public API.
async fn assert_records(index: &Index<MemoryBackend>, model: &Model) {
    for id in model.keys() {
        let stored = index
            .get(id.clone(), Default::default())
            .await
            .expect("get")
            .expect("record exists");
        assert_eq!(stored.id(), id);
    }
}

/// Polls until background Fixup workers and persisted `MaintenanceHint`
/// recovery converge the forest to a quiet topology without any manual
/// state-machine drive.
async fn settle(index: &Index<MemoryBackend>, backend: &MemoryBackend, model: &Model) {
    audit::settle(index, backend, model.len() as u32).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inserts_drive_splits_to_completion() {
    let backend = backend();
    let runtime = Runtime::new(backend.clone(), runtime_config(2, 16, 8)).expect("runtime");
    let index = runtime
        .create_index("split", index_config(1, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for id in 0..12_u8 {
        insert(&index, &mut model, id, f32::from(id)).await;
    }
    settle(&index, &backend, &model).await;
    assert_converged(&backend, &index, &model).await;
    assert_records(&index, &model).await;

    // A search over the converged index returns the exact nearest neighbor.
    let outcome = index
        .search(SearchRequest::new([5.1_f32], 3).expect("request"))
        .await
        .expect("search");
    let first = outcome.hits.first().expect("a hit");
    assert_eq!(first.id(), &rid(5));
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn split_completion_cascades_overfull_targets_without_rediscovery() {
    let backend = backend();
    let runtime = Runtime::new(backend.clone(), runtime_config(1, 16, 32)).expect("runtime");
    let index = runtime
        .create_index("split-cascade", index_config(1, 4))
        .await
        .expect("create index");
    let mutations = (0..17_u8)
        .map(|id| Mutation::Insert(record(id, f32::from(id))))
        .collect();
    index.batch_mutate(mutations).await.expect("burst insert");

    wait_for_ready_partitions(
        &backend,
        &index,
        4,
        "split targets did not cascade without another foreground access",
    )
    .await;

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn successful_step_exhaustion_yields_without_rediscovery() {
    // A tight mutation budget (max_mutations = 15) bounds each split drain batch
    // to 4 entries (`1 source + 2 targets + 4*3 = 15`), so splitting a 33-entry
    // leaf needs 1 expose + 9 drains = 10 steps (> MAX_STEPS_PER_TURN = 8),
    // exercising turn yielding independently of `fixup_attempts`.
    let backend = MemoryBackend::with_test_config(TestConfig {
        admission_budget: AdmissionBudget {
            max_mutations: 15,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        },
        ..TestConfig::default()
    });
    let runtime = Runtime::new(backend.clone(), runtime_config(1, 16, 8)).expect("runtime");
    let index = runtime
        .create_index("split-yield", index_config(1, 32))
        .await
        .expect("create index");
    for id in 0..33_u8 {
        index
            .insert(record(id, f32::from(id)))
            .await
            .expect("insert");
    }

    wait_for_ready_partitions(
        &backend,
        &index,
        32,
        "split did not yield and resume across per-turn step quanta",
    )
    .await;
    assert!(
        !format!("{runtime:?}").contains("yielded: 0"),
        "expected >= 1 yielded fixup turn across >8 split steps, got {runtime:?}"
    );

    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn duplicate_heavy_split_converges_without_immediate_merge() {
    let backend = backend();
    let runtime = Runtime::new(backend.clone(), runtime_config(2, 16, 8)).expect("runtime");
    let index = runtime
        .create_index("duplicate-heavy", index_config(2, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for (id, x) in [0.0_f32, 0.0, 0.0, 0.0, 100.0].into_iter().enumerate() {
        insert(
            &index,
            &mut model,
            u8::try_from(id).expect("five fixtures fit in u8"),
            x,
        )
        .await;
    }

    settle(&index, &backend, &model).await;
    assert_converged(&backend, &index, &model).await;
    let partitions = audit::list_partitions(&backend, index.logical_index_id()).await;
    let mut leaf_counts = partitions
        .iter()
        .filter(|(_, _, header)| header.level() == 1)
        .map(|(_, _, header)| header.entry_count())
        .collect::<Vec<_>>();
    leaf_counts.sort_unstable();
    assert_eq!(leaf_counts, [2, 3]);
    assert_records(&index, &model).await;
    runtime.shutdown().await.expect("shutdown");
}

/// One Fixup turn counter (`settled`, `stalled`, ...) read from the runtime's
/// `Debug` stats.
fn fixup_stat<B: Backend>(runtime: &Runtime<B>, label: &str) -> u64 {
    let debug = format!("{runtime:?}");
    let start = debug.find(&format!(" {label}: ")).expect("stat") + label.len() + 3;
    debug[start..]
        .chars()
        .take_while(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .expect("count")
}

/// Total Fixup worker turns so far.
fn fixup_turns<B: Backend>(runtime: &Runtime<B>) -> u64 {
    ["settled", "stalled", "yielded", "retired"]
        .iter()
        .map(|label| fixup_stat(runtime, label))
        .sum()
}

/// Waits until no Fixup turn has run for `window`, then asserts none runs for
/// another `window`. Turns that keep recurring at most `window` apart never
/// stabilise and fail at the generous deadline.
async fn assert_turns_go_quiet<B: Backend>(runtime: &Runtime<B>, window: Duration) {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut turns = fixup_turns(runtime);
    let mut since = Instant::now();
    while since.elapsed() < window {
        assert!(
            Instant::now() < deadline,
            "turns never went quiet: {runtime:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
        let current = fixup_turns(runtime);
        if current != turns {
            (turns, since) = (current, Instant::now());
        }
    }
    tokio::time::sleep(window).await;
    assert_eq!(fixup_turns(runtime), turns, "{runtime:?}");
}

/// Polls until `index` has no persisted `MaintenanceHint`, failing after a
/// generous deadline.
async fn wait_for_no_hints(backend: &MemoryBackend, index: LogicalIndexId, context: &str) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while maintenance_hint_count(backend, index).await > 0 {
        assert!(Instant::now() < deadline, "{context}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Deletes drive merges to completion without periodic hint sweeps, and the
/// final lone under-minimum leaf, which has no same-level `Ready` merge target,
/// then stops being retried: a turn that commits nothing arms no confirmation
/// scan, so settled workers and `HintScanner` go quiet.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn deletes_drive_merges_to_completion() {
    let backend = backend();
    let config = runtime_config(2, 16, 8)
        .with_background_hint_sweep(None)
        .expect("valid runtime config");
    let runtime = Runtime::new(backend.clone(), config).expect("runtime");
    let index = runtime
        .create_index("merge", index_config(2, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for id in 0..8_u8 {
        insert(&index, &mut model, id, f32::from(id)).await;
    }
    settle(&index, &backend, &model).await;
    assert_converged(&backend, &index, &model).await;
    let partitions_before = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .len();
    assert!(
        partitions_before > 2,
        "the inserts forced at least one split"
    );

    // Delete down to a single record, settling between deletes: at most one
    // under-minimum leaf begins a merge at a time, so two leaves can never
    // begin merging into each other and stall with no `Ready` target (merge
    // convergence is conditional on a legal target by design). A delete does
    // not read its source leaf, so its merge starts from the hint it marks
    // once the confirmation scan the delete requested runs (after a 1 s
    // delay). Before settling, each delete therefore waits until the hints
    // resolve or that scan has offered a turn (merging, or stalling the final
    // delete's lone under-minimum leaf, whose hint stays marked).
    for id in 0..7_u8 {
        let turns = fixup_turns(&runtime);
        assert!(index.delete(rid(id)).await.expect("delete"));
        model.remove(&rid(id));
        let deadline = Instant::now() + Duration::from_secs(30);
        while maintenance_hint_count(&backend, index.logical_index_id()).await > 0
            && fixup_turns(&runtime) == turns
        {
            assert!(
                Instant::now() < deadline,
                "delete {id} was never confirmed: {runtime:?}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        settle(&index, &backend, &model).await;
    }
    assert_converged(&backend, &index, &model).await;
    assert_records(&index, &model).await;
    let partitions_after = audit::list_partitions(&backend, index.logical_index_id())
        .await
        .len();
    assert!(
        partitions_after < partitions_before,
        "merges shrank the forest: {partitions_before} -> {partitions_after}"
    );

    // The single-child internal root collapses cleanly onto the lone remaining
    // leaf, leaving a 1-partition level-1 root with zero hints and quiet turns.
    assert_eq!(partitions_after, 1, "tree collapsed back to level-1 root");
    assert_eq!(
        maintenance_hint_count(&backend, index.logical_index_id()).await,
        0,
        "collapsed level-1 root leaves zero stale or stalled hints"
    );
    assert_turns_go_quiet(&runtime, Duration::from_millis(2_500)).await;
    runtime.shutdown().await.expect("shutdown");
}

/// A delete whose commit lands but reports an unknown outcome still requests
/// the confirmation scan, so without periodic sweeps the under-minimum leaf it
/// left (a delete never offers its source leaf directly) still merges.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_outcome_delete_still_confirms_its_undersized_leaf() {
    let backend = backend();
    let config = runtime_config(2, 16, 8)
        .with_background_hint_sweep(None)
        .expect("valid runtime config");
    let runtime = Runtime::new(backend.clone(), config).expect("runtime");
    let index = runtime
        .create_index("unknown-delete", index_config(2, 4))
        .await
        .expect("create index");
    let index_id = index.logical_index_id();
    let mut model = Model::new();
    for id in 0..8_u8 {
        insert(&index, &mut model, id, f32::from(id)).await;
    }
    settle(&index, &backend, &model).await;
    runtime.shutdown().await.expect("shutdown");

    // Shrink one leaf to the minimum in a Runtime without maintenance, so no
    // confirmation scan is pending. Reopening the index then runs one startup
    // ring scan, which clears the deletes' stale hints, so only the
    // unknown-outcome delete below can request the next scan.
    let quiet = Runtime::new(backend.clone(), runtime_config(0, 16, 8)).expect("runtime");
    let index = quiet
        .open_index("unknown-delete")
        .await
        .expect("open index");
    let (leaf, _, _) = bucket_leaves(&backend, index_id, 7)
        .await
        .into_iter()
        .find(|&(_, state, count)| state == PartitionState::Ready && count >= 2)
        .expect("a leaf with entries");
    let mut ids = leaf_record_ids(&backend, index_id, 7, leaf).await;
    while ids.len() > 2 {
        let id = ids.pop().expect("id");
        assert!(index.delete(id.clone()).await.expect("delete"));
        model.remove(&id);
    }
    quiet.shutdown().await.expect("shutdown");
    let config = runtime_config(2, 16, 8)
        .with_background_hint_sweep(None)
        .expect("valid runtime config");
    let runtime = Runtime::new(backend.clone(), config).expect("runtime");
    let index = runtime
        .open_index("unknown-delete")
        .await
        .expect("open index");
    wait_for_no_hints(
        &backend,
        index_id,
        "the startup scan left the shrinking deletes' hints marked",
    )
    .await;

    // The delete taking the leaf under the minimum lands, but its outcome is
    // unknown.
    backend
        .push_fault(CommitFault::UnknownApplied)
        .expect("fault");
    let id = ids.pop().expect("id");
    assert_eq!(
        index.delete(id.clone()).await.unwrap_err().kind(),
        ktann::api::ErrorKind::CommitOutcomeUnknown
    );
    model.remove(&id);
    wait_for_converged_topology(
        &backend,
        &index,
        2,
        4,
        "an unknown-outcome delete left its undersized leaf unconfirmed",
    )
    .await;
    assert_converged(&backend, &index, &model).await;
    runtime.shutdown().await.expect("shutdown");
}

/// Blocks read-transaction scans whose range starts inside one partition
/// while armed, holding a Fixup turn after its snapshot is fixed.
struct ScanGate {
    prefix: Vec<u8>,
    armed: std::sync::atomic::AtomicBool,
    arrivals: std::sync::atomic::AtomicUsize,
    open: tokio::sync::Semaphore,
}

impl ScanGate {
    fn new(prefix: Vec<u8>, armed: bool) -> Self {
        Self {
            prefix,
            armed: std::sync::atomic::AtomicBool::new(armed),
            arrivals: std::sync::atomic::AtomicUsize::new(0),
            open: tokio::sync::Semaphore::new(0),
        }
    }

    async fn pass(&self, range: &KeyRange) {
        use std::sync::atomic::Ordering;
        if self.armed.load(Ordering::SeqCst) && range.start().starts_with(&self.prefix) {
            self.arrivals.fetch_add(1, Ordering::SeqCst);
            if let Ok(permit) = self.open.acquire().await {
                permit.forget();
            }
        }
    }

    fn release(&self) {
        self.armed.store(false, std::sync::atomic::Ordering::SeqCst);
        self.open.add_permits(1 << 20);
    }
}

/// Builds a [`HookBackend`] whose read scans pass through `gates`.
fn scan_gated(inner: MemoryBackend, gates: Arc<Vec<ScanGate>>) -> HookBackend {
    HookBackend::new(inner).on_read_op(move |event| {
        let gates = Arc::clone(&gates);
        Box::pin(async move {
            match event {
                ReadHookEvent::Scan(range) => {
                    for gate in gates.iter() {
                        gate.pass(range).await;
                    }
                }
                ReadHookEvent::BatchScan(ranges) => {
                    for range in ranges {
                        for gate in gates.iter() {
                            gate.pass(range).await;
                        }
                    }
                }
                _ => {}
            }
            Ok(())
        })
    })
}

/// Record IDs stored in leaf `partition` of `bucket`.
async fn leaf_record_ids(
    backend: &MemoryBackend,
    index_id: LogicalIndexId,
    bucket: i64,
    partition: PartitionKey,
) -> Vec<Bytes> {
    let manifest = crate::support::read_manifest(backend, index_id).await;
    let tree_id =
        crate::support::builders::tree_id_of(backend, &manifest, &tree_key_for(bucket)).await;
    let raw = backend.begin_read().await.expect("begin read");
    let mut txn = ReadLogicalTxn::for_index(raw, &manifest);
    let range = keys::leaf_entry_range(manifest.logical_index_id(), tree_id, partition);
    audit::scan_all_raw(&mut txn, &range)
        .await
        .expect("scan leaf entries")
        .into_iter()
        .map(|(raw_key, _)| {
            keys::parse_raw_leaf_entry_id(range.start(), &raw_key).expect("leaf entry key")
        })
        .collect()
}

/// Leaf `(Partition Key, state, entry count)`s of `bucket`'s tree.
async fn bucket_leaves(
    backend: &MemoryBackend,
    index_id: LogicalIndexId,
    bucket: i64,
) -> Vec<(PartitionKey, PartitionState, u32)> {
    audit::list_partitions(backend, index_id)
        .await
        .into_iter()
        .filter(|(tree, _, header)| *tree == tree_key_for(bucket) && header.level() == 1)
        .map(|(_, pk, header)| (pk, header.state(), header.entry_count()))
        .collect()
}

/// A stalled underfull `Ready` merge candidate beside a draining split in
/// bucket `1`'s tree of index `name`, seeded with maintenance off: leaf `a`
/// (the low values, two records left, returned as `a_ids`) is `Ready` below
/// `min_leaf` and leaf `b` (the high values) is `DrainingSplit`, so `a` has
/// no `Ready` merge target until `b`'s split completes.
struct StalledMerge {
    backend: MemoryBackend,
    index_id: LogicalIndexId,
    tid: ktann::api::TreeId,
    a: PartitionKey,
    b: PartitionKey,
}

async fn stalled_merge_beside_draining_split(name: &str) -> StalledMerge {
    let backend = backend();
    let seed_config = runtime_config(0, 4, 8);
    let retry = RetryPolicy::for_fixup(&seed_config);
    let seed = Runtime::new(backend.clone(), seed_config).expect("runtime");
    let index = seed
        .create_index(name, index_config(3, 6))
        .await
        .expect("create index");
    let index_id = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let bucket = 1_i64;
    for i in 0..7_u16 {
        index
            .insert(record_in_bucket(rid_u16(i), f32::from(i) * 10.0, bucket))
            .await
            .expect("insert");
    }
    let tid =
        crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(bucket)).await;
    let root = PartitionKey::new(1).expect("root");
    for _ in 0..16 {
        fixup::advance_partition(
            StepDriver::Standalone(&backend),
            &manifest,
            tid,
            root,
            None,
            &retry,
        )
        .await
        .expect("split root");
        let leaves = bucket_leaves(&backend, index_id, bucket).await;
        if leaves.len() == 2 && leaves.iter().all(|(_, s, _)| *s == PartitionState::Ready) {
            break;
        }
    }
    // `a` holds the low values and becomes the stalled underfull Ready source;
    // `b` holds the high values and becomes a draining split source.
    let mut leaves = Vec::new();
    for (pk, _, _) in bucket_leaves(&backend, index_id, bucket).await {
        let ids = leaf_record_ids(&backend, index_id, bucket, pk).await;
        leaves.push((ids.contains(&rid_u16(0)), pk, ids));
    }
    leaves.sort_by_key(|(low, _, _)| !*low);
    let [(true, a, a_ids), (false, b, _)] = &leaves[..] else {
        panic!("expected a low and a high leaf, got {leaves:?}");
    };
    let (a, b) = (*a, *b);
    for id in &a_ids[2..] {
        assert!(index.delete(id.clone()).await.expect("delete"));
    }
    for i in 0..6_u16 {
        index
            .insert(record_in_bucket(
                rid_u16(100 + i),
                70.0 + f32::from(i),
                bucket,
            ))
            .await
            .expect("insert");
    }
    split::expose_targets(StepDriver::Standalone(&backend), &manifest, tid, b, &retry)
        .await
        .expect("expose split");
    let states: Vec<_> = bucket_leaves(&backend, index_id, bucket)
        .await
        .into_iter()
        .filter(|(pk, _, _)| [a, b].contains(pk))
        .map(|(_, state, count)| (state, count))
        .collect();
    assert!(states.contains(&(PartitionState::Ready, 2)), "{states:?}");
    assert!(
        states
            .iter()
            .any(|(state, _)| *state == PartitionState::DrainingSplit),
        "{states:?}"
    );
    seed.shutdown().await.expect("shutdown seed");

    StalledMerge {
        backend,
        index_id,
        tid,
        a,
        b,
    }
}

/// Opens index `name` in a 2-worker Runtime over `backend` without periodic
/// sweeps or remote-progress deferral, with read scans of leaves `gated`
/// blocked until their [`ScanGate`] is released (`armed` per leaf).
async fn open_gated(
    backend: &MemoryBackend,
    stalled: &StalledMerge,
    name: &str,
    gated: [(PartitionKey, bool); 2],
) -> (Runtime<HookBackend>, Index<HookBackend>, Arc<Vec<ScanGate>>) {
    let gates = Arc::new(
        gated
            .map(|(pk, armed)| {
                let mut key = keys::leaf_center_key(stalled.index_id, stalled.tid, pk);
                key.pop();
                ScanGate::new(key, armed)
            })
            .into_iter()
            .collect::<Vec<_>>(),
    );
    let config = runtime_config(2, 16, 8)
        .with_background_hint_sweep(None)
        .expect("valid runtime config")
        .with_recovery_probe_interval(Duration::ZERO);
    let runtime =
        Runtime::new(scan_gated(backend.clone(), Arc::clone(&gates)), config).expect("runtime");
    let index = runtime.open_index(name).await.expect("open index");
    let deadline = Instant::now() + Duration::from_secs(5);
    while fixup_stat(&runtime, "stalled") == 0 {
        assert!(Instant::now() < deadline, "{runtime:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    (runtime, index, gates)
}

/// Polls until leaf `pk` of bucket `1` is gone, failing after a generous
/// deadline with `context`.
async fn wait_for_leaf_retired(
    backend: &MemoryBackend,
    index_id: LogicalIndexId,
    pk: PartitionKey,
    context: &str,
) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while bucket_leaves(backend, index_id, 1)
        .await
        .iter()
        .any(|(leaf, _, _)| *leaf == pk)
    {
        assert!(Instant::now() < deadline, "{context}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A stalled underfull `Ready` leaf resumes once a split in its tree completes
/// in the same Runtime, without periodic sweeps or foreground writes: the
/// completing turn committed, so its index's confirmation scan re-admits the
/// parked source, which then merges atomically into a newly `Ready` target.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_merge_resumes_after_a_same_tree_split_completes() {
    let stalled = stalled_merge_beside_draining_split("resume").await;
    let (backend, index_id, a, b) = (
        stalled.backend.clone(),
        stalled.index_id,
        stalled.a,
        stalled.b,
    );
    // `a` stalls while `b`'s drain is held, then `b`'s split completes.
    let (runtime, _index, gates) =
        open_gated(&backend, &stalled, "resume", [(b, true), (a, false)]).await;
    gates[0].release();
    wait_for_leaf_retired(
        &backend,
        index_id,
        a,
        "the stalled Ready merge candidate never resumed after the split completed",
    )
    .await;
    runtime.shutdown().await.expect("shutdown");
}

/// A hot underfull `Ready` leaf whose `cache_epoch` changes during atomic merge
/// planning backs off under per-partition cooldown (`contended`) without
/// triggering index-wide error rescans, and converges cleanly once churn pauses.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn hot_underfull_leaf_backs_off_without_spinning_and_converges_after_churn() {
    let stalled = stalled_merge_beside_draining_split("hot-cooldown").await;
    let (backend, index_id, a, b) = (
        stalled.backend.clone(),
        stalled.index_id,
        stalled.a,
        stalled.b,
    );
    // First finish `b`'s split with maintenance off so `a` has Ready targets.
    let seed_cfg = runtime_config(0, 4, 8);
    let retry = RetryPolicy::for_fixup(&seed_cfg);
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    for _ in 0..16 {
        fixup::advance_partition(
            StepDriver::Standalone(&backend),
            &manifest,
            stalled.tid,
            b,
            None,
            &retry,
        )
        .await
        .expect("finish split");
        if !bucket_leaves(&backend, index_id, 1)
            .await
            .iter()
            .any(|(pk, _, _)| *pk == b)
        {
            break;
        }
    }

    // Hold `a`'s read scan so we can mutate `a` in place (advancing its
    // `cache_epoch` while keeping count = 2 < min_leaf = 3) before `a`'s write
    // transaction runs, forcing `EpochChanged` -> `Contended` + cooldown.
    let mut prefix = keys::leaf_center_key(index_id, stalled.tid, a);
    prefix.pop();
    let gates = Arc::new(vec![ScanGate::new(prefix, true)]);
    let gated = scan_gated(backend.clone(), Arc::clone(&gates));
    let config = runtime_config(1, 16, 8)
        .with_background_hint_sweep(None)
        .expect("valid runtime config")
        .with_recovery_probe_interval(Duration::ZERO);
    let runtime = Runtime::new(gated, config).expect("runtime");
    let index = runtime
        .open_index("hot-cooldown")
        .await
        .expect("open index");

    let a_ids = leaf_record_ids(&backend, index_id, 1, a).await;
    let target_id = a_ids[0].clone();
    // Wait until the worker hits the scan gate (attempt 0), mutate `a`, let it
    // proceed to hit `EpochChanged` and enter its 1 fresh retry (attempt 1),
    // mutate `a` once more so the turn returns `Contended` and arms cooldown.
    let deadline = Instant::now() + Duration::from_secs(5);
    while gates[0].arrivals.load(std::sync::atomic::Ordering::SeqCst) == 0 {
        assert!(Instant::now() < deadline, "{runtime:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    index
        .upsert(record_in_bucket(target_id.clone(), 0.25, 1))
        .await
        .expect("churn 1");
    gates[0].open.add_permits(1);
    while gates[0].arrivals.load(std::sync::atomic::Ordering::SeqCst) < 2 {
        assert!(Instant::now() < deadline, "{runtime:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    index
        .upsert(record_in_bucket(target_id, 0.5, 1))
        .await
        .expect("churn 2");
    gates[0].release();

    let deadline = Instant::now() + Duration::from_secs(5);
    while fixup_stat(&runtime, "contended") == 0 {
        assert!(Instant::now() < deadline, "{runtime:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        fixup_stat(&runtime, "retired"),
        0,
        "contended atomic merge must not surface as a retired error: {runtime:?}"
    );
    // Once churn stops, the armed cooldown wakeup re-admits `a` without any
    // periodic sweep and retires it cleanly.
    wait_for_leaf_retired(
        &backend,
        index_id,
        a,
        "hot underfull leaf never converged after churn paused",
    )
    .await;
    runtime.shutdown().await.expect("shutdown");
}

/// Several stalled underfull `Ready` leaves rediscovered beside a draining split
/// without periodic sweeps go quiet after stalling (no probe-deferral ping-pong).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_ready_merges_beside_draining_split_go_quiet() {
    let backend = backend();
    let seed_config = runtime_config(0, 4, 8);
    let retry = RetryPolicy::for_fixup(&seed_config);
    let seed = Runtime::new(backend.clone(), seed_config).expect("runtime");
    let index = seed
        .create_index("pingpong", index_config(3, 6))
        .await
        .expect("create index");
    let index_id = index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let bucket = 1_i64;
    let tid = {
        for i in 0..7_u16 {
            index
                .insert(record_in_bucket(rid_u16(i), f32::from(i) * 10.0, bucket))
                .await
                .expect("insert");
        }
        crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(bucket)).await
    };
    let split_all = async || {
        for _ in 0..32 {
            let leaves = bucket_leaves(&backend, index_id, bucket).await;
            let unsettled: Vec<_> = leaves
                .iter()
                .filter(|&&(_, s, n)| s != PartitionState::Ready || n > 6)
                .map(|&(pk, _, _)| pk)
                .collect();
            if unsettled.is_empty() {
                return leaves;
            }
            for pk in unsettled {
                fixup::advance_partition(
                    StepDriver::Standalone(&backend),
                    &manifest,
                    tid,
                    pk,
                    None,
                    &retry,
                )
                .await
                .expect("split");
            }
        }
        panic!("splits never settled");
    };
    split_all().await;
    for i in 0..7_u16 {
        index
            .insert(record_in_bucket(
                rid_u16(100 + i),
                1_000.0 + f32::from(i),
                bucket,
            ))
            .await
            .expect("insert");
    }
    let leaves = split_all().await;
    assert!(leaves.len() >= 3, "{leaves:?}");

    // Shrink `source` below min and expose every other leaf as `DrainingSplit`
    // so `source` is the sole `Ready` leaf and has zero `Ready` targets.
    let source = leaves[0].0;
    let peers: Vec<_> = leaves[1..].iter().map(|&(pk, _, _)| pk).collect();
    let ids = leaf_record_ids(&backend, index_id, bucket, source).await;
    for id in &ids[2..] {
        assert!(index.delete(id.clone()).await.expect("delete"));
    }
    let root =
        crate::support::topology_probe::root_of(&backend, &manifest, &tree_key_for(bucket)).await;
    for (idx, &peer) in peers.iter().enumerate() {
        let centroid = crate::support::topology_probe::edge_of(
            &backend,
            &manifest,
            &tree_key_for(bucket),
            root,
            peer,
        )
        .await
        .expect("peer edge")
        .centroid()[0];
        for i in 0..7_u16 {
            index
                .insert(record_in_bucket(
                    rid_u16(200 + (idx as u16) * 20 + i),
                    centroid + f32::from(i) * 0.001,
                    bucket,
                ))
                .await
                .expect("insert");
        }
        let exposed = split::expose_targets(
            StepDriver::Standalone(&backend),
            &manifest,
            tid,
            peer,
            &retry,
        )
        .await
        .expect("expose split");
        assert!(
            matches!(exposed, StepStatus::Exposed { .. }),
            "expected peer {peer:?} to expose split, got {exposed:?}"
        );
    }
    let remaining_ready: Vec<_> = bucket_leaves(&backend, index_id, bucket)
        .await
        .into_iter()
        .filter(|(_, state, _)| *state == PartitionState::Ready)
        .collect();
    assert_eq!(
        remaining_ready,
        vec![(source, PartitionState::Ready, 2)],
        "only `source` should remain Ready"
    );
    seed.shutdown().await.expect("shutdown seed");

    let gates = Arc::new(
        peers
            .iter()
            .map(|&peer| {
                let mut prefix = keys::leaf_center_key(index_id, tid, peer);
                prefix.pop();
                ScanGate::new(prefix, true)
            })
            .collect::<Vec<_>>(),
    );
    let gated = scan_gated(backend.clone(), Arc::clone(&gates));
    let config = runtime_config(2, 16, 8)
        .with_background_hint_sweep(None)
        .expect("valid runtime config")
        .with_recovery_probe_interval(Duration::from_millis(100));
    let runtime = Runtime::new(gated, config).expect("runtime");
    let _index = runtime.open_index("pingpong").await.expect("open index");
    let deadline = Instant::now() + Duration::from_secs(5);
    while fixup_stat(&runtime, "stalled") == 0 {
        assert!(Instant::now() < deadline, "{runtime:?}");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // Probe deferrals (at most 125 ms each) resolve within a few intervals;
    // afterwards no scan or turn runs.
    assert_turns_go_quiet(&runtime, Duration::from_millis(1_500)).await;
    for gate in gates.iter() {
        gate.release();
    }
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_loss_leaves_searchable_state_and_reopen_resumes_it() {
    // Tight `max_mutations = 20` forces the 5-entry root leaf split onto the
    // `expose_split` fallback path (7 mutations <= 20) while keeping bounded
    // drain batches admissible, so `UnknownApplied` lands on `expose_split`.
    let backend = MemoryBackend::with_test_config(TestConfig::new(
        HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        },
        AdmissionBudget {
            max_mutations: 20,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        },
    ));
    let seed_runtime = Runtime::new(backend.clone(), runtime_config(0, 4, 1)).expect("runtime");
    let seed_index = seed_runtime
        .create_index("cold", index_config(1, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for id in 0..5_u8 {
        insert(&seed_index, &mut model, id, f32::from(id)).await;
    }
    seed_runtime.shutdown().await.expect("shutdown");

    // An applied unknown expose leaves a durable DrainingSplit source,
    // ReceivingSplit targets, and its persisted MaintenanceHint after the
    // worker retires, providing a deterministic queue-loss boundary.
    let runtime_a = Runtime::new(
        backend.clone(),
        runtime_config(1, 4, 1)
            .with_recovery_probe_interval(Duration::from_secs(86_400))
            .with_retry_backoff(Duration::from_secs(86_400), Duration::from_secs(86_400))
            .expect("config"),
    )
    .expect("runtime");
    // Let the cold Runtime's first KeyPool refill commit succeed
    // normally so the injected UnknownApplied lands on the expose_split commit.
    backend.push_fault(CommitFault::Normal).expect("refill");
    backend
        .push_fault(CommitFault::UnknownApplied)
        .expect("fault");
    let commits = backend.history().len();
    let index_a = runtime_a.open_index("cold").await.expect("open index");
    wait_for_commit(&backend, commits + 1).await;
    wait_for_runtime_debug(&runtime_a, "retired: 1", "worker retires on unknown commit").await;
    let (states, _) = topology(&backend, &index_a).await;
    assert!(states.contains(&PartitionState::DrainingSplit));
    assert!(states.contains(&PartitionState::ReceivingSplit));
    // The intermediate state stays searchable while the queue is live.
    assert_records(&index_a, &model).await;
    // Dropping the Runtime loses the queue; durable state and hints stay intact.
    runtime_a.shutdown().await.expect("shutdown");

    // A reopened Runtime scans persisted hints automatically on open, observes
    // an external DrainingSplit for the first time, records its (state, count)
    // snapshot, and defers by the configured recovery probe interval (zero
    // write locks, without any search or write).
    let waiting_runtime = Runtime::new(
        backend.clone(),
        runtime_config(1, 16, 1).with_recovery_probe_interval(Duration::from_secs(86_400)),
    )
    .expect("runtime");
    let waiting_index = waiting_runtime.open_index("cold").await.expect("open");
    let before = topology(&backend, &waiting_index).await;
    wait_for_runtime_debug(
        &waiting_runtime,
        "deferred: 1",
        "startup hint scan finishes its first progress probe",
    )
    .await;
    waiting_runtime.shutdown().await.expect("shutdown");
    assert_eq!(topology(&backend, &waiting_index).await, before);

    // A reopened Runtime with a short probe interval observes unchanged
    // (DrainingSplit, count) after one probe interval, takes over, and
    // converges automatically with zero searches and zero writes.
    let runtime_b = Runtime::new(
        backend.clone(),
        runtime_config(2, 16, 8).with_recovery_probe_interval(Duration::from_millis(5)),
    )
    .expect("runtime");
    let index_b = runtime_b.open_index("cold").await.expect("open index");
    wait_for_converged_topology(
        &backend,
        &index_b,
        1,
        4,
        "reopen did not automatically recover stalled DrainingSplit from persisted hints",
    )
    .await;
    assert_converged(&backend, &index_b, &model).await;
    assert_records(&index_b, &model).await;
    runtime_b.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lost_oversized_ready_offer_is_rediscovered_after_reopen() {
    let backend = backend();

    // With no workers, every foreground offer is deliberately dropped, while
    // the committed oversized Ready root and its MaintenanceHint persist.
    let runtime_a = Runtime::new(backend.clone(), runtime_config(0, 4, 8)).expect("runtime");
    let index_a = runtime_a
        .create_index("lost-ready", index_config(1, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for id in 0..5_u8 {
        insert(&index_a, &mut model, id, f32::from(id)).await;
    }
    let (states, entries) = topology(&backend, &index_a).await;
    assert_eq!(states, [PartitionState::Ready]);
    assert_eq!(entries, 5);
    assert_eq!(
        maintenance_hint_count(&backend, index_a.logical_index_id()).await,
        1
    );
    runtime_a.shutdown().await.expect("shutdown");

    // A new Runtime begins with an empty queue. Opening the index scans
    // persisted MaintenanceHints and converges the split with zero searches
    // and zero foreground writes even with a 24h probe interval (Ready never defers).
    let runtime_b = Runtime::new(
        backend.clone(),
        runtime_config(1, 16, 1).with_recovery_probe_interval(Duration::from_secs(86_400)),
    )
    .expect("runtime");
    let index_b = runtime_b
        .open_index("lost-ready")
        .await
        .expect("open index");
    wait_for_converged_topology(
        &backend,
        &index_b,
        1,
        4,
        "reopen did not converge oversized Ready root without search or write",
    )
    .await;
    assert_converged(&backend, &index_b, &model).await;
    assert_records(&index_b, &model).await;
    runtime_b.shutdown().await.expect("shutdown");
}

/// Injects an unknown outcome into the 1-transaction atomic leaf split commit
/// and proves the worker retires without losing searchable state. Both
/// in-process backoff rescanning and reopen-time hint recovery converge
/// idempotently whether the atomic split applied or not, without any search or
/// write.
async fn unknown_outcome_retires_and_rediscovery_resumes(fault: CommitFault, name: &str) {
    let backend = backend();
    let seed_runtime = Runtime::new(backend.clone(), runtime_config(0, 4, 1)).expect("runtime");
    let seed_index = seed_runtime
        .create_index(name, index_config(1, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for id in 0..5_u8 {
        insert(&seed_index, &mut model, id, f32::from(id)).await;
    }
    seed_runtime.shutdown().await.expect("shutdown");

    let runtime_a = Runtime::new(
        backend.clone(),
        runtime_config(1, 4, 1)
            .with_retry_backoff(Duration::from_secs(86_400), Duration::from_secs(86_400))
            .expect("backoff"),
    )
    .expect("runtime");
    // Let the cold Runtime's first KeyPool refill commit succeed
    // normally so the injected fault lands on the atomic leaf-split commit.
    backend.push_fault(CommitFault::Normal).expect("refill");
    backend.push_fault(fault).expect("fault");
    let commits = backend.history().len();
    let index_a = runtime_a.open_index(name).await.expect("open index");
    wait_for_commit(&backend, commits + 1).await;
    wait_for_runtime_debug(&runtime_a, "retired: 1", "worker retires on unknown commit").await;

    let (states, entries) = topology(&backend, &index_a).await;
    if fault == CommitFault::UnknownApplied {
        // The 1-transaction atomic leaf split committed despite the unknown
        // outcome: root promoted to level 2 with two Ready leaves.
        assert_eq!(states.len(), 3);
        assert!(states.iter().all(|&s| s == PartitionState::Ready));
    } else {
        assert_eq!(states, vec![PartitionState::Ready]);
    }
    assert_eq!(entries, 5);
    assert_records(&index_a, &model).await;
    runtime_a.shutdown().await.expect("shutdown");

    // Reopening recovers from persisted MaintenanceHints without any search or
    // write, and converges idempotently whether the split applied or not
    // immediately when recovery probe deferral is disabled (`Duration::ZERO`).
    let runtime_b = Runtime::new(
        backend.clone(),
        runtime_config(1, 4, 8).with_recovery_probe_interval(Duration::ZERO),
    )
    .expect("runtime");
    let index_b = runtime_b.open_index(name).await.expect("open index");
    wait_for_converged_topology(
        &backend,
        &index_b,
        1,
        4,
        "reopen did not resume after unknown commit outcome",
    )
    .await;
    assert_converged(&backend, &index_b, &model).await;
    runtime_b.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_outcome_not_applied_retires_and_rediscovery_resumes() {
    // Nothing is applied, yet the commit outcome is unknown.
    unknown_outcome_retires_and_rediscovery_resumes(CommitFault::UnknownNotApplied, "fault").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_outcome_applied_is_resumed_idempotently() {
    // The expose batch applies but reports an unknown outcome; hint recovery
    // observes the applied state and completes without a blind retry.
    unknown_outcome_retires_and_rediscovery_resumes(CommitFault::UnknownApplied, "fault2").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_outcome_recovers_in_process_after_backoff() {
    // Tight `max_mutations = 20` forces `expose_split` (`Ready -> DrainingSplit`)
    // so `UnknownApplied` leaves a durable `DrainingSplit` source that must
    // resume in-process without deferring behind the 24h probe interval.
    let backend = MemoryBackend::with_test_config(TestConfig::new(
        HardLimits {
            max_key_bytes: 1_024,
            max_value_bytes: 4_096,
        },
        AdmissionBudget {
            max_mutations: 20,
            max_mutation_bytes: 1 << 20,
            mutation_key_overhead_bytes: 0,
        },
    ));
    let seed_runtime = Runtime::new(backend.clone(), runtime_config(0, 4, 1)).expect("runtime");
    let seed_index = seed_runtime
        .create_index("backoff-recover", index_config(1, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for id in 0..5_u8 {
        insert(&seed_index, &mut model, id, f32::from(id)).await;
    }
    seed_runtime.shutdown().await.expect("shutdown");

    // Same-process retries after an UnknownApplied commit must NEVER defer
    // behind a 24h remote-progress probe interval.
    let runtime = Runtime::new(
        backend.clone(),
        runtime_config(1, 4, 8)
            .with_recovery_probe_interval(Duration::from_secs(86_400))
            .with_retry_backoff(Duration::from_millis(5), Duration::from_millis(20))
            .expect("config"),
    )
    .expect("runtime");
    // Let the cold Runtime's first KeyPool refill commit succeed
    // normally so the injected fault lands on the atomic leaf-split commit.
    backend.push_fault(CommitFault::Normal).expect("refill");
    backend
        .push_fault(CommitFault::UnknownApplied)
        .expect("fault");
    let index = runtime
        .open_index("backoff-recover")
        .await
        .expect("open index");
    wait_for_converged_topology(
        &backend,
        &index,
        1,
        4,
        "worker did not recover automatically after bounded backoff",
    )
    .await;
    let rendered = format!("{runtime:?}");
    assert!(rendered.contains("retired: 1"), "{rendered}");
    assert!(rendered.contains("deferred: 0"), "{rendered}");
    assert_converged(&backend, &index, &model).await;
    assert_records(&index, &model).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn saturated_queue_never_loses_correctness() {
    let backend = backend();
    // One worker and a single pending-or-running slot: offers saturate, and
    // persisted MaintenanceHints recover every dropped offer with zero searches.
    let runtime = Runtime::new(backend.clone(), runtime_config(1, 1, 8)).expect("runtime");
    let index = runtime
        .create_index("saturated", index_config(1, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for id in 0..24_u8 {
        insert(&index, &mut model, id, f32::from(id)).await;
    }
    wait_for_converged_topology(
        &backend,
        &index,
        1,
        4,
        "saturated queue did not converge from persisted hints",
    )
    .await;
    assert_converged(&backend, &index, &model).await;
    assert_records(&index, &model).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_with_pending_work_leaves_durable_state() {
    let backend = backend();
    let runtime = Runtime::new(backend.clone(), runtime_config(1, 1, 1)).expect("runtime");
    let index = runtime
        .create_index("shutdown", index_config(1, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    for id in 0..6_u8 {
        insert(&index, &mut model, id, f32::from(id)).await;
    }
    // Shutdown may interrupt the queue at any point; every durable state it
    // leaves is searchable.
    runtime.shutdown().await.expect("shutdown");
    let runtime = Runtime::new(
        backend.clone(),
        runtime_config(1, 4, 8).with_recovery_probe_interval(Duration::ZERO),
    )
    .expect("runtime");
    let index = runtime.open_index("shutdown").await.expect("open index");
    assert_records(&index, &model).await;
    wait_for_converged_topology(
        &backend,
        &index,
        1,
        4,
        "reopen after shutdown did not converge automatically",
    )
    .await;
    assert_converged(&backend, &index, &model).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn crash_restart_recovers_all_actionable_and_intermediate_states_without_search_or_write() {
    let backend = backend();
    let seed_runtime = Runtime::new(backend.clone(), runtime_config(0, 4, 8)).expect("runtime");
    let seed_index = seed_runtime
        .create_index("crash-all-states", index_config(2, 4))
        .await
        .expect("create index");
    let index_id = seed_index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let seed_config = runtime_config(0, 4, 8);
    let retry = RetryPolicy::for_fixup(&seed_config);
    let mut model = Model::new();
    let mut next_id = 0_u16;

    // Seed four independent trees with 5 records each (`min=2, max=4`).
    for bucket in 1..=4_i64 {
        for offset in 0..5_u16 {
            let id = rid_u16(next_id);
            next_id += 1;
            let x = f32::from(offset) * 10.0;
            seed_index
                .insert(record_in_bucket(id.clone(), x, bucket))
                .await
                .expect("insert");
            model.insert(id, model_record_in_bucket(x, bucket));
        }
    }

    let root = PartitionKey::new(1).expect("root");
    // Bucket 1: oversized Ready root (already actionable with persisted hint).

    // Bucket 2: DrainingSplit source + two ReceivingSplit targets.
    let tid_2 = crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(2)).await;
    split::expose_targets(
        StepDriver::Standalone(&backend),
        &manifest,
        tid_2,
        root,
        &retry,
    )
    .await
    .expect("expose split bucket 2");

    // Buckets 3 & 4: complete split, then delete one record from the 2-entry
    // leaf to create an undersized Ready non-root leaf (`count=1 < min=2`).
    let mut underfilled_leaf_4 = None;
    for bucket in [3_i64, 4_i64] {
        let tk = tree_key_for(bucket);
        let tid = crate::support::builders::tree_id_of(&backend, &manifest, &tk).await;
        for _ in 0..16_u64 {
            fixup::advance_partition(
                StepDriver::Standalone(&backend),
                &manifest,
                tid,
                root,
                None,
                &retry,
            )
            .await
            .expect("complete split");
            let partitions = audit::list_partitions(&backend, index_id).await;
            if partitions
                .iter()
                .filter(|(tree, _, _)| *tree == tk)
                .all(|(_, _, header)| header.state() == PartitionState::Ready)
            {
                break;
            }
        }
        let partitions = audit::list_partitions(&backend, index_id).await;
        let (_, leaf_pk, _) = partitions
            .into_iter()
            .find(|(tree, pk, header)| {
                *tree == tk && pk.get() != 1 && header.level() == 1 && header.entry_count() == 2
            })
            .expect("2-entry split leaf");
        let victim = first_leaf_record_id(&backend, index_id, bucket, leaf_pk).await;
        assert!(seed_index.delete(victim.clone()).await.expect("delete"));
        model.remove(&victim);
        if bucket == 4 {
            underfilled_leaf_4 = Some(leaf_pk);
        }
    }

    // Bucket 4: complete the leaf merge so its level-2 root is left with a
    // single child awaiting collapse after crash recovery.
    let tid_4 = crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(4)).await;
    fixup::advance_partition(
        StepDriver::Standalone(&backend),
        &manifest,
        tid_4,
        underfilled_leaf_4.expect("bucket 4 leaf"),
        Some(FixupKind::Merge),
        &retry,
    )
    .await
    .expect("merge bucket 4 leaf");

    // Confirm all expected states exist before dropping the seeding Runtime.
    let before = audit::list_partitions(&backend, index_id).await;
    let has_state = |state: PartitionState| before.iter().any(|(_, _, h)| h.state() == state);
    assert!(has_state(PartitionState::Ready));
    assert!(has_state(PartitionState::DrainingSplit));
    assert!(has_state(PartitionState::ReceivingSplit));
    assert!(
        before.iter().any(|(tk, _, h)| *tk == tree_key_for(4)
            && h.is_root()
            && h.level() == 2
            && h.entry_count() == 1),
        "bucket 4 root should await collapse"
    );
    assert!(maintenance_hint_count(&backend, index_id).await >= 4);

    // Simulate process crash / full Runtime drop (all in-memory state lost).
    seed_runtime.shutdown().await.expect("shutdown seed");

    // Reopen with a fresh Runtime: ZERO searches and ZERO foreground writes!
    let recovery_runtime = Runtime::new(
        backend.clone(),
        runtime_config(2, 16, 8).with_recovery_probe_interval(Duration::ZERO),
    )
    .expect("recovery runtime");
    let recovered = recovery_runtime
        .open_index("crash-all-states")
        .await
        .expect("open index");
    wait_for_converged_topology(
        &backend,
        &recovered,
        2,
        4,
        "fresh Runtime did not recover all 4 actionable/intermediate states without search or write",
    )
    .await;
    assert_converged(&backend, &recovered, &model).await;
    assert_records(&recovered, &model).await;
    recovery_runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queue_overflow_recovers_all_trees_from_persisted_hints() {
    let backend = backend();
    // Single worker with a 1-slot FixupQueue: a burst across 16 trees must
    // saturate the queue and drop most foreground offers.
    let runtime = Runtime::new(backend.clone(), runtime_config(1, 1, 8)).expect("runtime");
    let index = runtime
        .create_index("overflow-hints", index_config(1, 4))
        .await
        .expect("create index");
    let mut model = Model::new();
    let mut mutations = Vec::new();
    let mut id_counter = 0_u16;
    for bucket in 0..16_i64 {
        for offset in 0..5_u16 {
            let id = rid_u16(id_counter);
            id_counter += 1;
            let x = f32::from(offset);
            mutations.push(Mutation::Insert(record_in_bucket(id.clone(), x, bucket)));
            model.insert(id, model_record_in_bucket(x, bucket));
        }
    }
    index.batch_mutate(mutations).await.expect("burst insert");

    // Do NOT call search or issue any more writes: the worker must sweep the
    // persisted MaintenanceHint prefix after saturation and finish every tree.
    wait_for_converged_topology(
        &backend,
        &index,
        1,
        4,
        "queue overflow did not sweep persisted hints to finish all 16 trees",
    )
    .await;
    let rendered = format!("{runtime:?}");
    assert!(
        !rendered.contains("saturated: 0,"),
        "expected FixupQueue saturation during 16-tree burst with capacity=1: {rendered}"
    );
    assert_converged(&backend, &index, &model).await;
    assert_records(&index, &model).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn search_is_strictly_read_only_and_enqueues_no_fixups() {
    // Part 1: Actionable Ready root with workers = 0 -> search does zero writes.
    let backend = backend();
    let seed_runtime = Runtime::new(backend.clone(), runtime_config(0, 4, 1)).expect("runtime");
    let index = seed_runtime
        .create_index("readonly-search", index_config(1, 4))
        .await
        .expect("create index");
    let index_id = index.logical_index_id();
    let mut model = Model::new();
    for id in 0..5_u8 {
        insert(&index, &mut model, id, f32::from(id)).await;
    }
    assert_eq!(maintenance_hint_count(&backend, index_id).await, 1);

    backend.reset_operation_counts();
    let history_before = backend.history().len();
    let outcome = index
        .search(SearchRequest::new([2.1_f32], 3).expect("request"))
        .await
        .expect("search");
    assert_eq!(outcome.hits.first().expect("hit").id(), &rid(2));
    let counts = backend.operation_counts();
    assert_eq!(
        counts.begin_write, 0,
        "search opened a write txn: {counts:?}"
    );
    assert_eq!(counts.batch_mutate, 0, "search batch-mutated: {counts:?}");
    assert_eq!(counts.clear_range, 0, "search cleared ranges: {counts:?}");
    assert_eq!(backend.history().len(), history_before);

    // Advance into durable DrainingSplit state while workers = 0, then reopen
    // with an active worker whose recovery_probe_interval defers takeover.
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let seed_config = runtime_config(0, 4, 1);
    let retry = RetryPolicy::for_fixup(&seed_config);
    let tid_7 = crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(7)).await;
    split::expose_targets(
        StepDriver::Standalone(&backend),
        &manifest,
        tid_7,
        PartitionKey::new(1).expect("root"),
        &retry,
    )
    .await
    .expect("expose split");
    let (states, _) = topology(&backend, &index).await;
    assert!(
        states.contains(&PartitionState::DrainingSplit),
        "{states:?}"
    );
    seed_runtime.shutdown().await.expect("shutdown seed");

    // Part 2: Active maintenance worker (workers = 1) + DrainingSplit partition ->
    // after startup hint scan finishes its initial progress probe, repeated
    // searches perform ZERO writes and enqueue ZERO Fixups.
    let active_runtime = Runtime::new(
        backend.clone(),
        runtime_config(1, 16, 1).with_recovery_probe_interval(Duration::from_secs(86_400)),
    )
    .expect("active runtime");
    let active_index = active_runtime
        .open_index("readonly-search")
        .await
        .expect("open");
    wait_for_runtime_debug(
        &active_runtime,
        "deferred: 1",
        "startup scan completes initial progress probe",
    )
    .await;

    let debug_before = format!("{active_runtime:?}");
    assert!(debug_before.contains("enqueued: 0"), "{debug_before}");
    backend.reset_operation_counts();
    let history_before = backend.history().len();
    for query in [0.1_f32, 1.1, 2.1, 3.1, 4.1] {
        let outcome = active_index
            .search(SearchRequest::new([query], 2).expect("request"))
            .await
            .expect("search");
        assert!(!outcome.hits.is_empty());
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    let counts = backend.operation_counts();
    assert_eq!(counts.begin_write, 0, "search triggered writes: {counts:?}");
    assert_eq!(counts.batch_mutate, 0);
    assert_eq!(counts.clear_range, 0);
    assert_eq!(backend.history().len(), history_before);
    assert_eq!(
        format!("{active_runtime:?}"),
        debug_before,
        "search must not enqueue Fixups or wake maintenance workers"
    );
    active_runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn drop_index_clears_all_maintenance_hints() {
    let backend = MemoryBackend::with_test_config(TestConfig::default());
    let runtime = Runtime::new(backend.clone(), runtime_config(0, 4, 1)).expect("runtime");
    let index = runtime
        .create_index("drop-hints", index_config(1, 4))
        .await
        .expect("create index");
    let index_id = index.logical_index_id();
    let mut mutations = Vec::new();
    let mut id_counter = 0_u16;
    for bucket in 1..=4_i64 {
        for offset in 0..5_u16 {
            mutations.push(Mutation::Insert(record_in_bucket(
                rid_u16(id_counter),
                f32::from(offset),
                bucket,
            )));
            id_counter += 1;
        }
    }
    index.batch_mutate(mutations).await.expect("insert burst");
    assert_eq!(
        maintenance_hint_count(&backend, index_id).await,
        4,
        "expected 4 persisted hints before drop"
    );

    runtime.drop_index("drop-hints").await.expect("drop index");
    assert!(
        scan_raw_range(&backend, keys::maintenance_hint_range(index_id))
            .await
            .is_empty(),
        "drop_index left MaintenanceHint keys"
    );
    assert!(
        scan_raw_range(&backend, keys::index_range(index_id))
            .await
            .is_empty(),
        "drop_index left index keys"
    );
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_maintenance_hints_are_cleaned_without_touching_actionable_state() {
    let backend = backend();
    let seed_runtime = Runtime::new(backend.clone(), runtime_config(0, 4, 1)).expect("runtime");
    let seed_index = seed_runtime
        .create_index("stale-hints", index_config(1, 4))
        .await
        .expect("create index");
    let index_id = seed_index.logical_index_id();
    let mut model = Model::new();

    // Bucket 1: healthy non-actionable Ready root (2 entries <= max 4).
    for id in 0..2_u16 {
        let key = rid_u16(id);
        seed_index
            .insert(record_in_bucket(key.clone(), f32::from(id), 1))
            .await
            .expect("insert bucket 1");
        model.insert(key, model_record_in_bucket(f32::from(id), 1));
    }
    // Bucket 2: oversized actionable Ready root (5 entries > max 4).
    for offset in 0..5_u16 {
        let key = rid_u16(10 + offset);
        seed_index
            .insert(record_in_bucket(key.clone(), f32::from(offset), 2))
            .await
            .expect("insert bucket 2");
        model.insert(key, model_record_in_bucket(f32::from(offset), 2));
    }
    // Every insert marks its root; the seed Runtime has no workers to confirm
    // them, so the healthy bucket-1 root keeps a stale hint.
    assert_eq!(maintenance_hint_count(&backend, index_id).await, 2);

    // Inject stale empty hints: an idempotent one for the healthy Ready root
    // in bucket 1, and one for a non-existent partition in bucket 1.
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let tid_1 = crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(1)).await;
    raw_put(
        &backend,
        keys::maintenance_hint_key(index_id, tid_1, PartitionKey::new(1).expect("pk")),
        Bytes::new(),
    )
    .await;
    raw_put(
        &backend,
        keys::maintenance_hint_key(index_id, tid_1, PartitionKey::new(999).expect("pk")),
        Bytes::new(),
    )
    .await;
    assert_eq!(maintenance_hint_count(&backend, index_id).await, 3);
    seed_runtime.shutdown().await.expect("shutdown seed");

    // Reopening sweeps all 3 hints: deletes both stale hints and splits bucket 2.
    let runtime = Runtime::new(backend.clone(), runtime_config(1, 16, 8)).expect("runtime");
    let index = runtime.open_index("stale-hints").await.expect("open index");
    wait_for_converged_topology(
        &backend,
        &index,
        1,
        4,
        "worker did not clean stale hints and converge actionable bucket",
    )
    .await;

    // Bucket 1 remained a single healthy Ready root; bucket 2 split cleanly.
    let partitions = audit::list_partitions(&backend, index_id).await;
    let bucket_1: Vec<_> = partitions
        .iter()
        .filter(|(tk, _, _)| *tk == tree_key_for(1))
        .collect();
    assert_eq!(bucket_1.len(), 1);
    assert_eq!(bucket_1[0].2.entry_count(), 2);
    let bucket_2: Vec<_> = partitions
        .iter()
        .filter(|(tk, _, _)| *tk == tree_key_for(2))
        .collect();
    assert!(bucket_2.len() >= 3, "bucket 2 split: {bucket_2:?}");
    assert_converged(&backend, &index, &model).await;
    assert_records(&index, &model).await;
    runtime.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn background_hint_sweep_recovers_orphaned_peer_hints_without_reopen() {
    let backend = backend();

    // Writer A creates the index and stays open and idle with a fast periodic
    // background hint sweep enabled.
    let runtime_a = Runtime::new(
        backend.clone(),
        runtime_config(1, 16, 8)
            .with_background_hint_sweep(Some(Duration::from_millis(20)))
            .expect("sweep config"),
    )
    .expect("runtime a");
    let index_a = runtime_a
        .create_index("peer-crash-sweep", index_config(1, 4))
        .await
        .expect("create index");

    // Writer B (with 0 maintenance workers, simulating a writer that crashes
    // immediately after committing oversized writes) inserts 5 records and
    // shuts down without notifying Runtime A.
    let runtime_b = Runtime::new(backend.clone(), RuntimeConfig::read_only()).expect("runtime b");
    let index_b = runtime_b
        .open_index("peer-crash-sweep")
        .await
        .expect("open index b");
    let mut model = Model::new();
    for id in 0..5_u8 {
        insert(&index_b, &mut model, id, f32::from(id)).await;
    }
    assert_eq!(
        maintenance_hint_count(&backend, index_a.logical_index_id()).await,
        1
    );
    runtime_b.shutdown().await.expect("shutdown b");

    // Without Runtime A ever reopening, searching, or writing, its periodic
    // background hint sweep discovers and converges the orphaned hint.
    wait_for_converged_topology(
        &backend,
        &index_a,
        1,
        4,
        "background hint sweep did not recover orphaned peer hint",
    )
    .await;
    assert_converged(&backend, &index_a, &model).await;
    assert_records(&index_a, &model).await;
    runtime_a.shutdown().await.expect("shutdown a");
}

/// Sweeps recover every healthy hinted partition of an index that also holds a
/// corrupt one, which keeps its bytes and its hint: neither a partition nor its
/// hint is acted on, repaired, or cleared while its view does not decode.
///
/// Both hints fit one scan page and the corrupt one has the higher bucket, so
/// a page that failed as a whole would hide the healthy leaf from every random
/// ring start.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn corrupt_hinted_partition_does_not_block_recovery_of_its_neighbors() {
    for corrupt_counter in [false, true] {
        let backend = backend();
        let quiet = runtime_config(0, 16, 8);
        let retry = RetryPolicy::for_fixup(&quiet);
        let seed = Runtime::new(backend.clone(), quiet).expect("runtime");
        let index = seed
            .create_index("corrupt-hint", index_config(2, 4))
            .await
            .expect("create index");
        let index_id = index.logical_index_id();
        let manifest = crate::support::read_manifest(&backend, index_id).await;

        // Two trees, each split into two leaves and left with one of them
        // undersized: `(hint key, tree, leaf)`.
        let mut undersized = Vec::new();
        for bucket in [1_i64, 2] {
            for i in 0..5_u8 {
                let id = rid(10 * bucket as u8 + i);
                index
                    .insert(record_in_bucket(id, f32::from(i), bucket))
                    .await
                    .expect("insert");
            }
            let tree =
                crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(bucket))
                    .await;
            let root = PartitionKey::new(1).expect("root");
            while bucket_leaves(&backend, index_id, bucket).await.len() != 2 {
                fixup::advance_partition(
                    StepDriver::Standalone(&backend),
                    &manifest,
                    tree,
                    root,
                    None,
                    &retry,
                )
                .await
                .expect("split root");
            }
            let (leaf, _, _) = bucket_leaves(&backend, index_id, bucket).await[0];
            for id in &leaf_record_ids(&backend, index_id, bucket, leaf).await[1..] {
                assert!(index.delete(id.clone()).await.expect("delete"));
            }
            undersized.push((keys::maintenance_hint_key(index_id, tree, leaf), tree, leaf));
        }
        seed.shutdown().await.expect("shutdown seed");
        undersized.sort();
        let [
            (_, healthy_tree, healthy),
            (corrupt_hint, corrupt_tree, corrupt),
        ] = &undersized[..]
        else {
            panic!("one undersized leaf per tree");
        };
        let corrupt_key = if corrupt_counter {
            keys::leaf_counter_key(index_id, *corrupt_tree, *corrupt)
        } else {
            keys::header_key(index_id, *corrupt_tree, *corrupt)
        };
        // Only the two undersized leaves stay hinted.
        for (key, _) in scan_raw_range(&backend, keys::maintenance_hint_range(index_id)).await {
            if undersized.iter().all(|(hint, _, _)| key != hint.as_slice()) {
                raw_delete(&backend, key).await;
            }
        }
        let junk = Bytes::from_static(b"junk");
        raw_put(&backend, corrupt_key.clone(), junk.clone()).await;

        let runtime = Runtime::new(
            backend.clone(),
            runtime_config(1, 16, 8)
                .with_background_hint_sweep(Some(Duration::from_millis(20)))
                .expect("sweep config"),
        )
        .expect("runtime");
        runtime.open_index("corrupt-hint").await.expect("open");

        let healthy_header = Bytes::from(keys::header_key(index_id, *healthy_tree, *healthy));
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut read = backend.begin_read().await.expect("begin read");
            let retired = read
                .get(healthy_header.clone())
                .await
                .expect("get")
                .is_none();
            let hints = scan_raw_range(&backend, keys::maintenance_hint_range(index_id)).await;
            assert!(
                hints.iter().any(|(key, _)| key == corrupt_hint.as_slice()),
                "the corrupt leaf lost its hint"
            );
            if retired && hints.len() == 1 {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "corrupt_counter={corrupt_counter}: healthy leaf not recovered: {runtime:?}"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let mut read = backend.begin_read().await.expect("begin read");
        assert!(
            read.get(corrupt_key.into()).await.expect("get") == Some(junk),
            "the corrupt view was rewritten"
        );
        runtime.shutdown().await.expect("shutdown");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fresh_create_skips_empty_hint_scan_while_idempotent_reopen_scans() {
    let backend = backend();

    // Fresh create with periodic sweep disabled performs zero hint scans.
    let runtime_fresh = Runtime::new(
        backend.clone(),
        runtime_config(1, 16, 8)
            .with_background_hint_sweep(None)
            .expect("no sweep"),
    )
    .expect("runtime fresh");
    backend.reset_operation_counts();
    let _created = runtime_fresh
        .create_index("fresh-no-scan", index_config(1, 4))
        .await
        .expect("fresh create");
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        backend.operation_counts().scan,
        0,
        "fresh empty create must skip guaranteed-empty startup hint scan"
    );
    runtime_fresh.shutdown().await.expect("shutdown fresh");

    // Seed an oversized partition while workers = 0 so a hint persists.
    let seed = Runtime::new(backend.clone(), RuntimeConfig::read_only()).expect("seed");
    let seed_idx = seed.open_index("fresh-no-scan").await.expect("open seed");
    let mut model = Model::new();
    for id in 0..5_u8 {
        insert(&seed_idx, &mut model, id, f32::from(id)).await;
    }
    seed.shutdown().await.expect("shutdown seed");

    // Idempotent `create_index` reopen (same name + config) MUST pass
    // `scan_now = true` and converge the persisted hint even with periodic
    // sweep disabled.
    let runtime_reopen = Runtime::new(
        backend.clone(),
        runtime_config(1, 16, 8)
            .with_background_hint_sweep(None)
            .expect("no sweep"),
    )
    .expect("runtime reopen");
    let reopened = runtime_reopen
        .create_index("fresh-no-scan", index_config(1, 4))
        .await
        .expect("idempotent create reopen");
    wait_for_converged_topology(
        &backend,
        &reopened,
        1,
        4,
        "idempotent create_index reopen did not scan and converge persisted hints",
    )
    .await;
    assert_converged(&backend, &reopened, &model).await;
    runtime_reopen.shutdown().await.expect("shutdown reopen");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn external_progress_probe_defers_active_remote_and_takes_over_stalled() {
    let backend = backend();
    let seed = Runtime::new(backend.clone(), runtime_config(0, 4, 8)).expect("seed");
    let seed_index = seed
        .create_index("probe-takeover", index_config(2, 4))
        .await
        .expect("create");
    let index_id = seed_index.logical_index_id();
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let mut model = Model::new();
    for id in 0..12_u8 {
        insert(&seed_index, &mut model, id, f32::from(id)).await;
    }
    let root = PartitionKey::new(1).expect("root");
    let tk = tree_key_for(7);
    let tid = crate::support::builders::tree_id_of(&backend, &manifest, &tk).await;
    let retry = RetryPolicy::for_fixup(&runtime_config(0, 4, 8));
    // Expose the split so `pk(1)` is durably `DrainingSplit(count = 12)` with a hint.
    let exposed = ktann::maintenance::split::expose_targets(
        StepDriver::Standalone(&backend),
        &manifest,
        tid,
        root,
        &retry,
    )
    .await
    .expect("expose");
    assert!(matches!(exposed, StepStatus::Exposed { .. }));
    seed.shutdown().await.expect("shutdown seed");

    // Reopen with a 200ms probe interval (jittered [200ms, 250ms]): the
    // recovering peer observes DrainingSplit(12) on startup scan and defers
    // with zero write locks or commits.
    let peer = Runtime::new(
        backend.clone(),
        runtime_config(1, 16, 8)
            .with_recovery_probe_interval(Duration::from_millis(200))
            .with_background_hint_sweep(None)
            .expect("no sweep"),
    )
    .expect("peer");
    backend.reset_operation_counts();
    let peer_index = peer.open_index("probe-takeover").await.expect("open peer");
    tokio::time::sleep(Duration::from_millis(40)).await;
    let root_header = audit::list_partitions(&backend, index_id)
        .await
        .into_iter()
        .find(|(_, pk, _)| *pk == root)
        .expect("root")
        .2;
    assert_eq!(root_header.state(), PartitionState::DrainingSplit);
    assert_eq!(root_header.entry_count(), 12);
    assert_eq!(
        backend.operation_counts().begin_write,
        0,
        "first external sight of DrainingSplit must defer with zero write txns"
    );

    // Simulate active remote progress before the first probe fires: drain one
    // batch (12 -> 4). On the next probe (~200-250ms), the peer observes
    // progress (4 < 12) and re-defers for another [200ms, 250ms] with zero writes.
    let drained = ktann::maintenance::split::drain_batch(&backend, &manifest, tid, root, &retry)
        .await
        .expect("remote drain batch");
    assert_eq!(
        drained,
        StepStatus::Drained {
            moved: 8,
            remaining: 4,
        }
    );
    backend.reset_operation_counts();
    tokio::time::sleep(Duration::from_millis(250)).await;
    let root_header = audit::list_partitions(&backend, index_id)
        .await
        .into_iter()
        .find(|(_, pk, _)| *pk == root)
        .expect("root")
        .2;
    assert_eq!(root_header.state(), PartitionState::DrainingSplit);
    assert_eq!(root_header.entry_count(), 4);
    assert_eq!(
        backend.operation_counts().begin_write,
        0,
        "active remote progress (12 -> 4) must re-defer with zero write txns"
    );

    // Now the remote writer stalls/crashes at count = 4: after the re-deferred
    // probe interval elapses with count still 4, the peer takes over and
    // converges the split cleanly.
    wait_for_converged_topology(
        &backend,
        &peer_index,
        2,
        4,
        "peer did not take over stalled remote DrainingSplit after probe interval",
    )
    .await;
    assert_converged(&backend, &peer_index, &model).await;
    assert_records(&peer_index, &model).await;
    peer.shutdown().await.expect("shutdown peer");
}

/// A leaf that overgrew far past the training sample while no worker ran
/// (`maintenance_workers = 0`) still converges once workers start: its split
/// trains from a bounded stride sample, exposes, and drains every entry, and
/// the converged index passes the full audit and `Index::verify`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn overgrown_leaf_splits_from_a_bounded_sample_and_verifies() {
    const RECORDS: u16 = 5_000;
    let backend = backend();
    let runtime_a = Runtime::new(backend.clone(), runtime_config(0, 4, 8)).expect("runtime");
    let index_a = runtime_a
        .create_index("overgrown", index_config(64, 512))
        .await
        .expect("create index");
    let mut model = Model::new();
    let ids: Vec<u16> = (0..RECORDS).collect();
    for chunk in ids.chunks(250) {
        let mutations = chunk
            .iter()
            .map(|&id| {
                let x = f32::from(id) / 10.0;
                model.insert(rid_u16(id), model_record(x));
                Mutation::Insert(record_in_bucket(rid_u16(id), x, 7))
            })
            .collect();
        index_a.batch_mutate(mutations).await.expect("insert");
    }
    let (states, entries) = topology(&backend, &index_a).await;
    assert_eq!(states, [PartitionState::Ready]);
    assert_eq!(entries, u32::from(RECORDS));
    runtime_a.shutdown().await.expect("shutdown");

    let runtime_b = Runtime::new(backend.clone(), runtime_config(1, 64, 8)).expect("runtime");
    let index_b = runtime_b.open_index("overgrown").await.expect("open index");
    settle(&index_b, &backend, &model).await;
    assert_converged(&backend, &index_b, &model).await;
    let report = index_b
        .verify(ktann::api::VerifyOptions::default())
        .await
        .expect("verify");
    assert!(report.complete, "{report:?}");
    assert!(report.issues.is_empty(), "{report:?}");
    assert_eq!(report.objects.vector_records, u64::from(RECORDS));
    runtime_b.shutdown().await.expect("shutdown");
}

/// Foreground mutations confirm only their locally marked leaves via coalesced
/// point reads with zero `0x08` hint-ring scans, skip confirmation entirely on
/// in-place upserts and absent deletes, and isolate symmetric peer Runtimes
/// from scanning each other's unrelated persistent hints.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_hint_confirmation_avoids_ring_scans_and_isolates_peers() {
    let backend = backend();
    let cfg = runtime_config(1, 16, 8)
        .with_background_hint_sweep(None)
        .expect("no sweep");
    let runtime_a = Runtime::new(backend.clone(), cfg.clone()).expect("runtime a");
    let index_a = runtime_a
        .create_index("local-confirm", index_config(1, 8))
        .await
        .expect("create index");
    let index_id = index_a.logical_index_id();

    // Plant an unrelated orphaned hint on a retired partition key in tree 99.
    let orphan_hint = keys::maintenance_hint_key(
        index_id,
        ktann::api::TreeId::new(99).expect("tid"),
        PartitionKey::new(77).expect("pk"),
    );
    raw_put(&backend, orphan_hint.clone(), Bytes::new()).await;

    // Healthy insert in Runtime A writes a hint and confirms it ~1 s later via
    // point reads with ZERO hint-ring scans, leaving the unrelated orphan hint untouched.
    backend.reset_operation_counts();
    index_a
        .insert(record_in_bucket(rid(1), 1.0, 1))
        .await
        .expect("insert bucket 1");
    let mut test_scans = 1_usize;
    assert_eq!(maintenance_hint_count(&backend, index_id).await, 2);

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        test_scans += 1;
        if maintenance_hint_count(&backend, index_id).await <= 1 {
            break;
        }
        assert!(Instant::now() < deadline, "bucket 1 hint never cleared");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let ops = backend.operation_counts();
    assert_eq!(
        (
            ops.scan - test_scans,
            ops.batch_scan,
            ops.batch_get_and_scan
        ),
        (0, 0, 0),
        "local hint confirmation must not scan the 0x08 ring: {ops:?}"
    );
    // The unrelated orphan hint was never scanned or cleaned by Runtime A's write.
    let remaining_hints = scan_raw_range(&backend, keys::maintenance_hint_range(index_id)).await;
    assert_eq!(remaining_hints.len(), 1);
    assert_eq!(remaining_hints[0].0.as_ref(), orphan_hint.as_slice());

    // In-place upsert (`changes_count() == false`) and absent delete write zero
    // hints and schedule zero background confirmation reads or writes.
    index_a
        .upsert(record_in_bucket(rid(1), 1.5, 1))
        .await
        .expect("in-place upsert");
    assert!(!index_a.delete(rid(250)).await.expect("absent delete"));
    backend.reset_operation_counts();
    tokio::time::sleep(Duration::from_millis(1_300)).await;
    let quiet_ops = backend.operation_counts();
    assert_eq!(
        (
            quiet_ops.get,
            quiet_ops.batch_get,
            quiet_ops.begin_write,
            quiet_ops.scan,
            quiet_ops.batch_get_and_scan,
        ),
        (0, 0, 0, 0, 0),
        "in-place upsert and absent delete must schedule zero background confirmation: {quiet_ops:?}"
    );

    // A second symmetric Runtime B opening the index runs its startup ring scan
    // (clearing the orphan hint), after which writes on A and B confirm locally
    // with zero ring scans.
    let runtime_b = Runtime::new(backend.clone(), cfg).expect("runtime b");
    let index_b = runtime_b
        .open_index("local-confirm")
        .await
        .expect("open index b");
    wait_for_no_hints(&backend, index_id, "startup ring scan clears orphan hint").await;

    backend.reset_operation_counts();
    index_a
        .insert(record_in_bucket(rid(2), 2.0, 1))
        .await
        .expect("insert on A");
    index_b
        .insert(record_in_bucket(rid(3), 3.0, 2))
        .await
        .expect("insert on B");
    let mut peer_test_scans = 0_usize;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        peer_test_scans += 1;
        if maintenance_hint_count(&backend, index_id).await == 0 {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "both peers clear their own hints"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let peer_ops = backend.operation_counts();
    assert_eq!(
        (
            peer_ops.scan - peer_test_scans,
            peer_ops.batch_scan,
            peer_ops.batch_get_and_scan,
        ),
        (0, 0, 0),
        "symmetric peer writes must confirm without ring scans: {peer_ops:?}"
    );

    runtime_a.shutdown().await.expect("shutdown a");
    runtime_b.shutdown().await.expect("shutdown b");
}

/// Commits a canonical 17-byte `LeafCounter` add operand bumping only the
/// epoch (tag 0 + (Δcount = 0, Δepoch = 1)) directly on `backend`.
async fn bump_leaf_counter_epoch(
    backend: &MemoryBackend,
    counter: &Bytes,
) -> ktann::api::Result<()> {
    use ktann::storage::backend::WriteTxn;

    let mut operand = Vec::with_capacity(17);
    operand.push(0);
    operand.extend_from_slice(&(1_u128 << 64).to_le_bytes());
    let mut bump = backend.begin_write().await?;
    bump.batch_mutate(vec![ktann::storage::backend::Mutation::Add {
        key: counter.clone(),
        operand: Bytes::from(operand),
    }])
    .await?;
    bump.commit().await
}

/// Under continuous write contention on one hot `Ready` leaf, stale-hint
/// cleanup drops the mutated hot leaf on retry and deletes every uncontended
/// cold neighbor in the same scan page; meanwhile a `ReceivingSplit` leaf's
/// stale hint clears without aborting on concurrent `LeafCounter` writes.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stale_hint_cleanup_isolates_contended_hot_leaf_without_starving_cold_neighbors() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let backend = backend();
    let seed_cfg = runtime_config(0, 4, 8);
    let retry = RetryPolicy::for_fixup(&seed_cfg);
    let seed = Runtime::new(backend.clone(), seed_cfg).expect("seed");
    let seed_index = seed
        .create_index("stale-contend", index_config(1, 4))
        .await
        .expect("create");
    let index_id = seed_index.logical_index_id();

    // Seed 20 healthy `Ready` leaves (buckets 0..20, > STALE_LEAF_CLEANUP_BATCH=16),
    // all leaving persisted stale hints because seed has 0 workers.
    for bucket in 0..20_i64 {
        seed_index
            .insert(record_in_bucket(rid_u16(bucket as u16), 1.0, bucket))
            .await
            .expect("seed healthy leaf");
    }
    // Seed bucket 100 with an exposed split so we have a `ReceivingSplit` leaf
    // carrying a stale hint alongside its `DrainingSplit` source (which will be
    // deferred by a 24h probe interval so it stays `ReceivingSplit` during cleanup).
    for offset in 0..5_u16 {
        seed_index
            .insert(record_in_bucket(
                rid_u16(1000 + offset),
                f32::from(offset) * 10.0,
                100,
            ))
            .await
            .expect("seed split bucket");
    }
    let manifest = crate::support::read_manifest(&backend, index_id).await;
    let tid_hot = crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(0)).await;
    let tid_split =
        crate::support::builders::tree_id_of(&backend, &manifest, &tree_key_for(100)).await;
    let root = PartitionKey::new(1).expect("root");
    let StepStatus::Exposed { left, .. } = split::expose_targets(
        StepDriver::Standalone(&backend),
        &manifest,
        tid_split,
        root,
        &retry,
    )
    .await
    .expect("expose") else {
        panic!("expected exposed split");
    };
    // Plant a stale hint on the `ReceivingSplit` target `left`.
    let receiving_hint = keys::maintenance_hint_key(index_id, tid_split, left);
    raw_put(&backend, receiving_hint.clone(), Bytes::new()).await;
    seed.shutdown().await.expect("shutdown seed");

    // 20 healthy Ready leaves + 1 DrainingSplit source + 1 ReceivingSplit target = 22 hints.
    assert_eq!(maintenance_hint_count(&backend, index_id).await, 22);

    // Injects deterministic `LeafCounter` epoch bumps right before a write
    // transaction commits:
    // - when `hot_counter` is protected, forces one genuine `RetryableAbort` on
    //   the hot leaf while leaving cold neighbors untouched;
    // - when `receiving_header` is protected, bumps `receiving_counter` to prove
    //   `ReceivingSplit` stale-hint cleanup protects only `Header` (never aborts).
    let hot_counter = Bytes::from(keys::leaf_counter_key(index_id, tid_hot, root));
    let receiving_header = Bytes::from(keys::header_key(index_id, tid_split, left));
    let receiving_counter = Bytes::from(keys::leaf_counter_key(index_id, tid_split, left));
    let hot_bumps_left = Arc::new(AtomicUsize::new(1));
    let hot_aborts_injected = Arc::new(AtomicUsize::new(0));
    let receiving_bumps = Arc::new(AtomicUsize::new(0));
    let hook = {
        let raw = backend.clone();
        let (hot_bumps_left, hot_aborts_injected, receiving_bumps) = (
            Arc::clone(&hot_bumps_left),
            Arc::clone(&hot_aborts_injected),
            Arc::clone(&receiving_bumps),
        );
        HookBackend::new(backend.clone()).on_commit(move |protected| {
            let raw = raw.clone();
            let (hot_counter, receiving_header, receiving_counter) = (
                hot_counter.clone(),
                receiving_header.clone(),
                receiving_counter.clone(),
            );
            let (hot_bumps_left, hot_aborts_injected, receiving_bumps) = (
                Arc::clone(&hot_bumps_left),
                Arc::clone(&hot_aborts_injected),
                Arc::clone(&receiving_bumps),
            );
            Box::pin(async move {
                if protected.contains(&hot_counter)
                    && hot_bumps_left
                        .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                        .is_ok()
                {
                    bump_leaf_counter_epoch(&raw, &hot_counter).await?;
                    hot_aborts_injected.fetch_add(1, Ordering::SeqCst);
                }
                if protected.contains(&receiving_header) {
                    bump_leaf_counter_epoch(&raw, &receiving_counter).await?;
                    receiving_bumps.fetch_add(1, Ordering::SeqCst);
                }
                Ok(())
            })
        })
    };
    let cfg = runtime_config(1, 64, 8)
        .with_background_hint_sweep(None)
        .expect("no sweep")
        .with_recovery_probe_interval(Duration::from_secs(86_400));
    let runtime = Runtime::new(hook, cfg).expect("runtime");
    let _index = runtime.open_index("stale-contend").await.expect("open");

    // Wait for the startup ring scan to finish: every cold healthy leaf (19) and
    // the ReceivingSplit target must have their hints deleted, leaving ONLY the
    // contended hot leaf (bucket 0) and the deferred DrainingSplit source (bucket 100).
    let hot_hint = keys::maintenance_hint_key(index_id, tid_hot, root);
    let draining_hint = keys::maintenance_hint_key(index_id, tid_split, root);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let hints = scan_raw_range(&backend, keys::maintenance_hint_range(index_id)).await;
        if hints.len() == 2 {
            let keys_left: Vec<Vec<u8>> = hints.into_iter().map(|(k, _)| k.to_vec()).collect();
            assert!(
                keys_left.contains(&hot_hint),
                "hot hint kept: {keys_left:?}"
            );
            assert!(
                keys_left.contains(&draining_hint),
                "draining hint kept: {keys_left:?}"
            );
            assert!(
                !keys_left.contains(&receiving_hint),
                "ReceivingSplit hint cleaned"
            );
            break;
        }
        assert!(
            Instant::now() < deadline,
            "cold stale hints starved behind contended hot leaf: {} remaining",
            hints.len()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert_eq!(
        hot_aborts_injected.load(Ordering::SeqCst),
        1,
        "hot leaf must have triggered a real RetryableAbort before being dropped"
    );
    assert_eq!(
        receiving_bumps.load(Ordering::SeqCst),
        1,
        "ReceivingSplit cleanup must have succeeded despite concurrent LeafCounter bump"
    );
    runtime.shutdown().await.expect("shutdown");
}
