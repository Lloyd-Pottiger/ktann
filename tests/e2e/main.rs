//! Data-driven end-to-end integration corpus runner.
//!
//! Each `tests/datadriven/*.kddt` file runs as its own parallel `#[tokio::test]`
//! against the public `Runtime` / `Index` / `BulkBuildJob` API on the
//! deterministic `MemoryBackend`, diffing actual output against recorded
//! expectations. Run `KTANN_REWRITE=1 cargo test --test e2e` to regenerate
//! expectations intentionally and review the diff carefully.
//!
//! KDDT search requests use a test-only default leaf beam of 8 so small trees
//! exercise approximate routing while production `SearchOptions` keep their
//! default of 384. Directives may override it with `beam-size=`.

use std::collections::HashSet;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use ktann::api::{
    BulkBuildJob, BulkBuildOptions, BulkWorkerOptions, DataType, ErrorKind, FieldId, FieldSchema,
    GetOptions, Index, IndexConfig, LocalGraphConfig, LogicalIndexId, Metric, Mutation,
    MutationOutcome, PayloadProjection, Predicate, Record, RoutingMode, RuntimeConfig,
    SearchOptions, SearchRequest, SynopsisConfig, UpsertResult, Value, VerifyOptions,
};
use ktann::bulk::InputSnapshot;
use ktann::maintenance::merge::{self, Advance as MergeAdvance};
use ktann::maintenance::split::{self, Advance as SplitAdvance};
use ktann::runtime::{RetryPolicy, Runtime};
use ktann::storage::backend::{Backend, HardLimits, ReadOps, ScanLimits};
use ktann::storage::keys::{self, KeyRange, LogicalKey, TreeKey};
use ktann::storage::values::PartitionState;

#[path = "../support/mod.rs"]
#[allow(dead_code)]
mod support;

mod datadriven;
#[path = "../support/dataset.rs"]
mod dataset;
#[path = "../support/fixtures.rs"]
mod fixtures;
mod predicate;

use datadriven::{Directive, Mismatch};
use support::oracle::{Model, ModelRecord};
use support::{CommitFault, Durability, MemoryBackend, Rng, TestConfig};

/// The corpus directory, relative to the crate root.
const CORPUS_DIR: &str = "tests/datadriven";

/// Keeps small KDDT datasets approximate enough to exercise tree routing.
const TEST_DEFAULT_LEAF_BEAM: u32 = 8;

/// Every registered `.kddt` file stem in alphabetical order.
const CORPUS_FILES: &[&str] = &[
    "bulk_build",
    "crud",
    "fanout",
    "faults",
    "filtering",
    "local_hnsw",
    "maintenance_hints",
    "merge_steps",
    "search",
    "split_steps",
];

macro_rules! kddt_test {
    ($name:ident) => {
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn $name() {
            run_corpus_file(stringify!($name)).await;
        }
    };
}

kddt_test!(bulk_build);
kddt_test!(crud);
kddt_test!(fanout);
kddt_test!(faults);
kddt_test!(filtering);
kddt_test!(local_hnsw);
kddt_test!(maintenance_hints);
kddt_test!(merge_steps);
kddt_test!(search);
kddt_test!(split_steps);

#[test]
fn all_kddt_files_are_registered() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(CORPUS_DIR);
    let actual: Vec<String> = datadriven::corpus_files(&dir)
        .into_iter()
        .map(|path| {
            path.file_stem()
                .expect("kddt file stem")
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let expected: Vec<String> = CORPUS_FILES.iter().map(|s| (*s).to_string()).collect();
    assert_eq!(
        actual, expected,
        "every tests/datadriven/*.kddt file must be registered in CORPUS_FILES and kddt_test!"
    );
}

async fn run_corpus_file(stem: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(CORPUS_DIR)
        .join(format!("{stem}.kddt"));
    let rewrite = datadriven::rewrite_enabled();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let directives = datadriven::parse(&path, &text);

    let mut harness = Harness::new();
    let mut outputs = Vec::with_capacity(directives.len());
    let mut mismatches = Vec::new();

    for directive in &directives {
        let actual = harness.execute(directive).await;
        if !rewrite && directive.expected != actual {
            let mismatch = Mismatch {
                path: path.clone(),
                line: directive.line,
                raw_header: directive.raw_header.clone(),
                expected: directive.expected.clone(),
                actual: actual.clone(),
            };
            eprintln!("{mismatch}");
            mismatches.push(mismatch);
        }
        outputs.push(actual);
    }

    harness.shutdown().await;

    if rewrite {
        let rendered = datadriven::render(&directives, &outputs);
        if rendered != text {
            std::fs::write(&path, rendered)
                .unwrap_or_else(|error| panic!("rewrite {}: {error}", path.display()));
        }
        return;
    }

    assert!(
        mismatches.is_empty(),
        "data-driven mismatches in {} (set KTANN_REWRITE=1 to regenerate):\n\n{}",
        path.display(),
        mismatches
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n\n")
    );
}

/// Pending Bulk Build reservation held across `leave-building` directives.
struct PendingBulkBuild {
    name: String,
    job: BulkBuildJob<MemoryBackend>,
    worker_opts: BulkWorkerOptions,
    expect_disk: bool,
    records: Vec<Record>,
    _temp_dir: tempfile::TempDir,
}

/// One corpus file's world: backend, runtime, active index, pending bulk job,
/// and the caller-side ground-truth model.
struct Harness {
    backend: Option<MemoryBackend>,
    runtime: Option<Runtime<MemoryBackend>>,
    index: Option<Index<MemoryBackend>>,
    pending_bulk: Option<PendingBulkBuild>,
    name: String,
    workers: usize,
    model: Model,
    maintenance_clock: u64,
}

impl Harness {
    fn new() -> Self {
        Self {
            backend: None,
            runtime: None,
            index: None,
            pending_bulk: None,
            name: "index".to_string(),
            workers: 0,
            model: Model::new(),
            maintenance_clock: 1_000,
        }
    }

    async fn shutdown(&mut self) {
        self.pending_bulk = None;
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown().await.expect("runtime shutdown");
        }
        self.index = None;
    }

    fn backend(&self) -> &MemoryBackend {
        self.backend
            .as_ref()
            .expect("directive requires new-index or bulk-build first")
    }

    fn runtime(&self) -> &Runtime<MemoryBackend> {
        self.runtime
            .as_ref()
            .expect("directive requires an active runtime")
    }

    fn index(&self) -> &Index<MemoryBackend> {
        self.index
            .as_ref()
            .expect("directive requires an open active index")
    }

    async fn execute(&mut self, directive: &Directive) -> String {
        match directive.command() {
            "new-index" => self.new_index(directive).await,
            "bulk-build" => self.bulk_build(directive).await,
            "complete-bulk-build" => self.complete_bulk_build(directive).await,
            "abort-bulk-build" => self.abort_bulk_build(directive).await,
            "open-index" => self.open_index(directive).await,
            "load" => self.load(directive).await,
            "insert" | "upsert" => self.mutate_lines(directive).await,
            "batch-mutate" => self.batch_mutate(directive).await,
            "delete" => self.delete_lines(directive).await,
            "get" => self.get_lines(directive).await,
            "batch-get" => self.batch_get_lines(directive).await,
            "search" => self.search(directive).await,
            "verify" => self.verify(directive).await,
            "settle" => self.settle(directive).await,
            "split-step" => self.split_step(directive).await,
            "split" => self.split_full(directive).await,
            "merge-step" => self.merge_step(directive).await,
            "merge" => self.merge_full(directive).await,
            "format-tree" => self.format_tree(directive).await,
            "inject-fault" => self.inject_fault(directive),
            "restart" => self.restart(directive).await,
            "drop-index" => self.drop_index(directive).await,
            "shutdown" => self.shutdown_runtime(directive).await,
            other => panic!("unknown directive `{other}` at line {}", directive.line),
        }
    }

    async fn new_index(&mut self, directive: &Directive) -> String {
        directive.validate_args(
            &[
                "name",
                "dimension",
                "metric",
                "fields",
                "tree-key-fields",
                "min-entries",
                "max-entries",
                "leaf-min",
                "leaf-max",
                "internal-min",
                "internal-max",
                "local-graph",
                "graph-m",
                "graph-ef",
                "workers",
            ],
            &[],
            &[],
        );
        self.shutdown().await;
        let name = directive.arg("name").unwrap_or("index").to_string();
        let config = match parse_index_config(directive) {
            Ok(config) => config,
            Err(error) => return format!("error: {:?}\n", error.kind()),
        };
        let workers = directive.arg_usize("workers", 0);
        let backend = durable_backend();
        let runtime = Runtime::new(backend.clone(), runtime_config(workers)).expect("runtime");
        match runtime.create_index(&name, config).await {
            Ok(index) => {
                self.backend = Some(backend);
                self.runtime = Some(runtime);
                self.index = Some(index);
                self.name = name.clone();
                self.workers = workers;
                self.model.clear();
                format!("created index {name:?}\n")
            }
            Err(error) => {
                runtime.shutdown().await.expect("runtime shutdown");
                format!("error: {:?}\n", error.kind())
            }
        }
    }

    async fn bulk_build(&mut self, directive: &Directive) -> String {
        directive.validate_args(
            &[
                "name",
                "dimension",
                "metric",
                "fields",
                "tree-key-fields",
                "min-entries",
                "max-entries",
                "leaf-min",
                "leaf-max",
                "internal-min",
                "internal-max",
                "local-graph",
                "graph-m",
                "graph-ef",
                "dataset",
                "seed",
                "tree",
                "sample-items",
                "refinement-rounds",
                "distributed-workers",
                "memory-bytes",
            ],
            &["disk", "validate", "leave-building", "reuse-runtime"],
            &[],
        );
        let reuse_runtime = directive.flag("reuse-runtime");
        if !reuse_runtime {
            self.shutdown().await;
        } else {
            self.pending_bulk = None;
        }

        let name = directive.arg("name").unwrap_or("index").to_string();
        let config = match parse_index_config(directive) {
            Ok(config) => config,
            Err(error) => return format!("error: {:?}\n", error.kind()),
        };

        let records = build_bulk_records(directive, &config);
        let temp_dir = tempfile::tempdir().expect("bulk temp dir");
        let source_dir = temp_dir.path().join("source");
        let input = match InputSnapshot::create(
            &source_dir,
            config.clone(),
            64 << 20,
            records.iter().cloned().map(Ok),
        ) {
            Ok(input) => input,
            Err(error) => return format!("error: {:?}\n", error.kind()),
        };

        let build_opts = BulkBuildOptions::new()
            .with_sample_items(directive.arg_usize("sample-items", 8))
            .and_then(|opts| {
                opts.with_refinement_rounds(
                    u8::try_from(directive.arg_usize("refinement-rounds", 2))
                        .expect("refinement-rounds u8"),
                )
            })
            .expect("valid bulk build options");

        let expect_disk = directive.flag("disk");
        let distributed_workers = directive.arg_usize("distributed-workers", 1);
        let mut worker_opts =
            BulkWorkerOptions::new().with_validate_before_activate(directive.flag("validate"));
        if expect_disk || distributed_workers > 1 {
            let work_dir = temp_dir.path().join("work");
            std::fs::create_dir(&work_dir).expect("create bulk work dir");
            worker_opts = worker_opts.with_workspace(work_dir).expect("workspace");
        }
        if distributed_workers > 1 {
            worker_opts = worker_opts
                .with_distributed_workers(distributed_workers)
                .expect("distributed workers");
        }
        if let Some(mem) = directive.arg("memory-bytes") {
            let bytes: usize = mem.parse().expect("memory-bytes");
            worker_opts = worker_opts.with_memory_bytes(bytes).expect("memory-bytes");
        } else if expect_disk {
            // Small resident cap forces spill to the scratch workspace.
            worker_opts = worker_opts
                .with_memory_bytes(8 * 1024)
                .expect("disk spill memory budget");
        }

        if !reuse_runtime {
            let backend = durable_backend();
            let runtime = Runtime::new(backend.clone(), runtime_config(0)).expect("runtime");
            self.backend = Some(backend);
            self.runtime = Some(runtime);
            self.workers = 0;
        }

        let job = match self
            .runtime()
            .start_bulk_build(&name, &input, build_opts)
            .await
        {
            Ok(job) => job,
            Err(error) => return format!("error: {:?}\n", error.kind()),
        };

        if directive.flag("leave-building") {
            let status = job.status().await.expect("bulk build status");
            self.name = name.clone();
            self.pending_bulk = Some(PendingBulkBuild {
                name: name.clone(),
                job,
                worker_opts,
                expect_disk,
                records,
                _temp_dir: temp_dir,
            });
            return format!("reserved index {name:?} status={status:?}\n");
        }

        match job
            .complete_with_report(worker_opts, Default::default())
            .await
        {
            Ok((index, report)) => {
                if expect_disk {
                    assert!(
                        !report.in_memory_mode() && report.scratch_written_bytes() > 0,
                        "bulk-build disk mode at line {} did not spill to workspace",
                        directive.line
                    );
                }
                self.index = Some(index);
                self.name = name.clone();
                self.model.clear();
                self.accept_model_chunk(&records);
                format!(
                    "published index {name:?} records={} trees={} partitions={} in_memory={}\n",
                    report.records(),
                    report.trees(),
                    report.partitions(),
                    report.in_memory_mode()
                )
            }
            Err(error) => format!("error: {:?}\n", error.kind()),
        }
    }

    async fn complete_bulk_build(&mut self, directive: &Directive) -> String {
        directive.validate_args(&[], &[], &[]);
        let pending = self
            .pending_bulk
            .take()
            .expect("complete-bulk-build requires bulk-build with leave-building");
        match pending
            .job
            .complete_with_report(pending.worker_opts, Default::default())
            .await
        {
            Ok((index, report)) => {
                if pending.expect_disk {
                    assert!(
                        !report.in_memory_mode() && report.scratch_written_bytes() > 0,
                        "complete-bulk-build disk mode at line {} did not spill",
                        directive.line
                    );
                }
                self.index = Some(index);
                self.name = pending.name.clone();
                self.model.clear();
                self.accept_model_chunk(&pending.records);
                format!(
                    "published index {:?} records={} trees={} partitions={} in_memory={}\n",
                    pending.name,
                    report.records(),
                    report.trees(),
                    report.partitions(),
                    report.in_memory_mode()
                )
            }
            Err(error) => format!("error: {:?}\n", error.kind()),
        }
    }

    async fn abort_bulk_build(&mut self, directive: &Directive) -> String {
        directive.validate_args(&[], &[], &[]);
        let pending = self
            .pending_bulk
            .take()
            .expect("abort-bulk-build requires bulk-build with leave-building");
        match pending.job.abort().await {
            Ok(()) => "aborted\n".to_string(),
            Err(error) => format!("error: {:?}\n", error.kind()),
        }
    }

    async fn open_index(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["name"], &[], &[]);
        let name = directive
            .arg("name")
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| self.name.clone());
        match self.runtime().open_index(&name).await {
            Ok(index) => {
                if self.index.is_none() {
                    self.index = Some(index);
                    self.name = name.clone();
                }
                format!("opened index {name:?}\n")
            }
            Err(error) => format!("error: {:?}\n", error.kind()),
        }
    }

    async fn load(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["dataset", "tree", "seed", "batch"], &[], &[]);
        let spec = directive.require("dataset");
        let seed = directive.arg_u64("seed", 42);
        let batch_size = directive.arg_usize("batch", 100);
        assert!(batch_size > 0, "load batch= must be positive");
        let config = self.index().config().clone();
        let data = dataset::generate(spec, config.dimension(), seed);
        let count = data.len();
        let tree = TreeRule::parse(directive, &config);

        let records: Vec<Record> = (0..count)
            .map(|ordinal| {
                let fields = fill_fields(
                    &config,
                    tree.as_ref().map(|rule| rule.value(ordinal)).as_deref(),
                    ordinal,
                    &[],
                    directive.line,
                );
                Record::new(
                    data.ids[ordinal].clone(),
                    data.vectors[ordinal].clone(),
                    fields,
                )
                .expect("dataset record")
            })
            .collect();

        for chunk in records.chunks(batch_size) {
            let result = if batch_size == 1 {
                self.index().insert(chunk[0].clone()).await
            } else {
                self.index()
                    .batch_mutate(chunk.iter().cloned().map(Mutation::Insert).collect())
                    .await
                    .map(|_| ())
            };
            match result {
                Ok(()) => self.accept_model_chunk(chunk),
                Err(error) if error.kind() == ErrorKind::CommitOutcomeUnknown => {
                    for record in chunk {
                        self.recover_one(record.id()).await;
                    }
                }
                Err(error) => return format!("error: {:?}\n", error.kind()),
            }
        }
        format!("loaded {count} records (dataset={spec}, seed={seed})\n")
    }

    fn accept_model_chunk(&mut self, chunk: &[Record]) {
        for record in chunk {
            self.model.insert(
                record.id().clone(),
                ModelRecord {
                    vector: Arc::from(record.vector()),
                    fields: record.fields().to_vec().into_boxed_slice(),
                },
            );
        }
    }

    async fn mutate_lines(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["tree"], &[], &[]);
        let upsert = directive.command() == "upsert";
        let config = self.index().config().clone();
        let tree = TreeRule::parse(directive, &config);
        let mut out = String::new();
        for (ordinal, line) in directive.input.iter().enumerate() {
            let parsed = parse_record_line(line, directive.line);
            let fields = fill_fields(
                &config,
                tree.as_ref().map(|rule| rule.value(ordinal)).as_deref(),
                ordinal,
                &parsed.fields,
                directive.line,
            );
            let mut record = Record::new(parsed.id.clone(), parsed.vector, fields).expect("record");
            if let Some(payload) = parsed.payload {
                record = record.with_payload(payload).expect("payload");
            }
            let id = parsed.id;
            let result = if upsert {
                self.index()
                    .upsert(record.clone())
                    .await
                    .map(|outcome| match outcome {
                        UpsertResult::Created => "created",
                        UpsertResult::Replaced => "replaced",
                        _ => unreachable!("supported upsert outcomes"),
                    })
            } else {
                self.index().insert(record.clone()).await.map(|_| "ok")
            };
            match result {
                Ok(label) => {
                    self.model.insert(
                        id.clone(),
                        ModelRecord {
                            vector: record.vector().into(),
                            fields: record.fields().to_vec().into_boxed_slice(),
                        },
                    );
                    out.push_str(&format!("{}: {label}\n", datadriven::show_id(&id)));
                }
                Err(error) => out.push_str(&self.mutation_error_line(&id, &error).await),
            }
        }
        out
    }

    async fn batch_mutate(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["tree"], &[], &[]);
        let config = self.index().config().clone();
        let tree = TreeRule::parse(directive, &config);
        let mut mutations = Vec::with_capacity(directive.input.len());
        let mut ids = Vec::with_capacity(directive.input.len());

        for (ordinal, line) in directive.input.iter().enumerate() {
            let (op, rest) = line.split_once(' ').unwrap_or_else(|| {
                panic!(
                    "batch-mutate line {} needs `<insert|upsert|delete> ...`, got `{line}`",
                    directive.line
                )
            });
            match op {
                "insert" | "upsert" => {
                    let parsed = parse_record_line(rest.trim(), directive.line);
                    let fields = fill_fields(
                        &config,
                        tree.as_ref().map(|rule| rule.value(ordinal)).as_deref(),
                        ordinal,
                        &parsed.fields,
                        directive.line,
                    );
                    let mut record =
                        Record::new(parsed.id.clone(), parsed.vector, fields).expect("record");
                    if let Some(payload) = parsed.payload {
                        record = record.with_payload(payload).expect("payload");
                    }
                    ids.push(parsed.id);
                    mutations.push(if op == "upsert" {
                        Mutation::Upsert(record)
                    } else {
                        Mutation::Insert(record)
                    });
                }
                "delete" => {
                    let id = Bytes::from(rest.trim().to_string());
                    ids.push(id.clone());
                    mutations.push(Mutation::Delete(id));
                }
                other => panic!(
                    "batch-mutate at line {}: unknown op `{other}`",
                    directive.line
                ),
            }
        }

        match self.index().batch_mutate(mutations.clone()).await {
            Ok(outcomes) => {
                let mut out = String::new();
                for ((mutation, id), outcome) in mutations.iter().zip(&ids).zip(outcomes) {
                    match mutation {
                        Mutation::Insert(record) | Mutation::Upsert(record) => {
                            self.model.insert(
                                id.clone(),
                                ModelRecord {
                                    vector: Arc::from(record.vector()),
                                    fields: record.fields().to_vec().into_boxed_slice(),
                                },
                            );
                        }
                        Mutation::Delete(_) => {
                            self.model.remove(id);
                        }
                        _ => unreachable!("supported mutation variants"),
                    }
                    let label = match outcome {
                        MutationOutcome::Inserted => "inserted",
                        MutationOutcome::Upserted { replaced: false } => "created",
                        MutationOutcome::Upserted { replaced: true } => "replaced",
                        MutationOutcome::Deleted { existed: true } => "deleted=true",
                        MutationOutcome::Deleted { existed: false } => "deleted=false",
                        _ => unreachable!("supported mutation outcomes"),
                    };
                    out.push_str(&format!("{}: {label}\n", datadriven::show_id(id)));
                }
                out
            }
            Err(error) if error.kind() == ErrorKind::CommitOutcomeUnknown => {
                let mut recovered = Vec::with_capacity(ids.len());
                for id in &ids {
                    let status = self.recover_one(id).await;
                    recovered.push(format!("{}={status}", datadriven::show_id(id)));
                }
                format!(
                    "error: CommitOutcomeUnknown (recovered: {})\n",
                    recovered.join(" ")
                )
            }
            Err(error) => format!("error: {:?}\n", error.kind()),
        }
    }

    async fn delete_lines(&mut self, directive: &Directive) -> String {
        directive.validate_args(&[], &[], &[]);
        let mut out = String::new();
        for line in &directive.input {
            let id = Bytes::from(line.trim().to_string());
            match self.index().delete(id.clone()).await {
                Ok(existed) => {
                    if existed {
                        self.model.remove(&id);
                    }
                    out.push_str(&format!("{}: {existed}\n", datadriven::show_id(&id)));
                }
                Err(error) => out.push_str(&self.mutation_error_line(&id, &error).await),
            }
        }
        out
    }

    async fn get_lines(&mut self, directive: &Directive) -> String {
        directive.validate_args(&[], &["payload", "verbose"], &[]);
        let include_payload = directive.flag("payload");
        let verbose = directive.flag("verbose");
        let opts = if include_payload {
            GetOptions::default().with_payload()
        } else {
            GetOptions::default()
        };
        let mut out = String::new();
        for line in &directive.input {
            let id = Bytes::from(line.trim().to_string());
            match self.index().get(id.clone(), opts).await {
                Ok(stored) => {
                    out.push_str(&format_get_line(
                        &id,
                        stored.as_ref(),
                        include_payload,
                        verbose,
                    ));
                }
                Err(error) => out.push_str(&format!(
                    "{}: error {:?}\n",
                    datadriven::show_id(&id),
                    error.kind()
                )),
            }
        }
        out
    }

    async fn batch_get_lines(&mut self, directive: &Directive) -> String {
        directive.validate_args(&[], &["payload", "verbose"], &[]);
        let include_payload = directive.flag("payload");
        let verbose = directive.flag("verbose");
        let opts = if include_payload {
            GetOptions::default().with_payload()
        } else {
            GetOptions::default()
        };
        let ids: Vec<Bytes> = directive
            .input
            .iter()
            .map(|line| Bytes::from(line.trim().to_string()))
            .collect();
        match self.index().batch_get(ids.clone(), opts).await {
            Ok(results) => {
                let mut out = String::new();
                for (id, stored) in ids.iter().zip(results) {
                    out.push_str(&format_get_line(
                        id,
                        stored.as_ref(),
                        include_payload,
                        verbose,
                    ));
                }
                out
            }
            Err(error) => format!("error: {:?}\n", error.kind()),
        }
    }

    async fn recover_one(&mut self, id: &Bytes) -> &'static str {
        let stored = self
            .index()
            .get(id.clone(), GetOptions::default())
            .await
            .expect("recovery read");
        match stored {
            Some(stored) => {
                self.model.insert(
                    id.clone(),
                    ModelRecord {
                        vector: Arc::from(stored.vector()),
                        fields: stored.fields().to_vec().into_boxed_slice(),
                    },
                );
                "present"
            }
            None => {
                self.model.remove(id);
                "absent"
            }
        }
    }

    async fn mutation_error_line(&mut self, id: &Bytes, error: &ktann::api::Error) -> String {
        if error.kind() == ErrorKind::CommitOutcomeUnknown {
            let recovered = self.recover_one(id).await;
            format!(
                "{}: error CommitOutcomeUnknown (recovered: {recovered})\n",
                datadriven::show_id(id)
            )
        } else {
            format!("{}: error {:?}\n", datadriven::show_id(id), error.kind())
        }
    }

    async fn search(&mut self, directive: &Directive) -> String {
        directive.validate_args(
            &[
                "k",
                "vector",
                "where",
                "routing",
                "ef-search",
                "beam-size",
                "scanned-tree-keys",
                "visited-partitions",
            ],
            &["read-only"],
            &["where"],
        );
        let k = directive.arg_usize("k", 10);
        let vector = parse_vector(directive.require("vector"));
        let options = match build_search_options(directive) {
            Ok(options) => options,
            Err(error) => return format!("error: {:?}\n", error.kind()),
        };
        let mut request = match SearchRequest::new(vector.as_ref(), k) {
            Ok(request) => request,
            Err(error) => return format!("error: {:?}\n", error.kind()),
        };
        let schema = self.index().config().fields();
        let mut predicates: Vec<Predicate> = directive
            .args_of("where")
            .map(|clause| predicate::parse_expr(clause, schema, directive.line))
            .collect();
        match predicates.len() {
            0 => {}
            1 => request = request.with_predicate(predicates.pop().expect("single predicate")),
            _ => request = request.with_predicate(Predicate::And(predicates)),
        }
        request = request.with_options(options);

        let read_only = directive.flag("read-only");
        let outcome = if read_only {
            let backend = self.backend().clone();
            let reader_rt = Runtime::new(backend.clone(), runtime_config(0)).expect("reader rt");
            let reader_idx = reader_rt
                .open_index(&self.name)
                .await
                .expect("open reader index");
            let before = backend.operation_counts();
            let result = reader_idx.search(request).await;
            let after = backend.operation_counts();
            reader_rt.shutdown().await.expect("reader rt shutdown");
            assert_eq!(
                (
                    after.begin_write,
                    after.put,
                    after.insert,
                    after.delete,
                    after.batch_mutate,
                    after.clear_range,
                ),
                (
                    before.begin_write,
                    before.put,
                    before.insert,
                    before.delete,
                    before.batch_mutate,
                    before.clear_range,
                ),
                "read-only search at line {} performed backend writes",
                directive.line
            );
            result
        } else {
            self.index().search(request).await
        };

        match outcome {
            Ok(outcome) => {
                let mut out = String::new();
                for hit in &outcome.hits {
                    out.push_str(&format!(
                        "{}: {}\n",
                        datadriven::show_id(hit.id()),
                        format_distance(hit.distance())
                    ));
                }
                out.push_str(&format!(
                    "usage: scanned_tree_keys={} visited_partitions={} visited_leaf_entries={}\n",
                    outcome.usage.scanned_tree_keys,
                    outcome.usage.visited_partitions,
                    outcome.usage.visited_leaf_entries,
                ));
                let mut exhausted = Vec::new();
                if outcome.exhausted.scanned_tree_keys {
                    exhausted.push("scanned_tree_keys");
                }
                if outcome.exhausted.visited_partitions {
                    exhausted.push("visited_partitions");
                }
                if !exhausted.is_empty() {
                    out.push_str(&format!("exhausted: {}\n", exhausted.join(" ")));
                }
                if read_only {
                    out.push_str("read-only: 0 writes\n");
                }
                out
            }
            Err(error) => format!("error: {:?}\n", error.kind()),
        }
    }

    async fn verify(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["max-objects", "max-issues"], &["hints"], &[]);
        let mut opts = VerifyOptions::default();
        if let Some(raw) = directive.arg("max-objects") {
            let limit: u64 = raw.parse().expect("max-objects");
            opts = opts.with_object_limit(limit).expect("valid object limit");
        }
        if let Some(raw) = directive.arg("max-issues") {
            let limit: usize = raw.parse().expect("max-issues");
            opts = opts.with_issue_limit(limit).expect("valid issue limit");
        }
        let report = match self.index().verify(opts).await {
            Ok(report) => report,
            Err(error) => return format!("error: {:?}\n", error.kind()),
        };

        // Cross-check exact record content against the caller model whenever
        // full public verification reports zero issues.
        if report.complete && report.issues.is_empty() {
            let audit_report =
                support::audit::run(self.backend(), self.index().logical_index_id(), &self.model)
                    .await
                    .unwrap_or_else(|mismatch| {
                        panic!(
                            "verify at line {}: model audit mismatch: {mismatch}",
                            directive.line
                        )
                    });
            assert_eq!(
                report.objects.vector_records, audit_report.records as u64,
                "verify record count disagrees with model at line {}",
                directive.line
            );
        }

        let mut line = format!(
            "verify: complete={} issues={} records={} trees={} partitions={} max_level={}",
            report.complete,
            report.issues.len(),
            report.objects.vector_records,
            report.topology.trees,
            report.topology.partitions,
            report.topology.max_level.unwrap_or(0),
        );
        if self.index().config().local_graph().is_some() {
            let graphs = count_persisted_graphs(
                self.backend(),
                self.index().logical_index_id(),
                self.index().config(),
            )
            .await;
            line.push_str(&format!(" graphs={graphs}"));
        }
        if directive.flag("hints") {
            let hints =
                maintenance_hint_count(self.backend(), self.index().logical_index_id()).await;
            line.push_str(&format!(" hints={hints}"));
        }
        line.push('\n');
        for issue in &report.issues {
            line.push_str(&format!(
                "issue: kind={:?} pk={}\n",
                issue.kind,
                issue.partition_key.get()
            ));
        }
        line
    }

    async fn settle(&mut self, directive: &Directive) -> String {
        directive.validate_args(&[], &[], &[]);
        let backend = self.backend().clone();
        let expected_records = self.model.len() as u32;

        // If the active runtime has workers=0, open a fresh maintainer runtime
        // (empty in-memory Fixup queue) so convergence is driven purely by
        // persisted MaintenanceHint recovery scans.
        if self.workers == 0 {
            let maintainer_rt =
                Runtime::new(backend.clone(), runtime_config(2)).expect("maintainer runtime");
            let maintainer_idx = maintainer_rt
                .open_index(&self.name)
                .await
                .expect("maintainer open index");
            wait_for_settled(&maintainer_idx, &backend, expected_records).await;
            maintainer_rt
                .shutdown()
                .await
                .expect("maintainer runtime shutdown");
        } else {
            wait_for_settled(self.index(), &backend, expected_records).await;
        }

        let report = self
            .index()
            .verify(VerifyOptions::default())
            .await
            .expect("verify after settle");
        assert!(
            report.complete && report.issues.is_empty(),
            "post-settle verify issues: {:?}",
            report.issues
        );
        let hints = maintenance_hint_count(&backend, self.index().logical_index_id()).await;
        format!(
            "settled: records={} trees={} partitions={} max_level={} hints={hints}\n",
            report.objects.vector_records,
            report.topology.trees,
            report.topology.partitions,
            report.topology.max_level.unwrap_or(0),
        )
    }

    async fn split_step(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["tree", "partition"], &[], &[]);
        let Some((tree_key, source)) = self.split_source(directive).await else {
            return "idle: nothing to split\n".to_string();
        };
        match self.advance_split_once(&tree_key, source).await {
            Ok(outcome) => format!("pk={}: {}\n", source.get(), describe_split(&outcome)),
            Err(error) => format!("pk={}: error {:?}\n", source.get(), error.kind()),
        }
    }

    async fn split_full(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["tree", "partition"], &[], &[]);
        let Some((tree_key, source)) = self.split_source(directive).await else {
            return "idle: nothing to split\n".to_string();
        };
        match self.run_split(&tree_key, source).await {
            Ok(summary) => summary,
            Err(error) => format!("pk={}: error {:?}\n", source.get(), error.kind()),
        }
    }

    async fn split_source(
        &self,
        directive: &Directive,
    ) -> Option<(TreeKey, ktann::api::PartitionKey)> {
        let tree_key = self.tree_key_arg(directive);
        if let Some(raw) = directive.arg("partition") {
            let key = ktann::api::PartitionKey::new(raw.parse().expect("partition key"))
                .expect("split source Partition Key is nonzero");
            return Some((tree_key, key));
        }
        self.split_candidate(&tree_key)
            .await
            .map(|source| (tree_key, source))
    }

    async fn split_candidate(&self, tree_key: &TreeKey) -> Option<ktann::api::PartitionKey> {
        let backend = self.backend();
        let index = self.index().logical_index_id();
        let manifest = support::read_manifest(backend, index).await;
        let listing = support::audit::list_partitions(backend, index)
            .await
            .expect("partition listing");
        let in_flight = listing
            .iter()
            .filter(|(key, _, header)| {
                key == tree_key
                    && matches!(
                        header.state(),
                        PartitionState::Splitting | PartitionState::DrainingSplit
                    )
            })
            .map(|(_, partition, _)| *partition)
            .min();
        if in_flight.is_some() {
            return in_flight;
        }
        listing
            .into_iter()
            .filter(|(key, _, header)| {
                key == tree_key
                    && header.state() == PartitionState::Ready
                    && header.entry_count()
                        > manifest.config().max_partition_entries(header.level())
            })
            .max_by(|left, right| {
                left.2
                    .entry_count()
                    .cmp(&right.2.entry_count())
                    .then_with(|| right.1.cmp(&left.1))
            })
            .map(|(_, partition, _)| partition)
    }

    async fn run_split(
        &mut self,
        tree_key: &TreeKey,
        source: ktann::api::PartitionKey,
    ) -> ktann::api::Result<String> {
        let mut targets = None;
        for _ in 0..4_096 {
            match self.advance_split_once(tree_key, source).await? {
                SplitAdvance::Idle => {
                    assert!(targets.is_none(), "split idled mid-machine");
                    return Ok(format!("pk={}: idle\n", source.get()));
                }
                SplitAdvance::Began { left, right } | SplitAdvance::Exposed { left, right } => {
                    targets = Some((left, right));
                }
                SplitAdvance::Drained { .. } => {}
                SplitAdvance::Completed { .. } => {
                    return Ok(match targets {
                        Some((left, right)) => format!(
                            "pk={}: split into left={} right={}\n",
                            source.get(),
                            left.get(),
                            right.get()
                        ),
                        None => format!("pk={}: split resumed\n", source.get()),
                    });
                }
                other => panic!("unexpected split outcome {other:?}"),
            }
        }
        panic!(
            "split of pk={} did not complete within 4096 steps",
            source.get()
        );
    }

    async fn advance_split_once(
        &mut self,
        tree_key: &TreeKey,
        source: ktann::api::PartitionKey,
    ) -> ktann::api::Result<SplitAdvance> {
        let started_at = self.maintenance_clock;
        self.maintenance_clock += 100;
        let backend = self.backend();
        let manifest = support::read_manifest(backend, self.index().logical_index_id()).await;
        split::advance(
            backend,
            &manifest,
            tree_key,
            source,
            started_at,
            &retry_policy(),
        )
        .await
    }

    async fn merge_step(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["tree", "partition"], &[], &[]);
        let Some((tree_key, source)) = self.merge_source(directive).await else {
            return "idle: nothing to merge\n".to_string();
        };
        match self.advance_merge_once(&tree_key, source).await {
            Ok(outcome) => format!("pk={}: {}\n", source.get(), describe_merge(&outcome)),
            Err(error) => format!("pk={}: error {:?}\n", source.get(), error.kind()),
        }
    }

    async fn merge_full(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["tree", "partition"], &[], &[]);
        let Some((tree_key, source)) = self.merge_source(directive).await else {
            return "idle: nothing to merge\n".to_string();
        };
        match self.run_merge(&tree_key, source).await {
            Ok(summary) => summary,
            Err(error) => format!("pk={}: error {:?}\n", source.get(), error.kind()),
        }
    }

    async fn merge_source(
        &self,
        directive: &Directive,
    ) -> Option<(TreeKey, ktann::api::PartitionKey)> {
        let tree_key = self.tree_key_arg(directive);
        if let Some(raw) = directive.arg("partition") {
            let key = ktann::api::PartitionKey::new(raw.parse().expect("partition key"))
                .expect("merge source Partition Key is nonzero");
            return Some((tree_key, key));
        }
        self.merge_candidate(&tree_key)
            .await
            .map(|source| (tree_key, source))
    }

    async fn merge_candidate(&self, tree_key: &TreeKey) -> Option<ktann::api::PartitionKey> {
        let backend = self.backend();
        let index = self.index().logical_index_id();
        let manifest = support::read_manifest(backend, index).await;
        let listing = support::audit::list_partitions(backend, index)
            .await
            .expect("partition listing");
        let in_flight = listing
            .iter()
            .filter(|(key, _, header)| key == tree_key && header.state() == PartitionState::Merging)
            .map(|(_, partition, _)| *partition)
            .min();
        if in_flight.is_some() {
            return in_flight;
        }
        listing
            .into_iter()
            .filter(|(key, partition, header)| {
                key == tree_key
                    && partition.get() != 1
                    && header.state() == PartitionState::Ready
                    && header.entry_count()
                        < manifest.config().min_partition_entries(header.level())
            })
            .min_by(|left, right| {
                left.2
                    .entry_count()
                    .cmp(&right.2.entry_count())
                    .then_with(|| left.1.cmp(&right.1))
            })
            .map(|(_, partition, _)| partition)
    }

    async fn run_merge(
        &mut self,
        tree_key: &TreeKey,
        source: ktann::api::PartitionKey,
    ) -> ktann::api::Result<String> {
        let mut began = false;
        for _ in 0..4_096 {
            match self.advance_merge_once(tree_key, source).await? {
                MergeAdvance::Idle => {
                    assert!(!began, "merge idled mid-machine");
                    return Ok(format!("pk={}: idle\n", source.get()));
                }
                MergeAdvance::Stalled => return Ok(format!("pk={}: stalled\n", source.get())),
                MergeAdvance::Began => began = true,
                MergeAdvance::Drained { .. } => {}
                MergeAdvance::Completed => return Ok(format!("pk={}: merged\n", source.get())),
                other => panic!("unexpected merge outcome {other:?}"),
            }
        }
        panic!(
            "merge of pk={} did not complete within 4096 steps",
            source.get()
        );
    }

    async fn advance_merge_once(
        &mut self,
        tree_key: &TreeKey,
        source: ktann::api::PartitionKey,
    ) -> ktann::api::Result<MergeAdvance> {
        let started_at = self.maintenance_clock;
        self.maintenance_clock += 100;
        let backend = self.backend();
        let manifest = support::read_manifest(backend, self.index().logical_index_id()).await;
        merge::advance(
            backend,
            &manifest,
            tree_key,
            source,
            started_at,
            &retry_policy(),
        )
        .await
    }

    fn tree_key_arg(&self, directive: &Directive) -> TreeKey {
        let config = self.index().config();
        let tree_fields = config.tree_key_fields();
        if tree_fields.is_empty() {
            assert!(
                directive.arg("tree").is_none(),
                "directive `{}` at line {}: `tree=` is invalid on a zero-Tree-Key index",
                directive.raw_header,
                directive.line
            );
            return TreeKey::encode(&[], &[]).expect("empty tree key");
        }
        let raw = directive.require("tree");
        let types: Vec<DataType> = tree_fields
            .iter()
            .map(|fid| config.fields()[usize::from(fid.0)].data_type())
            .collect();
        let parts: Vec<&str> = if tree_fields.len() == 1 {
            vec![raw]
        } else {
            let split: Vec<&str> = raw.split('/').collect();
            assert_eq!(
                split.len(),
                tree_fields.len(),
                "directive `{}` at line {}: composite `tree=` needs {} `/`-separated parts, got `{raw}`",
                directive.raw_header,
                directive.line,
                tree_fields.len()
            );
            split
        };
        let values: Vec<Value> = types
            .iter()
            .zip(parts)
            .map(|(dt, part)| predicate::parse_typed(*dt, part, directive.line))
            .collect();
        TreeKey::encode(&types, &values).expect("canonical tree key")
    }

    async fn format_tree(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["tree"], &["entries"], &[]);
        let filter = directive.arg("tree").map(|_| self.tree_key_arg(directive));
        match support::audit::render_tree(
            self.backend(),
            self.index().logical_index_id(),
            directive.flag("entries"),
            filter.as_ref(),
        )
        .await
        {
            Ok(rendered) => rendered,
            Err(mismatch) => format!("audit mismatch: {mismatch}\n"),
        }
    }

    fn inject_fault(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["kind"], &[], &[]);
        let kind = match directive.require("kind") {
            "abort" => CommitFault::Abort,
            "unknown-applied" => CommitFault::UnknownApplied,
            "unknown-not-applied" => CommitFault::UnknownNotApplied,
            other => panic!("unknown fault kind `{other}` at line {}", directive.line),
        };
        self.backend().push_fault(kind).expect("push fault");
        "ok\n".to_string()
    }

    async fn restart(&mut self, directive: &Directive) -> String {
        directive.validate_args(&["workers"], &[], &[]);
        let workers = directive.arg_usize("workers", self.workers);
        self.shutdown().await;
        let backend = self
            .backend
            .take()
            .expect("restart requires new-index or bulk-build first")
            .reopen();
        let runtime = Runtime::new(backend.clone(), runtime_config(workers)).expect("runtime");
        match runtime.open_index(&self.name).await {
            Ok(index) => {
                self.backend = Some(backend);
                self.runtime = Some(runtime);
                self.index = Some(index);
                self.workers = workers;
                "restarted\n".to_string()
            }
            Err(error) => {
                self.backend = Some(backend);
                self.runtime = Some(runtime);
                self.workers = workers;
                format!("error: {:?}\n", error.kind())
            }
        }
    }

    async fn drop_index(&mut self, directive: &Directive) -> String {
        directive.validate_args(&[], &[], &[]);
        match self.runtime().drop_index(&self.name).await {
            Ok(()) => {
                self.index = None;
                self.model.clear();
                "dropped\n".to_string()
            }
            Err(error) => format!("error: {:?}\n", error.kind()),
        }
    }

    async fn shutdown_runtime(&mut self, directive: &Directive) -> String {
        directive.validate_args(&[], &[], &[]);
        self.pending_bulk = None;
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown().await.expect("runtime shutdown");
        }
        "shutdown\n".to_string()
    }
}

fn durable_backend() -> MemoryBackend {
    MemoryBackend::with_test_config(TestConfig {
        durability: Durability::Durable,
        hard_limits: HardLimits {
            max_key_bytes: 10_000,
            max_value_bytes: 100_000,
        },
        ..TestConfig::default()
    })
}

fn runtime_config(workers: usize) -> RuntimeConfig {
    if workers == 0 {
        support::manual_maintenance_config()
    } else {
        RuntimeConfig::default()
            .with_maintenance(workers, 256)
            .expect("valid maintenance config")
    }
}

fn parse_index_config(directive: &Directive) -> ktann::api::Result<IndexConfig> {
    let dimension = directive.arg_usize("dimension", 0);
    assert!(
        dimension > 0,
        "directive `{}` at line {} requires `dimension=`",
        directive.raw_header,
        directive.line
    );
    let metric = match directive.arg("metric").unwrap_or("L2") {
        "L2" => Metric::L2,
        "Cosine" => Metric::Cosine,
        "InnerProduct" => Metric::InnerProduct,
        other => panic!("unknown metric `{other}` at line {}", directive.line),
    };
    let mut config = IndexConfig::new(dimension, metric)?;
    match directive.arg("local-graph").unwrap_or("off") {
        "off" => config = config.without_local_graph(),
        "on" => {
            let m = u32::try_from(directive.arg_usize("graph-m", 4)).expect("graph-m u32");
            let ef = u32::try_from(directive.arg_usize("graph-ef", 32)).expect("graph-ef u32");
            config = config.with_local_graph(LocalGraphConfig::new(m, ef, [9; 32])?);
        }
        other => panic!("unknown local-graph `{other}` at line {}", directive.line),
    }

    let fields = parse_fields(directive)?;
    if !fields.is_empty() {
        config = config.with_fields(fields)?;
    }

    if let Some(tree_fields) = directive.arg("tree-key-fields") {
        let fields: Vec<FieldId> = tree_fields
            .split(',')
            .map(|index| FieldId(index.parse().expect("tree key field index")))
            .collect();
        config = config.with_tree_key_fields(fields)?;
    }

    let has_shared =
        directive.arg("min-entries").is_some() || directive.arg("max-entries").is_some();
    let has_split = directive.arg("leaf-min").is_some()
        || directive.arg("leaf-max").is_some()
        || directive.arg("internal-min").is_some()
        || directive.arg("internal-max").is_some();
    assert!(
        !(has_shared && has_split),
        "line {}: do not mix min-entries/max-entries with leaf-*/internal-*",
        directive.line
    );

    if has_shared {
        let min: u32 = directive
            .require("min-entries")
            .parse()
            .expect("min-entries");
        let max: u32 = directive
            .require("max-entries")
            .parse()
            .expect("max-entries");
        config = config
            .with_leaf_partition_entries(min, max)?
            .with_internal_partition_entries(min, max)?;
    }
    if directive.arg("leaf-min").is_some() || directive.arg("leaf-max").is_some() {
        let min: u32 = directive.require("leaf-min").parse().expect("leaf-min");
        let max: u32 = directive.require("leaf-max").parse().expect("leaf-max");
        config = config.with_leaf_partition_entries(min, max)?;
    }
    if directive.arg("internal-min").is_some() || directive.arg("internal-max").is_some() {
        let min: u32 = directive
            .require("internal-min")
            .parse()
            .expect("internal-min");
        let max: u32 = directive
            .require("internal-max")
            .parse()
            .expect("internal-max");
        config = config.with_internal_partition_entries(min, max)?;
    }

    config.validate()?;
    Ok(config)
}

/// Parses `fields=name:type[?][@minmax|@bloom|@none],...`.
fn parse_fields(directive: &Directive) -> ktann::api::Result<Vec<FieldSchema>> {
    let Some(spec) = directive.arg("fields") else {
        return Ok(Vec::new());
    };
    let mut result = Vec::new();
    for field in spec.split(',') {
        let (name, rest) = field.split_once(':').unwrap_or_else(|| {
            panic!("line {}: field `{field}` needs `name:type`", directive.line)
        });
        let (type_part, synopsis_part) = match rest.split_once('@') {
            Some((t, s)) => (t, Some(s)),
            None => (rest, None),
        };
        let nullable = type_part.ends_with('?');
        let data_type = match type_part.trim_end_matches('?') {
            "i64" => DataType::I64,
            "f64" => DataType::F64,
            "bool" => DataType::Bool,
            "string" => DataType::String,
            other => panic!("line {}: unknown field type `{other}`", directive.line),
        };
        let mut schema = FieldSchema::new(name, data_type)?;
        if nullable {
            schema = schema.nullable();
        }
        if let Some(syn) = synopsis_part {
            let synopsis = match syn {
                "minmax" => SynopsisConfig::MinMax,
                "bloom" => SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(64).expect("nonzero"),
                    false_positive_rate: 0.01,
                },
                "none" => SynopsisConfig::None,
                other => panic!(
                    "line {}: unknown synopsis mode `@{other}` (use @minmax, @bloom, or @none)",
                    directive.line
                ),
            };
            schema = schema.with_synopsis(synopsis)?;
        }
        result.push(schema);
    }
    Ok(result)
}

fn build_bulk_records(directive: &Directive, config: &IndexConfig) -> Vec<Record> {
    let has_dataset = directive.arg("dataset").is_some();
    assert!(
        !(has_dataset && !directive.input.is_empty()),
        "bulk-build at line {}: supply either `dataset=` or input lines, not both",
        directive.line
    );
    let tree = TreeRule::parse(directive, config);
    if let Some(spec) = directive.arg("dataset") {
        let seed = directive.arg_u64("seed", 42);
        let data = dataset::generate(spec, config.dimension(), seed);
        (0..data.len())
            .map(|ordinal| {
                let fields = fill_fields(
                    config,
                    tree.as_ref().map(|rule| rule.value(ordinal)).as_deref(),
                    ordinal,
                    &[],
                    directive.line,
                );
                Record::new(
                    data.ids[ordinal].clone(),
                    data.vectors[ordinal].clone(),
                    fields,
                )
                .expect("bulk dataset record")
            })
            .collect()
    } else {
        directive
            .input
            .iter()
            .enumerate()
            .map(|(ordinal, line)| {
                let parsed = parse_record_line(line, directive.line);
                let fields = fill_fields(
                    config,
                    tree.as_ref().map(|rule| rule.value(ordinal)).as_deref(),
                    ordinal,
                    &parsed.fields,
                    directive.line,
                );
                let mut record =
                    Record::new(parsed.id, parsed.vector, fields).expect("bulk record");
                if let Some(payload) = parsed.payload {
                    record = record.with_payload(payload).expect("bulk payload");
                }
                record
            })
            .collect()
    }
}

/// Parsed components of one corpus record line.
struct ParsedRecordLine {
    id: Bytes,
    vector: Arc<[f32]>,
    fields: Vec<(usize, String)>,
    payload: Option<Bytes>,
}

/// Parses one record line: `id: [v1,v2,...] [fI=val ...] [payload=TEXT]`.
fn parse_record_line(line: &str, line_num: usize) -> ParsedRecordLine {
    let (id, rest) = line.split_once(':').unwrap_or_else(|| {
        panic!("line {line_num}: record line needs `id: [vector]`, got `{line}`")
    });
    let mut tokens = rest.split_whitespace();
    let vector = parse_vector(
        tokens
            .next()
            .unwrap_or_else(|| panic!("line {line_num}: record line `{line}` needs a vector")),
    );
    let mut fields = Vec::new();
    let mut seen_fields = HashSet::new();
    let mut payload: Option<Bytes> = None;
    for token in tokens {
        let (name, value) = token
            .split_once('=')
            .unwrap_or_else(|| panic!("line {line_num}: bad record token `{token}`"));
        if name == "payload" {
            assert!(
                payload.replace(Bytes::from(value.to_string())).is_none(),
                "line {line_num}: duplicate `payload=` token"
            );
            continue;
        }
        let index: usize = name
            .strip_prefix('f')
            .and_then(|idx| idx.parse().ok())
            .unwrap_or_else(|| {
                panic!("line {line_num}: record token must be `fI=value` or `payload=TEXT`, got `{token}`")
            });
        assert!(
            seen_fields.insert(index),
            "line {line_num}: duplicate field override `f{index}=`"
        );
        fields.push((index, value.to_string()));
    }
    ParsedRecordLine {
        id: Bytes::from(id.trim().to_string()),
        vector,
        fields,
        payload,
    }
}

fn parse_vector(raw: &str) -> Arc<[f32]> {
    let inner = raw
        .strip_prefix('[')
        .and_then(|raw| raw.strip_suffix(']'))
        .unwrap_or_else(|| panic!("vector must be `[v1,v2,...]`, got `{raw}`"));
    inner
        .split(',')
        .map(|component| component.parse().expect("f32 component"))
        .collect()
}

/// The `tree=` rule: a constant value (or composite `a/b`) or an `A..B` range.
enum TreeRule {
    Constant(String),
    Range { low: i64, span: i64 },
}

impl TreeRule {
    fn parse(directive: &Directive, config: &IndexConfig) -> Option<TreeRule> {
        let rule = directive.arg("tree")?;
        assert!(
            !config.tree_key_fields().is_empty(),
            "directive `{}` at line {}: `tree=` is invalid on an index with no tree-key fields",
            directive.raw_header,
            directive.line
        );
        if let Some((low, high)) = rule.split_once("..") {
            assert_eq!(
                config.tree_key_fields().len(),
                1,
                "line {}: `tree=A..B` range requires a single i64 tree-key field",
                directive.line
            );
            let low: i64 = low.parse().expect("tree range low");
            let high: i64 = high.parse().expect("tree range high");
            assert!(low <= high, "tree range must be ascending");
            Some(TreeRule::Range {
                low,
                span: high - low + 1,
            })
        } else {
            Some(TreeRule::Constant(rule.to_string()))
        }
    }

    fn value(&self, ordinal: usize) -> String {
        match self {
            Self::Constant(value) => value.clone(),
            Self::Range { low, span } => (*low + (ordinal % *span as usize) as i64).to_string(),
        }
    }
}

/// Builds the full positional field list for a record, validating that every
/// explicit `fI=` override names an existing field in the schema.
fn fill_fields(
    config: &IndexConfig,
    tree: Option<&str>,
    ordinal: usize,
    explicit: &[(usize, String)],
    line: usize,
) -> Box<[Value]> {
    let field_count = config.fields().len();
    for &(index, _) in explicit {
        assert!(
            index < field_count,
            "line {line}: explicit field override `f{index}=` out of range for {field_count}-field schema"
        );
    }

    let tree_parts: Option<Vec<&str>> = tree.map(|raw| {
        if config.tree_key_fields().len() == 1 {
            vec![raw]
        } else {
            let parts: Vec<&str> = raw.split('/').collect();
            assert_eq!(
                parts.len(),
                config.tree_key_fields().len(),
                "line {line}: composite `tree=` needs {} `/`-separated parts, got `{raw}`",
                config.tree_key_fields().len()
            );
            parts
        }
    });

    config
        .fields()
        .iter()
        .enumerate()
        .map(|(index, schema)| {
            if let Some((_, raw)) = explicit.iter().find(|(field, _)| *field == index) {
                return predicate::parse_typed(schema.data_type(), raw, line);
            }
            if let Some(tk_pos) = config
                .tree_key_fields()
                .iter()
                .position(|field| usize::from(field.0) == index)
            {
                let raw = tree_parts
                    .as_ref()
                    .unwrap_or_else(|| {
                        panic!(
                            "line {line}: tree-key field {index} must be provided via `tree=` or `f{index}=`"
                        )
                    })[tk_pos];
                return predicate::parse_typed(schema.data_type(), raw, line);
            }
            if schema.is_nullable() && ordinal % 7 == 3 {
                return Value::Null;
            }
            match schema.data_type() {
                DataType::I64 => Value::I64(ordinal as i64),
                DataType::F64 => Value::f64(ordinal as f64 + 0.5).expect("finite"),
                DataType::Bool => Value::Bool(ordinal.is_multiple_of(2)),
                DataType::String => Value::string(format!("s{ordinal:06}")).expect("string"),
                _ => unreachable!("supported field types"),
            }
        })
        .collect()
}

fn build_search_options(directive: &Directive) -> ktann::api::Result<SearchOptions> {
    let beam = u32::try_from(directive.arg_usize("beam-size", TEST_DEFAULT_LEAF_BEAM as usize))
        .expect("beam-size u32");
    let mut options = SearchOptions::default().with_leaf_beam_size(beam)?;
    if let Some(routing) = directive.arg("routing") {
        match routing {
            "auto" => {}
            "exact" => options = options.with_routing_mode(RoutingMode::Exact),
            "hnsw" => options = options.with_routing_mode(RoutingMode::PartitionLocalHnsw),
            other => panic!(
                "line {}: unknown routing `{other}` (use auto, exact, or hnsw)",
                directive.line
            ),
        }
    }
    if let Some(ef) = directive.arg("ef-search") {
        let val: usize = ef.parse().expect("ef-search");
        options = options.with_ef_search(val)?;
    }
    if let Some(value) = directive.arg("scanned-tree-keys") {
        options = options.with_scanned_tree_keys(value.parse().expect("scanned-tree-keys"))?;
    }
    if let Some(value) = directive.arg("visited-partitions") {
        options = options.with_visited_partitions(value.parse().expect("visited-partitions"))?;
    }
    Ok(options)
}

fn format_get_line(
    id: &Bytes,
    stored: Option<&ktann::api::StoredRecord>,
    include_payload: bool,
    verbose: bool,
) -> String {
    let shown_id = datadriven::show_id(id);
    let Some(record) = stored else {
        return format!("{shown_id}: absent\n");
    };
    let payload_str = match record.payload() {
        PayloadProjection::NotLoaded => "not-loaded".to_string(),
        PayloadProjection::Absent => "absent".to_string(),
        PayloadProjection::Present(bytes) => {
            format!("present({:?})", String::from_utf8_lossy(bytes))
        }
        _ => unreachable!("supported payload projections"),
    };
    if verbose {
        let vec_str = record
            .vector()
            .iter()
            .map(|c| format!("{c}"))
            .collect::<Vec<_>>()
            .join(",");
        let fields_str = record
            .fields()
            .iter()
            .map(format_value)
            .collect::<Vec<_>>()
            .join(",");
        format!("{shown_id}: vec=[{vec_str}] fields=[{fields_str}] payload={payload_str}\n")
    } else if include_payload {
        format!("{shown_id}: present payload={payload_str}\n")
    } else {
        format!("{shown_id}: present\n")
    }
}

fn format_value(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::I64(i) => i.to_string(),
        Value::F64(f) => format!("{f}"),
        Value::String(s) => format!("{s:?}"),
        _ => unreachable!("supported field values"),
    }
}

fn format_distance(distance: f64) -> String {
    let rounded = (distance * 10_000.0).round() / 10_000.0;
    let rounded = if rounded == 0.0 { 0.0 } else { rounded };
    format!("{rounded:.4}")
}

fn describe_split(outcome: &SplitAdvance) -> String {
    match outcome {
        SplitAdvance::Idle => "idle".to_string(),
        SplitAdvance::Began { left, right } => {
            format!("began left={} right={}", left.get(), right.get())
        }
        SplitAdvance::Exposed { left, right } => {
            format!("exposed left={} right={}", left.get(), right.get())
        }
        SplitAdvance::Drained { moved, remaining } => {
            format!("drained moved={moved} remaining={remaining}")
        }
        SplitAdvance::Completed { .. } => "completed".to_string(),
        other => panic!("unexpected split outcome {other:?}"),
    }
}

fn describe_merge(outcome: &MergeAdvance) -> String {
    match outcome {
        MergeAdvance::Idle => "idle".to_string(),
        MergeAdvance::Began => "began".to_string(),
        MergeAdvance::Drained { moved, remaining } => {
            format!("drained moved={moved} remaining={remaining}")
        }
        MergeAdvance::Stalled => "stalled".to_string(),
        MergeAdvance::Completed => "completed".to_string(),
        other => panic!("unexpected merge outcome {other:?}"),
    }
}

fn retry_policy() -> RetryPolicy {
    RetryPolicy::for_fixup(&RuntimeConfig::default())
}

async fn scan_raw_range(backend: &MemoryBackend, range: KeyRange) -> Vec<Bytes> {
    let mut txn = backend.begin_read().await.expect("begin read");
    let mut keys_out = Vec::new();
    let mut current = range;
    let limits = ScanLimits {
        item_limit: 256,
        byte_limit: 1 << 20,
    };
    loop {
        let page = txn.scan(&current, limits).await.expect("raw scan");
        for item in page.items() {
            keys_out.push(item.key().clone());
        }
        let Some(next_start) = page.next_start() else {
            break;
        };
        current = KeyRange::new(next_start.to_vec(), current.end().to_vec());
    }
    keys_out
}

async fn maintenance_hint_count(backend: &MemoryBackend, index_id: LogicalIndexId) -> usize {
    scan_raw_range(backend, keys::maintenance_hint_range(index_id))
        .await
        .len()
}

async fn count_persisted_graphs(
    backend: &MemoryBackend,
    index_id: LogicalIndexId,
    config: &IndexConfig,
) -> usize {
    let tree_types: Vec<DataType> = config
        .tree_key_fields()
        .iter()
        .map(|fid| config.fields()[usize::from(fid.0)].data_type())
        .collect();
    let mut count = 0;
    for raw_key in scan_raw_range(backend, keys::index_range(index_id)).await {
        if let Ok(LogicalKey::GraphDescriptor { .. }) = keys::decode_key(&tree_types, &raw_key) {
            count += 1;
        }
    }
    count
}

async fn wait_for_settled(index: &Index<MemoryBackend>, backend: &MemoryBackend, expected: u32) {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut stable = 0_u32;
    loop {
        let partitions = support::audit::list_partitions(backend, index.logical_index_id())
            .await
            .expect("list partitions");
        let hints = maintenance_hint_count(backend, index.logical_index_id()).await;
        let quiet = hints == 0
            && partitions
                .iter()
                .all(|(_, _, header)| header.state() == PartitionState::Ready)
            && partitions.iter().all(|(_, _, header)| {
                header.entry_count() <= index.config().max_partition_entries(header.level())
            })
            && partitions
                .iter()
                .filter(|(_, _, header)| header.level() == 1)
                .map(|(_, _, header)| header.entry_count())
                .sum::<u32>()
                == expected;
        stable = if quiet { stable + 1 } else { 0 };
        if stable >= 3 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for topology and MaintenanceHints to settle (hints={hints}, partitions={})",
            partitions.len()
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}
