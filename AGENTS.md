# Repository Guidelines

## Design Principles

Use the [product goals](README.md#project-goals) to evaluate designs. Day-0
distributed hyperscale (billion- to ten-billion-vector scale on distributed
transactional KV storage such as FoundationDB, high-dimensional vectors,
concurrent multi-node readers/writers, and crash recovery) is a hard
architectural requirement—never trade it away for temporary or
single-node-first designs. Do not add speculative infrastructure outside those
real requirements or claim capacity without workload-specific evidence.

- Required capabilities, correctness, and data integrity define acceptable designs.
  Establish externally observable behavior and real constraints from first
  principles; distinguish product requirements from replaceable implementation
  choices.
- Performance and scalability take precedence over implementation simplicity
  within the required capabilities and correctness guarantees: continuously
  pursue faster Bulk Build, higher QPS, and lower latency at comparable recall,
  both at distributed FoundationDB scale and for extreme single-node performance
  on embedded RocksDB (within RocksDB's small-to-medium dataset scope). Apply
  "simple is best" by eliminating accidental complexity—every non-trivial
  mechanism must provide a required capability, distributed fault tolerance, or
  a meaningful, measured performance benefit; when outcomes are comparable,
  choose the simpler design.
- Evaluate storage, maintenance, caching, and bulk designs against real
  distributed KV limits and failure modes: FoundationDB transaction size and
  value size limits, TLog commit-latency hygiene, 5-second transaction windows,
  skewed hot-key write contention, and multi-node crashes.
- Use observability to validate and operate the system. Add instrumentation for a
  concrete diagnostic or operational need, not as a reason to expand public APIs,
  configuration, or state machines.
- Share backend semantics and useful algorithms behind small interfaces; allow
  execution to differ where justified. Keep distributed coordination out of the
  embedded path unless needed. Read/write separation does not relax consistency;
  assess shared-storage contention when evaluating independent read scaling.

## Project Sources of Truth

Verify available APIs and behavior against the code. Resolve discrepancies among
code, designs, and decisions explicitly; do not silently choose one as authority.

- `CONTEXT.md`: canonical domain terms and conceptual relationships only (no wire
  layouts, tuning constants, or implementation types).
- `README.md`: product goals, quick start, high-level capabilities, and setup
  entry points.
- `docs/design/overview.md`: product boundary, authoritative invariants, module
  ownership, and end-to-end flow.
- `docs/design/`: sole source of truth for detailed module contracts, constants,
  formulas, wire formats, and state machines (`api`, `storage`, `filtering`,
  `search`, `maintenance`, `runtime-operations`, `bulk-build`). Other docs link
  here instead of repeating specifications.
- `docs/adr/`: concise architectural rationale (*why*) for hard-to-reverse
  choices. Update in place or remove superseded ADRs pre-release; do not stack
  `Amendment` or changelog patches across any document, and do not rewrite
  accepted rationale silently in code.

Any local `refwiki/` material is background reading, not an authoritative KTANN
contract. Do not edit or depend on it unless the task explicitly requires it.

## Commands

`make help` lists convenient targets. Default Makefile targets exclude the
FoundationDB package; `make verify-all` includes every package and feature and
requires its native client library. `make test-fdb` also needs a local cluster.

- Build: `cargo build --workspace`
- Test: `cargo test --workspace`
- Focused test: `cargo test -p <crate> <test_name>`
- Check: `cargo check --workspace --all-targets`
- Lint: `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- Format: check with `cargo fmt --all -- --check`, apply with `cargo fmt --all`

Select checks by the changed contract. For Rust changes, run formatting, Clippy,
and relevant tests; use workspace-wide checks for shared contracts or changes
across crates. For documentation-only changes, check accuracy, the diff, and
run `python3 .github/scripts/check-docs.py`; run `RUSTDOCFLAGS='-Dwarnings'
cargo doc` and `cargo test --doc` when touching Rustdoc or compiled README
doctests (`ktann-memory/README.md`). After relevant checks pass, broaden testing
only for unresolved risks or failures. Report what ran and any verification gaps.
Never run Cargo commands concurrently: they contend on Cargo and target-directory
locks. Use Rust Edition 2024 and the latest stable toolchain in development and CI.
Production code uses no nightly features.

## Code Readability

- Keep a blank line between adjacent functions, methods, and type or impl
  definitions. Run `cargo fmt --all`; stable rustfmt preserves this spacing
  but does not insert missing separators with its default configuration.
- Document non-trivial modules (`//!` module header), key internal types and
  functions, and public APIs. Explain their role, ownership, invariants, and
  failure, concurrency, or resource boundaries where not obvious from the
  signature, without duplicating volatile cross-module constants.
- Comment non-obvious algorithmic and concurrency decisions. Keep comments
  accurate when editing code; avoid comments that only repeat names or syntax.

## Workflow Principles

- KTANN has no stable release: do not add backward compatibility unless explicitly
  requested. APIs, formats, algorithms, variables, configuration, module boundaries,
  internal constraints, and prior design decisions are all open to revision.
  Preserve needed behavioral guarantees, not the historical mechanisms that
  implement them. Evaluate existing and proposed implementations on equal terms.
- Apply Chesterton's Fence before simplifying or deleting concurrency,
  persistence, cache-coherence, retry/backoff, cleanup, or crash-recovery
  mechanisms: first identify the concrete failure mode or physical limit the
  existing code defends against (citing the relevant code, ADR, or test), and
  verify the replacement under worst-case vector dimensions, partition fanout,
  backend transaction/value limits, skewed hot-key contention, and node crashes.
  Separate isomorphic redundancy (dual APIs, extra wrappers, dead code) from
  essential distributed fault tolerance.
- Validate untrusted boundaries and handle realistic failures. Rely on established
  internal invariants; do not add fallbacks for impossible states or abstractions
  for hypothetical requirements.
- Evolve in runnable increments. Remove obsolete code, configuration, tests, and
  documentation within the changed boundary, preserving distinct guarantees that
  remain part of the intended contract. Match process and verification to risk.
- Before a non-trivial change, read `CONTEXT.md`, the relevant sections of
  `docs/design/overview.md`, the owning module design, and every directly
  relevant ADR. Trace callers, persistent state, backend behavior, and runtime
  effects before editing.
- Use the domain terms from `CONTEXT.md` exactly. Do not introduce synonyms
  such as "table" for Logical Index or "partition key" for Tree Key.
- Give each invariant and responsibility a clear owner.
- Preserve behavior outside the requested change. Update only the single owning
  design doc in `docs/design/` when changing a module contract, `CONTEXT.md`
  only when changing domain terms or conceptual relationships, and `docs/adr/`
  in place (or removing obsolete ADRs) rather than stacking `Amendment` blocks;
  add new ADRs only for hard-to-reverse decisions.
- Keep commits and diffs scoped to one coherent outcome. Do not mix formatting,
  dependency churn, or unrelated cleanup into a behavioral change.
- Continue authorized work through verification. Resolve routine choices from
  context; ask only when missing information materially affects the outcome or
  an action needs authorization not already given. If an instruction blocks
  completion, cite its file and exact requirement and explain why it applies.
- Keep updates and final reports concise: outcome, meaningful verification,
  and unresolved decisions.

## Correctness and Storage Rules

- Preserve the exact-membership invariant: every committed Vector Record has
  exactly one Record Location and one corresponding Leaf Entry.
- A Foreground Mutation atomically updates the record, location, leaf
  membership, and exact counts. Never split this contract
  across best-effort writes or asynchronous repair.
- Every committed split or merge state must remain searchable. Structure
  Maintenance may be delayed or lost from process-local queues; correctness
  cannot depend on a durable worker, lease, or coordinator.
- Persistent Logical Index IDs and Partition Keys are never reused. Gaps are
  valid. Follow `docs/design/storage.md` for explicit format changes and
  the shared index-storage and bulk-artifact format version.
- Use canonical, deterministic codecs. Reject malformed and noncanonical
  bytes; do not silently normalize persistent data.
- Fail closed: invalid persistent encoding or invariant mismatches are
  `Corruption`; invalid caller input and non-finite caller-derived arithmetic
  are `InvalidArgument`. Do not skip, repair, or hide corruption on hot paths.
- Preserve transaction semantics across Memory (including its test controls),
  FoundationDB, and RocksDB. Expose real backend capability differences
  explicitly; never weaken the shared contract to accommodate an adapter.
- Unknown commit outcomes must follow the documented idempotency/recovery
  protocol. Never report success, retry a partial mutation, or allocate a new
  identity based on an uncertain outcome.

## Search, Concurrency, and Performance

- One search uses one consistent backend snapshot for manifest validation,
  Tree Key enumeration, traversal, filtering, record loads, and exact
  reranking.
- Filter predicates are exact; Tree Key range planning is conservative and may
  never exclude a record that could satisfy the predicate.
- Search is bounded and deterministic: stable traversal and tie-breaking
  order, every budget dimension accounted for, truncation exposed rather than
  claiming exact global top-k or guaranteed `k` results.
- Keep all queues, retries, scans, transactions, caches, concurrency, and
  memory bounded. Respect backend transaction and blocking-resource limits.
- Avoid per-vector allocation, repeated decoding or conversion, unnecessary
  copies, unbounded fan-out, coarse locks, and blocking work on async executor
  threads. Make performance claims only with reproducible benchmarks.
- Cache entries are only hints. Reuse decoded partition data only after
  validating its epoch and kind in the search snapshot; never cache
  corruption.

## Rust Style

- Prefer small, explicit interfaces and typed domain operations over generic
  KV access, boolean flags, or stringly typed state.
- Make illegal states hard to represent, but do not mirror persistent state
  with redundant in-memory authorities.
- Use checked arithmetic and explicit conversions for IDs, counts, sizes, and
  budget accounting. Handle floating-point edge cases according to the numeric
  contract.
- Return structured errors with useful context while keeping vectors,
  payloads, filter values, and raw Tree Keys out of logs and error messages.
- Avoid `unwrap`, `expect`, and `panic!` in production paths unless an
  invariant is statically guaranteed and documented. Production libraries
  forbid `unsafe`, except the runtime-dispatched x86 and ARM64 SIMD kernels in
  `src/search/rabitq/dot.rs` (FastScan leaf-scan bit sums and bounds, and
  centroid-code dots) and the exact-rerank AVX2+F16C kernels and target-feature
  entry points in `src/search/numeric.rs`, which must stay bit-identical to
  their portable paths; keep any test-only FFI exceptions narrowly scoped.
- Document public APIs in backend-neutral terms. Use `rustfmt` defaults and
  keep Clippy clean under the repository command above.

## Testing

Choose the relevant coverage below; this is not a checklist for every change.
Test observable contracts with deterministic, replayable inputs, using the
owning design's evidence matrix to select the layer without duplicating coverage.

Place each test at the smallest layer that can observe the contract, reusing
the shared helpers in [tests/README.md](tests/README.md) instead of duplicating
fixtures or happy-path checks across layers:

- Core unit tests (`src/`): pure algorithms, codecs, numeric/3VL properties,
  and low-level seams invisible end to end (cache, commit/cancel linearization,
  batching, and working-memory bounds). Do not mirror `MemoryBackend` flows or
  freeze trivial constants and private eviction internals.
- Data-driven corpus (`tests/datadriven/*.kddt`): default home for new
  user-visible capabilities and deterministic end-to-end flows (CRUD, filtering,
  routing, Bulk Build, split/merge/hint lifecycles).
- Integration suites (`tests/`): add to an existing suite in
  [tests/README.md](tests/README.md) instead of creating new top-level
  `tests/*.rs` binaries or extra seeded model-history loops. Reserve these for
  what `kddt` cannot express: fault/conflict/corruption injection, cancellation
  and deadlines, KV-call and cache invariants, process-global telemetry
  isolation (`tests/observability.rs`), seeded crash replay
  (`tests/model_history.rs`), and backend adapter contracts.

Coverage dimensions:

- Backend semantics: run the shared contract suite unchanged on affected
  backends; shared-contract changes cover Memory, FoundationDB,
  and RocksDB. Cover conflicts, snapshots, read-your-writes, pagination, limits,
  rollback, commit outcomes, durability, and declared capabilities.
- Persistent formats: golden bytes, ordering properties, malformed/noncanonical
  inputs, and cross-process determinism.
- Mutation and maintenance: model/history tests and fault injection for exact
  membership, retries, unknown outcomes, crashes, and committed topology states.
- Search: SQL three-valued-logic and brute-force numeric oracles for predicates,
  Tree Key planning, and reranking; cover changed resource limits and truncation.
- Performance: reproducible recall, latency, contention, memory, and write
  amplification measurements, without freezing tunable implementation details.

Use these entry points for harness details and commands:

| Concern | Reference |
| --- | --- |
| Integration suite layout and shared test helpers | [tests/README.md](tests/README.md) |
| Public API corpus and expectation regeneration | `tests/e2e/main.rs`, `tests/datadriven/*.kddt`; run `KTANN_REWRITE=1 cargo test --test e2e` only for intended expectation changes and review the diff |
| Real-dataset provenance and ground truth | `tests/datadriven/data/README.md`, `tests/adapter_contract.rs` |
| Metric labels/counts and telemetry privacy | `tests/observability.rs` |
| Seeded crash/recovery replay and expanded profile | `tests/model_history.rs`, `.github/workflows/nightly.yml` |
| Production-adapter recall parity | `ktann-rocksdb/tests/rocksdb_recall.rs`, `ktann-foundationdb/tests/foundationdb_recall.rs`, shared `tests/support/adapter_recall.rs` |
| Benchmark profiles, FoundationDB setup, and report comparability | `benchmarks/README.md`, `benchmarks/vdbbench.md`, `benchmarks/routing-experiments.md`; run optimized `full` profiles on an otherwise idle host |

FoundationDB integration tests need a local cluster; follow the test's documented
invocation, including `--ignored` where required. Benchmark results are empirical,
not an SLA.
