# Test layout and support

The [validation matrix](../docs/design/runtime-operations.md#8-whole-system-validation)
defines the guarantees; [AGENTS.md](../AGENTS.md#testing) describes their checks.
Tests belong at the smallest seam that can observe a failure. Public-operation
wiring, native backend behavior, and individual fault outcomes remain distinct
coverage even when their setup looks similar.

## Integration binaries

| Binary | Responsibility |
| --- | --- |
| `tests/public_api/` | Public `Runtime` / `Index` contracts: API validation, lifecycle, reads, mutations, retries, search, `verify` |
| `tests/bulk_build/` | Sharded Bulk Build local driver (`parity`, `complete`, `load`, `mips`, `routing`) and source-agnostic external-engine stage primitives ([`support/bulk_driver.rs`](support/bulk_driver.rs)) with adversarial receipts (`distributed`) |
| `tests/runtime_ops/` | Concurrency, demand-driven maintenance scheduling & `MaintenanceHint` recovery, indexes dropped by another Runtime |
| `tests/observability.rs` | Privacy-safe metrics/tracing redaction and metric contracts (isolated process for global recorder) |
| `tests/whitebox/` | `MemoryBackend`-backed internal contracts: storage operations, manifests, membership, split/merge state machines |
| `tests/model_history.rs` | Seeded crash/recovery and interleaved mutation/maintenance history replay (pinned by nightly CI) |
| `tests/adapter_contract.rs` | Shared adapter Bulk Build load/update recovery contract and real-dataset ground-truth cross-check |
| `tests/e2e/` | Parallel data-driven corpus (`tests/datadriven/*.kddt`); `KTANN_REWRITE=1 cargo test --test e2e` |

## Shared helpers

| Shared responsibility | Owner |
| --- | --- |
| Backend contract cases and byte-redacted comparisons | `support/backend_contract.rs`, used unchanged by every adapter |
| Typed IDs, Tree Keys, transactions, initial trees | `support/builders.rs` |
| Backend wrapper with read, write-op, and commit pause/fault/counting hooks | `support/hook_backend.rs` |
| Default verification (`verify`) and the complete-and-issue-free assertion (`assert_clean`) | `support/mod.rs` |
| Default `MemoryBackend`, manual-maintenance Runtime, `[b'r', n]` byte Record IDs, small-partition L2 fixtures, committed topology reads, paged membership, maintenance candidate ordering, drained-branch fixtures | `support/topology_probe.rs` |
| Core unit-test RNG, manifest/key builders, read instrumentation, and failing backend | `src/storage/test_support.rs` |
| Independent numeric reference for core search tests | `src/search/test_support.rs` |
| Metric counter snapshot helpers for core unit tests | `src/observe.rs` (`test_support`) |
| Temporary-directory ownership and cleanup | `tempfile::TempDir` |

Corpus loaders and telemetry capture are declared only by their consumers;
the shared RNG does not depend on dataset loading.

Keep special configurations, transaction boundaries, and fault placement visible
in their tests. Share repeated domain operations, not a configurable framework
that hides those differences. Use standard assertions for scalar results; byte
comparisons must retain redacted diagnostics. Deterministic backend cases need
case labels; generated histories also need their actual replay seed.

Constructors that create their own directories receive an absent child of a
`TempDir`, and its owner stays alive until the artifact is no longer used.
Lifecycle smoke tests use small multi-batch fixtures. Real-vector recall keeps
its full datasets and thresholds, reusing loaded data across compatible phases.

Before removing coverage, identify the retained assertion or compiler constraint
that detects the same regression. Boundary, corruption, unknown-outcome,
committed-topology, and native durability coverage is not replaced by a passing
happy-path test. Changes to shared backend cases require Memory, RocksDB, and
the documented FoundationDB integration tests.
