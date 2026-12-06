# Transactional Storage and Persistent Format

This module owns the common backend contract, persistent identity and lifecycle,
logical key/value codecs, and typed atomic storage operations.

## 1. Backend contract

`Backend` uses GAT transaction types and stable RPITIT futures. A ReadTxn offers
snapshot `get`, same-order `batch_get`, bounded forward `scan`, and same-order
multi-range `batch_scan` — one independently paginated page per range from one
backend interaction. A WriteTxn
adds `get_for_update`, `batch_get_for_update`, `put`, unique `insert`, `delete`,
bounded `batch_mutate`, optional transactional `clear_range`, and consuming
commit/rollback.

Every adapter provides:

- one consistent read snapshot and atomic multi-key writes;
- read-your-writes behavior;
- update-protected point reads for conflict establishment;
- ordered, half-open forward scans with explicit item/byte bounds;
- hard limits, conservative admission budgets, and declared capabilities;
- an asynchronous native-resource shutdown hook invoked after Runtime drain;
- error classes `RetryableAbort`, `CommitOutcomeUnknown`, `LimitExceeded`,
  `Unsupported`, `Corruption`, and `Other`.

The common interface has no reverse scan, unbounded scan, implicit read renewal,
or cross-transaction logical snapshot. A scan may return one oversized first
item so callers can make progress; otherwise it never exceeds the requested
adapter byte bound. A page is explicitly terminal (the range is exhausted) or
non-terminal; a non-terminal page carries a `next_start` equal to the
byte-lexicographic successor of its last key — the smallest key strictly
greater than it within the backend's key-length limit — so resuming at that
bound returns every remaining key exactly once, with no skipped eligible key
and no duplicated returned key.

## 2. Transaction sizing and retry

Core plans logical work before starting a transaction and checks adapter
budgets while building mutations. The Admission Budget exposes the adapter's
physical key-prefix charge to operations that need an exact worst-case plan,
such as leaf relocation. Adapters re-check exact encoded keys, values, and
affected-data accounting. Exceeding a declared limit returns `LimitExceeded`,
not an unbounded internal retry.

RetryableAbort from transaction opening, Manifest validation, operation reads or
writes, or commit restarts the complete logical attempt against a fresh snapshot
under the configured bounded retry/backoff policy. Each failed transaction is
discarded before retry; foreground cancellation and deadlines still apply.
CommitOutcomeUnknown is surfaced unless a lifecycle operation has an
idempotent persistent-state recovery rule.

## 3. Backend mappings

### 3.1 Memory

Memory uses a structurally shared ordered map with immutable read snapshots
and optimistic write transactions. Each new backend is one isolated Backend
Namespace; clones share its keyspace. Commits validate protected point reads,
including absent-key ABA changes, and atomically publish only the staged writes
on the latest committed root. A short-lived mutex serializes snapshot
registration and commits. There is no IO, persistence, eviction, or total-memory
quota. Live snapshots retain old data; applications control their lifetime.
Conflict history is reclaimed when writers finish and capped at 100,000 key
references and 8 MiB of key bytes. Writers with protected reads older than that
window abort with `RetryableAbort`. The adapter enforces 10,000-byte keys,
100,000-byte values, and budgets of 10,000 mutations and 1 MiB of mutation bytes per transaction.
It does not advertise transactional range clear, so index drop uses bounded
point deletes. See [ADR 0024](../adr/0024-production-memory-adapter.md).

### 3.2 FoundationDB

FoundationDB maps update-protected reads to conflict-establishing reads and
supports transactional logical range clear. Its adapter exposes actual database
limits and keeps write transactions short; snapshot expiry is a Backend error,
not a hidden four-second deadline.
ReadTxn disables native read-your-writes bookkeeping because it cannot mutate;
its pinned snapshot is unchanged. WriteTxn retains native read-your-writes.

Snapshot `batch_get` may combine two equal-length keys with consecutive final
bytes into one native range request, notably adjacent Record/Location values.
It fetches at most two rows, returns only the requested keys, and point-reads
missing targets if intervening keys or a short page prevented completion.
Order, duplicates, absent values, and the transaction snapshot are preserved.
The combined read remains bounded even when key extensions intervene. Maximum
length keys and update-protected reads use ordinary point reads, preserving
native key limits and exact write-conflict scope. Range values retain their
native owner rather than copying value buffers.

### 3.3 RocksDB

RocksDB uses `OptimisticTransactionDB` with one shared `BlockingPool` bounded
by `RocksDbConfig::blocking_resource_limit`.

`ReadTxn` directly owns an immutable native `SnapshotWithThreadMode` captured
by `OptimisticTransactionDB::snapshot()` without pinning a pooled native thread
across `.await` points. Each short native read (`get`, `batch_get`, `scan`,
`batch_scan`) acquires a borrowed `ReadPermit` from `BlockingPool::acquire`
only for the duration of the RocksDB call and executes via
`tokio::task::block_in_place` on multi-threaded Tokio runtimes (or inline on
`current_thread` runtimes), releasing the permit on return without spawning a
worker thread.

`WriteTxn` acquires one owned permit via `BlockingPool::start` and retains it
from admission through native cleanup on a lazily spawned, reusable pooled
native worker thread (`write_actor`). The actor creates the
`OptimisticTransaction` with `set_snapshot(true)`, WAL enabled
(`disable_wal(false)`), and `sync=true`, binding every read option to the
transaction snapshot while retaining read-your-writes. Point `get_for_update`
establishes conflicts; state machines never depend on range conflicts. Its
capacity-one command channel serializes every synchronous call, commit,
rollback, and destruction; async tasks never run write-transaction native
cleanup or wait synchronously for it. Existing write transactions reuse their
actor rather than reacquiring admission, so saturating the configured blocking
limit delays only new blocking reads and new write transaction opens. Native
write workers are created lazily and reused up to that limit; if worker
creation fails, opening the write transaction returns a Backend error before
queuing its actor and releases its admission permit so a later open can retry.
Existing workers may be occupied by live write transactions and cannot
guarantee progress for another queued actor.

The backend shutdown hook (`BlockingPool::wait_for_idle`) waits for active
blocking reads and detached write-actor cleanup before Runtime releases the
adapter; direct users get the same barrier from consuming asynchronous
`RocksDbBackend::shutdown`. RocksDB does not advertise transactional range
clear.

## 4. Persistent identity and lifecycle

A Backend Namespace contains name mappings and never-reused Logical Index IDs.
Create reserves an ID and atomically inserts the name mapping and Active
Manifest. Bulk Build instead reserves a hidden Building Manifest and an initial
`BuildState` (`0x05`) embedding the immutable source identity and construction
options; [publication](bulk-build.md#4-homomorphic-multiset-verification-and-publication)
transitions it to Active after exact validation. ID gaps are valid. Drop
transitions the Manifest to Dropping before
deleting data. Each drop binds the first resolved Logical Index ID across all
transactions, retries, and unknown-outcome recovery. An absent name mapping or
a mapping to another ID proves the original target was removed; the operation
succeeds without touching a same-name replacement. Bulk Build abort additionally
rejects an Active Manifest for its bound ID. All ordinary operations validate
Active state; mutations update-protect that Manifest read. Each `IndexManifest`
precomputes its canonical Active wire bytes (`expected_active_manifest_bytes`),
so hot read paths validate the persisted Manifest with a zero-allocation
`memcmp` and fall back to full decoding only on mismatch to classify
`IndexDropping`, `IndexBuilding`, or `Corruption` accurately.

FoundationDB may atomically clear the complete data range and remove the
Dropping Manifest. Without transactional range clear, core deletes bounded
pages of logical keys while preserving the Dropping Manifest, then atomically
removes the empty Manifest and name mapping. Unknown outcomes recover by reading
the lifecycle records.

## 5. Logical keyspace

The core defines one logical namespace for:

- allocator and Index Name mapping;
- namespace-owned Build Workspace (minimal disk-scratch ledger persisted only for disk or multi-worker builds);
- Index Manifest, Build State, and Build Unit;
- Vector Record, Opaque Payload, and Record Location;
- Tree Manifest directory entries;
- Partition Header, immutable Centroid, Synopsis, transition State, and
  level-1 `ReceivingSplit` Drain Header and Drain Synopsis sidecars;
- Leaf Entry and Child Entry;
- partition-local Graph Descriptor and numbered Graph Chunks;
- persistent lightweight Maintenance Hint (`KIND_MAINTENANCE_HINT = 0x07`, `[Tree Key][Partition Key BE]`, tagless 0-byte empty value `b""`) marking actionable partitions for startup and overflow recovery without search-time writes.

Every data key begins with Logical Index ID, so drop owns one contiguous logical
range. Tree-local keys embed the canonical encoded Tree Key and Partition Key;
there is no Tree ID. Physical adapters add their own bounded prefix without a
second unbounded escaping pass.

Logical keys begin with their namespace or index scope tag. The canonical layout
specifies exact type tags, integer endianness, tuple escaping, terminators, and
field ordering in codec source plus checked-in golden vectors. The Tree Key
codec is memcomparable: byte ordering exactly matches typed comparison and
supports field-prefix half-open ranges. String fields and escaped Record IDs
encode NUL as `00 FF` and terminate with `00 00`; no other byte may follow an
unescaped `00`. The terminator sorts before every continuation and delimits
the field independently of the next field or logical-key suffix. Bulk forest
projections use the same framing before vector bytes. Decoders reject unknown
tags, duplicate fields, noncanonical values, nonzero padding, and trailing bytes.

## 6. Persistent values

### 6.1 Manifests and serving values

Index storage and bulk artifacts use one persistent format version,
`storage::FORMAT_VERSION = 1`, encoded as a big-endian u16 at each format boundary.
The Index Manifest stores this version,
lifecycle state, immutable configuration, Logical Index ID, and RaBitQ rotation
seed; concrete multi-probe Bloom bit/hash counts and non-Tree-Key synopsis field
mappings are derived deterministically from the configuration on construction
and decode rather than persisted redundantly on wire. The configuration encodes four big-endian
u32 capacities in leaf minimum, leaf maximum, internal minimum, internal maximum
order, followed by the local-graph option and rotation seed. The option is 0 for
no graph or 1 followed by `M:u32`, `ef_construction:u32` and a 32-byte graph seed.
Both capacity pairs and graph parameters are validated on decode; other option
tags are invalid. The Persistent Format covers Logical Keys,
stored values, adapter physical keys, and algorithms that determine persisted
bytes. Loading a Manifest validates its format version; an unsupported version
returns `UnsupportedFormat`.

Each stored value consists of a one-byte type tag followed by its payload,
except `MaintenanceHint`, which encodes canonically as the tagless 0-byte empty
slice `b""` (any non-empty payload fails closed as `Corruption`). Large
`PersistentValue` variants (`BuildState`, `BuildUnit`, `IndexManifest`) are
heap-boxed (`Box<...>`) to keep the stack enum compact across hot read/write
paths. Wrong key/value pairings and malformed or noncanonical encodings return
`Corruption`, including in allocator and Index Name values.

A Tree Manifest (`0x03` tag + 8-byte big-endian `partition_key_high_water`,
9 bytes total) is the directory entry and Partition Key allocator high-water
mark for one Tree Key; every tree's root is fixed at `PartitionKey(1)`.
Reservation allocates fixed ranges (default 1,024) through an update-protected
manifest; unused keys remain gaps.

Partition Header stores level (1 for a leaf), exact entry count, cache epoch,
and the small Partition State discriminator needed for traversal; level alone
determines whether the partition contains Leaf or Child Entries. `FieldSchema`
encodes its synopsis policy with tag `0 = MinMax`, `1 = MinMaxBloom` (followed
by `expected_distinct` and `false_positive_rate`), or `2 = None`. `Synopsis`
(subkey `0x01`, value tag `0x0b`) and `DrainSynopsis` (subkey `0x09`, value tag
`0x0b`) track only synopsis-tracked non-Tree-Key fields (`MinMax` or
`MinMaxBloom`, excluding `SynopsisConfig::None` and Tree Key fields) in
ascending schema order and are persisted if and only if the schema declares at
least one synopsis-tracked non-Tree-Key field; indexes with zero
synopsis-tracked fields persist neither key, and any stray `Synopsis` or
`DrainSynopsis` key fails closed as `Corruption`. A level-1 `ReceivingSplit`
leaf stores `DrainHeader` (subkey `0x08`, value tag `0x14`: big-endian `u32`
entry count and `u64` cache epoch) alongside the primary `Header`, and retains
`DrainSynopsis` alongside the primary `Synopsis` when the schema has
synopsis-tracked fields for split-target write isolation. These sidecars exist
if and only if `level == 1` and `state == ReceivingSplit` (with `DrainSynopsis`
additionally conditioned on having synopsis-tracked fields): split exposure
creates them empty, split draining updates them without conflicting against
foreground writes to the primary `Header` and `Synopsis`, and split completion
folds them into the primary `Header` and `Synopsis` and deletes the sidecar keys
atomically. Presence on any other state or internal level, absence on a level-1
`ReceivingSplit` leaf when required, or presence of any synopsis key on a schema
with zero synopsis-tracked fields is `Corruption`. Transition
payloads store the source/target references required to resume a transition and
`started_at_unix_millis`, an unsigned 64-bit Unix-epoch millisecond timestamp
used for recovery age checks and diagnostic metrics. Zero denotes an unavailable timestamp. Structural drain
and paged deletion restart from the
current prefix beginning.
Vector Records, Partition Centroids, Child Entries, and Input Snapshot source
frames encode `f32` vector coordinates in little-endian without a redundant
`u32` dimension prefix (dimension comes from `IndexManifest`).
Leaf Entries contain Record ID, only non-Tree-Key typed filter fields in
ascending schema order without a count prefix (including `SynopsisConfig::None`
fields; 0 field bytes on pure-vector and Tree-Key-only indexes — declared Tree
Key fields are omitted because they are encoded in the enclosing
`LogicalKey::LeafEntry`), and fixed-length absolute contiguous `i8` RaBitQ bytes
(`8 + dimension` bytes: an 8-byte little-endian header of `scale: f32` and
`code_norm_squared: u32` followed by `dimension` signed `i8` codes in
`[-127, 127]` rejecting `0x80` fail-closed, with no `reconstruction_error_upper`
and no redundant `u32` byte-length prefix).
Partition Centroids are immutable after creation and encode little-endian `f32`
coordinates followed by one finite big-endian `f64` dispersion in `[0, 1]`
(negative zero is rejected).
Child Entries contain child Partition Key and duplicate the complete child
centroid model.

Graph Descriptor and Graph Chunk values use tags `0x12` and `0x13`; their
partition subkeys are `0x06` and `0x07`. Chunk keys end in a big-endian u32
ordinal. Every complete graph value is at most 100,000 bytes. The
descriptor encodes the node count in
`64..=16_386` (`GRAPH_MIN_NODES..=MAX_GRAPH_NODES`), source Header epoch,
payload byte length, and 16-byte domain-separated XXH3-128 source binding and
payload checksum digests; structural and digest validation precede graph
allocation. Internal partitions with fewer than `GRAPH_MIN_NODES` (64) Child
Entries must have neither a Graph Descriptor nor Graph Chunks; stray graph keys
are `Corruption`. The
[graph codec](../../src/storage/values/graph.rs) defines the envelopes, and the
[pure-Rust CSR stream codec](../../src/search/local_hnsw/codec.rs) defines the
canonical little-endian active-edges-only topology layout. Source binding and
loading constraints belong to
[the local graph design](partition-local-hnsw.md#persistence-and-snapshot-binding).
Generic typed transactions support both families; `LogicalRange::graph_chunks`
scans the complete chunk range with ordinary snapshot pagination. Producing
these records alone does not authorize serving publication.

### 6.2 Deterministic persistent algorithms

All persistent algorithms that affect bytes are format protocol:

- the seeded orthogonal rotation uses the persisted 32 bytes as the ChaCha8
  256-bit key, with little-endian words, block counter zero, and stream
  identifier zero. Dimension `1` is the exact identity (`0` rounds). Dimensions
  `2 <= d < 32` execute `3` rounds; dimensions `d >= 32` execute `2` rounds.
  Each round draws `ceil(d / 64)` little-endian `u64` sign-mask words (two
  consecutive `u32` ChaCha8 outputs per `u64`, low word first; bit `i` flips
  coordinate `i`'s IEEE-754 sign bit via XOR with `0x80000000`). A normalized
  power-of-2 Walsh-Hadamard transform of length `m = 2^e >= 2` applies
  ascending radix-2 stages `half = 1, 2, ..., m / 2` — replacing each `(a, b)`
  with `(a + b, a - b)` — and then multiplies every component by
  `inv_sqrt_pow2(m)` (`2^{-(e/2)}` exact for even `e`, or
  `f32::from_bits(0x3f3504f3 - ((e / 2) << 23))` for odd `e`). When `d` is a
  power of two, each round applies its sign flips followed by the `d`-point WHT.
  When `d` is not a power of two, each round applies its sign flips, an exact
  orthogonal half-butterfly pairing `[0..floor(d/2)]` with `[ceil(d/2)..d]` via
  `(x, y) -> ((x + y) * c, (x - y) * c)` where `c = f32::from_bits(0x3f3504f3)`
  (leaving an odd middle index unmixed for that step), and normalized WHT blocks
  over the binary (dyadic) decomposition of `d` — largest power-of-2 block
  first, anchored at index `0` (left-to-right) in even rounds (`0`, `2`) and
  anchored at `d` (right-to-left) in odd round `1` (leaving any trailing
  length-1 remainder unchanged). Each arithmetic step rounds as IEEE-754 `f32`
  without fused contraction;
- Bloom uses XXH3-128 with the domain seed `0x4b54414e4e01b100`
  over the canonical non-NULL typed-value bytes. The low 64 digest bits are
  `h1` and the high 64 bits are `h2`; they drive enhanced double hashing
  `probe(i) = (h1 + i*h2 + i*(i+1)/2) mod m` (wrapping `u64` arithmetic for
  `0 <= i < k`) with LSB-first bit numbering inside each byte. For expected
  distinct count `n` and target false-positive rate `p`, the format derives
  `m = ceil(-n * ln(p) / (ln 2)^2)` bits (clamped to `1..=u32::MAX`) and
  `k = round((m / n) * ln 2)` probes (clamped to `1..=255`). Both `IndexConfig`
  validation and `IndexManifest` construction share one unified 64-KiB
  worst-case encoded `PartitionSynopsis` byte-length check and reject
  `MinMaxBloom` on Tree Key fields;
- RaBitQ uses the exact contiguous `i8` layout defined by the search design.

Codec golden vectors fix these constants and steps. Processes and restarts
must produce equivalent summaries and codes; implementation-defined randomness
or hashing is not permitted.

### 6.3 Build metadata and bulk file formats

Bulk Build persists three logical key families:

- **Build State** (index key kind `0x05`, value tag `0x0d`) is the unified
  authoritative state record for one `Building` index. It embeds the immutable
  request descriptor (absolute segmented source path, 90-byte `InputManifest`,
  and `BulkBuildOptions`: `u64 sample_items >= 2` and `u8 refinement_rounds`
  in `0..=5`, rejecting `> 5` as `Corruption`) together with mutable execution state: `BuildPhase`
  (`0 = Preparing`, `1 = Loading`, `2 = Loaded`, `3 = Validating`), attempt
  `epoch` (`0` when freshly reserved, `>= 1` once claimed), active
  `writer_token` (`[0; 32]` when reserved or frozen in `Validating`, non-zero
  otherwise), optional terminal `failure` (`ErrorKind` tag), counts
  (`total_records`, `total_entries`, `trees`, `partitions`), optional expected
  serving KV digest (`expected_kv_lthash: Option<LtHash>`, encoded as `0` for
  `None` or `1` followed by 64 big-endian bytes for `Some`; tags `>= 2` are
  `Corruption`; required `None` when `epoch == 0` and required `Some` when
  `phase == Validating`), and `0..=255` strictly ascending validation split keys
  inside `serving_data_range(id)` (`[0x01..0x05)`). Deleted atomically on
  activation, abort, or drop.
- **Build Workspace** (namespace key `[0x00, 0x02] || id`, value tag `0x0f`) is
  a minimal disk-scratch ledger `{ root, token, collaborative }`, persisted only
  when a build spills to disk or collaborates across multiple workers. The
  random non-zero 32-byte `token` names `{root}/{token}`; `collaborative`
  records whether multi-worker lease checks apply. Local worker budgets are not
  stored here. Its namespace scope lets exclusive-lock directory reclamation
  survive index deletion.
- **Build Unit** (index key kind `0x06 || stage: u8 || unit: u32 BE`, value tag
  `0x10`) tracks stage work units (`stage = 1..=3` for Scatter, Dedup, and
  Leaves; `stage = 30..=32` for Emit Records, Trees, and Leaves) and opt-in
  validation slices (`stage = 40`).
  Absent keys are implicitly unclaimed. Persisted values use a fail-closed
  tagged enum: `0 = Leased` (`epoch >= 1`, non-zero `owner`, `expires_ms > 0`;
  ~50 bytes) or `1 = Complete` (appending `records`, `kv_count`, `aux_count`,
  and three 64-byte `LtHash` digests; ~266 bytes).

Bulk Build binary files use `storage::FORMAT_VERSION = 1`:

- **Input Snapshot** (caller-owned directory):
  - Segment files (`seg-{i:08x}.bin`, active unsealed `data.partial`) roll at
    `16,384` items or `64 MiB` of framed data. Each file starts with `KTANNBF`,
    big-endian `FORMAT_VERSION`, kind byte `2`, and a 32-byte schema binding
    over dimension and ordered field schemas. Each frame encodes a big-endian
    `u32` payload length, canonical source bytes, and an 8-byte big-endian
    `xxh3_64` per-frame checksum.
  - `segments.bin` (kind byte `1`) binds every segment's item count, byte
    length, and whole-segment SHA-256 digest.
  - `manifest.bin` (`InputManifest`, 90 bytes, kind byte `0`) binds the schema
    hash, total item count, total byte length, and SHA-256 of `segments.bin`.
    Version mismatch returns `UnsupportedFormat`; unknown kinds, checksum
    mismatches, truncation, or trailing bytes return `Corruption`.
- **Shard Plan** (`plan-e{epoch}.bin` in collaborative workspaces): starts with
  magic `KTANNPL4` and binds `target_shard_rows`, light shard bounds,
  `id_bounds`, and heavy-tree coarse centers plus optional two-level
  `super_index` (`super_centers` and `super_children` when
  `centers.len() >= 256`, validated fail-closed on load).
- **Homomorphic multiset digest (`LtHash`)**: 64 bytes encoded as eight
  big-endian `u64` lanes combined by wrapping lane-wise addition over
  `(Z / 2^64 Z)^8`. `LtHash::from_kv` uses domain-separated cryptographic
  SHA-512 over length-prefixed `(key, value)` bytes; internal conservation
  digests (`from_membership`, `from_edge`) use four seeded `xxh3_128`
  evaluations over canonical domain-separated bytes.

Build metadata Debug output redacts source/workspace locators, validation split
keys, worker options, and ownership tokens. Canonical codecs belong to
[`build.rs`](../../src/storage/values/build.rs),
[`workspace.rs`](../../src/storage/values/workspace.rs),
[`unit.rs`](../../src/storage/values/unit.rs),
[`files.rs`](../../src/bulk/files.rs),
[`plan.rs`](../../src/bulk/plan.rs), and
[`digest.rs`](../../src/bulk/digest.rs).
[Bulk Build](bulk-build.md) defines execution, recovery, and publication.

## 7. Typed atomic operations

Only this module may compose raw logical keys. It exposes typed operations for:

- validating/opening manifests (including zero-allocation `expected_active_manifest_bytes` `memcmp` on hot reads) and tree directory pages;
- reserving persistent IDs;
- reading records, locations, headers, states, synopses, and entries (including raw batched metadata/record point reads `batch_get_raw` / `batch_get_raw_records` and validated multi-range scans `batch_scan_raw_validated`);
- atomically changing record membership, exact metadata, and `MaintenanceHint` actionable-boundary transitions;
- installing and advancing split/merge states and update-protected stale `MaintenanceHint` cleanup;
- fencing source graph bodies and composing atomic graph replacements;
- applying pre-encoded, strictly key-sorted Bulk Build serving KV batches via
  `WriteLogicalTxn::apply_sorted_blind_puts`, enforcing strict ascending key
  order, uniqueness, hard limits, mutation/byte and affected-bytes budgets, and
  overlapping read-cache invalidation;
- bounded deletion of one partition prefix or full index range.

Algorithm modules do not hand-build keys or partially update counts/synopses.
Natural decode or cross-value invariant failures return Corruption.

Graph-aware topology prepares replacements privately, protects every source
through `graph_transitions::protect_sources`, and edits authoritative Child
Entries, centroids and Headers in one transaction. Source fences protect the exact
Manifest, Headers and descriptors used for preparation. Storage's
`graph_transitions::publish_batch` owns complete target-Header validation and
publication of all participating graph records; the topology owner commits the
combined transaction. Empty internal bodies have no graph records. State-only
changes preserve the body epoch and graph bytes. The
[local graph design](partition-local-hnsw.md#local-graph-transitions) owns graph
preparation and topology bounds.

`WriteLogicalTxn::affected_bytes` accounts for protected point reads, mutation
keys/values, range endpoints and physical key overhead. Batch publication admits
all topology and graph authority mutations, including obsolete-tail deletions,
against one 900,000-byte non-payload envelope before applying graph payloads.
Callers do not assemble or admit individual graph mutations. There is no separate
graph staging namespace or maintenance record.

Initial graph records are emitted directly during Bulk Build upper-tree encoding.
Building isolation allows bounded concurrent loading across fenced writer lanes;
publication verifies internal conservation digests (and runs opt-in frozen
backend byte verification when enabled) before atomic activation. After
activation, graph indexes use ordinary write admission and atomic replacement.

## 8. Partition deletion

Split and merge drain a source while its committed transition state remains
searchable. The exact zero Header count proves that all entries have drained;
only the fixed source metadata remains. One final transaction validates that
proof, changes topology, and removes the source:

- with transactional range clear, clear the complete source prefix;
- otherwise, delete its fixed metadata keys with bounded point deletes.

Both paths remove the source atomically with the topology switch. Neither path
rescans entries or leaves a terminal state awaiting paged cleanup. Root split
completion instead converts the stable root in place, as defined by
[maintenance](maintenance.md#43-complete).

Full index drop has no equivalent zero-count proof. Its bounded deletion and
Dropping lifecycle are defined in [persistent identity and lifecycle](#4-persistent-identity-and-lifecycle).

## 9. Verification

Backend contract tests run unchanged against Memory, FoundationDB, and RocksDB.
Core tests use Memory's optional `test-support` controls for faults, replay,
resource ceilings, and simulated restart; there is no separate in-memory
transaction implementation. Default adapter builds omit this instrumentation.
The tests cover snapshot consistency, read-your-writes,
conflicts, unique insertion, gap-free scan pagination across item and byte
boundaries, empty ranges, oversized values, exact-boundary exhaustion, batched
multi-range scans with independent per-range pagination, limits,
rollback, commit outcome, range-clear capability, and durability mappings.

Codec tests use golden bytes, ordering properties, malformed/noncanonical input,
and cross-process deterministic vectors for rotation, Bloom, Tree Key, values,
and RaBitQ. Model tests assert that typed atomic operations preserve exact
membership under conflicts and injected unknown outcomes.
