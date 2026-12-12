# Transactional Storage and Persistent Format

This module owns the common backend contract, persistent identity and lifecycle,
logical key/value codecs, and typed atomic storage operations.

## 1. Backend contract

`Backend` uses GAT transaction types and stable RPITIT futures. A `ReadTxn`
offers snapshot `get`, same-order `batch_get`, bounded forward `scan`, and
same-order multi-range `batch_scan` — one independently paginated page per range
from one backend interaction. A `WriteTxn` adds I/O-free `protect`, the
read-and-protect conveniences `get_for_update` and `batch_get_for_update`,
`put`, `delete`, bounded `batch_mutate` (puts, deletes, and commutative
little-endian `Add`s), optional transactional `clear_range`, and consuming
`commit`/`rollback`.

Conflicts come only from protected keys: a commit aborts with
`RetryableAbort` exactly when another transaction committed a put, delete, add,
or range clear over one of its protected keys after its snapshot. Writes never
conflict with each other; concurrent puts resolve to the later commit and
concurrent adds accumulate. An add treats its operand and the stored value as
unsigned little-endian integers of the operand's width (an absent value reads
as zero) and wraps on overflow; callers use one width per key.

Every adapter provides:

- one consistent read snapshot and atomic multi-key writes;
- read-your-writes behavior, including adds;
- protected keys as the only source of conflicts;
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
budgets while building mutations. `AdmissionBudget` exposes the adapter's
physical key-prefix charge to operations that need an exact worst-case plan,
such as leaf relocation. Adapters re-check exact encoded keys, values, and
affected-data accounting. Exceeding a declared limit returns `LimitExceeded`,
not an unbounded internal retry.

`RetryableAbort` from transaction opening, Manifest validation, operation reads
or writes, or commit restarts the complete logical attempt against a fresh
snapshot under the configured bounded retry/backoff policy. Each failed
transaction is discarded before retry; foreground cancellation and deadlines
still apply. `CommitOutcomeUnknown` is surfaced unless a lifecycle operation has
an idempotent persistent-state recovery rule.

## 3. Backend mappings

### 3.1 Memory

Memory (`ktann-memory`) uses an `imbl` structurally shared ordered map with
immutable read snapshots and optimistic write transactions. Each
`MemoryBackend::new()` creates an isolated Backend Namespace; clones share it.
Commits validate protected point reads (including absent-key ABA changes), cap
conflict history at 100,000 key references / 8 MiB of key bytes, enforce 10,000-byte
keys, 100,000-byte values, and 10,000 mutations / 1 MiB mutation budgets, and
omit transactional range clear. See the
[Memory adapter guide](../../ktann-memory/README.md) and
[ADR 0024](../adr/0024-production-memory-adapter.md).

### 3.2 FoundationDB

FoundationDB (`ktann-foundationdb`) reads at the snapshot, maps `protect` to
native point read-conflict ranges and `Add` to the native `ADD` atomic
operation, and supports transactional range clear. `ReadTxn`
disables native read-your-writes bookkeeping (preserving its pinned snapshot) and
may coalesce two adjacent equal-length keys (notably `Record`/`Location`) into
one bounded range request; `WriteTxn` retains read-your-writes. Snapshot expiry
(`1007 transaction_too_old`, 5s native window) surfaces directly as `Backend`
rather than `RetryableAbort`; native affected-data accounting maps oversized
transactions to `TransactionTooLarge`. See the
[FoundationDB adapter guide](../../ktann-foundationdb/README.md).

### 3.3 RocksDB

RocksDB (`ktann-rocksdb`) wraps `OptimisticTransactionDB` with a shared
`BlockingPool` (`RocksDbConfig::blocking_resource_limit`), WAL enabled,
`sync=true`, and no transactional range clear. Its native optimistic
transaction is only the snapshot read-your-writes buffer: RocksDB would also
validate written keys, so the adapter validates protected keys against its own
bounded in-process conflict history and publishes validated batches through a
leader-follower group commit that holds the tracker lock only for in-memory
validation (never across WAL sync) and merges queued commits into one ordered
`WriteBatch` per sync. Adds are merge operands applied by the
merge operator that `open_database` installs on the default column family,
whose handle the database must expose; construction rejects it otherwise
(`InvalidArgument`). `ReadTxn` owns an immutable native snapshot directly,
serves `batch_get` through RocksDB's batched `MultiGet` on that handle, and
acquires a `ReadPermit` only for each short `block_in_place` read call; `WriteTxn` holds one permit through native cleanup
on a lazily spawned reusable `write_actor` thread so async drops remain
nonblocking and `Runtime::shutdown` awaits `BlockingPool::wait_for_idle`. See the
[RocksDB adapter guide](../../ktann-rocksdb/README.md).

## 4. Persistent identity and lifecycle

A Backend Namespace contains name mappings and never-reused Logical Index IDs.
Create reserves an ID and atomically inserts the name mapping and Active
Manifest. Bulk Build instead reserves a hidden Building Manifest and an initial
`BuildState` (`0x05`) embedding the immutable source identity and construction
options; [publication](bulk-build.md#45-unit-receipts-and-publication)
transitions it to Active after exact conservation checks. ID gaps are valid. Drop
transitions the Manifest to Dropping before deleting data. Each drop binds the
first resolved Logical Index ID across all transactions, retries, and
unknown-outcome recovery. An absent name mapping or a mapping to another ID
proves the original target was removed; the operation succeeds without touching a
same-name replacement. Bulk Build abort additionally rejects an Active Manifest
for its bound ID.

All ordinary operations validate Active state; mutations update-protect that
Manifest read. Each `IndexManifest` precomputes its canonical Active wire bytes
(`expected_active_manifest_bytes`), so hot read paths validate the persisted
Manifest with a zero-allocation `memcmp` and fall back to full decoding only on
mismatch to classify `IndexDropping`, `IndexBuilding`, or `Corruption`.

FoundationDB may atomically clear the complete data range and remove the
Dropping Manifest. Without transactional range clear, core deletes bounded
pages of logical keys while preserving the Dropping Manifest, then atomically
removes the empty Manifest and name mapping. Unknown outcomes recover by reading
the lifecycle records.

## 5. Logical keyspace

[`src/storage/keys.rs`](../../src/storage/keys.rs) is the sole owner of logical
keys. Every key starts with a 1-byte scope tag (`0x00` Namespace, `0x01` Index).
`Index`-scoped keys start with `[0x01][index_id: u64 BE][kind: u8]` so dropping a
Logical Index owns one contiguous logical range (`serving_data_range` covers
kinds `0x01..0x05`). Physical adapters prepend their own bounded namespace prefix
without a second escaping pass.

| Scope / Kind | Subkind | Key suffix layout | Purpose |
| --- | --- | --- | --- |
| `0x00 / 0x00` `IndexIdAllocator` | — | `—` | Monotonic Logical Index ID high-water mark |
| `0x00 / 0x01` `IndexNameDirectory` | — | `[name: UTF-8]` | Maps Index Name to current `LogicalIndexId` |
| `0x01 / 0x00` `Manifest` | — | `—` | Authoritative `IndexManifest` |
| `0x01 / 0x01` `RecordGroup` | `0x00` `Record` | `[escaped_id][0x00]` | Source `VectorRecord` |
| `0x01 / 0x01` `RecordGroup` | `0x01` `Location` | `[escaped_id][0x01]` | Authoritative `RecordLocation` (adjacent to `Record`) |
| `0x01 / 0x01` `RecordGroup` | `0x02` `Payload` | `[escaped_id][0x02]` | Optional `OpaquePayload` |
| `0x01 / 0x02` `LeafCounter` | — | `[tree_key][pk: u64 BE]` | Level-1 exact entry count and cache epoch, updated by commutative adds; a dense family outside partition bodies so per-leaf search reads stay block-cache resident even when adds leave operands across LSM levels |
| `0x01 / 0x03` `TreeManifest` | — | `[tree_key]` | Per-tree directory entry & Partition Key allocator |
| `0x01 / 0x04` `Partition` | `0x00` `Header` | `[tree_key][pk: u64 BE][0x00]` | Partition structure (level, advisory `parent_hint`, inline transition); internal partitions also hold count, cache epoch, and graph/digest metadata |
| `0x01 / 0x04` `Partition` | `0x02` `Synopsis` | `[tree_key][pk: u64 BE][0x02]` | `PartitionSynopsis` (only when schema has tracked non-TK fields) |
| `0x01 / 0x04` `Partition` | `0x03` `LeafCenter` | `[tree_key][pk: u64 BE][0x03]` | Immutable leaf encoding center (exists **iff** `level == 1`); sorts directly before the leaf's entries so one range read returns a whole leaf body |
| `0x01 / 0x04` `Partition` | `0x04` `LeafEntry` | `[tree_key][pk: u64 BE][0x04][escaped_id]` | Searchable leaf entry (non-Tree-Key fields + center-relative RaBitQ code; ID in key) |
| `0x01 / 0x04` `Partition` | `0x05` `ChildEntry` | `[tree_key][pk: u64 BE][0x05][child_pk: u64 BE]` | Child centroid & dispersion (`child_pk` in key) |
| `0x01 / 0x04` `Partition` | `0x06` `GraphDescriptor` | `[tree_key][pk: u64 BE][0x06]` | Local HNSW node count, length, offline binding & checksum |
| `0x01 / 0x04` `Partition` | `0x07` `GraphChunk` | `[tree_key][pk: u64 BE][0x07][ordinal: u32 BE]` | Contiguous flat-CSR graph payload chunk (includes `base_keys`) |
| `0x01 / 0x04` `Partition` | `0x08` `Centroid` | `[tree_key][pk: u64 BE][0x08]` | Transient `PartitionCentroid` (exists **iff** `state == ReceivingSplit`) |
| `0x01 / 0x04` `Partition` | `0x0A` `ChildDelta` | `[tree_key][pk: u64 BE][0x0A][epoch: u64 BE]` | Internal membership commit delta (`added`/`removed` keys, rolling window `256`; `0x09` unused) |
| `0x01 / 0x05` `BuildState` | — | `—` | Authoritative Bulk Build request identity, epoch, writer fence, Unit Plan binding, failure |
| `0x01 / 0x07` `MaintenanceHint` | — | `[bucket: u16 BE][tree_key][pk: u64 BE]` | Hash-sharded advisory zero-value key (`bucket = xxh3_64(tree_key \|\| pk_be) as u16`; mismatched bucket is `Corruption`; kind `0x06` unused) |

Tree-local keys embed the canonical encoded Tree Key directly; there is no Tree
ID. The Tree Key codec is memcomparable: byte ordering exactly matches typed
comparison and supports field-prefix half-open ranges. String fields and escaped
Record IDs encode `0x00` as `00 FF` and terminate with `00 00`; no other byte
may follow an unescaped `00`. The terminator sorts before every continuation and
delimits the field independently of the next field or logical-key suffix. Bulk
forest projections use the same framing before vector bytes. Decoders reject
unknown tags, duplicate fields, noncanonical values, nonzero padding, and
trailing bytes fail closed as `Corruption`.

## 6. Persistent values

### 6.1 Manifests and serving values

Index storage and bulk artifacts share one persistent format version,
`storage::FORMAT_VERSION = 1`, encoded as a big-endian `u16` at each format
boundary. Loading a Manifest validates its format version; an unsupported version
returns `UnsupportedFormat`.

Every stored value in [`src/storage/values.rs`](../../src/storage/values.rs)
begins with a one-byte type tag followed by its payload, except
`MaintenanceHint`, which encodes canonically as the tagless 0-byte empty slice
`b""` (any non-empty payload is `Corruption`). Large `PersistentValue` variants
(`BuildState`, `IndexManifest`) are heap-boxed (`Box<...>`) to keep
the stack enum compact. Wrong key/value pairings and malformed or noncanonical
encodings return `Corruption`.

| Tag | Value type | Key layout highlights |
| --- | --- | --- |
| `0x00` | `IndexIdAllocator` | `u64 BE` high-water mark |
| `0x01` | `IndexNameEntry` | `u64 BE` `logical_index_id` |
| `0x02` | `IndexManifest` | `u16` format, `u8` lifecycle, `u64` id, `u32` dim, `u8` metric, fields (`SynopsisConfig` tag `0=MinMax`, `1=MinMaxBloom`, `2=None`), tree fields, 4 `u32` capacities (`leaf_min/max`, `internal_min/max`), optional graph config (`M`, `ef_construction`, 32B seed), 32B rotation seed |
| `0x03` | `TreeManifest` | `u64 BE` `partition_key_high_water` (9B total; root is fixed at `PartitionKey(1)`, reserving ranges of 1,024) |
| `0x04` | `VectorRecord` | `[f32 LE; dim]`, `[TypedValue; schema.fields().len()]` (Record ID is in the key; field count comes from `IndexManifest`) |
| `0x05` | `OpaquePayload` | `sized32` raw bytes |
| `0x06` | `RecordLocation` | `sized32` `TreeKey`, `u64 BE` leaf `PartitionKey` |
| `0x07` | `PartitionHeader` | Structure (13B + transition): `u32` level, `u64` advisory `parent_hint` (`0` iff root), `u8` state (`0=Ready` +0B, `1=ReceivingSplit` +`u64 source`, `2=DrainingSplit` +`u64 left, right`, `3=Merging` +0B); internal (`level > 1`): +52B (`u32` count, `u64` `cache_epoch`, `u64` `child_edits`, `u64` `graph_epoch`, `u64` `graph_edits`, 16B big-endian homomorphic `child_digest`) |
| `0x08` | `PartitionCentroid` | `[u8; 8 + dim]` absolute `i8` centroid code ([Search](search.md#1-vector-and-distance-semantics)), `f64 BE` dispersion in `[0, 1]` (`-0.0` rejected); transient `ReceivingSplit`-only |
| `0x09` | `ChildEntry` | Same payload as `PartitionCentroid` (child `PartitionKey` is in the key) |
| `0x0a` | `LeafEntry` | `[TypedValue; non_tree_key_fields]` (no count prefix; 0B on pure-vector/TK-only), `[u8; 20 + 8 * ceil(dim / 64)]` center-relative 1-bit RaBitQ code ([Search](search.md#22-leaf-entry-code); Record ID is in the key) |
| `0x0b` | `PartitionSynopsis` | `sized16<FieldSynopsis>` for synopsis-tracked non-Tree-Key fields only |
| `0x0c` | `LeafCenter` | `[u8; 8 + dim]` absolute `i8` RaBitQ code of the leaf's encoding center ([Search](search.md#21-leaf-encoding-center)) |
| `0x0d` | `BuildState` | Immutable `BuildDescriptor` + `u64` epoch (`0` = unclaimed `Preparing`), 32B `writer_token`, 32B Unit Plan digest, `u32` unit count (all zero iff `epoch == 0`), failure (only when `epoch >= 1`) (`0x0e..=0x11` unused) |
| `0x12` | `GraphDescriptor` | `u32` nodes (`1_024..=16_386`), `u64` payload bytes, 16B offline binding (covers the Header `graph_epoch`), 16B checksum |
| `0x13` | `GraphChunk` | `sized32` chunk bytes (complete KV value `<= 100,000` bytes; embeds `base_keys`) |
| `0x15` | `ChildDelta` | `sized32<u64 BE>` `added`, `sized32<u64 BE>` `removed` (strictly ascending, disjoint, non-empty; `0x14` unused) |
| `0x16` | `LeafCounter` | `u64 LE` entry count, `u64 LE` `cache_epoch` (17B with tag) |
| `—` | `MaintenanceHint` | Tagless 0-byte empty slice `b""` |

Key structural invariants on serving values:

- **Derived Bloom metadata**: `IndexManifest` stores `expected_distinct` and
  `false_positive_rate` inside `FieldSchema`; concrete multi-probe Bloom bit/hash
  counts and non-Tree-Key synopsis mappings are derived deterministically on
  construct/decode. Both `IndexConfig` validation and `IndexManifest`
  construction enforce the same 64 KiB worst-case encoded `PartitionSynopsis`
  limit and reject `MinMaxBloom` on Tree Key fields.
- **Deduplicated value bodies & advisory `parent_hint`**: `VectorRecord`,
  `LeafEntry`, `ChildEntry`, `PartitionCentroid`, and Input Snapshot frames omit
  redundant vector dimension prefixes, field counts, and key-carried identities
  (`record_id` / `child_pk`); `IndexManifest` and the key provide them.
  `level == 0` is rejected fail-closed, `parent_hint == 0` iff
  `pk == PartitionKey::ROOT`, and non-root `parent_hint` is an advisory hint
  set on partition creation / Bulk Build and never rewritten when an ancestor
  splits or merges.
- **Structure and Leaf Counter**: `Header` holds partition structure and is
  written only by Structure Maintenance, Bulk Build, and tree creation. A
  level-1 partition's exact count and cache epoch live in its `LeafCounter`
  (outside the partition prefix, so retiring a leaf deletes it explicitly),
  which exists if and only if `Header` is level 1; an internal
  `Header` carries its own count and epoch. A partition view composes both
  keys, and a missing or stray `LeafCounter` is `Corruption`. Membership
  changes update a `LeafCounter` only with one 17-byte little-endian `Add`
  whose first byte is `0` (preserving the tag) and whose remaining 16 bytes
  add `added - removed + epoch_delta * 2^64` as one wrapping `u128`; every
  membership change advances the epoch by at least the number of entries it
  adds, removes, or replaces, so an unchanged epoch proves unchanged
  membership. Foreground writes therefore never conflict on a leaf's count.
  Readers decode the composed value and fail closed if the count leaves the
  `u32` range that `PartitionHeader` exposes.
- **Transient `Centroid` & level-1 `Synopsis` invariants**: `LogicalKey::Centroid`
  is transient and exists **if and only if** `state == ReceivingSplit` (written
  at split exposure, deleted at split completion, never written by Bulk Build);
  steady-state routing centroids live solely in parent `ChildEntry` values.
  A level-1 `Synopsis` exists if and only if the schema declares at least one
  synopsis-tracked non-Tree-Key field (`MinMax` or `MinMaxBloom`, excluding
  `SynopsisConfig::None` and Tree Key fields). Missing required keys or stray
  centroids/synopses fail closed as `Corruption`.
- **Internal `PartitionHeader`, `child_digest`, and `ChildDelta` epoch log**:
  Internal (`level > 1`) headers increment `cache_epoch` by exactly `+1` per
  membership commit (never `+1` per child) and increment `child_edits` by
  `added.len() + removed.len()`. `child_digest` is the 16-byte big-endian
  commutative wrapping `u128` sum (`wrapping_add` / `wrapping_sub`) of
  per-child domain-separated `XXH3-128(child_pk_be, centroid_code_bytes, dispersion_f64_be_bits)`,
  making O(delta) catch-up cryptographically equivalent to a full `ChildEntry`
  scan. Every internal membership commit stages one `ChildDelta` (`0x0A` / `0x15`)
  at `new_cache_epoch` and one point delete at
  `new_cache_epoch.checked_sub(CHILD_DELTA_WINDOW)` (`CHILD_DELTA_WINDOW = 256`,
  when `> 0`) in the same `MutationBuilder`. Leaves (`level == 1`) never write
  `ChildDelta` keys.
- **Graph records**: `Header::graph_epoch` (`0` = no graph; monotonic
  `<= cache_epoch`) is the persisted-graph authority. Updating or dropping a
  graph changes `graph_epoch` and `graph_edits` without bumping `cache_epoch`
  or writing a `ChildDelta`. Non-graph indexes and leaf partitions never hold
  graph records (`graph_epoch == 0`, `graph_edits == 0`; stray graph keys are
  `Corruption`). The [graph codec](../../src/storage/values/graph.rs) defines
  the KV envelopes and the [CSR stream codec](../../src/search/local_hnsw/codec.rs)
  defines the topology layout (including embedded `base_keys`); source binding
  and loading belong to
  [Partition-local HNSW](partition-local-hnsw.md#persistence-and-snapshot-binding).

### 6.2 Deterministic persistent algorithms

All persistent algorithms that determine persisted bytes are part of the
Persistent Format:

- **Seeded orthogonal rotation (`src/search/rotation.rs`)**: uses the persisted
  32 bytes as the ChaCha8 256-bit key (little-endian words, block counter `0`,
  stream ID `0`). Dimension `1` is the exact identity (`0` rounds);
  `2 <= d < 32` execute `3` rounds; `d >= 32` execute `2` rounds. Each round
  draws `ceil(d / 64)` little-endian `u64` sign-mask words (two consecutive
  `u32` ChaCha8 outputs per `u64`, low word first; bit `i` flips coordinate `i`'s
  IEEE-754 sign bit via XOR with `0x80000000`). A normalized power-of-2
  Walsh-Hadamard transform (WHT) of length `m = 2^e >= 2` applies ascending
  radix-2 stages `(a + b, a - b)` and multiplies by `inv_sqrt_pow2(m)`
  (`2^{-(e/2)}` exact for even `e`, or `f32::from_bits(0x3f3504f3 - ((e / 2) << 23))`
  for odd `e`). When `d` is a power of two, each round applies sign flips +
  `d`-point WHT; otherwise each round applies sign flips, an orthogonal
  half-butterfly pairing `[0..floor(d/2)]` with `[ceil(d/2)..d]` via
  `((x + y) * c, (x - y) * c)` (`c = f32::from_bits(0x3f3504f3)`), and normalized
  dyadic WHT blocks (largest power-of-2 first, left-to-right from `0` in even
  rounds and right-to-left from `d` in odd round `1`). All arithmetic rounds as
  non-FMA IEEE-754 `f32`.
- **Enhanced double-hashed Bloom (`src/storage/values/synopsis.rs`)**: uses
  `XXH3-128` with domain seed `0x4b54414e4e01b100` over canonical non-NULL
  typed-value bytes (`h1` = low 64 bits, `h2` = high 64 bits), driving
  `probe(i) = (h1 + i*h2 + i*(i+1)/2) mod m` (wrapping `u64`, `0 <= i < k`) with
  LSB-first bit numbering, `m = ceil(-n * ln(p) / (ln 2)^2)` clamped to
  `1..=u32::MAX`, and `k = round((m / n) * ln 2)` clamped to `1..=255`.
- **RaBitQ**: Leaf Entries use the center-relative 1-bit sign code and leaf
  centers the absolute `i8` layout defined in [Search](search.md#2-leaf-codes).

Codec golden vectors fix these constants and steps. Processes and restarts must
produce equivalent summaries and codes; implementation-defined randomness or
hashing is not permitted.

### 6.3 Build metadata and bulk file formats

Bulk Build binary files use `storage::FORMAT_VERSION = 1`:

- **Input Snapshot** (caller-owned directory):
  - Segment files (`seg-{i:08x}.bin`, active unsealed `data.partial`) roll at
    `16,384` items or `64 MiB` of framed data. Each file starts with `KTANNBF`,
    big-endian `FORMAT_VERSION`, kind byte `2`, and a 32-byte schema binding
    over dimension and ordered field schemas. Each frame encodes a big-endian
    `u32` payload length, canonical source bytes
    (`[sized16<record_id>][0x04][vector][fields][has_payload][optional payload]`,
    allowing Bulk Build to slice `[0x04][vector][fields]` zero-copy directly
    into serving `LogicalKey::Record`), and an 8-byte big-endian `xxh3_64`
    per-frame checksum.
  - `segments.bin` (kind byte `1`) binds every segment's item count, byte
    length, and whole-segment SHA-256 digest.
  - `manifest.bin` (`InputManifest`, 90 bytes, kind byte `0`) binds the schema
    hash, total item count, total byte length, and SHA-256 of `segments.bin`.
    Version mismatch returns `UnsupportedFormat`; unknown kinds, checksum
    mismatches, truncation, or trailing bytes return `Corruption`.
- **Stage Artifacts**: `KTANNBF`, big-endian `FORMAT_VERSION`, kind byte
  (`3..=15`, one per `ArtifactKey` variant), a big-endian `u64` fingerprint of
  the KTANN build (FNV-1a over its source and lockfile, from `build.rs`; another
  build's frame is `InvalidArgument`), the 32-byte SHA-256 Build Plan
  digest (the Build Plan's own artifact carries zeros), the routing key's
  big-endian `u32` fields, an opaque body, and a trailing 8-byte big-endian
  `xxh3_64` over everything before it. Bodies are
  internal and change with `FORMAT_VERSION`; decoding follows the
  [artifact rules](bulk-build.md#41-stage-artifacts). The local driver's
  spill files reuse the same codecs under one attempt's private
  `ktann-bulk-*` directory.
- **Writer Grant and Unit Receipt**: the same frame with kind bytes `17` and
  `16` and canonical big-endian bodies; receipts sort partition spans by
  `(Tree Key, first)` and Tree Manifests by Tree Key, and decoding rejects
  unsorted or duplicate entries.
- **Homomorphic multiset digest (`LtHash`)**: eight `u64` lanes combined by
  wrapping lane-wise addition over `(Z / 2^64 Z)^8`, carried in Unit Receipts
  and never persisted in the backend. Conservation digests (`from_membership`, `from_edge`) use
  four seeded `xxh3_128` evaluations over canonical domain-separated bytes.

Build metadata `Debug` output redacts source and workspace locators, worker
options, and writer tokens. Canonical codecs live in
[`build.rs`](../../src/storage/values/build.rs),
[`files.rs`](../../src/bulk/files.rs), and
[`digest.rs`](../../src/bulk/digest.rs).

## 7. Typed atomic operations

Only this module may compose raw logical keys. [`LogicalRange`](../../src/storage/operations.rs)
binds the Logical Index ID and `TreeKeySchema` (for serving scans) or bootstrap
scope so algorithm modules cannot scan outside authorized bounds. It exposes
typed operations via `ReadLogicalTxn` and `WriteLogicalTxn` for:

- validating/opening manifests (including zero-allocation `expected_active_manifest_bytes`
  `memcmp` on hot reads) and tree directory pages;
- reserving persistent IDs;
- reading records, locations, single-key headers, synopses, and entries (including
  raw slab batched reads `batch_get_raw` / `batch_get_raw_records` and validated
  multi-range scans `batch_scan_raw_validated`);
- atomically changing record membership with commutative `LeafCounter` adds,
  their `MaintenanceHint` marks, and Synopsis expansion;
- installing and advancing split/merge states, `ChildDelta` epoch logs, and
  batched, exactly fenced stale `MaintenanceHint` cleanup;
- single-partition decoupled graph publication and stale-graph deletion;
- applying pre-encoded, strictly key-sorted Bulk Build serving KV batches via
  `WriteLogicalTxn::apply_sorted_blind_puts`, enforcing strict ascending key
  order, uniqueness, hard limits, mutation/byte and affected-bytes budgets, and
  overlapping read-cache invalidation;
- bounded deletion of one partition prefix or full index range.

`WriteLogicalTxn::affected_bytes` accounts for protected point reads, mutation
keys/values, range endpoints, and physical key overhead.

## 8. Partition deletion

Split and merge drain a source while its committed transition state remains
searchable. The exact zero source count (read with its `LeafCounter` protected
for a leaf) proves that all entries have drained;
only fixed source metadata (plus any `ChildDelta` window and persisted graph
keys on an internal source) remains. One final transaction validates that proof,
changes topology, and removes the source:

- with transactional range clear, clear the complete source prefix in O(1);
- otherwise (`PointDeletes`), delete its fixed metadata keys plus any retained
  `ChildDelta`, `GraphDescriptor`, and `GraphChunk` keys under the retiring
  internal source prefix.

Both paths remove the source atomically with the topology switch without
rescanning entries or leaving a terminal state awaiting paged cleanup. Root split
completion instead converts the stable root in place, as defined by
[Maintenance](maintenance.md#43-complete).

Full index drop has no equivalent zero-count proof; its bounded deletion and
Dropping lifecycle are defined in
[persistent identity and lifecycle](#4-persistent-identity-and-lifecycle).

## 9. Verification

Backend contract tests run unchanged against Memory, FoundationDB, and RocksDB.
Core tests use Memory's optional `test-support` controls for faults, replay,
resource ceilings, and simulated restart; default adapter builds omit this
instrumentation. Tests cover snapshot consistency, read-your-writes, conflicts,
gap-free scan pagination across item and byte boundaries, empty ranges,
oversized values, exact-boundary exhaustion, batched multi-range scans, limits,
rollback, commit outcome, range-clear capability, and durability.

Codec tests use golden bytes, ordering properties, malformed/noncanonical input,
and cross-process deterministic vectors for rotation, Bloom, Tree Key, values,
and RaBitQ. Model tests assert that typed atomic operations preserve exact
membership under conflicts and injected unknown outcomes.
