# Transactional Storage and Persistent Format

This module owns the common backend contract, persistent identity and lifecycle,
logical key/value codecs, and typed atomic storage operations.

## 1. Backend contract

`Backend` uses GAT transaction types and stable RPITIT futures. A `ReadTxn`
offers snapshot `get`, same-order `batch_get`, bounded forward `scan`,
same-order multi-range `batch_scan` — one independently paginated page per range
from one backend interaction — and pipelined `batch_get_and_scan`, which issues
snapshot point reads and bounded multi-range scans in one backend interaction
(concurrently in one network round trip on FoundationDB, and under at most
one blocking permit on RocksDB). A `WriteTxn` adds I/O-free `protect` and
`protect_range`, the read-and-protect conveniences `get_for_update` and
`batch_get_for_update`, `put`, `delete`, bounded `batch_mutate` (puts, deletes,
and commutative little-endian `Add`s), `put_sorted_run` (strictly ascending
blind puts), `ingest_bulk_run` (atomic ingestion of a pre-staged `BulkRun`),
transactional `clear_range`, and consuming `commit`/`rollback`.
`Backend::begin_bulk_run` optionally returns a synchronous `BulkRunWriter` for
out-of-band staging of strictly ascending Bulk Build runs (`Ok(None)` when the
adapter has no native bulk-load path, in which case `BulkRun` is the
uninhabited `NoBulkRun`).

Conflicts come only from protected keys and protected key ranges: a commit
aborts with `RetryableAbort` exactly when another transaction committed a put,
delete, add, range clear, or bulk-run ingestion overlapping one of its
protected keys or protected ranges after its snapshot. Writes never
conflict with each other; concurrent puts resolve to the later commit and
concurrent adds accumulate. An add treats its operand and the stored value as
unsigned little-endian integers of the operand's width (an absent value reads
as zero) and wraps on overflow; callers use one width per key. An adapter may
record a `put_sorted_run` or `ingest_bulk_run`'s conflict evidence as its
covering key range, so a protected key inside that range may conflict even if
the run did not write it; only Bulk Build emission into a hidden index uses
them, whose emitted families contain no key another transaction protects. A
transaction calling `ingest_bulk_run` must mix no other mutations or subsequent
reads (protected reads prior to staging are valid), and the staged run is
reusable after a definite `RetryableAbort` but single-use once an ingestion
succeeds or returns `CommitOutcomeUnknown`. A commit whose writes are all
sorted runs may also be acknowledged before it is durable;
`Backend::sync_commits` makes every acknowledged commit durable, and each Bulk
Build unit calls it before returning its receipt.

Every adapter provides:

- one consistent read snapshot and atomic multi-key writes;
- read-your-writes behavior, including adds;
- protected keys and protected key ranges as the only source of conflicts;
- ordered, half-open forward scans with explicit item/byte bounds;
- hard limits and conservative admission budgets;
- an asynchronous native-resource shutdown hook invoked after Runtime drain;
- `sync_commits`, a durability barrier for early-acknowledged sorted-run
  commits (a no-op where every commit is durable when acknowledged);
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
Commits validate protected point reads and protected key ranges (including
absent-key ABA changes), cap
conflict history at 100,000 key references / 8 MiB of key bytes, enforce 10,000-byte
keys, 100,000-byte values, and 10,000 mutations / 9,000,000-byte mutation budgets, and
support transactional `clear_range`. See the
[Memory adapter guide](../../ktann-memory/README.md) and
[ADR 0024](../adr/0024-production-memory-adapter.md).

### 3.2 FoundationDB

FoundationDB (`ktann-foundationdb`) reads at the snapshot, maps `protect` and
`protect_range` to native read-conflict ranges, maps `put_sorted_run` to one
covering
write-conflict range `[first, keyAfter(last))` via
`NEXT_WRITE_NO_WRITE_CONFLICT_RANGE` and `add_conflict_range`, maps `Add` to
the native `ADD` atomic operation, and supports transactional range clear. `ReadTxn`
disables native read-your-writes bookkeeping (preserving its pinned snapshot) and
may coalesce two adjacent equal-length keys (notably `Record`/`Location`) into
one bounded range request; `WriteTxn` retains read-your-writes. Snapshot expiry
(`1007 transaction_too_old`, 5s native window) surfaces directly as `Backend`
rather than `RetryableAbort`; native affected-data accounting maps oversized
transactions to `TransactionTooLarge`. See the
[FoundationDB adapter guide](../../ktann-foundationdb/README.md).

### 3.3 RocksDB

RocksDB (`ktann-rocksdb`) wraps plain `rocksdb::DB` with a shared
`BlockingPool` (`RocksDbConfig::blocking_resource_limit`), WAL enabled,
`sync=true` except for sorted-run-only commits (whose WAL bytes
`sync_commits` syncs with `DB::flush_wal(true)`), and native transactional
`clear_range` via `WriteBatch::delete_range_cf`. Both `ReadTxn` and `WriteTxn` own an immutable
native snapshot directly without pinning a worker thread or blocking permit
across `.await`. Point reads (`get`, `batch_get`, and the point half of a
`batch_get_and_scan` whose ranges are all empty or that runs in a `WriteTxn`
with staged writes, where points and scans are read separately; otherwise a
call with a non-empty range reads its points and scans under one permit) of
at most 1,024 keys first run inline at RocksDB's memory-only
`ReadTier::BlockCache` (memtable and block cache, never storage IO; batched
`MultiGet` does not honor that tier): per-key `Get`s for `< 8` keys, and a
1-key cold cutoff followed by sorted `DBRawIterator` chunks of at most 256
keys (yielding cooperatively between chunks) for `8..=1,024` keys, stopping at
the first key that needs storage IO. The remaining keys (or a whole larger
batch) are read from the same snapshot under a short-lived `BlockingPermit`
(`block_in_place` on multi-thread runtimes, inline on `current_thread`): one
`get` for a single key, otherwise `MultiGet` calls of at most 1,024 keys each.
Scans and the active group commit also hold a permit. `WriteTxn` stages puts, deletes, adds, and
range clears in an in-memory read-your-writes overlay; commit validates
protected keys and protected key ranges (against committed writes, cleared
ranges, and the covering ranges of sorted put runs and ingested bulk runs) in
the adapter's bounded in-process conflict
history and publishes validated batches through an async leader-follower
group commit where only the active leader holds a blocking permit during WAL
sync (merging queued commits into one ordered `WriteBatch` per sync while
followers await a `oneshot`). The leader, the only writer of its Backend
Namespace, folds each add onto the key's current value (the database value
overlaid by the group's earlier mutations, in validation order) and writes a
plain put, so no merge operands are stored.
For Bulk Build, `Backend::begin_bulk_run` streams strictly ascending KVs
directly into external SST files via `rocksdb::SstFileWriter` (inheriting the
database's normalized `Options`, rolling at `64 MiB` under
`<db_path>/.ktann-sst-staging/`, and unlinking uningested files on drop).
`WriteTxn::ingest_bulk_run` publishes each finished SST as a solo commit
through the same `ConflictTracker` (never coalesced into a `WriteBatch` group)
via `DB::ingest_external_file_cf_opts` (`move_files = true`,
`snapshot_consistency = true`, `allow_global_seqno = true`,
`allow_blocking_flush = true`), bypassing the WAL and memtable while landing
non-overlapping runs directly in the bottommost level, shadowing retry range
clears cleanly, and remaining crash-durable (`SstFileWriter::finish` syncs the
SST, ingestion syncs the DB directory and `MANIFEST`).
`open_database` returns a [`RocksDbDatabase`](../../ktann-rocksdb/src/backend.rs)
bundling the database opened with its explicit default column family handle
(needed by `batched_multi_get_cf_opt`, `delete_range_cf`, and
`ingest_external_file_cf_opts`), normalized `Options` (`paranoid_checks = true`,
`allow_mmap_writes = false`), and a startup sweep of `.ktann-sst-staging/` once
RocksDB holds the exclusive database lock. `Runtime::shutdown` awaits
`BlockingPool::wait_for_idle`. See the
[RocksDB adapter guide](../../ktann-rocksdb/README.md).

## 4. Persistent identity and lifecycle

A Backend Namespace contains name mappings and never-reused Logical Index IDs.
Create reserves an ID and atomically inserts the name mapping and Active
Manifest. Bulk Build instead reserves a hidden Building Manifest and an initial
unclaimed `BuildState` (`0x06`); claiming a Shard Map binds the active epoch,
Shard Map generation, unit count, and authoritative `total_items`, and
[publication](bulk-build.md#35-unit-receipts-and-publication) transitions it to
Active after exact conservation checks. ID gaps are valid.
Drop executes as a single atomic transaction that range-clears the index's
complete owned keyspace (including its Manifest) via `clear_range` and deletes
the Index Name mapping. Each drop binds the first resolved Logical Index ID
across retries and unknown-outcome recovery. An absent name mapping or a
mapping to another ID proves the original target was removed; the operation
succeeds without touching a same-name replacement. Bulk Build abort
additionally rejects an Active Manifest for its bound ID.

All ordinary operations validate Active state; mutations update-protect that
Manifest read. Each `IndexManifest` precomputes its canonical Active wire bytes
(`expected_active_manifest_bytes`), so hot read paths validate the persisted
Manifest with a zero-allocation `memcmp` and fall back to full decoding only on
mismatch to classify `IndexBuilding` or `Corruption`.

Unknown outcomes recover by reading the lifecycle records (`IndexNameDirectory`
and `Manifest`).

## 5. Logical keyspace

[`src/storage/keys.rs`](../../src/storage/keys.rs) is the sole owner of logical
keys. Every key starts with a 1-byte scope tag (`0x00` Namespace, `0x01` Index).
`Index`-scoped keys start with `[0x01][index_id: u64 BE][kind: u8]` so dropping a
Logical Index owns one contiguous logical range (`serving_data_range` covers
kinds `0x01..0x06`). Physical adapters prepend their own bounded namespace prefix
without a second escaping pass.

| Scope / Kind | Subkind | Key suffix layout | Purpose |
| --- | --- | --- | --- |
| `0x00 / 0x00` `IndexIdAllocator` | — | `—` | Monotonic Logical Index ID high-water mark |
| `0x00 / 0x01` `IndexNameDirectory` | — | `[name: UTF-8]` | Maps Index Name to current `LogicalIndexId` |
| `0x01 / 0x00` `Manifest` | — | `—` | Authoritative `IndexManifest` |
| `0x01 / 0x01` `RecordGroup` | `0x00` `Record` | `[escaped_id][0x00]` | Source `VectorRecord` |
| `0x01 / 0x01` `RecordGroup` | `0x01` `Location` | `[escaped_id][0x01]` | Authoritative `RecordLocation` (adjacent to `Record`); the record's only hot-path read and conflict anchor: every record mutation protects it and writes or deletes it ([Maintenance](maintenance.md#1-foreground-mutation-protocol)) |
| `0x01 / 0x01` `RecordGroup` | `0x02` `Payload` | `[escaped_id][0x02]` | Optional `OpaquePayload` |
| `0x01 / 0x02` `LeafCounter` | — | `[tree_id: u64 BE][pk: u64 BE]` | Level-1 exact entry count and cache epoch, updated by commutative adds; a dense family outside partition bodies, so the one counter read per visited leaf hits few, block-cache-resident blocks and every foreground mutation's counter rewrite stays out of the large leaf body blocks |
| `0x01 / 0x03` `TreeManifest` | — | `[tree_key]` | Per-tree ordered directory entry mapping canonical `TreeKey` to immutable `TreeId` and authoritative root `PartitionKey` |
| `0x01 / 0x04` `TreeReverse` | — | `[tree_id: u64 BE]` | Immutable reverse binding from `TreeId` back to canonical `TreeKey` (sorts directly after `TreeManifest` `0x03` and before `Partition` `0x05`) |
| `0x01 / 0x05` `Partition` | `0x00` `Header` | `[tree_id: u64 BE][pk: u64 BE][0x00]` | Partition structure (level, advisory `parent_hint`, inline transition); internal partitions also hold count, cache epoch, and `child_digest` |
| `0x01 / 0x05` `Partition` | `0x03` `LeafCenter` | `[tree_id: u64 BE][pk: u64 BE][0x03]` | Immutable leaf encoding center (exists **iff** `level == 1`); sorts directly before the leaf's entries so one range read returns a whole leaf body |
| `0x01 / 0x05` `Partition` | `0x04` `LeafEntry` | `[tree_id: u64 BE][pk: u64 BE][0x04][raw id: terminal, 1..=MAX_RECORD_ID_BYTES]` | Searchable leaf entry (non-Tree-Key fields + center-relative RaBitQ code; ID in key) |
| `0x01 / 0x05` `Partition` | `0x05` `ChildEntry` | `[tree_id: u64 BE][pk: u64 BE][0x05][child_pk: u64 BE]` | Child centroid & dispersion (`child_pk` in key) |
| `0x01 / 0x05` `Partition` | `0x0A` `ChildDelta` | `[tree_id: u64 BE][pk: u64 BE][0x0A][epoch: u64 BE]` | Internal membership commit delta (inline added `ChildEntry` projections up to `64 KiB` or key-only fallback, rolling window `1,024`) |
| `0x01 / 0x06` `BuildState` | — | `—` | Authoritative Bulk Build writer-fencing `epoch`, Shard Map generation `map_epoch`, Shard Map binding, unit count, and authoritative `total_items` |
| `0x01 / 0x07` `KeyAllocator` | — | `—` | Index-wide monotonic `u64` allocator high-water mark shared by never-reused `TreeId`s and `PartitionKey`s (reserved in chunks of `65,536`) |
| `0x01 / 0x08` `MaintenanceHint` | — | `[bucket: u16 BE][tree_id: u64 BE][pk: u64 BE]` | Hash-sharded advisory zero-value key (`bucket = xxh3_64(tree_id_be \|\| pk_be) as u16`; mismatched bucket is `Corruption`) |
| `0x01 / 0x09` `UnitAttempt` | — | `[unit: u32 BE]` | Per-unit monotonic Bulk Build attempt fence (14B fixed, outside `serving_data_range [0x01..0x06)`; cleared atomically on map switch or activation) |

Only `TreeManifest` (`0x03`) embeds the variable-length canonical `TreeKey` in
its key (and `TreeReverse` at `0x04 / [tree_id]` stores it in its value
so maintenance root splits, stale-parent discovery, and offline verification can
map `TreeId -> TreeKey` with one point read). All partition, counter, hint, and
location keys embed the fixed 8-byte `TreeId`, bounding partition/location key
lengths independently of `TreeKey` size (up to `8 KiB`). The Tree Key codec is
memcomparable: byte ordering exactly matches typed comparison and supports
field-prefix half-open ranges. String fields and the escaped Record IDs of
`RecordGroup` keys encode `0x00` as `00 FF` and terminate with `00 00`; no other
byte may follow an unescaped `00` (a `LeafEntry` key instead ends with the raw
Record ID, which its key length delimits). The terminator sorts before every continuation and delimits the
field independently of the next field or logical-key suffix. Bulk forest
projections use the same framing before vector bytes. Decoders reject unknown
tags, duplicate fields, noncanonical values, nonzero padding, and trailing bytes
fail closed as `Corruption`.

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
| `0x02` | `IndexManifest` | `u16` format, `u8` lifecycle, `u64` id, `u32` dim, `u8` metric, fields (`name`, `data_type`, `nullable`), tree fields, 4 `u32` capacities (`leaf_min/max`, `internal_min/max`), 32B rotation seed |
| `0x03` | `TreeManifest` | `u64 BE` immutable `tree_id` (`>= 1`), `u64 BE` authoritative `root` `PartitionKey` (17B total; zero-Tree-Key uses `TreeId(1)`, keyed trees allocate online `TreeId >= 2` from `KeyAllocator` or deterministic Bulk Build `TreeId >= 1`; initial tree root is `PartitionKey(1)`, advancing to a freshly allocated level `L + 1` root on every root split) |
| `0x04` | `VectorRecord` | `[f32 LE; dim]`, `[TypedValue; schema.fields().len()]` (Record ID is in the key; field count comes from `IndexManifest`) |
| `0x05` | `OpaquePayload` | `sized32` raw bytes |
| `0x06` | `RecordLocation` | `u64 BE` `TreeId`, `u64 BE` leaf `PartitionKey` (17B fixed total) |
| `0x07` | `PartitionHeader` | Structure (13B + transition): `u32` level (immutable), `u64` advisory `parent_hint` (`0` iff current tree root, which must be `Ready`), `u8` state (`0=Ready` +0B, `1=ReceivingSplit` +`u64 source`, `2=DrainingSplit` +`u64 left, right`; unassigned tags including `3` fail closed); internal (`level > 1`): +28B (`u32` count, `u64` `cache_epoch`, 16B big-endian homomorphic `child_digest`) |
| `0x09` | `ChildEntry` | `[u8; 8 + code_bytes]` level- and dimension-adaptive routing centroid code (`u4` with `ceil(dim / 2)` bytes for `level == 2 && dim > 256`; `i8` with `dim` bytes for `dim <= 256` and `level >= 3`; [Search](search.md#1-vector-and-distance-semantics)), `f64 BE` dispersion in `[0, 1]` (`-0.0` rejected; child `PartitionKey` is in the key; cross-level format mismatches fail closed as `Corruption`) |
| `0x0a` | `LeafEntry` | `[TypedValue; non_tree_key_fields]` (no count prefix; 0B on pure-vector/TK-only), `[u8; 20 + B * 8 * ceil(dim / 64)]` center-relative RaBitQ code (`B = 2` for `dim <= 256`, `B = 1` for `dim > 256`; [Search](search.md#22-leaf-entry-code); Record ID is in the key) |
| `0x0c` | `LeafCenter` | `[u8; 8 + dim]` absolute `i8` RaBitQ code of the leaf's encoding center ([Search](search.md#21-leaf-encoding-center)) |
| `0x0d` | `BuildState` | Fixed 60B body: `u64 BE` `epoch` (`0` = unclaimed), `u64 BE` `map_epoch` (`0` = unclaimed; `1 <= map_epoch <= epoch` when claimed), 32B Shard Map digest, `u32 BE` unit count, `u64 BE` `total_items` (`map_epoch`, digest, count, and `total_items` are zero when `epoch == 0`; when `epoch >= 1`, digest is non-zero and either `total_items == 0 && units == 0` or `total_items > 0 && units >= 2`) |
| `0x15` | `ChildDelta` | `u8` mode (`0x00` key-only: `sized32<u64 BE>` `added`; `0x01` inline-added `i8`: non-empty `sized32<(u64 BE child_pk, [u8; 8 + dim] centroid_code, f64 BE dispersion)>` `added`; `0x02` inline-added `u4`, rejected at `dim <= 256`: non-empty `sized32<(u64 BE child_pk, [u8; 8 + ceil(dim / 2)] centroid_code, f64 BE dispersion)>` `added`), `sized32<u64 BE>` `removed` (strictly ascending, disjoint, non-empty; inline format must match parent level) |
| `0x16` | `LeafCounter` | `u64 LE` entry count, `u64 LE` `cache_epoch` (17B with tag) |
| `0x17` | `KeyAllocator` | `u64 BE` index-wide high-water mark (9B total; initialized to `1` on `create_index` and to `max(max_tree_id, max_partition_key)` on Bulk Build publication) |
| `0x18` | `TreeReverse` | `sized32` canonical encoded `TreeKey` bytes (validated against `IndexManifest` `TreeKeySchema`; immutable once installed) |
| `0x19` | `UnitAttempt` | `u64 BE` nonzero monotonic attempt counter (`>= 1`, 9B total with tag) |
| `—` | `MaintenanceHint` | Tagless 0-byte empty slice `b""` |

Key structural invariants on serving values:

- **Deduplicated value bodies & advisory `parent_hint`**: `VectorRecord`,
  `LeafEntry`, and `ChildEntry` omit redundant vector dimension prefixes, field
  counts, and key-carried identities (`record_id` / `child_pk`); `IndexManifest`
  and the key provide them.
  `level == 0` is rejected fail-closed, `parent_hint == 0` iff the partition is
  the tree's current `Ready` root named by `TreeManifest` (any non-zero
  `PartitionKey` may be root; a root in `DrainingSplit` or `ReceivingSplit`
  is rejected fail-closed), and non-root `parent_hint` is an advisory
  hint set on partition creation, root demotion, or Bulk Build, refreshed
  when split exposure rewrites the partition's own `Header`, and never
  rewritten when an ancestor splits or merges.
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
- **Routing centroids invariant**: Routing centroids live solely in parent
  `ChildEntry` values, and leaf encoding centers live in immutable `LeafCenter`
  keys; unassigned key subkinds and value tags are rejected fail-closed as
  `Corruption`.
- **Internal `PartitionHeader`, `child_digest`, and `ChildDelta` epoch log**:
  Internal (`level > 1`) headers increment `cache_epoch` by exactly `+1` per
  membership commit (never `+1` per child). `child_digest` is the 16-byte
  big-endian [multiset digest](#homomorphic-multiset-digest) of per-child
  `ChildEntry` elements `(child_pk, centroid_code_bytes, dispersion)`, so O(delta)
  catch-up proves the same membership as a full `ChildEntry` scan. Every internal membership commit stages one `ChildDelta` (`0x0A` / `0x15`)
  at `new_cache_epoch` and one point delete at
  `new_cache_epoch.checked_sub(CHILD_DELTA_WINDOW)` (`CHILD_DELTA_WINDOW = 1,024`,
  when `> 0`) in the same `MutationBuilder`. Parent membership edits inline
  added `ChildEntry` projections when the framed delta fits
  `min(64 KiB, max_value_bytes)` and the transaction's remaining byte budget,
  falling back to key-only otherwise (bulk internal split drains and internal
  atomic-merge target relocations always write key-only deltas). Leaves
  (`level == 1`) never write `ChildDelta` keys.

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
- **RaBitQ**: Leaf Entries use the center-relative dimension-adaptive 1/2-bit
  code, leaf centers use the absolute `i8` layout, and `ChildEntry` routing
  centroids use the level- and dimension-adaptive `i8`/`u4` layouts defined in
  [Search](search.md#1-vector-and-distance-semantics) and
  [Search](search.md#2-leaf-codes).

Codec golden vectors fix these constants and steps. Processes and restarts must
produce equivalent summaries and codes; implementation-defined randomness or
hashing is not permitted.

### 6.3 Build metadata and bulk artifact formats

Bulk Build boundary tokens use `storage::FORMAT_VERSION = 1`:

- **Framed boundary tokens (`KTANNBF`)**: `BuildSpec` (kind `1`: `Building`
  `IndexManifest` + `HardLimits`), `BuildPlan` (kind `2`), `ScatterSummary`
  (kind `3`, carrying 32B `BuildPlan` digest), `ShardMap` (kind `4`, carrying
  32B `BuildPlan` digest), `ShardUpper` (kind `5`, carrying 32B `BuildPlan`
  digest + `(tree, shard)`), `WriterGrant` (kind `6`), `UnitReceipt` (kind
  `7`), `CoarsePlan` (kind `8`: Stage 0a `id_bounds`, `light_pool`, ready heavy
  trees, and two-stage L1 `i8` super-centers / `sub_k` budgets), and
  `PlanBucket` (kind `9`, carrying 32B `CoarsePlan` digest + `(bucket, sub_k)`
  + quantized `i8` coarse centers and optional salted spans) share one frame:
  `KTANNBF`, big-endian `FORMAT_VERSION`, kind byte, canonical body, and
  trailing 8-byte big-endian `xxh3_64` over everything before it. Bodies are
  internal and change with `FORMAT_VERSION`; decoding follows the
  [token rules](bulk-build.md#31-boundary-tokens-and-plain-row-shuffles).
- **Plain row shuffles**: `PlanSampleRows` (emitted by
  `BuildSpec::route_plan_sample`, consumed by `BuildSpec::train_plan_bucket`:
  self-delimiting `(record_id, rotated_vector)` rows), `ScatterRows` (emitted
  by `BuildSpec::scatter_records`, consumed by `emit_shard`), and
  `ShardLocations` (emitted by `emit_shard`, consumed by `emit_records`) carry
  no per-chunk frame header, count prefix, or checksum: each row is
  self-delimiting so chunks concatenate arbitrarily across splits and shards.
  The local driver's process-private spill files under `ktann-bulk-*` reuse the
  exact same self-delimiting row codecs.
- **Writer Grant and Unit Receipt**: kind bytes `6` and `7` with canonical
  big-endian bodies. A `WriterGrant` carries `(epoch,
  map_epoch, shard_map)` (rejecting `epoch == 0`, `map_epoch == 0`,
  `map_epoch > epoch`, or zero `shard_map`). Each Unit Receipt is O(1) in size
  and binds `(map_epoch, shard_map, unit, attempt)` plus a role-tagged body
  (`0 = Records`, `1 = HeavySlice`, `2 = TreeTop` with optional non-root
  `upper_partitions` span, `3 = CompleteTrees` with `TreeKeyBounds` tag
  `0 = Heavy(tree_key)` or `1 = LightRange(first, last)`), carrying only that
  role's bounds, contiguous identifier spans, counts, and 1–3
  `BulkMembership`/`BulkEdge` 128-bit multiset digests (`BulkRoot` is verified
  inside `TreeBatchEmitter` and never serialized), as specified in
  [Unit Receipts](bulk-build.md#35-unit-receipts-and-publication). Decoding
  rejects zero `map_epoch`, zero `attempt`, zero `shard_map`, unknown role or
  bounds tags, root-colliding or inverted spans/counts, and trailing bytes.
- **Unit Receipt digests**: [multiset digests](#homomorphic-multiset-digest)
  carried inside opaque Unit Receipts and never persisted in the backend.
- **Distributed verify frames (`KTANNVF`)**: `VerifyShardRange` (kind `1`) and
  `VerifyShardSummary` (kind `2`) use `KTANNVF`, big-endian `FORMAT_VERSION`,
  kind byte, canonical big-endian body, and trailing 8-byte `xxh3_64` checksum.

#### Homomorphic multiset digest

[`storage::digest::MultisetDigest`](../../src/storage/digest.rs) is the one
128-bit multiset digest behind `PartitionHeader::child_digest`, Bulk Build
receipt conservation, and `Index::verify` conservation: the wrapping `u128` sum
(and difference, for removals) of one `xxh3_128` hash per element under the seed
`0x4b54_414e_4e5f_4d53` (`"KTANN_MS"`). Each element hash starts with its domain
byte, followed by big-endian identifiers, `u64` big-endian length-prefixed
variable-length bytes, fixed-width bytes (fingerprints and centroid codes whose
width the index dimension fixes), and canonical `f64` bits (`-0.0` folded into
`0.0`):

| Byte | Domain | Element |
| --- | --- | --- |
| `1` | `ChildEntry` | `(child_pk, centroid code, dispersion)`, persisted in `child_digest` |
| `2` | `BulkEdge` | `(tree_id, child_pk, centroid code, dispersion)` |
| `3` | `BulkMembership` | `(tree_id, leaf_pk, record_id, leaf fields)` |
| `4` | `VerifyMembership` | `(tree_id, leaf_pk, record_id)` |
| `5` | `VerifyProjection` | `(tree_id, leaf_pk, record_id, 16-byte fields fingerprint, 32-byte Tree Key hash)` |
| `6` | `VerifyTreeBinding` | `(tree_id, 32-byte Tree Key hash)` (`TreeManifest` <-> `TreeReverse` bijection) |
| `7` | `VerifyTreeRoot` | `(tree_id, root_pk)` (`TreeManifest.root` <-> `is_root` `PartitionHeader`) |
| `8` | `VerifyEdge` | `(tree_id, pk, level)` (non-root `PartitionHeader` <-> incoming `ChildEntry`) |
| `9` | `VerifySplitPair` | `(tree_id, source_pk, target_pk, level)` (`DrainingSplit` <-> `ReceivingSplit`) |
| `10` | `BulkRoot` | `(tree_id, root_pk)` (`+` on `TreeManifest`, `-` on emitted root `Header`, verified by `TreeBatchEmitter` before flushing tails) |

Golden tests pin the `ChildEntry` and Bulk Build element hashes. Digests detect
bugs and corruption, not adversarial writers.

Build metadata `Debug` output redacts workspace locators and worker options.
Canonical codecs live in
[`build.rs`](../../src/storage/values/build.rs),
[`bulk_emit.rs`](../../src/storage/bulk_emit.rs),
[`artifact.rs`](../../src/bulk/artifact.rs), and
[`receipt.rs`](../../src/bulk/receipt.rs).

## 7. Typed atomic operations

Only this module may compose raw logical keys. [`LogicalRange`](../../src/storage/operations.rs)
binds the Logical Index ID and `TreeKeySchema` (for serving scans) or bootstrap
scope so algorithm modules cannot scan outside authorized bounds. It exposes
typed operations via `ReadLogicalTxn` and `WriteLogicalTxn` for:

- validating/opening manifests (including zero-allocation `expected_active_manifest_bytes`
  `memcmp` on hot reads) and tree directory pages;
- reserving persistent IDs;
- reading records, locations, single-key headers, and entries (including
  raw slab batched reads `batch_get_and_scan_raw` / `batch_get_raw_records`
  and validated multi-range scans `batch_scan_raw_validated`);
- atomically changing record membership with commutative `LeafCounter` adds and
  their `MaintenanceHint` marks;
- installing and advancing split/merge states, `ChildDelta` epoch logs, and
  batched, exactly fenced stale `MaintenanceHint` cleanup;
- applying pre-encoded, strictly key-sorted Bulk Build serving KV batches via
  `WriteLogicalTxn::apply_sorted_blind_puts` (one `put_sorted_run`) or
  ingesting pre-staged runs via `WriteLogicalTxn::ingest_bulk_run`, enforcing
  that every key lies in the bound index's serving-data range (the range
  evidence precondition), strict ascending key order, uniqueness, hard limits,
  mutation/byte and affected-bytes budgets (for inline chunks), and read-cache
  invalidation (overlapping keys for inline chunks; full cache clear for
  `ingest_bulk_run`);
- bounded deletion of one partition prefix or full index range.

`WriteLogicalTxn::affected_bytes` accounts for protected point reads, protected
range endpoints, mutation keys/values, clear range endpoints, and physical key
overhead.

## 8. Partition deletion

Split and merge drain a source while its committed transition state remains
searchable. The exact zero source count (read with its `LeafCounter` protected
for a leaf) proves that all entries have drained; only fixed source metadata
(plus any `ChildDelta` window on an internal source) remains. One final
transaction validates that proof, changes topology, deletes any out-of-prefix
keys (`MaintenanceHint` and, for a leaf, `LeafCounter`), and atomically removes
the complete source prefix in O(1) via transactional `clear_range`, without
rescanning entries or leaving a terminal state awaiting paged cleanup — for both
root splits (which install a new level `L + 1` root and retire the prior root
through the same non-root path) and ordinary non-root splits/merges.

Full index drop likewise executes as a single atomic `clear_range` over the
index prefix; see
[persistent identity and lifecycle](#4-persistent-identity-and-lifecycle).

## 9. Verification

Backend contract tests run unchanged against Memory, FoundationDB, and RocksDB.
Core tests use Memory's optional `test-support` controls for faults, replay,
resource ceilings, and simulated restart; default adapter builds omit this
instrumentation. Tests cover snapshot consistency, read-your-writes, conflicts,
gap-free scan pagination across item and byte boundaries, empty ranges,
oversized values, exact-boundary exhaustion, batched multi-range scans, limits,
rollback, commit outcome, transactional `clear_range`, `protect_range`, and
durability.

Codec tests use golden bytes, ordering properties, malformed/noncanonical input,
and cross-process deterministic vectors for rotation, Tree Key, values,
and RaBitQ. Model tests assert that typed atomic operations preserve exact
membership under conflicts and injected unknown outcomes.
