# Allocate non-reusable Logical Index IDs and govern them with manifests

KTANN allocates Logical Index IDs one at a time from a persistent monotonic high-water mark and never reuses them; therefore a recreated index receives a new physical key range without an incarnation or per-ID retirement tombstone. A caller supplies a stable Index Name: create atomically allocates an ID and installs a versioned manifest, an identical retry returns the current ID, and conflicting configuration is rejected; after drop completes the name may identify a newly allocated ID. If create commit has an unknown outcome, KTANN opens a fresh snapshot and reads that name: an Active manifest with the identical configuration recovers and returns its Index, a different configuration returns IndexAlreadyExists, and absence returns CommitOutcomeUnknown without allocating another ID because absence cannot prove that the uncertain commit will never become visible.

Open accepts only Index Name, reconstructs all immutable configuration from the
current adapter's manifest, and validates that adapter's supported format. Every
operation validates that its handle's ID-keyed Index Manifest is Active and has
the expected immutable identity; mutations update-protect that read. Never-reused
Logical Index IDs prevent an old handle from retargeting a replacement index with
the same name.

Drop is a single-transaction idempotent atomic removal: it resolves the target
Logical Index ID from the Index Name, atomically range-clears that Logical Index
ID's entire owned keyspace (including its Manifest) via `clear_range`, and deletes
the Index Name mapping; an absent or already-reassigned name mapping proves the
original target is dropped. After `CommitOutcomeUnknown`, a missing or replaced
Index Name proves completion while the same name-to-ID mapping permits retry.
Unsupported formats are rejected and immutable schema, metric, quantizer, or Tree-Key
changes require a new Logical Index rather than online migration.

IndexConfig contains persistent caller choices: dimension, metric, ordered field schema, ordered Tree Key fields, per-field `MinMax` or `None` synopsis policy, and partition entry thresholds. RuntimeConfig controls process caches, maintenance, and default search policy. SearchOptions provides request-level search settings. Adapter configuration owns backend controls such as RocksDB blocking concurrency.

The Persistent Format defines RaBitQ, binary fanout, Lloyd iteration count, rotation algorithm, and safety limits. The Index Manifest stores the canonical caller configuration, persistent format version, Logical Index ID, and rotation seed; non-Tree-Key synopsis mappings are derived deterministically from `IndexConfig` on construction and decode rather than persisted redundantly on wire. Idempotent create compares the canonical caller configuration.
