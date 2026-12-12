//! Byte-bounded sharded cache of snapshot-validated, immutable Partition search
//! bodies, persisted Partition Synopses, and leaf canonical record vectors.
//!
//! Bodies contain Child Entries or Leaf Entries, including empty partitions.
//! Explicit graph-index reads can attach a restored graph sharing the Child
//! Entries (`Arc<InternalBody>`). Persisted Partition Synopses of leaves are
//! cached under [`PartitionKind::Synopsis`] and are never synthesized from
//! cached `LeafEntry`s (ADR 0010). Validated canonical `f32` vectors from
//! leaves are cached under [`PartitionKind::Record`] keyed by `(index,
//! tree_key, partition, record_id)` and validated against the leaf's monotonic
//! `cache_epoch`; `OpaquePayload` and filter fields are never cached.
//!
//! An entry is reusable only when its kind and epoch match the snapshot Header.
//! Older cached epochs are reported as stale misses under the shard read lock
//! and superseded naturally by installation or S3-FIFO eviction; a stale
//! internal body is also returned so the caller can advance it through its
//! `ChildDelta` window. Newer epochs survive historical reads. Misses load and
//! validate complete bodies in the same transaction. Corrupt bodies are never
//! cached; oversized entries are served without installation.
//!
//! Concurrent misses may load independently. Cache warmth does not change
//! logical budget accounting. Foreground preparation may reuse committed
//! internal bodies; write transactions must never publish read-your-writes
//! bodies (ADR 0023).

pub(crate) mod graph;
mod internal;
mod leaf;
mod loader;
mod store;

#[cfg(test)]
mod tests;

pub(crate) use internal::{BodyEntries, CachedBody, InternalBody, InternalBodyBuilder};
pub(crate) use leaf::{LeafBody, LeafColumn, LeafColumns, LeafColumnsBuilder};
pub(crate) use loader::{
    BODY_PREFETCH_BATCH, BODY_PREFETCH_MAX_BYTES, BODY_SCAN_LIMITS, BodyRequest, BodyScan,
    ChildDeltaFold, load_bodies_lockstep, load_internal_body, visit_internal_bodies,
};
pub(crate) use store::{
    CacheKey, CacheKeyRef, CachedRecordInstall, CachedSynopsisInstall, PartitionCache,
    PartitionKind, record_entry_bytes,
};

use loader::{CatchUp, await_observing_readiness, catch_up_bodies};
#[cfg(test)]
use store::{NUM_SHARDS, body_entry_bytes};
