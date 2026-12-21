//! Byte-bounded sharded cache of snapshot-validated, immutable Partition search
//! bodies and leaf canonical record vectors.
//!
//! Bodies contain Child Entries or Leaf Entries, including empty partitions.
//! Validated canonical little-endian `f32`/`f16` vectors (`Arc<[u8]>`) and
//! exact `f64` norms from leaves are cached under [`PartitionKind::Record`]
//! keyed by `(index, tree_id, partition, record_id)` and validated against the
//! leaf's monotonic `cache_epoch`; `OpaquePayload` and filter fields are never
//! cached.
//!
//! An entry is reusable only when its kind and epoch match the snapshot Header.
//! Older cached epochs are reported as stale misses under the shard read lock
//! and superseded naturally by installation or 2-bit Clock eviction; a stale
//! internal body is also returned so the caller can advance it through its
//! `ChildDelta` window. Newer epochs survive historical reads. Misses load and
//! validate complete bodies in the same transaction. Corrupt bodies are never
//! cached; oversized entries are served without installation.
//!
//! Concurrent misses for `Leaf` bodies load independently, while committed
//! `InternalBody` misses coalesce per `(index, tree_id, partition, epoch)` via
//! drop-safe singleflight when caching is enabled. Cache warmth does not change
//! logical budget accounting. Foreground preparation may reuse committed
//! internal bodies; write transactions must never publish read-your-writes
//! bodies (ADR 0010).

mod clock;
mod flight;
mod internal;
mod leaf;
mod loader;
mod store;

#[cfg(test)]
mod tests;

pub(crate) use internal::{CachedInternal, InternalBody};
pub(crate) use leaf::{
    LeafBody, LeafColumn, LeafColumns, LeafColumnsBuilder, estimated_leaf_body_bytes,
};
pub(crate) use loader::{
    BODY_PREFETCH_BATCH, BODY_PREFETCH_MAX_BYTES, BODY_SCAN_LIMITS, BodyRequest, BodyScan,
    BodyWave, LoadedBody, leg_scan_limits, load_internal_bodies, load_internal_body,
    max_round_legs,
};
#[cfg(test)]
pub(crate) use loader::{MIN_LEG_PAGE_BYTES, load_bodies_lockstep, take_wave_peaks};
pub(crate) use store::{
    CachedRecord, CachedRecordInstall, PartitionCache, PartitionKind, RecordIdKey,
    record_entry_bytes,
};

#[cfg(test)]
use internal::InternalBodyBuilder;
#[cfg(test)]
use store::{NUM_SHARDS, internal_entry_bytes, leaf_entry_bytes};
