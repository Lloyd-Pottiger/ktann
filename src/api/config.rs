//! Immutable Logical Index and process-local Runtime configuration.

use std::collections::HashSet;
use std::sync::OnceLock;
use std::thread;
use std::time::Duration;

use sysinfo::{MemoryRefreshKind, System};

use super::record::MAX_RECORD_ID_BYTES;
use super::schema::{MAX_FIELDS, MAX_STRING_BYTES};
use super::search::{DEFAULT_LEAF_BEAM_SIZE, MAX_LEAF_BEAM_SIZE};
use super::{DataType, Error, FieldId, FieldSchema, Metric, Result, SearchBudgets};

pub(crate) const MAX_DIMENSION: usize = 16_384;
const MAX_TREE_KEY_BYTES: usize = 8 * 1_024;
/// Worst-case physical mutation byte ceiling for a 1-transaction atomic merge
/// (`2 MiB`, well inside FoundationDB's 10 MB hard limit and TLog hygiene).
const MERGE_TXN_MAX_PHYSICAL_BYTES: usize = 2 * 1024 * 1024;
/// Conservative affected-data byte ceiling matching `MAX_TXN_AFFECTED_BYTES`.
const MERGE_TXN_MAX_AFFECTED_BYTES: usize = 8 * 1024 * 1024;
/// Mutation count ceiling matching backend `AdmissionBudget::max_mutations`.
const MERGE_TXN_MAX_MUTATIONS: usize = 10_000;
/// Conservative upper bound on adapter physical namespace key prefix overhead
/// (`<= 14` header bytes + `255` max `BackendNamespace` bytes).
const MERGE_MAX_KEY_OVERHEAD_BYTES: usize = 272;
/// Fixed mutation count and byte allowance for parent edit, source retirement,
/// and protected reads in one atomic merge transaction.
const MERGE_FIXED_MUTATIONS: usize = 12;
const MERGE_FIXED_PHYSICAL_BYTES: usize = 4 * 1024;
const MERGE_FIXED_AFFECTED_BYTES: usize = 12 * 1024;
// Compact 1-bit leaf codes make per-leaf overhead (metadata reads, cache
// lookups, frontier work) cost more than scanning entries, so leaves are large;
// 4,096-entry internal partitions keep 1M at 2 levels and 10M–1B at 3 levels
// while keeping exact tiled i8 SIMD scans fast and cold internal reads bounded.
const DEFAULT_MIN_LEAF_PARTITION_ENTRIES: u32 = 64;
const DEFAULT_MAX_LEAF_PARTITION_ENTRIES: u32 = 512;
const DEFAULT_MIN_INTERNAL_PARTITION_ENTRIES: u32 = 64;
const DEFAULT_MAX_INTERNAL_PARTITION_ENTRIES: u32 = 4_096;
/// Format and configuration ceiling for one partition, not an entire tree.
pub(crate) const MAX_PARTITION_ENTRIES: u32 = 65_536;
const DEFAULT_FIXUP_QUEUE_CAPACITY: usize = 1_024;
const DEFAULT_FOREGROUND_OPERATION_LIMIT: usize = 1_024;
const MAX_FOREGROUND_OPERATION_LIMIT: usize = 65_536;
const DEFAULT_ATTEMPTS: u32 = 8;
const MAX_ATTEMPTS: u32 = 256;
const DEFAULT_WRITE_BEAM_SIZE: u32 = 4;
const MAX_WRITE_BEAM_SIZE: u32 = 16_384;
const DEFAULT_BACKGROUND_HINT_SWEEP: Duration = Duration::from_secs(30);
const DEFAULT_RECOVERY_PROBE_INTERVAL: Duration = Duration::from_millis(500);
const MAX_INTERNAL_RECOVERY_PROBE_CAP: Duration = Duration::from_secs(30);

/// Immutable configuration persisted in an Index Manifest.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct IndexConfig {
    dimension: usize,
    metric: Metric,
    fields: Box<[FieldSchema]>,
    tree_key_fields: Box<[FieldId]>,
    min_leaf_partition_entries: u32,
    min_internal_partition_entries: u32,
    max_leaf_partition_entries: u32,
    max_internal_partition_entries: u32,
}

impl IndexConfig {
    /// Creates an immutable Logical Index configuration.
    pub fn new(dimension: usize, metric: Metric) -> Result<Self> {
        let config = Self {
            dimension,
            metric,
            fields: Box::new([]),
            tree_key_fields: Box::new([]),
            min_leaf_partition_entries: DEFAULT_MIN_LEAF_PARTITION_ENTRIES,
            min_internal_partition_entries: DEFAULT_MIN_INTERNAL_PARTITION_ENTRIES,
            max_leaf_partition_entries: DEFAULT_MAX_LEAF_PARTITION_ENTRIES,
            max_internal_partition_entries: DEFAULT_MAX_INTERNAL_PARTITION_ENTRIES,
        };
        config.validate()?;
        Ok(config)
    }

    /// Sets the ordered Vector Record schema.
    pub fn with_fields(mut self, fields: Vec<FieldSchema>) -> Result<Self> {
        self.fields = fields.into_boxed_slice();
        self.validate_schema()?;
        Ok(self)
    }

    /// Sets the ordered unique non-null Tree Key fields.
    pub fn with_tree_key_fields(mut self, fields: Vec<FieldId>) -> Result<Self> {
        self.tree_key_fields = fields.into_boxed_slice();
        let mut unique = HashSet::with_capacity(self.tree_key_fields.len());
        if self
            .tree_key_fields
            .iter()
            .any(|field| !unique.insert(*field))
        {
            return Err(Error::invalid_argument());
        }
        Ok(self)
    }

    /// Sets leaf occupancy bounds and the asynchronous split threshold.
    pub fn with_leaf_partition_entries(mut self, minimum: u32, maximum: u32) -> Result<Self> {
        validate_partition_entries(minimum, maximum)?;
        validate_leaf_merge_budget(self.dimension, 0, minimum)?;
        self.min_leaf_partition_entries = minimum;
        self.max_leaf_partition_entries = maximum;
        Ok(self)
    }

    /// Sets internal occupancy bounds and the asynchronous split threshold.
    pub fn with_internal_partition_entries(mut self, minimum: u32, maximum: u32) -> Result<Self> {
        validate_partition_entries(minimum, maximum)?;
        if maximum > 16_384 || minimum > 128 {
            return Err(Error::invalid_argument());
        }
        validate_internal_merge_budget(self.dimension, minimum)?;
        self.min_internal_partition_entries = minimum;
        self.max_internal_partition_entries = maximum;
        Ok(self)
    }

    /// Validates every immutable and cross-field invariant.
    pub fn validate(&self) -> Result<()> {
        if !(1..=MAX_DIMENSION).contains(&self.dimension) {
            return Err(Error::invalid_argument());
        }
        if self.max_internal_partition_entries > 16_384 || self.min_internal_partition_entries > 128
        {
            return Err(Error::invalid_argument());
        }
        self.validate_tree_key_fields()?;
        self.validate_schema()?;
        validate_partition_entries(
            self.min_leaf_partition_entries,
            self.max_leaf_partition_entries,
        )?;
        validate_partition_entries(
            self.min_internal_partition_entries,
            self.max_internal_partition_entries,
        )?;
        validate_leaf_merge_budget(
            self.dimension,
            self.worst_case_leaf_field_bytes()?,
            self.min_leaf_partition_entries,
        )?;
        validate_internal_merge_budget(self.dimension, self.min_internal_partition_entries)
    }

    /// Computes the worst-case encoded byte length of non-Tree-Key fields in
    /// one `LeafEntry`.
    fn worst_case_leaf_field_bytes(&self) -> Result<usize> {
        let mut total = 0_usize;
        for (index, field) in self.fields.iter().enumerate() {
            let Ok(field_id) = u16::try_from(index).map(FieldId) else {
                return Err(Error::invalid_argument());
            };
            if self.tree_key_fields.contains(&field_id) {
                continue;
            }
            let field_bytes = match field.data_type() {
                DataType::Bool => 1 + 1,
                DataType::I64 | DataType::F64 => 1 + 8,
                DataType::String => 1 + 4 + MAX_STRING_BYTES,
            };
            total = total
                .checked_add(field_bytes)
                .ok_or_else(Error::invalid_argument)?;
        }
        Ok(total)
    }

    /// Validates the field inventory and index-wide limits before any storage work begins.
    fn validate_schema(&self) -> Result<()> {
        if self.fields.len() > MAX_FIELDS {
            return Err(Error::invalid_argument());
        }
        let mut names = HashSet::with_capacity(self.fields.len());
        for field in &self.fields {
            if !names.insert(field.name()) {
                return Err(Error::invalid_argument());
            }
        }
        Ok(())
    }

    /// Checks that Tree Key field references are valid, unique, non-nullable,
    /// and stay within `MAX_TREE_KEY_BYTES`.
    fn validate_tree_key_fields(&self) -> Result<()> {
        let mut tree_fields = HashSet::with_capacity(self.tree_key_fields.len());
        let mut worst_case_tree_key_bytes = 0_usize;
        for field_id in &self.tree_key_fields {
            if !tree_fields.insert(*field_id) {
                return Err(Error::invalid_argument());
            }
            let field = self
                .fields
                .get(usize::from(field_id.0))
                .ok_or_else(Error::invalid_argument)?;
            if field.is_nullable() {
                return Err(Error::invalid_argument());
            }
            // Exact maximum memcomparable Tree Key bytes per field:
            // Bool = 1B, I64/F64 = 8B, String = 2 * MAX_STRING_BYTES + 2B terminator.
            let encoded_field_bytes = match field.data_type() {
                DataType::String => 2 * MAX_STRING_BYTES + 2,
                DataType::Bool => 1,
                DataType::I64 | DataType::F64 => 8,
            };
            worst_case_tree_key_bytes = worst_case_tree_key_bytes
                .checked_add(encoded_field_bytes)
                .ok_or_else(Error::invalid_argument)?;
        }
        if worst_case_tree_key_bytes > MAX_TREE_KEY_BYTES {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    /// Returns the exact vector dimension.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the exact distance metric.
    #[must_use]
    pub const fn metric(&self) -> Metric {
        self.metric
    }

    /// Returns the ordered Vector Record schema.
    #[must_use]
    pub fn fields(&self) -> &[FieldSchema] {
        &self.fields
    }

    /// Returns the position of the uniquely named field, for building
    /// [`Predicate`](super::Predicate)s by name.
    #[must_use]
    pub fn field_id(&self, name: &str) -> Option<FieldId> {
        let position = self.fields.iter().position(|field| field.name() == name)?;
        // `with_fields` bounds the schema to `MAX_FIELDS`, so positions fit.
        u16::try_from(position).ok().map(FieldId)
    }

    /// Returns the ordered Tree Key field positions.
    #[must_use]
    pub fn tree_key_fields(&self) -> &[FieldId] {
        &self.tree_key_fields
    }

    /// Returns the configured minimum leaf partition entry count.
    #[must_use]
    pub const fn min_leaf_partition_entries(&self) -> u32 {
        self.min_leaf_partition_entries
    }

    /// Returns the configured maximum leaf partition entry count.
    #[must_use]
    pub const fn max_leaf_partition_entries(&self) -> u32 {
        self.max_leaf_partition_entries
    }

    /// Returns the configured minimum internal partition entry count.
    #[must_use]
    pub const fn min_internal_partition_entries(&self) -> u32 {
        self.min_internal_partition_entries
    }

    /// Returns the configured maximum internal partition entry count.
    #[must_use]
    pub const fn max_internal_partition_entries(&self) -> u32 {
        self.max_internal_partition_entries
    }

    /// Selects occupancy by level; the root's minimum exception belongs to its caller.
    pub const fn min_partition_entries(&self, level: u32) -> u32 {
        if level == 1 {
            self.min_leaf_partition_entries
        } else {
            self.min_internal_partition_entries
        }
    }

    /// Selects the split threshold by level, including for the root.
    pub const fn max_partition_entries(&self, level: u32) -> u32 {
        if level == 1 {
            self.max_leaf_partition_entries
        } else {
            self.max_internal_partition_entries
        }
    }
}

/// Validates each independently configured capacity pair.
fn validate_partition_entries(minimum: u32, maximum: u32) -> Result<()> {
    if minimum == 0
        || minimum.checked_mul(2).is_none_or(|twice| twice > maximum)
        || maximum > MAX_PARTITION_ENTRIES
    {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

/// Conservative affected-data bytes for one point mutation under `overhead`.
const fn merge_point_affected_bytes(key_len: usize, value_len: usize) -> Option<usize> {
    let Some(phys_key) = key_len.checked_add(MERGE_MAX_KEY_OVERHEAD_BYTES) else {
        return None;
    };
    let Some(tripled) = phys_key.checked_mul(3) else {
        return None;
    };
    let Some(with_value) = tripled.checked_add(value_len) else {
        return None;
    };
    with_value.checked_add(64)
}

/// Conservative affected-data bytes for one protected read key under `overhead`.
const fn merge_read_affected_bytes(key_len: usize) -> Option<usize> {
    let Some(phys_key) = key_len.checked_add(MERGE_MAX_KEY_OVERHEAD_BYTES) else {
        return None;
    };
    let Some(doubled) = phys_key.checked_mul(2) else {
        return None;
    };
    doubled.checked_add(64)
}

/// Validates that a worst-case 1-transaction atomic leaf merge of
/// `min_leaf - 1` entries fits inside the `2 MiB` physical, `8 MiB` affected,
/// and `10,000`-mutation ceilings regardless of target dispersion.
fn validate_leaf_merge_budget(
    dimension: usize,
    worst_case_leaf_field_bytes: usize,
    min_leaf: u32,
) -> Result<()> {
    let entries =
        usize::try_from(min_leaf.saturating_sub(1)).map_err(|_| Error::invalid_argument())?;
    if entries == 0 {
        return Ok(());
    }
    let bits = if dimension <= 256 { 2 } else { 1 };
    let rabitq_bytes = 20_usize
        .checked_add(
            dimension
                .div_ceil(64)
                .checked_mul(8 * bits)
                .ok_or_else(Error::invalid_argument)?,
        )
        .ok_or_else(Error::invalid_argument)?;
    // LeafEntry value: 1B tag + non-Tree-Key fields + RaBitQ code.
    let leaf_val_len = 1_usize
        .checked_add(worst_case_leaf_field_bytes)
        .and_then(|n| n.checked_add(rabitq_bytes))
        .ok_or_else(Error::invalid_argument)?;
    // Logical key upper bounds (fixed 8B TreeId; Record ID <= MAX_RECORD_ID_BYTES).
    let leaf_key_len = 27 + MAX_RECORD_ID_BYTES;
    let location_key_len = 13 + 2 * MAX_RECORD_ID_BYTES;
    let location_val_len = 17;
    let counter_key_len = 26;
    let counter_val_len = 17;
    let hint_key_len = 28;
    let header_key_len = 27;

    // Worst case: every moved entry lands in a distinct target leaf (4 mutations/entry).
    let per_entry_phys = (leaf_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES + leaf_val_len)
        .checked_add(location_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES + location_val_len)
        .and_then(|n| {
            n.checked_add(counter_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES + counter_val_len)
        })
        .and_then(|n| n.checked_add(hint_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES))
        .ok_or_else(Error::invalid_argument)?;
    let per_entry_affected = merge_point_affected_bytes(leaf_key_len, leaf_val_len)
        .and_then(|a| {
            a.checked_add(merge_point_affected_bytes(
                location_key_len,
                location_val_len,
            )?)
        })
        .and_then(|a| {
            a.checked_add(merge_point_affected_bytes(
                counter_key_len,
                counter_val_len,
            )?)
        })
        .and_then(|a| a.checked_add(merge_point_affected_bytes(hint_key_len, 0)?))
        .and_then(|a| a.checked_add(merge_read_affected_bytes(header_key_len)?))
        .ok_or_else(Error::invalid_argument)?;

    check_merge_totals(entries, 4, per_entry_phys, per_entry_affected)
}

/// Validates that a worst-case 1-transaction atomic internal merge of
/// `min_internal - 1` children fits inside the `2 MiB` physical, `8 MiB`
/// affected, and `10,000`-mutation ceilings regardless of target dispersion.
fn validate_internal_merge_budget(dimension: usize, min_internal: u32) -> Result<()> {
    let entries =
        usize::try_from(min_internal.saturating_sub(1)).map_err(|_| Error::invalid_argument())?;
    if entries == 0 {
        return Ok(());
    }
    // ChildEntry: 35B key + (1B tag + 8B scale/norm + dimension + 8B dispersion).
    let child_key_len = 35;
    let child_val_len = 17_usize
        .checked_add(dimension)
        .ok_or_else(Error::invalid_argument)?;
    let header_key_len = 27;
    let header_val_len = 58;
    let delta_key_len = 35;
    let delta_val_len = 9 + 8;
    let hint_key_len = 28;

    // Worst case: every moved child lands in a distinct target internal
    // partition (ChildEntry put + target Header + ChildDelta put/expire + Hint = 5 mutations/child).
    let per_child_phys = (child_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES + child_val_len)
        .checked_add(header_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES + header_val_len)
        .and_then(|n| n.checked_add(delta_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES + delta_val_len))
        .and_then(|n| n.checked_add(delta_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES))
        .and_then(|n| n.checked_add(hint_key_len + MERGE_MAX_KEY_OVERHEAD_BYTES))
        .ok_or_else(Error::invalid_argument)?;
    let per_child_affected = merge_point_affected_bytes(child_key_len, child_val_len)
        .and_then(|a| a.checked_add(merge_point_affected_bytes(header_key_len, header_val_len)?))
        .and_then(|a| a.checked_add(merge_point_affected_bytes(delta_key_len, delta_val_len)?))
        .and_then(|a| a.checked_add(merge_point_affected_bytes(delta_key_len, 0)?))
        .and_then(|a| a.checked_add(merge_point_affected_bytes(hint_key_len, 0)?))
        .and_then(|a| a.checked_add(merge_read_affected_bytes(header_key_len)?))
        .ok_or_else(Error::invalid_argument)?;

    check_merge_totals(entries, 5, per_child_phys, per_child_affected)
}

fn check_merge_totals(
    entries: usize,
    mutations_per_entry: usize,
    per_entry_phys: usize,
    per_entry_affected: usize,
) -> Result<()> {
    let total_mutations = entries
        .checked_mul(mutations_per_entry)
        .and_then(|n| n.checked_add(MERGE_FIXED_MUTATIONS))
        .ok_or_else(Error::invalid_argument)?;
    let total_phys = entries
        .checked_mul(per_entry_phys)
        .and_then(|n| n.checked_add(MERGE_FIXED_PHYSICAL_BYTES))
        .ok_or_else(Error::invalid_argument)?;
    let total_affected = entries
        .checked_mul(per_entry_affected)
        .and_then(|n| n.checked_add(MERGE_FIXED_AFFECTED_BYTES))
        .ok_or_else(Error::invalid_argument)?;
    if total_mutations > MERGE_TXN_MAX_MUTATIONS
        || total_phys > MERGE_TXN_MAX_PHYSICAL_BYTES
        || total_affected > MERGE_TXN_MAX_AFFECTED_BYTES
    {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

/// Resolves the default partition cache capacity (25% of total physical RAM)
/// lazily once per process so callers overriding `partition_cache_bytes` avoid
/// OS memory queries entirely.
fn default_partition_cache_bytes() -> u64 {
    static DEFAULT_BYTES: OnceLock<u64> = OnceLock::new();
    *DEFAULT_BYTES.get_or_init(|| {
        let mut system = System::new();
        system.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());
        (system.total_memory() / 4).min(usize::MAX as u64)
    })
}

/// Process-local configuration owned by one Runtime.
///
/// The default partition cache budget is one quarter of the machine's total
/// physical memory, capped at `usize::MAX`, resolved lazily on first use. If
/// memory discovery is unavailable, the default cache is disabled. Explicit
/// cache capacities override this budget without querying system memory.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RuntimeConfig {
    foreground_operation_limit: usize,
    maintenance_workers: usize,
    fixup_queue_capacity: usize,
    fixup_attempts: u32,
    foreground_attempts: u32,
    partition_cache_bytes: Option<u64>,
    routing_working_bytes: usize,
    default_search_budgets: SearchBudgets,
    default_leaf_beam_size: u32,
    write_beam_size: u32,
    recovery_probe_interval: Duration,
    retry_initial_backoff: Duration,
    retry_max_backoff: Duration,
    background_hint_sweep: Option<Duration>,
}

impl PartialEq for RuntimeConfig {
    fn eq(&self, other: &Self) -> bool {
        let cache_equal = match (self.partition_cache_bytes, other.partition_cache_bytes) {
            (None, None) => true,
            (Some(left), Some(right)) => left == right,
            (None, Some(explicit)) | (Some(explicit), None) => {
                default_partition_cache_bytes() == explicit
            }
        };
        cache_equal
            && self.foreground_operation_limit == other.foreground_operation_limit
            && self.maintenance_workers == other.maintenance_workers
            && self.fixup_queue_capacity == other.fixup_queue_capacity
            && self.fixup_attempts == other.fixup_attempts
            && self.foreground_attempts == other.foreground_attempts
            && self.routing_working_bytes == other.routing_working_bytes
            && self.default_search_budgets == other.default_search_budgets
            && self.default_leaf_beam_size == other.default_leaf_beam_size
            && self.write_beam_size == other.write_beam_size
            && self.recovery_probe_interval == other.recovery_probe_interval
            && self.retry_initial_backoff == other.retry_initial_backoff
            && self.retry_max_backoff == other.retry_max_backoff
            && self.background_hint_sweep == other.background_hint_sweep
    }
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        let available = thread::available_parallelism().map_or(1, usize::from);
        let workers = available.clamp(1, 8);
        Self {
            foreground_operation_limit: DEFAULT_FOREGROUND_OPERATION_LIMIT,
            maintenance_workers: workers,
            fixup_queue_capacity: DEFAULT_FIXUP_QUEUE_CAPACITY,
            fixup_attempts: DEFAULT_ATTEMPTS,
            foreground_attempts: DEFAULT_ATTEMPTS,
            partition_cache_bytes: None,
            routing_working_bytes: 512 * 1024 * 1024,
            default_search_budgets: SearchBudgets::default(),
            default_leaf_beam_size: DEFAULT_LEAF_BEAM_SIZE,
            write_beam_size: DEFAULT_WRITE_BEAM_SIZE,
            recovery_probe_interval: DEFAULT_RECOVERY_PROBE_INTERVAL,
            retry_initial_backoff: Duration::from_millis(1),
            retry_max_backoff: Duration::from_millis(100),
            background_hint_sweep: Some(DEFAULT_BACKGROUND_HINT_SWEEP),
        }
    }
}

impl RuntimeConfig {
    /// Returns a configuration for read-only / multi-reader processes with
    /// background Structure Maintenance disabled (`0` workers, `0` queue
    /// capacity, no periodic hint sweep).
    ///
    /// A Runtime constructed with `read_only()` skips allocating the process-local
    /// Fixup queue and maintenance workers while keeping the full read/search/verify
    /// API available.
    #[must_use]
    pub fn read_only() -> Self {
        Self {
            maintenance_workers: 0,
            fixup_queue_capacity: 0,
            background_hint_sweep: None,
            ..Self::default()
        }
    }

    /// Sets the per-query retained traversal working-byte ceiling (default 512 MiB).
    /// Every search also charges its candidate/identity state, and filtered
    /// searches their pending branches, before growth; exceeding the ceiling
    /// returns `LimitExceeded`.
    /// Cache capacity controls retention independently.
    pub fn with_routing_working_bytes(mut self, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::invalid_argument());
        }
        self.routing_working_bytes = bytes;
        Ok(self)
    }

    /// Returns the retained traversal working-byte ceiling.
    pub const fn routing_working_bytes(&self) -> usize {
        self.routing_working_bytes
    }

    /// Sets the base leaf-level recovery probe interval for externally
    /// rediscovered in-flight maintenance (default `500 ms`; internal levels
    /// scale `4x`, capped at `30 s`).
    ///
    /// [`Duration::ZERO`] disables external rediscovery deferral so
    /// rediscovered `DrainingSplit` partitions are taken over immediately.
    #[must_use]
    pub const fn with_recovery_probe_interval(mut self, interval: Duration) -> Self {
        self.recovery_probe_interval = interval;
        self
    }

    /// Sets equal bounds for running and waiting foreground operations.
    pub fn with_foreground_operation_limit(mut self, limit: usize) -> Result<Self> {
        if limit == 0 || limit > MAX_FOREGROUND_OPERATION_LIMIT {
            return Err(Error::invalid_argument());
        }
        self.foreground_operation_limit = limit;
        Ok(self)
    }

    /// Sets maintenance worker and pending/running Fixup capacity.
    ///
    /// Zero workers disables background Structure Maintenance (and permits a
    /// zero queue capacity): this Runtime's Fixup offers are dropped, and
    /// topology changes advance only through drives outside this Runtime. This
    /// stays correct — every committed intermediate state remains searchable —
    /// and exists for read-only processes and tests that drive the state
    /// machines deterministically.
    pub fn with_maintenance(mut self, workers: usize, queue_capacity: usize) -> Result<Self> {
        if queue_capacity < workers {
            return Err(Error::invalid_argument());
        }
        self.maintenance_workers = workers;
        self.fixup_queue_capacity = queue_capacity;
        Ok(self)
    }

    /// Configures the optional low-frequency jittered background hint sweep
    /// interval across open tracked indexes (default `Some(30 s)`).
    ///
    /// When `Some(interval)` is configured and `maintenance_workers > 0`, one
    /// shared runtime timer periodically sweeps idle tracked indexes'
    /// `MaintenanceHint` prefixes with jitter in `[interval / 2, interval]` so
    /// multi-writer deployments recover orphaned hints left by crashed peers
    /// without reopening indexes. `None` disables periodic sweeps so settled
    /// workers sleep indefinitely with zero polling.
    pub fn with_background_hint_sweep(mut self, interval: Option<Duration>) -> Result<Self> {
        if interval.is_some_and(|d| d.is_zero()) {
            return Err(Error::invalid_argument());
        }
        self.background_hint_sweep = interval;
        Ok(self)
    }

    /// Sets per-transaction conflict-retry attempt limits (`1..=256`) for
    /// Fixup steps and Foreground Mutations.
    pub fn with_attempts(mut self, fixup: u32, foreground: u32) -> Result<Self> {
        if fixup == 0 || fixup > MAX_ATTEMPTS || foreground == 0 || foreground > MAX_ATTEMPTS {
            return Err(Error::invalid_argument());
        }
        self.fixup_attempts = fixup;
        self.foreground_attempts = foreground;
        Ok(self)
    }

    /// Sets the decoded partition cache capacity in bytes; zero disables it.
    pub fn with_partition_cache_bytes(mut self, bytes: u64) -> Result<Self> {
        if usize::try_from(bytes).is_err() {
            return Err(Error::invalid_argument());
        }
        self.partition_cache_bytes = Some(bytes);
        Ok(self)
    }

    /// Sets default Search Budgets; [`SearchBudgets`] constructors already
    /// enforce the hard caps.
    #[must_use]
    pub const fn with_default_search_budgets(mut self, budgets: SearchBudgets) -> Self {
        self.default_search_budgets = budgets;
        self
    }

    /// Sets the default leaf-level base beam used when a search request does
    /// not override [`SearchOptions::leaf_beam_size`](super::SearchOptions::leaf_beam_size)
    /// (default 196, cap 16,384).
    pub fn with_default_leaf_beam_size(mut self, beam: u32) -> Result<Self> {
        if beam == 0 || beam > MAX_LEAF_BEAM_SIZE {
            return Err(Error::invalid_argument());
        }
        self.default_leaf_beam_size = beam;
        Ok(self)
    }

    /// Sets the per-level beam used when routing inserted and upserted
    /// records. A record is still committed to exactly one leaf; a wider beam
    /// only keeps more candidate paths alive before that final choice.
    pub fn with_write_beam_size(mut self, beam: u32) -> Result<Self> {
        if beam == 0 || beam > MAX_WRITE_BEAM_SIZE {
            return Err(Error::invalid_argument());
        }
        self.write_beam_size = beam;
        Ok(self)
    }

    /// Sets the inclusive retry backoff range.
    pub fn with_retry_backoff(mut self, initial: Duration, maximum: Duration) -> Result<Self> {
        if initial.is_zero() || initial > maximum {
            return Err(Error::invalid_argument());
        }
        self.retry_initial_backoff = initial;
        self.retry_max_backoff = maximum;
        Ok(self)
    }

    /// Returns each bound for running and waiting foreground operations.
    #[must_use]
    pub const fn foreground_operation_limit(&self) -> usize {
        self.foreground_operation_limit
    }

    /// Returns the maintenance worker count; zero disables background
    /// Structure Maintenance.
    #[must_use]
    pub const fn maintenance_workers(&self) -> usize {
        self.maintenance_workers
    }

    /// Returns the pending/running Fixup capacity.
    #[must_use]
    pub const fn fixup_queue_capacity(&self) -> usize {
        self.fixup_queue_capacity
    }

    /// Returns the per-transaction Fixup conflict-retry attempt limit.
    #[must_use]
    pub const fn fixup_attempts(&self) -> u32 {
        self.fixup_attempts
    }

    /// Returns the per-transaction Foreground Mutation conflict-retry attempt limit.
    #[must_use]
    pub const fn foreground_attempts(&self) -> u32 {
        self.foreground_attempts
    }

    /// Returns the decoded partition cache capacity in bytes, resolving the
    /// physical-memory default lazily when no explicit capacity was set.
    #[must_use]
    pub fn partition_cache_bytes(&self) -> u64 {
        self.partition_cache_bytes
            .unwrap_or_else(default_partition_cache_bytes)
    }

    /// Returns the default Search Budgets.
    #[must_use]
    pub const fn default_search_budgets(&self) -> SearchBudgets {
        self.default_search_budgets
    }

    /// Returns the default leaf-level base beam size.
    #[must_use]
    pub const fn default_leaf_beam_size(&self) -> u32 {
        self.default_leaf_beam_size
    }

    /// Returns the per-level beam used by foreground insert and upsert
    /// routing.
    #[must_use]
    pub const fn write_beam_size(&self) -> u32 {
        self.write_beam_size
    }

    /// Returns the base leaf-level recovery probe interval (`Duration::ZERO`
    /// disables external rediscovery deferral).
    #[must_use]
    pub const fn recovery_probe_base_interval(&self) -> Duration {
        self.recovery_probe_interval
    }

    /// Returns the clock-free recovery probe interval for partitions at
    /// `level` (`Duration::ZERO` disables external rediscovery deferral).
    ///
    /// Level-1 (leaf) partitions use the configured base interval (default
    /// `500 ms`); internal partitions (`level > 1`) scale `4x` (default `2 s`),
    /// capped at `30 s` when the configured base interval is below `30 s`.
    #[must_use]
    pub fn recovery_probe_interval(&self, level: u32) -> Duration {
        if self.recovery_probe_interval.is_zero() || level <= 1 {
            return self.recovery_probe_interval;
        }
        let scaled = self.recovery_probe_interval.saturating_mul(4);
        if self.recovery_probe_interval < MAX_INTERNAL_RECOVERY_PROBE_CAP {
            scaled.min(MAX_INTERNAL_RECOVERY_PROBE_CAP)
        } else {
            self.recovery_probe_interval
        }
    }

    /// Returns the first retry backoff interval.
    #[must_use]
    pub const fn retry_initial_backoff(&self) -> Duration {
        self.retry_initial_backoff
    }

    /// Returns the maximum retry backoff interval.
    #[must_use]
    pub const fn retry_max_backoff(&self) -> Duration {
        self.retry_max_backoff
    }

    /// Returns the optional periodic background hint sweep interval.
    #[must_use]
    pub const fn background_hint_sweep(&self) -> Option<Duration> {
        self.background_hint_sweep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_config_defers_default_partition_cache_sizing() {
        let default_a = RuntimeConfig::default();
        let default_b = RuntimeConfig::default();
        assert_eq!(default_a.partition_cache_bytes, None);
        assert_eq!(default_a, default_b);

        let explicit = RuntimeConfig::default()
            .with_partition_cache_bytes(4096)
            .expect("explicit cache bytes");
        assert_eq!(explicit.partition_cache_bytes, Some(4096));
        assert_eq!(explicit.partition_cache_bytes(), 4096);

        // Resolving the lazy default succeeds and matches an explicit override
        // with the same resolved capacity.
        let auto = default_a.partition_cache_bytes();
        assert!(auto <= usize::MAX as u64);
        assert_eq!(
            default_a,
            RuntimeConfig::default()
                .with_partition_cache_bytes(auto)
                .expect("resolved auto cache bytes")
        );
    }
}
