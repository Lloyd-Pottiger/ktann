//! Immutable Logical Index and process-local Runtime configuration.

use std::collections::HashSet;
use std::sync::OnceLock;
use std::thread;
use std::time::Duration;

use sysinfo::{MemoryRefreshKind, System};

use super::schema::{MAX_ENCODED_SYNOPSIS_BYTES, MAX_FIELDS, MAX_STRING_BYTES};
use super::search::{DEFAULT_LEAF_BEAM_SIZE, MAX_LEAF_BEAM_SIZE};
use super::{
    DataType, Error, FieldId, FieldSchema, Metric, Result, SearchBudgets, SynopsisConfig,
    maximum_typed_value_len,
};

pub(crate) const MAX_DIMENSION: usize = 16_384;
const MAX_BLOOM_FIELDS: usize = 4;
const MAX_TREE_KEY_BYTES: usize = 8 * 1_024;
// Compact 1-bit leaf codes make per-leaf overhead (metadata reads, cache
// lookups, frontier work) cost more than scanning entries, so leaves are large;
// wide internal partitions expose routing work to partition-local graphs
// without adding unnecessary tree levels.
const DEFAULT_MIN_LEAF_PARTITION_ENTRIES: u32 = 64;
const DEFAULT_MAX_LEAF_PARTITION_ENTRIES: u32 = 512;
const DEFAULT_MIN_INTERNAL_PARTITION_ENTRIES: u32 = 64;
const DEFAULT_MAX_INTERNAL_PARTITION_ENTRIES: u32 = 16_384;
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

/// Immutable construction parameters for partition-local HNSW graphs.
/// Defaults are M=16, ef_construction=200, and little-endian seed 7.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LocalGraphConfig {
    m: u32,
    ef_construction: u32,
    seed: [u8; 32],
}

impl Default for LocalGraphConfig {
    fn default() -> Self {
        let mut seed = [0; 32];
        seed[..8].copy_from_slice(&7_u64.to_le_bytes());
        Self {
            m: 16,
            ef_construction: 200,
            seed,
        }
    }
}

impl LocalGraphConfig {
    /// Creates graph parameters for bounded atomic internal-graph publication.
    pub fn new(m: u32, ef_construction: u32, seed: [u8; 32]) -> Result<Self> {
        if !(2..=16).contains(&m) || ef_construction < m {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            m,
            ef_construction,
            seed,
        })
    }

    /// Maximum upper-layer degree.
    pub const fn m(self) -> u32 {
        self.m
    }

    /// Construction candidate budget.
    pub const fn ef_construction(self) -> u32 {
        self.ef_construction
    }

    /// Deterministic seed, further scoped by Tree Key and Partition Key.
    pub const fn seed(self) -> [u8; 32] {
        self.seed
    }

    pub(crate) fn parameters(self) -> crate::search::local_hnsw::Parameters {
        crate::search::local_hnsw::Parameters {
            m: self.m as usize,
            ef_construction: self.ef_construction as usize,
            seed: self.seed,
        }
    }
}

/// Immutable configuration persisted in an Index Manifest.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct IndexConfig {
    graph: Option<LocalGraphConfig>,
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
    /// Enables atomically maintained partition-local graphs for internal routing.
    /// Foreground writes score internal bodies below 1024 nodes exactly and
    /// use HNSW for bodies with at least 1024 nodes.
    #[must_use]
    pub fn with_local_graph(mut self, graph: LocalGraphConfig) -> Self {
        self.graph = Some(graph);
        self
    }

    /// Disables local graphs. Default searches automatically use Exact routing;
    /// explicit `RoutingMode::PartitionLocalHnsw` or `ef_search` requests
    /// return `InvalidArgument`.
    ///
    /// ```
    /// use ktann::api::{IndexConfig, Metric, SearchOptions};
    /// let config = IndexConfig::new(3, Metric::L2)?.without_local_graph();
    /// let search = SearchOptions::default();
    /// # let _ = (config, search);
    /// # Ok::<(), ktann::api::Error>(())
    /// ```
    #[must_use]
    pub fn without_local_graph(mut self) -> Self {
        self.graph = None;
        self
    }

    /// Construction parameters for partition-local HNSW graphs.
    pub const fn local_graph(&self) -> Option<LocalGraphConfig> {
        self.graph
    }

    /// Creates an immutable Logical Index configuration with local graphs enabled.
    pub fn new(dimension: usize, metric: Metric) -> Result<Self> {
        let config = Self {
            graph: Some(LocalGraphConfig::default()),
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
        self.min_leaf_partition_entries = minimum;
        self.max_leaf_partition_entries = maximum;
        validate_partition_entries(minimum, maximum)?;
        Ok(self)
    }

    /// Sets internal occupancy bounds and the asynchronous split threshold.
    pub fn with_internal_partition_entries(mut self, minimum: u32, maximum: u32) -> Result<Self> {
        validate_partition_entries(minimum, maximum)?;
        if maximum > 16_384 || minimum > 128 {
            return Err(Error::invalid_argument());
        }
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
        )
    }

    /// Returns whether the field at schema position `index` is a Tree Key field.
    pub(crate) fn is_tree_key_field(&self, index: usize) -> bool {
        self.tree_key_fields
            .iter()
            .any(|field_id| usize::from(field_id.0) == index)
    }

    /// Returns whether the field at schema position `index` participates in
    /// persisted `PartitionSynopsis` rows (non-Tree-Key and not `SynopsisConfig::None`).
    pub(crate) fn is_synopsis_field(&self, index: usize) -> bool {
        !self.is_tree_key_field(index)
            && !matches!(self.fields[index].synopsis(), SynopsisConfig::None)
    }

    /// Returns whether this schema has at least one synopsis-tracked field and
    /// therefore persists `PartitionSynopsis` rows on Leaf Partitions.
    pub(crate) fn has_synopsis(&self) -> bool {
        (0..self.fields.len()).any(|index| self.is_synopsis_field(index))
    }

    /// Returns the exact maximum encoded `PartitionSynopsis` byte length for
    /// this configuration (`0` when no fields maintain a synopsis).
    ///
    /// Shared by `IndexConfig::validate_schema` and `IndexManifest` so config
    /// validation and manifest creation enforce the exact same byte boundary.
    pub(crate) fn maximum_synopsis_encoded_len(&self) -> Result<usize> {
        if !self.has_synopsis() {
            return Ok(0);
        }
        // ValueKind tag (1 byte) + synopsis-tracked field count (u16).
        let mut size = 1_usize + 2;
        for (index, field) in self.fields.iter().enumerate() {
            if !self.is_synopsis_field(index) {
                continue;
            }
            let extrema_bytes = maximum_typed_value_len(field.data_type())
                .checked_mul(2)
                .ok_or_else(Error::invalid_argument)?;
            let bloom_bytes = match field.synopsis() {
                SynopsisConfig::None | SynopsisConfig::MinMax => 0,
                SynopsisConfig::MinMaxBloom { .. } => 4_usize
                    .checked_add(field.synopsis().bloom_bytes()?)
                    .ok_or_else(Error::invalid_argument)?,
            };
            // Flags byte (1) + min/max extrema + optional u32-prefixed Bloom bytes.
            size = size
                .checked_add(1)
                .and_then(|bytes| bytes.checked_add(extrema_bytes))
                .and_then(|bytes| bytes.checked_add(bloom_bytes))
                .ok_or_else(Error::invalid_argument)?;
        }
        Ok(size)
    }

    /// Validates the field inventory and index-wide limits before any storage work begins.
    fn validate_schema(&self) -> Result<()> {
        if self.fields.len() > MAX_FIELDS {
            return Err(Error::invalid_argument());
        }
        let mut names = HashSet::with_capacity(self.fields.len());
        let mut bloom_fields = 0_usize;
        for field in &self.fields {
            if !names.insert(field.name()) {
                return Err(Error::invalid_argument());
            }
            field.synopsis().validate()?;
            if matches!(field.synopsis(), SynopsisConfig::MinMaxBloom { .. }) {
                bloom_fields += 1;
            }
        }
        if bloom_fields > MAX_BLOOM_FIELDS
            || self.maximum_synopsis_encoded_len()? > MAX_ENCODED_SYNOPSIS_BYTES
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    /// Checks that Tree Key field references are valid, unique, non-nullable,
    /// do not configure `MinMaxBloom`, and stay within `MAX_TREE_KEY_BYTES`.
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
            if field.is_nullable() || matches!(field.synopsis(), SynopsisConfig::MinMaxBloom { .. })
            {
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
            routing_working_bytes: 256 * 1024 * 1024,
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
    /// Fixup queue, maintenance workers, and graph-maintenance coordinator while
    /// keeping the full read/search/verify API available.
    #[must_use]
    pub fn read_only() -> Self {
        Self {
            maintenance_workers: 0,
            fixup_queue_capacity: 0,
            background_hint_sweep: None,
            ..Self::default()
        }
    }

    /// Sets the per-query retained traversal and graph working-byte ceiling (default 256 MiB).
    /// Filtered searches also charge pending branches and candidate/identity
    /// state before growth; exceeding the ceiling returns `LimitExceeded`.
    /// Includes held graph bodies, restoration buffers, native scratch and caller-reserved
    /// candidate/identity state. Cache capacity controls retention independently.
    pub fn with_routing_working_bytes(mut self, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::invalid_argument());
        }
        self.routing_working_bytes = bytes;
        Ok(self)
    }

    /// Returns the retained traversal and graph working-byte ceiling.
    pub const fn routing_working_bytes(&self) -> usize {
        self.routing_working_bytes
    }

    /// Sets the base leaf-level recovery probe interval for externally
    /// rediscovered in-flight maintenance (default `500 ms`; internal levels
    /// scale `4x`, capped at `30 s`).
    ///
    /// [`Duration::ZERO`] disables external rediscovery deferral so
    /// rediscovered `DrainingSplit` and `Merging` partitions are taken over
    /// immediately.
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
    /// enforce the v1 hard caps.
    #[must_use]
    pub const fn with_default_search_budgets(mut self, budgets: SearchBudgets) -> Self {
        self.default_search_budgets = budgets;
        self
    }

    /// Sets the default leaf-level base beam used when a search request does
    /// not override [`SearchOptions::leaf_beam_size`](super::SearchOptions::leaf_beam_size)
    /// (default 384, cap 16,384).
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

    #[test]
    fn synopsis_none_excludes_field_from_synopsis_tracking() {
        let config = IndexConfig::new(4, Metric::L2)
            .expect("config")
            .with_fields(vec![
                FieldSchema::new("raw_tag", DataType::String)
                    .expect("field")
                    .with_synopsis(SynopsisConfig::None)
                    .expect("none synopsis"),
            ])
            .expect("fields");
        assert!(!config.is_synopsis_field(0));
        assert!(!config.has_synopsis());
        assert_eq!(config.maximum_synopsis_encoded_len().expect("len"), 0);
    }
}
