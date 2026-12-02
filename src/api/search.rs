//! Bounded approximate-search requests and outcomes.

use std::fmt;
use std::sync::Arc;

use bytes::Bytes;

use super::{Error, IndexConfig, Predicate, Result, validate_id};

const MAX_K: usize = 65_536;
const MAX_SCANNED_TREE_KEYS: u32 = 65_536;
const MAX_VISITED_PARTITIONS: u32 = 16_384;
const MAX_EXACT_RERANK_CANDIDATES: u32 = 65_536;
/// Beam width is counted in partitions, so anything wider than the visited
/// partition hard cap is guaranteed to exhaust that budget instead.
const MAX_LEAF_BEAM_SIZE: u32 = MAX_VISITED_PARTITIONS;

/// Search bounds used as Runtime defaults and resolved per-Search limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct SearchBudgets {
    scanned_tree_keys: u32,
    visited_partitions: u32,
    exact_rerank_candidates: u32,
}

impl Default for SearchBudgets {
    fn default() -> Self {
        Self {
            scanned_tree_keys: 4_096,
            visited_partitions: 1_024,
            exact_rerank_candidates: 65_536,
        }
    }
}

impl SearchBudgets {
    /// Constructs positive Search Budgets.
    pub fn new(
        scanned_tree_keys: u32,
        visited_partitions: u32,
        exact_rerank_candidates: u32,
    ) -> Result<Self> {
        validate_override(scanned_tree_keys, MAX_SCANNED_TREE_KEYS)?;
        validate_override(visited_partitions, MAX_VISITED_PARTITIONS)?;
        validate_override(exact_rerank_candidates, MAX_EXACT_RERANK_CANDIDATES)?;
        Ok(Self {
            scanned_tree_keys,
            visited_partitions,
            exact_rerank_candidates,
        })
    }

    /// Returns the scanned Tree Key limit.
    #[must_use]
    pub const fn scanned_tree_keys(self) -> u32 {
        self.scanned_tree_keys
    }

    /// Returns the visited partition limit.
    #[must_use]
    pub const fn visited_partitions(self) -> u32 {
        self.visited_partitions
    }

    /// Returns the exact-rerank candidate limit.
    #[must_use]
    pub const fn exact_rerank_candidates(self) -> u32 {
        self.exact_rerank_candidates
    }
}

/// Candidate generation inside each internal partition.
///
/// When [`SearchOptions::routing_mode`] is left unset (`None`), search selects
/// routing automatically: `Exact` on graphless indexes, `PartitionLocalHnsw`
/// (`ef_search = 64`) for unfiltered queries on local-graph indexes, and
/// `Exact` for filtered queries on local-graph indexes so empty-leaf
/// replacement applies automatically. Explicit `PartitionLocalHnsw` requires a
/// graph index and a positive `ef_search`. The effective exploration width is
/// clipped to the parent size and is at least the requested local beam; it
/// does not change the exact-rerank budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RoutingMode {
    /// Score every child centroid.
    Exact,
    /// Search the persisted partition-local graph using its routing scores.
    PartitionLocalHnsw {
        /// Positive exploration width, raised to the local beam and clipped to parent size.
        ef_search: usize,
    },
}

impl Default for RoutingMode {
    fn default() -> Self {
        Self::PartitionLocalHnsw { ef_search: 64 }
    }
}

/// Optional per-request overrides of Runtime Search Budgets, traversal width,
/// and internal routing.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct SearchOptions {
    scanned_tree_keys: Option<u32>,
    visited_partitions: Option<u32>,
    leaf_beam_size: Option<u32>,
    routing_mode: Option<RoutingMode>,
}

impl SearchOptions {
    /// Explicitly selects internal routing. HNSW is valid only on a graph index.
    ///
    /// When left unset, search automatically selects `Exact` on graphless
    /// indexes, `PartitionLocalHnsw { ef_search: 64 }` for unfiltered queries
    /// on local-graph indexes, and `Exact` for filtered queries on local-graph
    /// indexes.
    ///
    /// ```
    /// use ktann::api::{RoutingMode, SearchOptions};
    /// let options = SearchOptions::default().with_routing_mode(
    ///     RoutingMode::PartitionLocalHnsw { ef_search: 64 },
    /// )?;
    /// # Ok::<(), ktann::api::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns `InvalidArgument` for zero `ef_search`.
    pub fn with_routing_mode(mut self, mode: RoutingMode) -> Result<Self> {
        if matches!(mode, RoutingMode::PartitionLocalHnsw { ef_search: 0 }) {
            return Err(Error::invalid_argument());
        }
        self.routing_mode = Some(mode);
        Ok(self)
    }

    /// Returns the explicit internal routing override, or `None` for automatic
    /// policy selection.
    #[must_use]
    pub const fn routing_mode(self) -> Option<RoutingMode> {
        self.routing_mode
    }

    /// Validates an explicit routing override against whether the index stores
    /// partition-local graphs.
    pub(crate) const fn validate_routing_for_index(self, has_local_graph: bool) -> Result<()> {
        if !has_local_graph
            && matches!(
                self.routing_mode,
                Some(RoutingMode::PartitionLocalHnsw { .. })
            )
        {
            return Err(Error::invalid_argument());
        }
        Ok(())
    }

    /// Resolves the effective internal routing mode from this option, whether
    /// the index has partition-local graphs, and whether traversal has an
    /// active per-leaf predicate.
    pub(crate) fn resolve_routing_mode(
        self,
        has_local_graph: bool,
        has_leaf_predicate: bool,
    ) -> Result<RoutingMode> {
        self.validate_routing_for_index(has_local_graph)?;
        Ok(match self.routing_mode {
            Some(mode) => mode,
            None => {
                if has_local_graph && !has_leaf_predicate {
                    RoutingMode::default()
                } else {
                    RoutingMode::Exact
                }
            }
        })
    }

    /// Overrides the positive scanned Tree Key budget.
    pub fn with_scanned_tree_keys(mut self, value: u32) -> Result<Self> {
        validate_override(value, MAX_SCANNED_TREE_KEYS)?;
        self.scanned_tree_keys = Some(value);
        Ok(self)
    }

    /// Overrides the positive visited partition budget.
    pub fn with_visited_partitions(mut self, value: u32) -> Result<Self> {
        validate_override(value, MAX_VISITED_PARTITIONS)?;
        self.visited_partitions = Some(value);
        Ok(self)
    }

    /// Returns the scanned Tree Key budget override.
    #[must_use]
    pub const fn scanned_tree_keys(self) -> Option<u32> {
        self.scanned_tree_keys
    }

    /// Returns the visited partition budget override.
    #[must_use]
    pub const fn visited_partitions(self) -> Option<u32> {
        self.visited_partitions
    }

    /// Overrides the positive leaf-level base beam width.
    ///
    /// With a predicate and Exact routing, each Tree Key targets this many leaves
    /// containing at least one exact match, continuing across upper branches as
    /// needed. Unfiltered and explicit HNSW searches retain level-scaled top-B
    /// selection. All searches still share the total visited-partition budget.
    ///
    /// The beam is a traversal-quality knob, not an accounted budget
    /// dimension: wider beams visit more partitions, all still charged to the
    /// visited-partition budget. When unset, the leaf-level base beam defaults
    /// to 384 (design `search.md` section 6).
    pub fn with_leaf_beam_size(mut self, value: u32) -> Result<Self> {
        validate_override(value, MAX_LEAF_BEAM_SIZE)?;
        self.leaf_beam_size = Some(value);
        Ok(self)
    }

    /// Returns the leaf-level base beam width override.
    #[must_use]
    pub const fn leaf_beam_size(self) -> Option<u32> {
        self.leaf_beam_size
    }

    /// Returns the leaf-level beam after applying the engine default.
    #[must_use]
    pub const fn resolved_leaf_beam_size(self) -> u32 {
        match self.leaf_beam_size {
            Some(value) => value,
            None => crate::search::traverse::DEFAULT_LEAF_BEAM,
        }
    }

    /// Resolves overrides against Runtime defaults and validates them for `k`.
    ///
    /// `SearchBudgets` fields are set only by validating constructors, so the
    /// defaults and the resolved budgets are always within the hard caps.
    pub fn resolve(self, defaults: SearchBudgets, k: usize) -> Result<SearchBudgets> {
        let exact_default = default_exact_rerank(k)?;
        let budgets = SearchBudgets {
            scanned_tree_keys: self.scanned_tree_keys.unwrap_or(defaults.scanned_tree_keys),
            visited_partitions: self
                .visited_partitions
                .unwrap_or(defaults.visited_partitions),
            exact_rerank_candidates: defaults.exact_rerank_candidates.min(exact_default),
        };
        let k = u32::try_from(k).map_err(|_| Error::invalid_argument())?;
        if budgets.exact_rerank_candidates < k {
            return Err(Error::invalid_argument());
        }
        Ok(budgets)
    }
}

fn validate_override(value: u32, maximum: u32) -> Result<()> {
    if value == 0 || value > maximum {
        Err(Error::invalid_argument())
    } else {
        Ok(())
    }
}

/// Keeps 25% candidate headroom while retaining the small-query floor.
fn default_exact_rerank(k: usize) -> Result<u32> {
    if !(1..=MAX_K).contains(&k) {
        return Err(Error::invalid_argument());
    }
    let value = k
        .checked_add(k.div_ceil(4))
        .ok_or_else(Error::invalid_argument)?
        .clamp(64, MAX_K);
    u32::try_from(value).map_err(|_| Error::invalid_argument())
}

/// One owned approximate-search request.
#[derive(Clone)]
#[non_exhaustive]
pub struct SearchRequest {
    vector: Arc<[f32]>,
    k: usize,
    predicate: Option<Predicate>,
    options: SearchOptions,
}

impl SearchRequest {
    /// Creates a request with no Filter Predicate and Runtime Search Budgets.
    pub fn new(vector: impl Into<Arc<[f32]>>, k: usize) -> Result<Self> {
        let vector = vector.into();
        if !(1..=MAX_K).contains(&k) || vector.iter().any(|value| !value.is_finite()) {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            vector,
            k,
            predicate: None,
            options: SearchOptions::default(),
        })
    }

    /// Adds an exact typed Filter Predicate.
    #[must_use]
    pub fn with_predicate(mut self, predicate: Predicate) -> Self {
        self.predicate = Some(predicate);
        self
    }

    /// Sets request Search Budgets, beam width, and internal routing.
    #[must_use]
    pub const fn with_options(mut self, options: SearchOptions) -> Self {
        self.options = options;
        self
    }

    /// Validates dimension, routing compatibility, Filter Predicate, and
    /// effective Search Budgets against `config` and `defaults`.
    pub fn validate(
        &mut self,
        config: &IndexConfig,
        defaults: SearchBudgets,
    ) -> Result<SearchBudgets> {
        // Vector finiteness is guaranteed by `SearchRequest::new` and the
        // vector is immutable, so only the index-dependent shape is checked.
        if self.vector.len() != config.dimension() {
            return Err(Error::invalid_argument());
        }
        self.options
            .validate_routing_for_index(config.local_graph().is_some())?;
        if let Some(predicate) = &mut self.predicate {
            predicate.validate(config.fields())?;
        }
        self.options.resolve(defaults, self.k)
    }

    /// Consumes this request into its raw owned fields so search preparation
    /// validates and compiles the predicate in one pass without cloning.
    pub(crate) fn into_parts(self) -> (Arc<[f32]>, usize, Option<Predicate>, SearchOptions) {
        (self.vector, self.k, self.predicate, self.options)
    }

    /// Returns the finite query vector.
    #[must_use]
    pub fn vector(&self) -> &[f32] {
        &self.vector
    }

    /// Returns the maximum requested hit count.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Returns the optional exact Filter Predicate.
    #[must_use]
    pub const fn predicate(&self) -> Option<&Predicate> {
        self.predicate.as_ref()
    }

    /// Returns the Search Budget overrides.
    #[must_use]
    pub const fn options(&self) -> SearchOptions {
        self.options
    }
}

impl fmt::Debug for SearchRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SearchRequest")
            .field("vector", &"[REDACTED]")
            .field("k", &self.k)
            .field("predicate", &self.predicate.as_ref().map(|_| "[REDACTED]"))
            .field("options", &self.options)
            .finish()
    }
}

/// One exactly reranked Search Hit.
#[derive(Clone)]
#[non_exhaustive]
pub struct SearchHit {
    id: Bytes,
    distance: f64,
}

impl SearchHit {
    /// Creates a hit from a valid Record ID and finite exact distance.
    pub fn new(id: Bytes, distance: f64) -> Result<Self> {
        validate_id(&id)?;
        if !distance.is_finite() {
            return Err(Error::invalid_argument());
        }
        Ok(Self { id, distance })
    }

    /// Creates a hit from a Record ID already validated by persistent decoding
    /// and a finite exact distance.
    pub(crate) fn from_validated(id: Bytes, distance: f64) -> Result<Self> {
        debug_assert!(validate_id(&id).is_ok());
        if !distance.is_finite() {
            return Err(Error::invalid_argument());
        }
        Ok(Self { id, distance })
    }

    /// Returns the opaque Record ID.
    #[must_use]
    pub const fn id(&self) -> &Bytes {
        &self.id
    }

    /// Returns the exact distance computed from the original vector.
    #[must_use]
    pub const fn distance(&self) -> f64 {
        self.distance
    }
}

impl fmt::Debug for SearchHit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SearchHit")
            .field("id", &"[REDACTED]")
            .field("distance", &self.distance)
            .finish()
    }
}

/// Logical search work, including uncapped Leaf Entry scans.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct SearchBudgetUsage {
    /// Tree Keys decoded and checked from the directory.
    pub scanned_tree_keys: u32,
    /// Distinct partition bodies logically visited, including cache hits.
    pub visited_partitions: u32,
    /// Leaf Entries read and considered under the exact Filter Predicate.
    pub visited_leaf_entries: u64,
    /// Vector Records read and exactly reranked.
    pub exact_rerank_candidates: u32,
}

/// Whether eligible work was prevented by each depleted Search Budget.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct SearchBudgetExhaustion {
    /// Scanned Tree Key budget prevented eligible work.
    pub scanned_tree_keys: bool,
    /// Visited partition budget prevented eligible work.
    pub visited_partitions: bool,
    /// Exact-rerank candidate budget prevented eligible work.
    pub exact_rerank_candidates: bool,
}

/// The bounded, deterministic result of approximate Search.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct SearchOutcome {
    /// Exactly reranked hits ordered by distance and Record ID.
    pub hits: Vec<SearchHit>,
    /// Logical search work, including Leaf Entry scans.
    pub usage: SearchBudgetUsage,
    /// Every Search Budget dimension that prevented eligible work.
    pub exhausted: SearchBudgetExhaustion,
}
