//! Bounded approximate-search requests and outcomes.

use std::fmt;

use bytes::Bytes;

#[cfg(debug_assertions)]
use super::validate_id;
use super::{Error, IndexConfig, Predicate, Result};

pub(crate) const MAX_K: usize = 65_536;
const MAX_SCANNED_TREE_KEYS: u32 = 65_536;
const DEFAULT_VISITED_PARTITIONS: u32 = 4_096;
const MAX_VISITED_PARTITIONS: u32 = 16_384;
/// Default leaf-level base beam width (design `search.md` section 6).
pub(crate) const DEFAULT_LEAF_BEAM_SIZE: u32 = 384;
/// Beam width is counted in partitions, so anything wider than the visited
/// partition hard cap is guaranteed to exhaust that budget instead.
pub(crate) const MAX_LEAF_BEAM_SIZE: u32 = MAX_VISITED_PARTITIONS;
/// Default HNSW exploration width when [`SearchOptions::ef_search`] is unset.
pub(crate) const DEFAULT_EF_SEARCH: usize = 64;

/// Search bounds used as Runtime defaults and resolved per-Search limits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct SearchBudgets {
    scanned_tree_keys: u32,
    visited_partitions: u32,
}

impl Default for SearchBudgets {
    fn default() -> Self {
        Self {
            scanned_tree_keys: 4_096,
            visited_partitions: DEFAULT_VISITED_PARTITIONS,
        }
    }
}

impl SearchBudgets {
    /// Constructs positive Search Budgets.
    pub fn new(scanned_tree_keys: u32, visited_partitions: u32) -> Result<Self> {
        validate_override(scanned_tree_keys, MAX_SCANNED_TREE_KEYS)?;
        validate_override(visited_partitions, MAX_VISITED_PARTITIONS)?;
        Ok(Self {
            scanned_tree_keys,
            visited_partitions,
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
}

/// Candidate generation inside each internal partition.
///
/// When [`SearchOptions::routing_mode`] is left unset (`None`), search selects
/// routing automatically: `Exact` on graphless indexes and
/// `PartitionLocalHnsw` on local-graph indexes. Traversal continuation is
/// orthogonal to routing mode: unfiltered queries use level-scaled top-B beams,
/// while filtered queries use `EffectiveLeaves` (with lazy per-parent Exact
/// fallback under `PartitionLocalHnsw` when HNSW-selected leaves run dry before
/// reaching `leaf_beam`). Explicit `PartitionLocalHnsw` and explicit
/// [`SearchOptions::ef_search`] require a local-graph index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum RoutingMode {
    /// Score every child centroid.
    Exact,
    /// Search the persisted partition-local graph using its routing scores.
    PartitionLocalHnsw,
}

/// Optional per-request overrides of Runtime Search Budgets, traversal width,
/// internal routing mode, and HNSW exploration width.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub struct SearchOptions {
    scanned_tree_keys: Option<u32>,
    visited_partitions: Option<u32>,
    leaf_beam_size: Option<u32>,
    routing_mode: Option<RoutingMode>,
    ef_search: Option<usize>,
}

impl SearchOptions {
    /// Default HNSW exploration width when [`Self::ef_search`] is unset.
    pub(crate) const DEFAULT_EF_SEARCH: usize = DEFAULT_EF_SEARCH;

    /// Explicitly selects internal routing. `PartitionLocalHnsw` is valid only
    /// on a local-graph index.
    ///
    /// When left unset, search automatically selects `Exact` on graphless
    /// indexes and `PartitionLocalHnsw` on local-graph indexes.
    ///
    /// ```
    /// use ktann::api::{RoutingMode, SearchOptions};
    /// let options = SearchOptions::default()
    ///     .with_routing_mode(RoutingMode::PartitionLocalHnsw)
    ///     .with_ef_search(64)?;
    /// # let _ = options;
    /// # Ok::<(), ktann::api::Error>(())
    /// ```
    #[must_use]
    pub const fn with_routing_mode(mut self, mode: RoutingMode) -> Self {
        self.routing_mode = Some(mode);
        self
    }

    /// Returns the explicit internal routing override, or `None` for automatic
    /// policy selection.
    #[must_use]
    pub const fn routing_mode(self) -> Option<RoutingMode> {
        self.routing_mode
    }

    /// Overrides the positive HNSW exploration width for partition-local graph
    /// routing.
    ///
    /// Applies both when `routing_mode` is unset (automatic graph routing) and
    /// when `RoutingMode::PartitionLocalHnsw` is selected explicitly. The
    /// effective width is raised to the local beam and clipped to parent size;
    /// it does not change the engine-sized exact-rerank candidate pool.
    ///
    /// # Errors
    /// Returns `InvalidArgument` when `ef_search` is zero. Combining an
    /// explicit `ef_search` with a graphless index or explicit
    /// `RoutingMode::Exact` also fails closed with `InvalidArgument` before
    /// foreground admission.
    pub fn with_ef_search(mut self, ef_search: usize) -> Result<Self> {
        if ef_search == 0 {
            return Err(Error::invalid_argument());
        }
        self.ef_search = Some(ef_search);
        Ok(self)
    }

    /// Returns the explicit HNSW exploration width override, or `None` for the
    /// default (`64`).
    #[must_use]
    pub const fn ef_search(self) -> Option<usize> {
        self.ef_search
    }

    /// Validates routing and `ef_search` compatibility against whether the
    /// index stores partition-local graphs, returning the effective internal
    /// routing mode and HNSW exploration width.
    pub(crate) const fn resolve_routing(
        self,
        has_local_graph: bool,
    ) -> Result<(RoutingMode, usize)> {
        if !has_local_graph
            && (matches!(self.routing_mode, Some(RoutingMode::PartitionLocalHnsw))
                || self.ef_search.is_some())
        {
            return Err(Error::invalid_argument());
        }
        if matches!(self.routing_mode, Some(RoutingMode::Exact)) && self.ef_search.is_some() {
            return Err(Error::invalid_argument());
        }
        let mode = match self.routing_mode {
            Some(mode) => mode,
            None if has_local_graph => RoutingMode::PartitionLocalHnsw,
            None => RoutingMode::Exact,
        };
        let ef_search = match self.ef_search {
            Some(ef) => ef,
            None => DEFAULT_EF_SEARCH,
        };
        Ok((mode, ef_search))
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
    /// With a residual leaf predicate, each Tree Key targets this many leaves
    /// containing at least one exact match (`EffectiveLeaves`), continuing
    /// across upper branches (and falling back lazily to Exact on HNSW parents
    /// whose selected leaves run dry) as needed. Unfiltered searches retain
    /// level-scaled top-B selection. All searches still share the total
    /// visited-partition budget.
    ///
    /// The beam is a traversal-quality knob, not an accounted budget
    /// dimension: wider beams visit more partitions, all still charged to the
    /// visited-partition budget. When unset, the leaf-level base beam uses
    /// [`RuntimeConfig::default_leaf_beam_size`](super::RuntimeConfig::default_leaf_beam_size)
    /// (default 384, design `search.md` section 6).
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

    /// Returns the leaf-level beam after applying `default` (typically
    /// [`RuntimeConfig::default_leaf_beam_size`](super::RuntimeConfig::default_leaf_beam_size)).
    #[must_use]
    pub const fn resolved_leaf_beam_size(self, default: u32) -> u32 {
        match self.leaf_beam_size {
            Some(value) => value,
            None => default,
        }
    }

    /// Resolves budget overrides against Runtime defaults.
    ///
    /// `SearchBudgets` fields are set only by validating constructors, so the
    /// defaults and the resolved budgets are always within the hard caps.
    #[must_use]
    pub const fn resolve(self, defaults: SearchBudgets) -> SearchBudgets {
        SearchBudgets {
            scanned_tree_keys: match self.scanned_tree_keys {
                Some(value) => value,
                None => defaults.scanned_tree_keys,
            },
            visited_partitions: match self.visited_partitions {
                Some(value) => value,
                None => defaults.visited_partitions,
            },
        }
    }
}

fn validate_override(value: u32, maximum: u32) -> Result<()> {
    if value == 0 || value > maximum {
        Err(Error::invalid_argument())
    } else {
        Ok(())
    }
}

/// One owned approximate-search request.
#[derive(Clone)]
#[non_exhaustive]
pub struct SearchRequest {
    vector: Vec<f32>,
    k: usize,
    predicate: Option<Predicate>,
    options: SearchOptions,
}

impl SearchRequest {
    /// Maximum caller-requested result count `k`.
    pub(crate) const MAX_K: usize = MAX_K;

    /// Creates a request with no Filter Predicate and Runtime Search Budgets.
    pub fn new(vector: impl Into<Vec<f32>>, k: usize) -> Result<Self> {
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

    /// Sets request Search Budgets, beam width, internal routing mode, and HNSW
    /// exploration width.
    #[must_use]
    pub const fn with_options(mut self, options: SearchOptions) -> Self {
        self.options = options;
        self
    }

    /// Validates dimension, routing compatibility, Filter Predicate, and
    /// effective Search Budgets against `config` and `defaults` without
    /// mutating this request.
    pub fn validate(&self, config: &IndexConfig, defaults: SearchBudgets) -> Result<SearchBudgets> {
        let (budgets, _, _) =
            Self::validate_shape(self.vector.len(), self.options, config, defaults)?;
        if let Some(predicate) = &self.predicate {
            predicate.validate(config.fields())?;
        }
        Ok(budgets)
    }

    /// Validates index-dependent request invariants shared by [`Self::validate`]
    /// and search preparation, returning effective budgets and resolved routing.
    pub(crate) fn validate_shape(
        vector_len: usize,
        options: SearchOptions,
        config: &IndexConfig,
        defaults: SearchBudgets,
    ) -> Result<(SearchBudgets, RoutingMode, usize)> {
        // Vector finiteness and `1..=MAX_K` are guaranteed by
        // `SearchRequest::new`; only index-dependent shape remains.
        if vector_len != config.dimension() {
            return Err(Error::invalid_argument());
        }
        let (routing_mode, ef_search) = options.resolve_routing(config.local_graph().is_some())?;
        Ok((options.resolve(defaults), routing_mode, ef_search))
    }

    /// Consumes this request into its raw owned fields so search preparation
    /// validates request shape and compiles the predicate in one pass.
    pub(crate) fn into_parts(self) -> (Vec<f32>, usize, Option<Predicate>, SearchOptions) {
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

    /// Returns the per-request search option overrides.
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

#[cfg(test)]
mod tests {
    use bytes::Bytes;

    use super::SearchHit;
    use crate::api::ErrorKind;

    #[test]
    fn search_hit_rejects_non_finite_distance() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = SearchHit::from_validated(Bytes::from_static(b"id"), bad).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidArgument);
        }
        let ok = SearchHit::from_validated(Bytes::from_static(b"id"), 1.25).unwrap();
        assert_eq!(ok.id().as_ref(), b"id");
        assert_eq!(ok.distance(), 1.25);
    }
}
