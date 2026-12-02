//! Private integration of USearch's graph-only C++ engine.
//!
//! No vectors, Rust references, or callbacks survive a call into C++. Node
//! ordinals are dense and immutable. Query scratch belongs to the caller.

use std::fmt;

mod persistence;
#[cfg(test)]
mod updates_tests;
pub use persistence::{
    NATIVE_ENCODING, NATIVE_HEADER_BYTES, decode_bound, encoded_bound, validate_bound,
    validate_encoded,
};

#[allow(unsafe_code)] // CXX checks signatures; raw pointers stay inside its generated bridge.
#[cxx::bridge(namespace = "ktann_usearch")]
mod ffi {
    /// One canonical ordinal and the distance computed during graph search.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    struct Hit {
        /// Ordinal in the canonical Child Entry sequence.
        node: u32,
        /// Unmodified finite routing distance; smaller is better.
        distance: f64,
    }

    /// Work performed inside the local graph, independent of partition visits.
    #[derive(Clone, Copy, Debug, Default)]
    struct Stats {
        /// Number of calls to the borrowed distance kernel.
        distances: usize,
        /// Number of graph expansion iterations.
        visits: usize,
    }

    extern "Rust" {
        type MetricContext<'a>;
        fn measure(context: &MetricContext, a: u32, b: u32) -> f64;
        fn proceed(context: &MetricContext) -> bool;
        fn has_batch(context: &MetricContext) -> bool;
        fn measure_batch(context: &MetricContext, a: u32, nodes: &[u32], output: &mut [f64]);
    }

    unsafe extern "C++" {
        include!("native/graph.h");
        type NativeGraph;
        type NativeWorkspace;
        fn build(
            n: u32,
            m: u32,
            ef: u32,
            seed: u64,
            limit: usize,
            context: &MetricContext,
        ) -> Result<UniquePtr<NativeGraph>>;
        fn restore(
            bytes: &[u8],
            n: u32,
            m: u32,
            limit: usize,
            context: &MetricContext,
        ) -> Result<UniquePtr<NativeGraph>>;
        fn insert(
            graph: UniquePtr<NativeGraph>,
            mapping: &[u32],
            ef: u32,
            seed: u64,
            limit: usize,
            context: &MetricContext,
        ) -> Result<UniquePtr<NativeGraph>>;
        fn retain(
            graph: UniquePtr<NativeGraph>,
            survivors: &[u32],
            ef: u32,
            limit: usize,
            context: &MetricContext,
        ) -> Result<UniquePtr<NativeGraph>>;
        fn workspace(n: u32, m: u32, limit: usize) -> Result<UniquePtr<NativeWorkspace>>;
        fn search(
            self: &NativeGraph,
            ef: u32,
            context: &MetricContext,
            workspace: Pin<&mut NativeWorkspace>,
            output: &mut [Hit],
        ) -> Result<Stats>;
        fn encoded_size(self: &NativeGraph) -> usize;
        fn save(self: &NativeGraph, output: &mut [u8], context: &MetricContext) -> Result<()>;
        fn resident_bytes(self: &NativeGraph) -> usize;
        fn peak_bytes(self: &NativeGraph) -> usize;
        fn allocated_bytes(self: &NativeWorkspace) -> usize;
        fn allocation_count(self: &NativeWorkspace) -> usize;
    }
}

/// A directly returned graph distance and canonical node ordinal.
pub use ffi::Hit;
/// Logical graph work, separate from KTANN partition-visit budgets.
pub use ffi::Stats;

/// Global node-level ceiling; the degree-specific limit is [`max_level`].
pub const MAX_LEVEL: u32 = 16;
/// Largest node count whose query sentinel fits the native u32 ordinal domain.
/// This is a representation bound, not a memory or workload capacity guarantee.
pub const MAX_NODES: usize = u32::MAX as usize;
/// Maximum supported upper-layer degree; independent of graph node capacity.
pub const MAX_CONNECTIVITY: usize = 32_768;

/// The bridge's bounded failure categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// An invalid size, configuration, or non-finite callback distance.
    InvalidArgument,
    /// Malformed or structurally invalid topology bytes.
    InvalidEncoding,
    /// Allocation or admission failed.
    LimitExceeded,
    /// The operation-control callback rejected further work.
    Cancelled,
    /// USearch violated an internal graph invariant.
    Invariant,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidArgument => "invalid graph input",
            Self::LimitExceeded => "graph resource limit exceeded",
            Self::Cancelled => "graph operation cancelled",
            Self::Invariant => "graph invariant violated",
            Self::InvalidEncoding => "invalid graph encoding",
        })
    }
}

impl std::error::Error for Error {}

impl From<cxx::Exception> for Error {
    fn from(value: cxx::Exception) -> Self {
        match value.what() {
            "limit" | "Out of memory" | "Out of memory!" | "std::bad_alloc" => Self::LimitExceeded,
            "cancelled" => Self::Cancelled,
            "invalid" => Self::InvalidArgument,
            _ => Self::Invariant,
        }
    }
}

/// Synchronous ordered scoring of two through four requested node ordinals.
pub type DistanceBatch<'a> = dyn Fn(u32, &[u32], &mut [f64]) + 'a;

// Opaque borrowed callbacks live only for a synchronous native call. C++ never
// retains them, invokes them on other threads, or unwinds through a Rust frame.
struct MetricContext<'a> {
    distance: &'a dyn Fn(u32, u32) -> f64,
    batch: Option<&'a DistanceBatch<'a>>,
    check: &'a dyn Fn() -> bool,
}

fn measure(context: &MetricContext<'_>, a: u32, b: u32) -> f64 {
    (context.distance)(a, b)
}

/// Whether ordered neighbor batching is enabled for this native call.
fn has_batch(context: &MetricContext<'_>) -> bool {
    context.batch.is_some()
}

fn measure_batch(context: &MetricContext<'_>, a: u32, nodes: &[u32], output: &mut [f64]) {
    assert!((2..=4).contains(&nodes.len()) && nodes.len() == output.len());
    context.batch.expect("enabled native batch")(a, nodes, output);
}

fn proceed(context: &MetricContext<'_>) -> bool {
    (context.check)()
}

fn validate(n: usize, m: usize) -> Result<(), Error> {
    if n > MAX_NODES || !(2..=MAX_CONNECTIVITY).contains(&m) {
        return Err(Error::InvalidArgument);
    }
    Ok(())
}

/// Fixed degree-specific hierarchy envelope, independent of node capacity.
/// The fixed 2^16 reference population preserves deterministic stored graphs;
/// it limits layers, not nodes. Integer arithmetic matches the native sampler.
pub fn max_level(m: usize) -> u32 {
    assert!(m >= 2);
    let mut level = 0;
    let mut population = 1_usize << MAX_LEVEL;
    while population >= m {
        population /= m;
        level += 1;
    }
    level
}

/// Conservative admission bound for reusable query scratch, including overhead.
pub fn workspace_bound(n: usize, m: usize) -> Result<usize, Error> {
    validate(n, m)?;
    n.checked_add(2 * m + 1)
        .and_then(|n| n.checked_mul(128))
        .and_then(|n| n.checked_add(8192))
        .ok_or(Error::LimitExceeded)
}

/// Conservative graph-plus-build-scratch bound; excludes caller-owned vectors.
pub fn build_bound(n: usize, m: usize) -> Result<usize, Error> {
    let scratch = workspace_bound(n, m)?;
    // Base layer 0 reserves 2*M slots plus a u32 count; each upper layer up to
    // `max_level(m)` reserves M slots plus a u32 count. Account for node headers,
    // allocator rounding/headers, `nodes_` plus remap/repair scratch, `top_for_refine`,
    // and up to two concurrent `striped_locks_gt` arrays during `insert` growth
    // (`ceil2(max(8*m, 256))` stripes of 128 bytes each).
    let layers = max_level(m) as usize + 1;
    let node = layers
        .checked_mul(4 + 4 * m)
        .and_then(|v| v.checked_add(4 * m + 256))
        .ok_or(Error::LimitExceeded)?;
    let stripes = m
        .checked_mul(8)
        .map(|v| v.max(256))
        .and_then(usize::checked_next_power_of_two)
        .ok_or(Error::LimitExceeded)?;
    let locks = stripes
        .checked_add(1)
        .and_then(|v| v.checked_mul(256))
        .ok_or(Error::LimitExceeded)?;
    let top_refine = m
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .and_then(usize::checked_next_power_of_two)
        .map(|v| v.max(16))
        .and_then(|v| v.checked_mul(16))
        .ok_or(Error::LimitExceeded)?;
    n.checked_mul(node)
        .and_then(|v| v.checked_add(locks))
        .and_then(|v| v.checked_add(top_refine))
        .and_then(|v| v.checked_add(32_768))
        .and_then(|v| v.checked_add(scratch))
        .ok_or(Error::LimitExceeded)
}

/// Immutable graph topology. Centroid ownership stays with KTANN.
pub struct Graph {
    inner: cxx::UniquePtr<ffi::NativeGraph>,
    n: usize,
    m: usize,
}

impl fmt::Debug for Graph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("nodes", &self.n)
            .field("m", &self.m)
            .finish()
    }
}

impl Graph {
    /// Consumes a private graph, appends new slots,
    /// and permutes the result into canonical order. `mapping[slot]` is the final
    /// ordinal; distances use pre-permutation slots throughout this operation.
    /// Existing nodes keep their coordinates. Deletion uses `retain`.
    pub fn insert(
        self,
        mapping: &[u32],
        ef: usize,
        seed: u64,
        limit: usize,
        distance: &dyn Fn(u32, u32) -> f64,
        check: &dyn Fn() -> bool,
    ) -> Result<Self, Error> {
        let n = mapping.len();
        if n < self.n || ef < self.m || n == 0 {
            return Err(Error::InvalidArgument);
        }
        let mapping_bytes = n.checked_add(128).ok_or(Error::LimitExceeded)?;
        let native_limit = limit
            .checked_sub(mapping_bytes)
            .ok_or(Error::LimitExceeded)?;
        if build_bound(n, self.m)? > native_limit {
            return Err(Error::LimitExceeded);
        }
        let mut seen = Vec::new();
        seen.try_reserve_exact(n)
            .map_err(|_| Error::LimitExceeded)?;
        seen.resize(n, false);
        for &target in mapping {
            if !check() {
                return Err(Error::Cancelled);
            }
            let target = target as usize;
            if target >= n || std::mem::replace(&mut seen[target], true) {
                return Err(Error::InvalidArgument);
            }
        }
        let context = MetricContext {
            distance,
            batch: None,
            check,
        };
        let inner = ffi::insert(
            self.inner,
            mapping,
            ef.min(n) as u32,
            seed,
            native_limit,
            &context,
        )?;
        Ok(Self {
            inner,
            n,
            m: self.m,
        })
    }

    /// Physically removes all but the sorted old `survivors` from a private
    /// graph. Distances address the compacted survivor order. Existing levels
    /// are retained; only neighborhoods touching removed nodes are refreshed.
    pub fn retain(
        self,
        survivors: &[u32],
        ef: usize,
        limit: usize,
        distance: &dyn Fn(u32, u32) -> f64,
        check: &dyn Fn() -> bool,
    ) -> Result<Self, Error> {
        let n = survivors.len();
        if n == 0
            || ef < self.m
            || survivors.iter().any(|&slot| slot as usize >= self.n)
            || survivors.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(Error::InvalidArgument);
        }
        let context = MetricContext {
            distance,
            batch: None,
            check,
        };
        let inner = ffi::retain(self.inner, survivors, ef.min(n) as u32, limit, &context)?;
        Ok(Self {
            inner,
            n,
            m: self.m,
        })
    }

    /// Builds in ordinal order with a fixed seed and borrowed distance callback.
    ///
    /// The callback receives only ordinals in `0..n`. It must return finite
    /// symmetric routing distances. Failure discards the unpublished graph.
    pub fn build(
        n: usize,
        m: usize,
        ef: usize,
        seed: u64,
        limit: usize,
        distance: &dyn Fn(u32, u32) -> f64,
        check: &dyn Fn() -> bool,
    ) -> Result<Self, Error> {
        if ef < m {
            return Err(Error::InvalidArgument);
        }
        if build_bound(n, m)? > limit {
            return Err(Error::LimitExceeded);
        }
        let context = MetricContext {
            distance,
            batch: None,
            check,
        };
        let inner = ffi::build(
            n as u32,
            m as u32,
            ef.min(n.max(1)) as u32,
            seed,
            limit,
            &context,
        )?;
        Ok(Self { inner, n, m })
    }

    /// Searches into caller-owned output without recomputing result distances.
    ///
    /// `n` is the query sentinel supplied as the first distance-callback
    /// argument; the second is always a node ordinal. Output length is the
    /// requested beam, already clipped to `n`. Scratch is reusable across graphs.
    pub fn search(
        &self,
        ef: usize,
        distance: &dyn Fn(u32, u32) -> f64,
        check: &dyn Fn() -> bool,
        scratch: &mut Workspace,
        output: &mut [Hit],
    ) -> Result<Stats, Error> {
        if ef == 0 || output.len() > self.n || scratch.n < self.n || scratch.m < self.m {
            return Err(Error::InvalidArgument);
        }
        let context = MetricContext {
            distance,
            batch: None,
            check,
        };
        Ok(self.inner.search(
            ef.max(output.len()).min(self.n) as u32,
            &context,
            scratch.inner.pin_mut(),
            output,
        )?)
    }

    /// Ordered scoring of two through four neighbors with identical scalar traversal.
    pub fn search_batched(
        &self,
        ef: usize,
        distance: &dyn Fn(u32, u32) -> f64,
        batch: &DistanceBatch<'_>,
        check: &dyn Fn() -> bool,
        scratch: &mut Workspace,
        output: &mut [Hit],
    ) -> Result<Stats, Error> {
        if ef == 0 || output.len() > self.n || scratch.n < self.n || scratch.m < self.m {
            return Err(Error::InvalidArgument);
        }
        let context = MetricContext {
            distance,
            batch: Some(batch),
            check,
        };
        Ok(self.inner.search(
            ef.max(output.len()).min(self.n) as u32,
            &context,
            scratch.inner.pin_mut(),
            output,
        )?)
    }

    /// Returns charged resident graph bytes, including allocation overhead.
    pub fn resident_bytes(&self) -> usize {
        self.inner.resident_bytes()
    }

    /// Returns peak charged construction bytes, excluding external vectors.
    pub fn peak_bytes(&self) -> usize {
        self.inner.peak_bytes()
    }
}

/// Exclusive, reusable query workspace with no graph or vector ownership.
pub struct Workspace {
    inner: cxx::UniquePtr<ffi::NativeWorkspace>,
    n: usize,
    m: usize,
}

impl fmt::Debug for Workspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("capacity", &self.n)
            .field("m", &self.m)
            .finish()
    }
}

impl Workspace {
    /// Allocates bounded scratch once, before queries begin.
    pub fn new(n: usize, m: usize, limit: usize) -> Result<Self, Error> {
        if workspace_bound(n, m)? > limit {
            return Err(Error::LimitExceeded);
        }
        Ok(Self {
            inner: ffi::workspace(n as u32, m as u32, limit)?,
            n,
            m,
        })
    }

    /// Returns charged allocation bytes, including native workspace metadata.
    pub fn allocated_bytes(&self) -> usize {
        self.inner.allocated_bytes()
    }

    /// Returns total successful native allocations, including freed allocations.
    pub fn allocation_count(&self) -> usize {
        self.inner.allocation_count()
    }
}

// SAFETY: immutable native graphs retain neither Rust pointers nor mutable
// query contexts. Searches only read graph nodes and use exclusive Workspace.
#[expect(
    unsafe_code,
    reason = "immutable native graph ownership is transferable"
)]
unsafe impl Send for Graph {}
// SAFETY: published graphs are marked immutable and release node lock stripes;
// searches only read graph topology and mutate caller-exclusive scratch.
#[expect(
    unsafe_code,
    reason = "immutable native graph with external query scratch"
)]
unsafe impl Sync for Graph {}

// SAFETY: scratch owns its allocations; all native mutation requires &mut self.
#[expect(
    unsafe_code,
    reason = "native scratch ownership is exclusive and transferable"
)]
unsafe impl Send for Workspace {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_graph_roundtrip_and_search_exceed_partition_capacity() {
        let n = 65_537;
        let m = 8;
        let bound = build_bound(n, m).unwrap();
        let distance = |a: u32, b: u32| (f64::from(a) - f64::from(b)).powi(2);
        let graph = Graph::build(n, m, 64, 7, bound, &distance, &|| true).unwrap();
        assert!(graph.peak_bytes() <= bound);
        let bytes = graph
            .encode(
                graph.resident_bytes() + encoded_bound(n, m).unwrap(),
                &|| true,
            )
            .unwrap();
        let restored = Graph::decode(
            &bytes,
            n,
            m,
            decode_bound(n, m, bytes.len()).unwrap(),
            &|| true,
        )
        .unwrap();
        assert_eq!(
            restored
                .encode(
                    restored.resident_bytes() + encoded_bound(n, m).unwrap(),
                    &|| true
                )
                .unwrap(),
            bytes
        );
        let scratch_bound = workspace_bound(n, m).unwrap();
        let mut scratch = Workspace::new(n, m, scratch_bound).unwrap();
        for query in [0, n / 2, n - 1] {
            let mut hits = [Hit::default(); 1];
            let stats = restored
                .search(
                    64,
                    &|_, node| distance(query as u32, node),
                    &|| true,
                    &mut scratch,
                    &mut hits,
                )
                .unwrap();
            assert_eq!(hits[0].node as usize, query);
            assert_eq!(hits[0].distance, 0.0);
            assert!(stats.distances < n);
        }
        assert!(scratch.allocated_bytes() <= scratch_bound);
    }

    #[test]
    fn native_capacity_and_degree_limits_are_independent() {
        assert!(build_bound(65_537, 8).is_ok());
        assert_eq!(
            workspace_bound(1, MAX_CONNECTIVITY + 1),
            Err(Error::InvalidArgument)
        );
        if let Some(unsupported) = MAX_NODES.checked_add(1) {
            assert_eq!(build_bound(unsupported, 8), Err(Error::InvalidArgument));
        }
    }

    #[test]
    fn visited_slots_cover_word_boundaries_and_reset_between_queries() {
        for n in [63, 64, 65, 127, 128, 129, 4097] {
            let distance = |a: u32, b: u32| (f64::from(a) - f64::from(b)).powi(2);
            let graph = Graph::build(n, 4, 16, 17, build_bound(n, 4).unwrap(), &distance, &|| {
                true
            })
            .unwrap();
            let mut scratch = Workspace::new(n, 4, workspace_bound(n, 4).unwrap()).unwrap();
            let allocations = scratch.allocation_count();
            for query in [n - 1, 0, n / 2, n - 1] {
                let mut hits = [Hit::default(); 1];
                graph
                    .search(
                        n,
                        &|_, node| distance(query as u32, node),
                        &|| true,
                        &mut scratch,
                        &mut hits,
                    )
                    .unwrap();
                assert_eq!(hits[0].node as usize, query);
                assert_eq!(hits[0].distance, 0.0);
                assert_eq!(scratch.allocation_count(), allocations);
            }
        }
    }

    #[test]
    fn admission_bounds_cover_small_sparse_and_large_degree_allocations() {
        for (n, m) in [
            (0, 2),
            (1, 2),
            (9, 3),
            (128, 12),
            (1, 129),
            (16, 129),
            (1, 32768),
        ] {
            let bound = build_bound(n, m).unwrap();
            let entered_native = std::cell::Cell::new(false);
            assert!(matches!(
                Graph::build(n, m, m, 17, bound - 1, &|_, _| 0.0, &|| {
                    entered_native.set(true);
                    true
                }),
                Err(Error::LimitExceeded)
            ));
            assert!(!entered_native.get());
            let graph = Graph::build(
                n,
                m,
                m,
                123,
                bound,
                &|a, b| {
                    let difference = f64::from(a) - f64::from(b);
                    difference * difference
                },
                &|| true,
            )
            .unwrap();
            assert!(graph.peak_bytes() <= bound);
            assert!(graph.resident_bytes() <= graph.peak_bytes());
            let bound = workspace_bound(n, m).unwrap();
            let mut scratch = Workspace::new(n, m, bound).unwrap();
            assert!(scratch.allocated_bytes() <= bound);
            let allocations = scratch.allocation_count();
            let mut output = vec![Hit::default(); n];
            let stats = graph
                .search(
                    usize::MAX,
                    &|query, node| {
                        assert_eq!(query as usize, n);
                        assert!((node as usize) < n);
                        -f64::from(node)
                    },
                    &|| true,
                    &mut scratch,
                    &mut output,
                )
                .unwrap();
            assert_eq!(scratch.allocation_count(), allocations);
            assert_eq!(output.len(), n);
            assert_eq!(stats.distances, n);
            assert_eq!(stats.visits, 0);
            for (rank, hit) in output.iter().enumerate() {
                assert_eq!(hit.node as usize, n - rank - 1);
                assert_eq!(hit.distance, -f64::from(hit.node));
            }
        }
    }

    #[test]
    fn malformed_callbacks_cancellation_and_small_workspaces_fail_without_unwinding_rust() {
        let limit = build_bound(8, 2).unwrap();
        for distance in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                Graph::build(8, 2, 8, 0, limit, &|_, _| distance, &|| true),
                Err(Error::InvalidArgument)
            ));
        }
        assert!(matches!(
            Graph::build(8, 2, 8, 0, limit, &|_, _| 0.0, &|| false),
            Err(Error::Cancelled)
        ));
        let graph = Graph::build(8, 2, 8, 0, limit, &|_, _| 0.0, &|| true).unwrap();
        let mut scratch = Workspace::new(7, 2, workspace_bound(7, 2).unwrap()).unwrap();
        assert!(matches!(
            graph.search(
                8,
                &|_, _| 0.0,
                &|| true,
                &mut scratch,
                &mut [Hit::default()]
            ),
            Err(Error::InvalidArgument)
        ));
        assert!(matches!(Workspace::new(8, 2, 0), Err(Error::LimitExceeded)));
    }
}

#[cfg(test)]
mod quartet_tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    /// Batched callbacks preserve distance bits, request order and traversal work.
    #[test]
    fn quartets_match_scalar_traces_and_reuse() {
        for n in [17, 128, 374] {
            for dot in [false, true] {
                let rows: Vec<[f64; 8]> = (0..=n)
                    .map(|i| {
                        std::array::from_fn(|d| {
                            // Repeated rows exercise ordinal tie-breaking.
                            (((i / 2 + 1) * (d + 7) * 73) % 251) as f64 / 251.0
                        })
                    })
                    .collect();
                let distance = |a: u32, b: u32| {
                    let mut value = 0.0;
                    for (av, bv) in rows[a as usize].iter().zip(&rows[b as usize]) {
                        value += if dot {
                            *av * *bv
                        } else {
                            let delta = *av - *bv;
                            delta * delta
                        };
                    }
                    if dot { -value } else { value }
                };
                let graph = Graph::build(
                    n,
                    16,
                    64,
                    19,
                    build_bound(n, 16).unwrap(),
                    &distance,
                    &|| true,
                )
                .unwrap();
                let mut scratch = Workspace::new(n, 16, workspace_bound(n, 16).unwrap()).unwrap();
                for query in 0..n.min(32) as u32 {
                    for beam in [1, 4, 64.min(n), n] {
                        let scalar_trace = RefCell::new(Vec::new());
                        let batch_trace = RefCell::new(Vec::new());
                        let score = |node| distance(query, node);
                        let scalar = |a, b| {
                            scalar_trace.borrow_mut().push((a, b));
                            score(b)
                        };
                        let tail = |a, b| {
                            batch_trace.borrow_mut().push((a, b));
                            score(b)
                        };
                        let four = |a, nodes: &[u32], output: &mut [f64]| {
                            for (&b, value) in nodes.iter().zip(output) {
                                batch_trace.borrow_mut().push((a, b));
                                *value = score(b);
                            }
                        };
                        let mut expected = vec![Hit::default(); beam];
                        let mut actual = expected.clone();
                        let scalar_stats = graph
                            .search(64, &scalar, &|| true, &mut scratch, &mut expected)
                            .unwrap();
                        let batch_stats = graph
                            .search_batched(64, &tail, &four, &|| true, &mut scratch, &mut actual)
                            .unwrap();
                        assert_eq!(scalar_trace.into_inner(), batch_trace.into_inner());
                        assert_eq!(scalar_stats.distances, batch_stats.distances);
                        assert_eq!(scalar_stats.visits, batch_stats.visits);
                        for (a, b) in expected.iter().zip(actual) {
                            assert_eq!(a.node, b.node);
                            assert_eq!(a.distance.to_bits(), b.distance.to_bits());
                        }
                    }
                }
            }
        }
    }

    /// Native cancellation and invalid batched scores return through CXX safely.
    #[test]
    fn quartets_reject_invalid_scores_and_cancel_then_reuse() {
        let n = 374;
        let distance = |a: u32, b: u32| (f64::from(a) - f64::from(b)).powi(2);
        let graph = Graph::build(
            n,
            16,
            64,
            7,
            build_bound(n, 16).unwrap(),
            &distance,
            &|| true,
        )
        .unwrap();
        let mut scratch = Workspace::new(n, 16, workspace_bound(n, 16).unwrap()).unwrap();
        let mut output = [Hit::default(); 4];
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                graph.search_batched(
                    64,
                    &distance,
                    &|_, _, output| output.fill(invalid),
                    &|| true,
                    &mut scratch,
                    &mut output
                ),
                Err(Error::InvalidArgument)
            ));
        }
        // Safe callbacks may leave output lanes untouched; reject those scores.
        for written in [0, 1] {
            assert!(matches!(
                graph.search_batched(
                    64,
                    &distance,
                    &|a, nodes, output| {
                        for i in 0..written {
                            output[i] = distance(a, nodes[i]);
                        }
                    },
                    &|| true,
                    &mut scratch,
                    &mut output,
                ),
                Err(Error::InvalidArgument)
            ));
        }
        let calls = Cell::new(0);
        let four = |a, nodes: &[u32], output: &mut [f64]| {
            calls.set(calls.get() + 1);
            for (&b, value) in nodes.iter().zip(output) {
                *value = distance(a, b);
            }
        };
        assert!(matches!(
            graph.search_batched(
                64,
                &distance,
                &four,
                &|| calls.get() == 0,
                &mut scratch,
                &mut output
            ),
            Err(Error::Cancelled)
        ));
        graph
            .search_batched(64, &distance, &four, &|| true, &mut scratch, &mut output)
            .unwrap();
    }

    struct Rendezvous {
        target: usize,
        arrived: std::sync::Mutex<usize>,
        ready: std::sync::Condvar,
    }

    impl Rendezvous {
        fn new(target: usize) -> Self {
            Self {
                target,
                arrived: std::sync::Mutex::new(0),
                ready: std::sync::Condvar::new(),
            }
        }

        fn arrive(&self) -> bool {
            use std::time::{Duration, Instant};

            let mut count = self.arrived.lock().unwrap_or_else(|e| e.into_inner());
            *count += 1;
            if *count >= self.target {
                self.ready.notify_all();
                return true;
            }
            let deadline = Instant::now() + Duration::from_secs(5);
            while *count < self.target {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let (guard, timeout) = self
                    .ready
                    .wait_timeout(count, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                count = guard;
                if timeout.timed_out() && *count < self.target {
                    return false;
                }
            }
            true
        }
    }

    /// Concurrent readers must traverse upper layers without serializing on `entry_slot_`.
    #[test]
    fn concurrent_readers_search_built_restored_and_updated_graphs_without_lock_contention() {
        use std::sync::Arc;
        use std::thread;

        const THREADS: usize = 4;
        const M: usize = 4;
        const EF: usize = 32;
        const BEAM: usize = 8;
        const LIMIT: usize = 64 * 1024 * 1024;

        let n = 128;
        let distance = |a: u32, b: u32| (f64::from(a) - f64::from(b)).powi(2);

        let built = Graph::build(n, M, EF, 7, LIMIT, &distance, &|| true).unwrap();
        let encoded = built.encode(LIMIT, &|| true).unwrap();
        let max_level = u64::from_ne_bytes(encoded[24..32].try_into().unwrap());
        assert!(
            max_level >= 1,
            "fixture must exercise upper-layer traversal"
        );
        let restored = Graph::decode(&encoded, n, M, LIMIT, &|| true).unwrap();

        let insert_mapping: Vec<u32> = (0..(n + 4) as u32).collect();
        let inserted = Graph::decode(&encoded, n, M, LIMIT, &|| true)
            .unwrap()
            .insert(&insert_mapping, EF, 19, LIMIT, &distance, &|| true)
            .unwrap();

        let survivors: Vec<u32> = (0..n as u32).filter(|&i| i % 5 != 0).collect();
        let retained = Graph::decode(&encoded, n, M, LIMIT, &|| true)
            .unwrap()
            .retain(&survivors, EF, LIMIT, &distance, &|| true)
            .unwrap();

        for (label, graph, nodes) in [
            ("built", Arc::new(built), n),
            ("restored", Arc::new(restored), n),
            ("inserted", Arc::new(inserted), n + 4),
            ("retained", Arc::new(retained), survivors.len()),
        ] {
            let encoded_variant = graph.encode(LIMIT, &|| true).unwrap();
            let variant_max_level = u64::from_ne_bytes(encoded_variant[24..32].try_into().unwrap());
            assert!(
                variant_max_level >= 1,
                "{label} fixture must retain upper-layer traversal"
            );

            for batched in [false, true] {
                let mut ref_scratch =
                    Workspace::new(nodes, M, workspace_bound(nodes, M).unwrap()).unwrap();
                let queries: Vec<u32> = (0..THREADS)
                    .map(|idx| ((idx * 29 + 7) % nodes) as u32)
                    .collect();
                let expected: Vec<(Vec<Hit>, usize, usize)> = queries
                    .iter()
                    .map(|&query| {
                        let mut hits = vec![Hit::default(); BEAM];
                        let stats = graph
                            .search(
                                EF,
                                &|_, node| distance(query, node),
                                &|| true,
                                &mut ref_scratch,
                                &mut hits,
                            )
                            .unwrap();
                        (hits, stats.distances, stats.visits)
                    })
                    .collect();

                let rendezvous = Arc::new(Rendezvous::new(THREADS));
                thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(THREADS);
                    for (idx, &query) in queries.iter().enumerate() {
                        let graph = Arc::clone(&graph);
                        let rendezvous = Arc::clone(&rendezvous);
                        handles.push(scope.spawn(move || {
                            let mut scratch =
                                Workspace::new(nodes, M, workspace_bound(nodes, M).unwrap())
                                    .unwrap();
                            let calls = Cell::new(0_usize);
                            let entered = Cell::new(None);
                            let arrive_once = || {
                                if entered.get().is_none() {
                                    entered.set(Some(rendezvous.arrive()));
                                }
                            };
                            let scalar = |_, node| {
                                let step = calls.get();
                                calls.set(step + 1);
                                // Call 0 measures `entry_slot_` before upper-layer descent;
                                // call 1 runs inside `search_for_one_` where `entry_slot_`
                                // would be spin-locked if `is_immutable()` were false.
                                if step == 1 {
                                    arrive_once();
                                }
                                distance(query, node)
                            };
                            let four = |_, batch_nodes: &[u32], output: &mut [f64]| {
                                arrive_once();
                                for (&node, slot) in batch_nodes.iter().zip(output) {
                                    *slot = distance(query, node);
                                }
                            };
                            let mut hits = vec![Hit::default(); BEAM];
                            let stats = if batched {
                                graph
                                    .search_batched(
                                        EF,
                                        &scalar,
                                        &four,
                                        &|| true,
                                        &mut scratch,
                                        &mut hits,
                                    )
                                    .unwrap()
                            } else {
                                graph
                                    .search(EF, &scalar, &|| true, &mut scratch, &mut hits)
                                    .unwrap()
                            };
                            assert_eq!(
                                entered.get(),
                                Some(true),
                                "{label} (batched={batched}) thread {idx}: readers serialized on entry_slot_"
                            );
                            (hits, stats.distances, stats.visits)
                        }));
                    }
                    for (idx, handle) in handles.into_iter().enumerate() {
                        let (hits, distances, visits) = handle.join().expect("reader thread");
                        assert_eq!(hits, expected[idx].0, "{label} thread {idx} hits");
                        assert_eq!(distances, expected[idx].1, "{label} thread {idx} distances");
                        assert_eq!(visits, expected[idx].2, "{label} thread {idx} visits");
                    }
                });
            }
        }
    }
}
