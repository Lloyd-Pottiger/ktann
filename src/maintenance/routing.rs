//! Tree routing through stable and split-intermediate topology states.
//!
//! Routing descends one tree of a Logical Index from its stable root
//! Partition Key 1 to the Leaf Partition nearest to a preprocessed routing
//! vector. The expose-then-drain split protocol (ADR 0014) keeps every
//! committed state routable: each `ReceivingSplit` target participates through
//! its own incoming reference, and a `DrainingSplit` source is covered by the
//! exact union of its body and its two persisted targets. The write path routes
//! a whole batch at once: one grouped descent per Tree Key shares the root
//! Header read (skipping `TreeManifest` on steady-state trees) and every
//! visited internal partition's reads across all of the batch's records, and
//! one level's Child Entry bodies are scanned in batched lockstep rounds rather
//! than one serialized page stream per body.
//!
//! # Contract
//!
//! - **Empty-root growth.** A foreground write route lazily installs the
//!   tree's Tree Manifest and initial leaf root through
//!   [`tree_manifest::create_tree`]; concurrent first inserts race through the
//!   unique directory insertion, and the loser retries and observes the
//!   winner's tree. Reads never create a tree and route an absent tree to
//!   `None`.
//! - **Header-only write validation.** The write route update-protects only
//!   the chosen leaf's structural Header. Every transition that stops a leaf
//!   accepting writes or retires it rewrites or clears that Header, and the
//!   leaf's `LeafCenter` never changes while it lives. An ancestor split or
//!   merge may move the leaf's incoming Child Entry to another parent without
//!   touching the leaf (ADR 0007), but the leaf stays reachable, so such a move
//!   neither invalidates nor aborts the write. A conflicting commit retries and
//!   reroutes from a fresh snapshot, which is deterministic because descent is
//!   a pure function of the snapshot and the canonical tie-breakers.
//! - **Split states.** A write-accepting leaf is `Ready` or `ReceivingSplit`.
//!   A `DrainingSplit` leaf accepts no writes: the route redirects to the
//!   nearer of the two persisted transient target centroids with the Partition
//!   Key tie-break, and validates ONLY the target's update-protected Header
//!   (`ReceivingSplit { source }`), never locking the draining source Header
//!   (preserving ADR 0014 conflict isolation against `relocate_split_raw_leaf_entries`).
//!   A `DrainingSplit` internal partition is descended through the union of
//!   its own remaining Child Entries and both targets', whose exact ownership
//!   is disjoint and complete. An internal `ReceivingSplit` partition is
//!   never descended alone: its source still owns the unmigrated children,
//!   so routing resolves the split family through the target's persisted
//!   source reference.
//! - **Merge state.** A `Merging` partition never accepts a write descent:
//!   the route reselects a current same-level `Ready` target via bounded
//!   `O(log N)` cached/HNSW top-`K` descent with a stop-on-first-`Ready` peer
//!   fallback — the merge drain's own target rule (ADR 0008) — and redirects a
//!   leaf descent or re-descends an internal hop there, so no insert enters the
//!   source and an upsert whose Record Location names the source relocates
//!   atomically. When no `Ready` candidate exists the grouped write descent
//!   reports it, and the operation retries under its bounded policy before
//!   surfacing `ContentionExhausted`. Search traversal
//!   instead visits the `Merging` source as an ordinary body (ADR 0006).
//! - **Bounded depth and work.** The root Header's level bounds the descent:
//!   every hop must descend exactly one level and a leaf is exactly level 1
//!   (ADR 0006), so hop count is bounded by the persisted root level and a
//!   level that fails to decrement — including any cycle — is Corruption.
//!   Each internal body scanned contributes its exact Header count of Child
//!   Entries in bounded pages; a count mismatch is Corruption. A merge
//!   reroute hop runs bounded `O(log N)` top-`K` descent reading `Header`s only
//!   for the top-`K` peers, falling back to a bounded stop-on-first-`Ready`
//!   peer scan only when every top-`K` candidate is non-`Ready` (ADR 0008).
//! - **Fail closed.** A missing Header or transient centroid, a wrong-kind
//!   value, a level mismatch, an incomplete split family, or a malformed
//!   centroid is Corruption; malformed caller vectors are InvalidArgument.
//!   Under ADR 0019, HNSW-routed internal bodies validate unique parent
//!   ownership only for selected children; tree-wide unique parent/child
//!   ownership is audited offline by `Index::verify`.

use crate::search::rabitq::{CentroidQuery, LeafCenter};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::runtime::routing_graph::RoutingExecution;
use crate::search::cache::graph::{BatchMemory, GraphBatch, QueryWorkspace};
use crate::search::cache::{BodyRequest, PartitionCache, visit_internal_bodies};
use crate::search::numeric::{VectorKernel, compare_finite};
#[cfg(any(test, feature = "test-support"))]
use crate::storage::ReadLogicalTxn;
#[cfg(any(test, feature = "test-support"))]
use crate::storage::backend::ReadOps;
use crate::storage::backend::{ScanLimits, WriteTxn};
use crate::storage::keys::{LogicalKey, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::topology::TargetUse;
use crate::storage::values::{
    GRAPH_MIN_NODES, IndexManifest, PartitionHeader, PartitionState, PartitionTransition,
    PersistentValue, expect_leaf_center, expect_stored_header,
};
use crate::storage::{LogicalReader, WriteLogicalTxn, topology, tree_manifest};

/// The number of Child Entry candidates scanned per page during descent.
const CHILD_SCAN_PAGE: usize = 256;

/// Bounded per-vector top-`K` candidate width for O(log N) merge target
/// selection (ADR 0008).
pub(crate) const MERGE_TARGET_TOP_K: usize = 16;

/// Intermediate-level beam width used by O(log N) merge target descent before
/// reaching `target_level + 1`.
const MERGE_INTERMEDIATE_BEAM: usize = 4;

/// Maximum `Header` keys requested per batch during merge target selection.
const MERGE_HEADER_BATCH_LIMIT: usize = 128;

/// One selected same-level `Ready` merge target (ADR 0008).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MergeTarget {
    pub(crate) partition: PartitionKey,
    pub(crate) header: PartitionHeader,
    pub(crate) distance: f64,
}

/// The stable-topology route of one routing vector through one tree.
///
/// A Route is the observed descent outcome: the Leaf Partition the vector
/// routes to and, for a `DrainingSplit` redirect, the draining source the
/// target's Header must still name.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Route {
    leaf: PartitionKey,
    /// The draining source of a redirect into its `ReceivingSplit` target.
    ///
    /// Validation checks the target's inline `ReceivingSplit { source }` and
    /// never locks `Header(source)`, which would conflict with
    /// `relocate_split_raw_leaf_entries`. `finalize_split` cannot retire the
    /// source or promote the target without writing `Header(target)`, so the
    /// protected target Header keeps the redirect serializable (ADR 0014).
    drain_source: Option<PartitionKey>,
}

impl Route {
    /// Returns the Leaf Partition the vector routes to.
    #[must_use]
    pub const fn leaf(self) -> PartitionKey {
        self.leaf
    }
}

/// Routes one caller vector through one tree on a read snapshot.
///
/// Returns `None` when the Tree Key has no tree yet; reads never create one.
/// The vector is validated and preprocessed (metric normalization and the
/// persisted rotation) exactly as the write path preprocesses it. This low-level
/// entrypoint uses exact routing with a beam of one; Runtime writes may use a
/// wider beam and adaptive local HNSW. A descent rerouted by a
/// `Merging` partition fails with `ContentionExhausted` when no `Ready`
/// same-level target exists — the single-vector shape has no retry layer,
/// unlike the grouped write path.
#[cfg(any(test, feature = "test-support"))]
pub async fn route_leaf<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    vector: &[f32],
) -> Result<Option<Route>> {
    let manifest = txn.require_manifest()?;
    let kernel = manifest.vector_kernel()?;
    let routing = kernel.preprocess(vector)?;
    let Some(tree) = tree_manifest::read_tree_manifest(txn, tree_key).await? else {
        return Ok(None);
    };
    Ok(Some(
        descend_one(txn, manifest, kernel, tree_key, tree.root(), &routing, 1).await?,
    ))
}

/// Routes one caller vector through one tree for a foreground write.
///
/// The tree is created lazily when absent (empty-root growth). The returned
/// Route is validated for the mutation: the leaf Header is update-protected,
/// so a concurrent transition of the leaf makes the commit fail with a
/// retryable conflict and the whole attempt reroutes from a fresh snapshot. A
/// descent rerouted by a `Merging` partition fails with `ContentionExhausted`
/// when no `Ready` same-level target exists — the single-vector shape has no
/// retry layer, unlike the grouped write path.
#[cfg(any(test, feature = "test-support"))]
pub async fn route_leaf_for_write<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    vector: &[f32],
) -> Result<Route> {
    route_leaf_for_write_with_beam(txn, tree_key, vector, 1).await
}

/// Routes one caller vector with an explicit write beam.
///
/// A beam wider than one explores several child paths at every internal level
/// and chooses the nearest terminal leaf among those paths. The vector is
/// still assigned to one leaf, and the same leaf Header validation as
/// [`route_leaf_for_write`] applies.
#[cfg(any(test, feature = "test-support"))]
pub async fn route_leaf_for_write_with_beam<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    vector: &[f32],
    write_beam_size: u32,
) -> Result<Route> {
    if write_beam_size == 0 {
        return Err(Error::invalid_argument());
    }
    let manifest = txn.require_manifest()?;
    let kernel = manifest.vector_kernel()?;
    let routing = kernel.preprocess(vector)?;
    let root = ensure_tree(txn, tree_key, &routing, PartitionKey::INITIAL_ROOT).await?;
    let route = descend_one(
        txn,
        manifest,
        kernel,
        tree_key,
        root,
        &routing,
        write_beam_size,
    )
    .await?;
    validate_routes_for_write(txn, manifest, tree_key, std::slice::from_ref(&route)).await?;
    Ok(route)
}

/// The outcome of a grouped write descent.
pub(crate) enum GroupedDescent {
    /// Every vector routed to a write-accepting leaf, in input order.
    Routed(Vec<Route>),
    /// A `Merging` partition blocked the descent and no `Ready` same-level
    /// target exists; the operation retries under its bounded policy and
    /// surfaces `ContentionExhausted` on exhaustion (ADR 0008).
    NoReadyMergeTarget,
}

/// Descends one batch of preprocessed routing vectors through one tree for a
/// foreground write without issuing the post-descent validation round trip yet.
///
/// The caller collects validation keys via [`collect_write_validation_keys`]
/// alongside membership prefetch keys into one combined `warm_for_update` RTT,
/// then validates every group via [`validate_routes_for_write`] from
/// `txn.read_cache` with zero additional backend round trips.
///
/// Every routing vector must be the exact output of
/// [`VectorKernel::preprocess`] under `kernel` for the bound Logical Index.
/// This is the foreground pre-mutation phase: internal bodies must still be
/// committed snapshot data. Only lazy creation of a new leaf root may have
/// staged writes. Never use this entry point after staging internal changes.
#[expect(
    clippy::too_many_arguments,
    reason = "grouped write descent binds transaction, tree, kernel, routing batch, beam, root hint, cache, and graph control"
)]
pub(crate) async fn descend_leaves_for_write_preprocessed<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    kernel: &VectorKernel,
    routings: &[&[f32]],
    write_beam_size: u32,
    root_hint: PartitionKey,
    cache: &PartitionCache,
    control: Option<&RoutingExecution<'_>>,
) -> Result<(PartitionKey, GroupedDescent)> {
    let manifest = txn.require_manifest()?;
    if write_beam_size == 0 {
        return Err(Error::invalid_argument());
    }
    if routings
        .iter()
        .any(|routing| routing.len() != manifest.config().dimension())
    {
        return Err(Error::invalid_argument());
    }
    if routings.is_empty() {
        return Ok((root_hint, GroupedDescent::Routed(Vec::new())));
    }
    let root = ensure_tree(txn, tree_key, routings[0], root_hint).await?;
    let descent = descend_grouped_with_beam(
        txn,
        manifest,
        kernel,
        tree_key,
        root,
        routings,
        write_beam_size,
        Some(cache),
        control,
    )
    .await?;
    Ok((root, descent))
}

/// Returns the authoritative root of `tree_key`'s tree, lazily installing the
/// tree when the first foreground write discovers its absence.
///
/// Steady-state trees read only `Header(root_hint)` (skipping `TreeManifest`
/// completely because `header.is_root() == (partition == TreeManifest.root)`
/// in every committed snapshot). On a stale hint (`Header(root_hint)` absent
/// or now non-root after a root split), reads `TreeManifest` to discover the
/// current root; if `TreeManifest` is also absent, installs the tree via
/// [`tree_manifest::create_tree`] with initial root `PartitionKey::INITIAL_ROOT`
/// centered on `first`.
async fn ensure_tree<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    first: &[f32],
    root_hint: PartitionKey,
) -> Result<PartitionKey> {
    let index = txn.require_manifest()?.logical_index_id();
    // One batch reads the hinted root's complete view; the descent then reuses
    // it from the transaction-local cache.
    let hinted = topology::read_header_opt(txn, index, tree_key, root_hint).await?;
    if let Some(header) = hinted
        && header.is_root()
    {
        return Ok(root_hint);
    }
    if let Some(tree) = tree_manifest::read_tree_manifest_with(txn, index, tree_key).await? {
        return Ok(tree.root());
    }
    // `TreeManifest` is absent in this snapshot, so any existing partition
    // under this Tree Key contradicts atomic tree creation.
    if hinted.is_some() {
        return Err(Error::new(ErrorKind::Corruption));
    }
    match tree_manifest::create_tree(txn, tree_key, first).await? {
        tree_manifest::TreeCreation::Created => Ok(PartitionKey::INITIAL_ROOT),
        tree_manifest::TreeCreation::AlreadyExists => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Validates one visited partition's level progression.
///
/// Every hop must descend exactly one level, so a level that fails to
/// decrement — including any cycle — is Corruption.
fn check_level(header: &PartitionHeader, expected_level: Option<u32>) -> Result<()> {
    if let Some(expected) = expected_level
        && header.level() != expected
    {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok(())
}

/// Validates that the root partition carries a legal root state (`Ready` only)
/// and that non-root partitions are not marked as roots.
fn check_root_state(
    root: PartitionKey,
    partition: PartitionKey,
    header: PartitionHeader,
) -> Result<()> {
    if partition == root {
        if !header.is_root() || header.transition() != PartitionTransition::Ready {
            return Err(Error::new(ErrorKind::Corruption));
        }
    } else if header.is_root() {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok(())
}

/// Descends from `root` to the write-accepting leaf nearest to `routing`.
///
/// Adapts one exact low-level route to the shared grouped descent. Runtime
/// writes supply cache and control directly to that same engine.
#[cfg(any(test, feature = "test-support"))]
async fn descend_one<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    root: PartitionKey,
    routing: &[f32],
    write_beam_size: u32,
) -> Result<Route> {
    match descend_grouped_with_beam(
        reader,
        manifest,
        kernel,
        tree_key,
        root,
        &[routing],
        write_beam_size,
        None,
        None,
    )
    .await?
    {
        GroupedDescent::Routed(routes) => routes
            .into_iter()
            .next()
            .ok_or_else(|| Error::new(ErrorKind::Corruption)),
        GroupedDescent::NoReadyMergeTarget => Err(Error::new(ErrorKind::ContentionExhausted)),
    }
}

/// One member of a write beam currently waiting at one partition.
///
/// `distance` is the distance of the edge that reached this partition. It is
/// used only to choose between the final candidate leaves; every intermediate
/// level replaces it with the distance of the newly selected Child Entry.
#[derive(Clone, Copy)]
struct PendingBeamMember {
    member: usize,
    distance: f64,
}

/// Descends from `root` with the whole group, reading each visited partition
/// once, retaining several candidate paths per vector, and returning one Route
/// per input vector in input order. [`resolve_hop`] owns the fail-closed level
/// and state contract. A descent blocked by a `Merging` partition with no `Ready`
/// same-level target reports [`GroupedDescent::NoReadyMergeTarget`] instead of
/// routes.
///
/// The grouped shape is important for imports: all vectors that currently
/// share a partition scan its Child Entry bodies once, while each vector keeps
/// its own top-N candidates. A vector still receives exactly one final Route;
/// the beam changes which leaves are eligible for that choice, not the
/// foreground membership invariant.
#[expect(
    clippy::too_many_arguments,
    reason = "snapshot routing inputs and an optional shared cache"
)]
async fn descend_grouped_with_beam<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    root: PartitionKey,
    routings: &[&[f32]],
    write_beam_size: u32,
    cache: Option<&PartitionCache>,
    control: Option<&RoutingExecution<'_>>,
) -> Result<GroupedDescent> {
    let mut routes: Vec<Option<(f64, Route)>> = vec![None; routings.len()];
    let mut pending: BTreeMap<PartitionKey, Vec<PendingBeamMember>> = BTreeMap::from([(
        root,
        (0..routings.len())
            .map(|member| PendingBeamMember {
                member,
                distance: 0.0,
            })
            .collect(),
    )]);
    let mut expected_level: Option<u32> = None;
    // Track the owner of every child reference observed across multi-body waves
    // (all scanned children on exact bodies and HNSW-selected children on
    // graph-routed bodies; unselected sibling ownership is audited offline by
    // `Index::verify`, ADR 0019). `PartitionKey::ROOT` and direct self-loops
    // are always rejected inline, so single-body waves leave this map empty
    // with zero heap allocation or inserts.
    let mut incoming_owners: HashMap<PartitionKey, PartitionKey> = HashMap::new();
    let mut write_workspace = QueryWorkspace::default();

    while !pending.is_empty() {
        // Process one level as a wave. Descent is inductively level-uniform:
        // `pending` starts at `(root, None)` and `Hop::Children` enforces that
        // every internal hop in a wave descends to the same `next_level`.
        let wave = std::mem::take(&mut pending);
        let WaveResolution::Resolved {
            bodies,
            child_level,
            mut nearest,
        } = resolve_wave_hops(
            reader,
            manifest,
            kernel,
            tree_key,
            root,
            expected_level,
            wave,
            routings,
            write_beam_size,
            cache,
            control,
            &mut routes,
        )
        .await?
        else {
            return Ok(GroupedDescent::NoReadyMergeTarget);
        };

        // The wave's hops are resolved; now every collected Child Entry body
        // is scanned in batched lockstep rounds, feeding the shared per-vector
        // beams and the dual-ownership check.
        if !bodies.is_empty() {
            let (bodies, body_members) = bodies.finish();
            let nearest = nearest
                .as_mut()
                .ok_or_else(|| Error::new(ErrorKind::Backend))?;
            score_wave_bodies(
                reader,
                manifest,
                kernel,
                tree_key,
                root,
                &bodies,
                &body_members,
                routings,
                None,
                cache,
                control,
                &mut write_workspace,
                &mut incoming_owners,
                nearest,
            )
            .await?;
        }

        // Child candidates from this wave become the next wave only after the
        // global per-vector beam has been selected.
        if let Some(next_level) = child_level {
            let nearest = nearest.ok_or_else(|| Error::new(ErrorKind::Backend))?;
            for (member, slot) in nearest.into_iter().enumerate() {
                for (distance, child) in slot.into_best() {
                    pending
                        .entry(child)
                        .or_default()
                        .push(PendingBeamMember { member, distance });
                }
            }
            expected_level = Some(next_level);
        }
    }

    Ok(GroupedDescent::Routed(
        routes
            .into_iter()
            .map(|route| {
                route
                    .map(|(_, route)| route)
                    .ok_or_else(|| Error::new(ErrorKind::Corruption))
            })
            .collect::<Result<Vec<_>>>()?,
    ))
}

/// Outcome of resolving all hops at one level wave.
enum WaveResolution {
    /// Every hop in the wave resolved into terminal routes or internal bodies
    /// to score before descending to `child_level`.
    Resolved {
        bodies: WaveBodies,
        child_level: Option<u32>,
        nearest: Option<Vec<NearestChildren>>,
    },
    /// A `Merging` partition had no legal same-level `Ready` target.
    NoReadyMergeTarget,
}

/// Upper-level (`level >= 2`) beam ceiling for foreground write descent.
/// Keeps boundary branching bounded when `write_beam_size` is raised.
const MAX_WRITE_UPPER_BEAM: u32 = 2;

/// Returns the level-scaled beam width for foreground write descent.
/// Level 1 keeps `write_beam_size` (at least 1); higher levels halve per level
/// and cap at [`MAX_WRITE_UPPER_BEAM`].
pub(crate) const fn write_beam_width(write_beam_size: u32, level: u32) -> u32 {
    if level <= 1 {
        return if write_beam_size == 0 {
            1
        } else {
            write_beam_size
        };
    }
    let shifted = match write_beam_size.checked_shr(level - 1) {
        Some(v) => v,
        None => 0,
    };
    if shifted == 0 {
        1
    } else if shifted > MAX_WRITE_UPPER_BEAM {
        MAX_WRITE_UPPER_BEAM
    } else {
        shifted
    }
}

/// Resolves every partition in one level `wave`, batch-reading its plain
/// `Header`s, recording terminal leaf / drain-redirect routes, handling
/// `Merging` reroutes, and collecting internal child bodies for batched scoring.
#[expect(
    clippy::too_many_arguments,
    reason = "wave hop resolution threads snapshot reader, manifest, kernel, tree, wave state, beam config, cache/control, and route sink"
)]
async fn resolve_wave_hops<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    root: PartitionKey,
    expected_level: Option<u32>,
    mut wave: BTreeMap<PartitionKey, Vec<PendingBeamMember>>,
    routings: &[&[f32]],
    write_beam_size: u32,
    cache: Option<&PartitionCache>,
    control: Option<&RoutingExecution<'_>>,
    routes: &mut [Option<(f64, Route)>],
) -> Result<WaveResolution> {
    let mut nearest = None;
    let mut child_level = None;
    let mut bodies = WaveBodies::default();
    // Read the complete current wave plain (`Snapshot`) before doing any
    // routing work. Keeping all descent authority reads unprotected avoids
    // conflicting on unchosen beam siblings and on `DrainingSplit` / `Merging`
    // sources before redirect; only the final chosen targets' structural
    // `Header`s are protected later by write-route validation.
    let partitions: Vec<PartitionKey> = wave.keys().copied().collect();
    let mut headers: HashMap<PartitionKey, PartitionHeader> =
        read_routing_header_batch(reader, manifest.logical_index_id(), tree_key, &partitions)
            .await?
            .into_iter()
            .zip(&partitions)
            .map(|(header, partition)| (*partition, header))
            .collect();
    while let Some((partition, members)) = wave.pop_first() {
        // A partition re-added by a sideways or merge hop during this wave
        // was not in its batch and is read on demand.
        let header = match headers.remove(&partition) {
            Some(header) => header,
            None => {
                read_routing_header(reader, manifest.logical_index_id(), tree_key, partition)
                    .await?
            }
        };
        match resolve_hop(
            reader,
            manifest,
            tree_key,
            root,
            partition,
            expected_level,
            header,
        )
        .await?
        {
            Hop::Leaf => {
                for member in members {
                    consider_write_route(
                        routes,
                        member.member,
                        member.distance,
                        Route {
                            leaf: partition,
                            drain_source: None,
                        },
                    );
                }
            }
            Hop::DrainRedirect {
                source,
                left,
                right,
            } => {
                for member in members {
                    let (distance, target) =
                        nearer_redirect_target(kernel, routings[member.member], &left, &right)?;
                    consider_write_route(
                        routes,
                        member.member,
                        distance,
                        Route {
                            leaf: target.partition,
                            drain_source: Some(source),
                        },
                    );
                }
            }
            Hop::Children {
                bodies: hop_bodies,
                next_level,
            } => {
                if child_level.is_some_and(|level| level != next_level) {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                child_level = Some(next_level);
                nearest.get_or_insert_with(|| {
                    vec![
                        NearestChildren::new(
                            usize::try_from(write_beam_width(write_beam_size, next_level))
                                .unwrap_or(usize::MAX),
                        );
                        routings.len()
                    ]
                });
                bodies.push(
                    members.into_iter().map(|member| member.member).collect(),
                    hop_bodies,
                );
                debug_assert!(
                    expected_level.is_none_or(|level| level > next_level),
                    "child level must descend"
                );
            }
            Hop::MergeReroute { level } => {
                let member_routings: Vec<&[f32]> = members
                    .iter()
                    .map(|member| routings[member.member])
                    .collect();
                let Some(targets) = select_merge_targets(
                    reader,
                    manifest,
                    kernel,
                    tree_key,
                    level,
                    partition,
                    &member_routings,
                    TargetUse::Write,
                    cache,
                    control,
                )
                .await?
                else {
                    return Ok(WaveResolution::NoReadyMergeTarget);
                };
                for (member, target) in members.into_iter().zip(targets) {
                    if level == 1 {
                        consider_write_route(
                            routes,
                            member.member,
                            target.distance,
                            Route {
                                leaf: target.partition,
                                drain_source: None,
                            },
                        );
                    } else {
                        debug_assert_eq!(expected_level, Some(level));
                        headers.entry(target.partition).or_insert(target.header);
                        wave.entry(target.partition)
                            .or_default()
                            .push(PendingBeamMember {
                                member: member.member,
                                distance: target.distance,
                            });
                    }
                }
            }
        }
    }
    Ok(WaveResolution::Resolved {
        bodies,
        child_level,
        nearest,
    })
}

/// Keeps the best terminal leaf for one member of a write beam.
fn consider_write_route(
    routes: &mut [Option<(f64, Route)>],
    member: usize,
    distance: f64,
    route: Route,
) {
    let replace = routes[member].is_none_or(|(best_distance, best_route)| {
        beats(distance, route.leaf(), (best_distance, best_route.leaf()))
    });
    if replace {
        routes[member] = Some((distance, route));
    }
}

/// The nearest `beam` Child Entries for one vector during grouped descent.
#[derive(Clone)]
struct NearestChildren {
    beam: usize,
    best: std::collections::BinaryHeap<WriteChildCandidate>,
}

impl NearestChildren {
    fn new(beam: usize) -> Self {
        Self {
            beam,
            best: std::collections::BinaryHeap::with_capacity(beam.min(8)),
        }
    }

    fn consider(&mut self, distance: f64, child: PartitionKey) {
        let candidate = WriteChildCandidate { distance, child };
        if self.best.len() < self.beam {
            self.best.push(candidate);
        } else if let Some(mut worst) = self.best.peek_mut()
            && candidate < *worst
        {
            *worst = candidate;
        }
    }

    fn into_best(self) -> impl Iterator<Item = (f64, PartitionKey)> {
        self.best
            .into_sorted_vec()
            .into_iter()
            .map(|candidate| (candidate.distance, candidate.child))
    }
}

/// One candidate retained by the bounded write beam. The heap's greatest
/// element is the worst candidate, so a better candidate can replace it in
/// logarithmic time without shifting a sorted vector on every scan.
#[derive(Clone, Copy, Debug)]
struct WriteChildCandidate {
    distance: f64,
    child: PartitionKey,
}

impl Ord for WriteChildCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        compare_finite(self.distance, other.distance).then_with(|| self.child.cmp(&other.child))
    }
}

impl PartialOrd for WriteChildCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for WriteChildCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for WriteChildCandidate {}

/// One resolved descent hop: the split-aware state machine's whole per-hop
/// decision for one visited partition in the shared descent.
enum Hop {
    /// A write-accepting leaf — `Ready` or `ReceivingSplit` — ends the descent
    /// here.
    Leaf,
    /// A draining leaf accepts no writes: each vector redirects to its nearer
    /// persisted target, validated via the target's `ReceivingSplit { source }`
    /// Header transition. Both targets' Headers and transient Centroids were
    /// read in one batch.
    DrainRedirect {
        /// The draining source named in both targets' `ReceivingSplit { source }`.
        source: PartitionKey,
        /// The left target's validated authority values.
        left: DrainTarget,
        /// The right target's validated authority values.
        right: DrainTarget,
    },
    /// Descend one level across the exact Child Entry union of these
    /// candidate bodies: the partition itself for stable descent, or its whole
    /// draining split family, source first.
    Children {
        /// The bodies whose Child Entry union covers this hop.
        bodies: Vec<(PartitionKey, PartitionHeader)>,
        /// The level every child of this hop must sit at.
        next_level: u32,
    },
    /// A `Merging` partition, or an internal hop with no Child Entry, is never
    /// descended into for writes: each vector reselects a current same-level
    /// merge target via bounded O(log N) descent (ADR 0008) and redirects
    /// (leaf) or re-descends (internal) there.
    MergeReroute {
        /// The level the rerouted partition and its peers sit at.
        level: u32,
    },
}

/// One draining leaf's redirect target with its immutable `LeafCenter`.
struct DrainTarget {
    partition: PartitionKey,
    center: LeafCenter,
}

/// Resolves one split-aware hop from an authoritative Header already read by
/// the caller. This state-machine body serves both the single-vector read
/// descent and the grouped write descent; batching changes only how the
/// snapshot Header arrives.
/// Split-family resolution stays within one level: a `ReceivingSplit`
/// internal partition hops sideways to its source's family at most once,
/// because targets cannot themselves split until their source drains.
async fn resolve_hop<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    root: PartitionKey,
    partition: PartitionKey,
    expected_level: Option<u32>,
    header: PartitionHeader,
) -> Result<Hop> {
    let state = header.transition();
    check_level(&header, expected_level)?;
    check_root_state(root, partition, header)?;
    // A write-accepting leaf — Ready or ReceivingSplit — is the descent's end.
    if header.level() == 1 && header.state().accepts_writes() {
        return Ok(Hop::Leaf);
    }
    let bodies = match state {
        PartitionTransition::Ready => vec![(partition, header)],
        PartitionTransition::ReceivingSplit { source } => {
            resolve_receiving_split_family(reader, manifest, tree_key, source, header.level())
                .await?
        }
        PartitionTransition::DrainingSplit { left, right } => {
            if header.level() == 1 {
                return drain_redirect(reader, manifest, tree_key, partition, left, right).await;
            }
            // The exact union of the source body and both targets covers the
            // source's original children.
            split_family_bodies(
                reader,
                manifest,
                tree_key,
                partition,
                header,
                [left, right],
                header.level(),
            )
            .await?
        }
        PartitionTransition::Merging => {
            // A Merging partition accepts no write descent: its entries are
            // leaving for reselected Ready targets via bounded O(log N)
            // top-K descent (ADR 0008).
            return Ok(Hop::MergeReroute {
                level: header.level(),
            });
        }
    };
    // Internal counts are exact, so empty bodies prove the hop has no child
    // to descend into: a non-root internal partition whose last child merged
    // away stays `Ready` and empty until its own merge retires it. Such a hop
    // reroutes like `Merging` to a peer holding children. The root
    // always keeps a child, because a merge start protects a `Ready` witness.
    if bodies.iter().all(|(_, body)| body.entry_count() == 0) {
        if partition == root {
            return Err(Error::new(ErrorKind::Corruption));
        }
        return Ok(Hop::MergeReroute {
            level: header.level(),
        });
    }
    Ok(Hop::Children {
        bodies,
        next_level: header.level() - 1,
    })
}

/// Resolves one draining leaf's redirect, reading both targets' immutable
/// `LeafCenter`s and Headers in one batched call and validating the complete
/// split family.
async fn drain_redirect<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    left: PartitionKey,
    right: PartitionKey,
) -> Result<Hop> {
    let index = manifest.logical_index_id();
    let mut values = reader
        .batch_get(vec![
            LogicalKey::LeafCenter {
                index,
                tree_key: tree_key.clone(),
                partition: left,
            },
            LogicalKey::LeafCenter {
                index,
                tree_key: tree_key.clone(),
                partition: right,
            },
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: left,
            },
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition: right,
            },
        ])
        .await?
        .into_iter();
    let (Some(left_center), Some(right_center), Some(left_header), Some(right_header)) =
        (values.next(), values.next(), values.next(), values.next())
    else {
        // The typed batch read returns exactly one value per input key.
        return Err(Error::new(ErrorKind::Backend));
    };
    let read_target = |partition, center, header| -> Result<DrainTarget> {
        let center = expect_leaf_center(center)?
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?
            .into_center();
        // Only the structure is checked, so the `Header` alone suffices.
        let header =
            expect_stored_header(header)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        if header.level() != 1
            || !matches!(
                header.transition(),
                PartitionTransition::ReceivingSplit { source: actual } if actual == source
            )
        {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(DrainTarget { partition, center })
    };
    Ok(Hop::DrainRedirect {
        source,
        left: read_target(left, left_center, left_header)?,
        right: read_target(right, right_center, right_header)?,
    })
}

/// Chooses the nearer of one draining leaf's two persisted targets, returning
/// its routing distance with the target.
///
/// The targets' immutable `LeafCenter`s are the quantized routing models
/// learned at exposure; exact movement, not centroid freshness, preserves
/// membership (ADR 0014).
fn nearer_redirect_target<'a>(
    kernel: &VectorKernel,
    routing: &[f32],
    left: &'a DrainTarget,
    right: &'a DrainTarget,
) -> Result<(f64, &'a DrainTarget)> {
    let dim = kernel.dimension();
    if routing.len() != dim || left.center.dimension() != dim || right.center.dimension() != dim {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let query = CentroidQuery::new(routing)?;
    let left_distance = kernel.placement_distance_code(&query, left.center.code_ref());
    let right_distance = kernel.placement_distance_code(&query, right.center.code_ref());
    Ok(
        if nearer_of_two(
            left.partition,
            left_distance,
            right.partition,
            right_distance,
        ) == left.partition
        {
            (left_distance, left)
        } else {
            (right_distance, right)
        },
    )
}

/// Validates and lists one draining split family's bodies: the source first,
/// then its two targets, each proven at the family's level with its expected
/// state. Both target Headers are read in one batch.
async fn split_family_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    source_header: PartitionHeader,
    targets: [PartitionKey; 2],
    level: u32,
) -> Result<Vec<(PartitionKey, PartitionHeader)>> {
    if source_header.level() != level || source_header.state() != PartitionState::DrainingSplit {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let index = manifest.logical_index_id();
    let headers = topology::read_headers(reader, index, tree_key, &targets).await?;
    let mut bodies = Vec::with_capacity(3);
    bodies.push((source, source_header));
    for (target, header) in targets.into_iter().zip(headers) {
        let header = header.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        if header.level() != level
            || !matches!(
                header.transition(),
                PartitionTransition::ReceivingSplit { source: actual } if actual == source
            )
        {
            return Err(Error::new(ErrorKind::Corruption));
        }
        bodies.push((target, header));
    }
    Ok(bodies)
}

/// Whether `(distance, child)` displaces the current best under the canonical
/// routing order: nearer distance wins and ties resolve to the smaller
/// Partition Key. IEEE equality makes -0.0 and +0.0 a distance tie, so the
/// Partition Key decides; the comparison is total because every distance is
/// validated finite.
fn beats(distance: f64, child: PartitionKey, best: (f64, PartitionKey)) -> bool {
    distance < best.0 || (distance == best.0 && child < best.1)
}

/// The canonical two-target split decision shared by drain placement and
/// descent redirect: the nearer routing distance wins and ties resolve to the
/// smaller Partition Key, which is stable across workers because
/// `split_or_expose` assigns the smaller reserved key to the left target.
pub(crate) fn nearer_of_two(
    left: PartitionKey,
    left_distance: f64,
    right: PartitionKey,
    right_distance: f64,
) -> PartitionKey {
    if beats(right_distance, right, (left_distance, left)) {
        right
    } else {
        left
    }
}

/// Scores one wave of internal bodies across all requesting members using
/// adaptive local HNSW (for bodies holding a persisted graph at or above
/// `GRAPH_MIN_NODES`, judged by each snapshot Header's node count) and
/// cached/exact lockstep scans for the rest.
///
/// Optionally skips `exclude_child` during candidate selection (requesting one
/// extra HNSW neighbor so the excluded partition cannot displace a legal peer)
/// while still validating unique parent ownership for every observed child.
#[expect(
    clippy::too_many_arguments,
    reason = "shared wave scoring binds reader, manifest, kernel, tree, wave bodies/members, optional exclusion, cache/control, and accumulators"
)]
async fn score_wave_bodies<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    root: PartitionKey,
    bodies: &[(PartitionKey, PartitionHeader)],
    body_members: &[Vec<usize>],
    routings: &[&[f32]],
    exclude_child: Option<PartitionKey>,
    cache: Option<&PartitionCache>,
    control: Option<&RoutingExecution<'_>>,
    write_workspace: &mut QueryWorkspace,
    incoming_owners: &mut HashMap<PartitionKey, PartitionKey>,
    nearest: &mut [NearestChildren],
) -> Result<()> {
    // On single-body waves with no prior owners recorded, each ChildEntry key
    // under one parent is unique by KV structure; checking only
    // `child == PartitionKey::ROOT || child == body` skips populating the
    // `incoming_owners` HashMap for up to 1,023 children per write.
    let skip_owners = bodies.len() == 1 && incoming_owners.is_empty();
    // Quantize every routing vector once for all bodies of this wave.
    let queries = routings
        .iter()
        .map(|routing| CentroidQuery::new(routing))
        .collect::<Result<Vec<_>>>()?;
    let graph_route = cache.zip(control).filter(|_| {
        manifest.config().local_graph().is_some()
            && bodies.iter().any(|(_, header)| {
                header.graph_epoch() > 0 && header.entry_count() >= GRAPH_MIN_NODES
            })
    });
    // Keep the ordinary exact arm allocation-free beyond its existing wave
    // state. Mixed waves batch all exact-scored bodies (including empty
    // split-family bodies) together in one lockstep scan.
    let mut exact_indices = None;
    let mut exact_bodies = None;
    if let Some((cache, control)) = graph_route {
        control.checkpoint()?;
        let limit = || Error::new(ErrorKind::LimitExceeded);
        let dimension = manifest.config().dimension();
        let beam_cap = nearest.first().map_or(1, |slot| slot.beam);
        let per_query = dimension
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| {
                beam_cap
                    .checked_mul(128)
                    .and_then(|beam| bytes.checked_add(beam))
            })
            .and_then(|bytes| bytes.checked_add(256))
            .ok_or_else(limit)?;
        let query_bytes = routings
            .len()
            .checked_mul(per_query)
            .and_then(|bytes| {
                let per_body = std::mem::size_of::<usize>()
                    + std::mem::size_of::<(PartitionKey, PartitionHeader)>();
                bodies
                    .len()
                    .checked_mul(per_body)
                    .and_then(|body_bytes| bytes.checked_add(body_bytes))
            })
            .ok_or_else(limit)?;

        let mut exact_idx = Vec::new();
        let mut exact_body = Vec::new();
        let mut graph_indices = Vec::new();
        for (index, &(partition, header)) in bodies.iter().enumerate() {
            if header.graph_epoch() > 0 && header.entry_count() >= GRAPH_MIN_NODES {
                graph_indices.push(index);
            } else {
                exact_idx.push(index);
                exact_body.push((partition, header));
            }
        }
        // Charge `incoming_owners` bookkeeping only for entries actually
        // inserted: zero on single-body waves, bounded by HNSW-selected
        // candidates (`members * beam`) on graph bodies, and `entry_count` on
        // exact bodies.
        let bookkeeping = if skip_owners {
            query_bytes
        } else {
            let extra = usize::from(exclude_child.is_some());
            let mut total = query_bytes;
            for &index in &graph_indices {
                let members = &body_members[index];
                let beam_with_exclude = members
                    .first()
                    .map_or(1, |&member| nearest[member].beam)
                    .saturating_add(extra);
                let selected_bound = members
                    .len()
                    .saturating_mul(beam_with_exclude)
                    .min(bodies[index].1.entry_count() as usize);
                total = selected_bound
                    .checked_mul(128)
                    .and_then(|entry_bytes| total.checked_add(entry_bytes))
                    .ok_or_else(limit)?;
            }
            for &index in &exact_idx {
                total = (bodies[index].1.entry_count() as usize)
                    .checked_mul(128)
                    .and_then(|entry_bytes| total.checked_add(entry_bytes))
                    .ok_or_else(limit)?;
            }
            total
        };
        control
            .working_byte_limit()
            .checked_sub(bookkeeping)
            .ok_or_else(limit)?;
        exact_indices = Some(exact_idx);
        exact_bodies = Some(exact_body);

        let check = || control.checkpoint();
        let body_req = |index: usize| BodyRequest {
            tree_key,
            partition: bodies[index].0,
            header: &bodies[index].1,
        };
        let requests: Vec<_> = graph_indices.iter().map(|&i| body_req(i)).collect();
        let mut graph_batch = GraphBatch::prepare(
            reader,
            cache,
            manifest,
            &requests,
            control.working_byte_limit(),
            bookkeeping,
            &check,
        )
        .await?;
        for &index in &graph_indices {
            let body = bodies[index].0;
            let members = &body_members[index];
            let beam = members
                .first()
                .map_or(1, |&member| nearest[member].beam)
                .saturating_add(usize::from(exclude_child.is_some()));
            let mem = BatchMemory::fixed(
                control.working_byte_limit(),
                bookkeeping,
                write_workspace.allocated_bytes(),
            );
            let read = graph_batch.next_read(reader, mem, &check).await?;
            let mut duplicate_owner = false;
            let returned_workspace = control
                .route_write_graph_read(
                    cache,
                    dimension,
                    read,
                    &queries,
                    members,
                    beam,
                    std::mem::take(write_workspace),
                    |member, child, distance| {
                        if child == root
                            || child == body
                            || (!skip_owners
                                && incoming_owners
                                    .insert(child, body)
                                    .is_some_and(|owner| owner != body))
                        {
                            duplicate_owner = true;
                        }
                        if exclude_child != Some(child) {
                            nearest[member].consider(distance, child);
                        }
                    },
                )
                .await?;
            *write_workspace = returned_workspace;
            if duplicate_owner {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
    }
    let scan = exact_bodies.as_deref().unwrap_or(bodies);
    if !scan.is_empty() {
        let check = || control.map_or(Ok(()), RoutingExecution::checkpoint);
        visit_internal_bodies(
            reader,
            manifest,
            tree_key,
            scan,
            cache,
            child_scan_limits(manifest.config().dimension())?,
            &check,
            &mut |index, child, centroid| {
                let index = exact_indices
                    .as_ref()
                    .map_or(index, |indices| indices[index]);
                let (body, _) = bodies[index];
                if child == root || child == body {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                if !skip_owners
                    && incoming_owners
                        .insert(child, body)
                        .is_some_and(|owner| owner != body)
                {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                if exclude_child == Some(child) {
                    return Ok(());
                }
                for &member in &body_members[index] {
                    let distance = kernel.placement_distance_code(&queries[member], centroid);
                    nearest[member].consider(distance, child);
                }
                Ok(())
            },
        )
        .await?;
    }
    Ok(())
}

/// Selects one same-level peer (`!= exclude_source`) that `target_use` admits
/// per vector in `routings` via bounded O(log N) cached/HNSW top-`K`
/// (`K = 16`) descent (ADR 0008).
///
/// Descends from the tree root to `target_level` using cached/HNSW internal
/// bodies (descending directly through intermediate `Merging` parents without
/// recursing), excludes `exclude_source` at `target_level`, and reads `Header`s
/// only for the top-`K` candidate peers. Falls back to
/// [`topology::find_first_ready_peer`] only when every top-`K` candidate for at
/// least one vector is not admitted, returning `Ok(None)` if and only if no
/// admitted peer exists anywhere at `target_level`.
#[expect(
    clippy::too_many_arguments,
    reason = "O(log N) merge target selection binds reader, manifest, kernel, tree, target level, exclusion, vectors, target use, and cache/control"
)]
pub(crate) async fn select_merge_targets<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    target_level: u32,
    exclude_source: PartitionKey,
    routings: &[&[f32]],
    target_use: TargetUse,
    cache: Option<&PartitionCache>,
    control: Option<&RoutingExecution<'_>>,
) -> Result<Option<Vec<MergeTarget>>> {
    if routings.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let dim = manifest.config().dimension();
    if routings.iter().any(|routing| routing.len() != dim) {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let index = manifest.logical_index_id();
    let root = tree_manifest::read_root(reader, index, tree_key).await?;
    let root_header = read_routing_header(reader, index, tree_key, root).await?;
    check_root_state(root, root, root_header)?;
    if root_header.level() <= target_level {
        return Err(Error::new(ErrorKind::Corruption));
    }

    let mut current_level = root_header.level();
    let mut wave: BTreeMap<PartitionKey, Vec<usize>> =
        BTreeMap::from([(root, (0..routings.len()).collect())]);
    let mut incoming_owners: HashMap<PartitionKey, PartitionKey> = HashMap::new();
    let mut write_workspace = QueryWorkspace::default();
    let mut cached_root = Some(root_header);

    while current_level > target_level {
        let next_level = current_level - 1;
        let partitions: Vec<PartitionKey> = wave.keys().copied().collect();
        let mut headers: HashMap<PartitionKey, PartitionHeader> = if let Some(header) =
            cached_root.take()
            && partitions.as_slice() == [root]
        {
            HashMap::from([(root, header)])
        } else {
            read_routing_header_batch(reader, index, tree_key, &partitions)
                .await?
                .into_iter()
                .zip(&partitions)
                .map(|(header, &partition)| (partition, header))
                .collect()
        };

        let mut bodies = WaveBodies::default();
        for (partition, members) in wave {
            let header = match headers.remove(&partition) {
                Some(header) => header,
                None => read_routing_header(reader, index, tree_key, partition).await?,
            };
            check_level(&header, Some(current_level))?;
            check_root_state(root, partition, header)?;
            let hop_bodies = match header.transition() {
                // Intermediate `Merging` parents still hold valid remaining
                // children; descend normally without recursing.
                PartitionTransition::Ready | PartitionTransition::Merging => {
                    vec![(partition, header)]
                }
                PartitionTransition::DrainingSplit { left, right } => {
                    split_family_bodies(
                        reader,
                        manifest,
                        tree_key,
                        partition,
                        header,
                        [left, right],
                        current_level,
                    )
                    .await?
                }
                PartitionTransition::ReceivingSplit { source } => {
                    resolve_receiving_split_family(
                        reader,
                        manifest,
                        tree_key,
                        source,
                        current_level,
                    )
                    .await?
                }
            };
            bodies.push(members, hop_bodies);
        }

        let (bodies_vec, body_members) = bodies.finish();

        let is_target_level = next_level == target_level;
        let beam = if is_target_level {
            MERGE_TARGET_TOP_K
        } else {
            MERGE_INTERMEDIATE_BEAM
        };
        let exclude_child = is_target_level.then_some(exclude_source);
        let mut nearest = vec![NearestChildren::new(beam); routings.len()];

        score_wave_bodies(
            reader,
            manifest,
            kernel,
            tree_key,
            root,
            &bodies_vec,
            &body_members,
            routings,
            exclude_child,
            cache,
            control,
            &mut write_workspace,
            &mut incoming_owners,
            &mut nearest,
        )
        .await?;

        if is_target_level {
            let per_member: Vec<Vec<(f64, PartitionKey)>> = nearest
                .into_iter()
                .map(|slot| slot.into_best().collect())
                .collect();
            let mut distinct_candidates = BTreeSet::new();
            for candidates in &per_member {
                for &(_, child) in candidates {
                    distinct_candidates.insert(child);
                }
            }
            let distinct: Vec<PartitionKey> = distinct_candidates.into_iter().collect();
            let mut headers = HashMap::with_capacity(distinct.len());
            for chunk in distinct.chunks(MERGE_HEADER_BATCH_LIMIT) {
                let values = topology::read_headers(reader, index, tree_key, chunk).await?;
                for (&partition, header) in chunk.iter().zip(values) {
                    let header = header.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    if header.level() != target_level {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                    headers.insert(partition, header);
                }
            }

            let mut selected: Vec<Option<MergeTarget>> = vec![None; routings.len()];
            let mut any_missing = false;
            for (member, candidates) in per_member.into_iter().enumerate() {
                for (distance, child) in candidates {
                    let Some(&header) = headers.get(&child) else {
                        return Err(Error::new(ErrorKind::Backend));
                    };
                    if target_use.admits(header) {
                        selected[member] = Some(MergeTarget {
                            partition: child,
                            header,
                            distance,
                        });
                        break;
                    }
                }
                if selected[member].is_none() {
                    any_missing = true;
                }
            }
            if !any_missing {
                let resolved = selected
                    .into_iter()
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                return Ok(Some(resolved));
            }
            return resolve_merge_fallback(
                reader,
                manifest,
                kernel,
                tree_key,
                target_level,
                exclude_source,
                routings,
                target_use,
                selected,
            )
            .await;
        }

        let mut next_wave: BTreeMap<PartitionKey, Vec<usize>> = BTreeMap::new();
        for (member, slot) in nearest.into_iter().enumerate() {
            for (_, child) in slot.into_best() {
                next_wave.entry(child).or_default().push(member);
            }
        }
        if next_wave.is_empty() {
            return resolve_merge_fallback(
                reader,
                manifest,
                kernel,
                tree_key,
                target_level,
                exclude_source,
                routings,
                target_use,
                vec![None; routings.len()],
            )
            .await;
        }
        wave = next_wave;
        current_level = next_level;
    }

    Err(Error::new(ErrorKind::Corruption))
}

/// Fills unresolved merge target slots using [`topology::find_first_ready_peer`],
/// returning `Ok(None)` when no admitted peer exists at `target_level`.
#[expect(
    clippy::too_many_arguments,
    reason = "fallback resolution binds reader, manifest, kernel, tree, level, exclusion, vectors, target use, and partial selections"
)]
async fn resolve_merge_fallback<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    kernel: &VectorKernel,
    tree_key: &TreeKey,
    target_level: u32,
    exclude_source: PartitionKey,
    routings: &[&[f32]],
    target_use: TargetUse,
    mut selected: Vec<Option<MergeTarget>>,
) -> Result<Option<Vec<MergeTarget>>> {
    let Some(fallback) = topology::find_first_ready_peer(
        reader,
        manifest,
        tree_key,
        target_level,
        exclude_source,
        target_use,
    )
    .await?
    else {
        return Ok(None);
    };
    let fallback_code = fallback.centroid().code().code_ref();
    if fallback_code.codes.len() != kernel.dimension() {
        return Err(Error::new(ErrorKind::Corruption));
    }
    for (member, slot) in selected.iter_mut().enumerate() {
        if slot.is_none() {
            let query = CentroidQuery::new(routings[member])?;
            let distance = kernel.placement_distance_code(&query, fallback_code);
            *slot = Some(MergeTarget {
                partition: fallback.partition(),
                header: *fallback.header(),
                distance,
            });
        }
    }
    let resolved = selected
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::new(ErrorKind::Backend))?;
    Ok(Some(resolved))
}

/// Builds the page bounds for a Child Entry scan during descent.
///
/// The byte limit covers one page of worst-case entries at the index
/// dimension — 28 fixed key bytes plus the canonical Tree Key, and the
/// `8 + dimension` centroid code plus the dispersion and value framing per
/// entry — so a legal page is never byte-truncated before its item limit.
fn child_scan_limits(dimension: usize) -> Result<ScanLimits> {
    let vector_bytes = crate::search::rabitq::center_encoded_len(dimension)
        .map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
    let per_item = 28_usize
        .checked_add(MAX_TREE_KEY_BYTES)
        .and_then(|bytes| bytes.checked_add(32))
        .and_then(|bytes| bytes.checked_add(vector_bytes))
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    let byte_limit = per_item
        .checked_mul(CHILD_SCAN_PAGE)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
    Ok(ScanLimits {
        item_limit: CHILD_SCAN_PAGE,
        byte_limit,
    })
}

/// Collects distinct internal bodies across a wave's hops and builds sorted,
/// deduplicated member lists per body before batch scoring.
#[derive(Default)]
struct WaveBodies {
    bodies: BTreeMap<PartitionKey, (PartitionHeader, Vec<usize>)>,
    member_slots: Vec<Vec<usize>>,
}

impl WaveBodies {
    fn push(&mut self, members: Vec<usize>, hop_bodies: Vec<(PartitionKey, PartitionHeader)>) {
        let slot = self.member_slots.len();
        self.member_slots.push(members);
        for (partition, header) in hop_bodies {
            self.bodies
                .entry(partition)
                .or_insert_with(|| (header, Vec::new()))
                .1
                .push(slot);
        }
    }

    fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    fn finish(self) -> (Vec<(PartitionKey, PartitionHeader)>, Vec<Vec<usize>>) {
        let member_slots = self.member_slots;
        let (bodies, body_slots): (Vec<_>, Vec<_>) = self
            .bodies
            .into_iter()
            .map(|(partition, (header, slots))| ((partition, header), slots))
            .unzip();
        // Overlapping split-family hops can request the same body for one
        // record more than once. Deduplicate members so each record scores
        // each body once and explores distinct beam candidates.
        let body_members = body_slots
            .into_iter()
            .map(|slots| {
                let mut members: Vec<usize> = slots
                    .into_iter()
                    .flat_map(|slot| member_slots[slot].iter().copied())
                    .collect();
                members.sort_unstable();
                members.dedup();
                members
            })
            .collect();
        (bodies, body_members)
    }
}

/// Resolves an internal `ReceivingSplit` target's split family through its
/// persisted `DrainingSplit` source (ADR 0014), failing closed on any other
/// source state.
async fn resolve_receiving_split_family<R: LogicalReader>(
    reader: &mut R,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    source: PartitionKey,
    level: u32,
) -> Result<Vec<(PartitionKey, PartitionHeader)>> {
    let source_header =
        read_routing_header(reader, manifest.logical_index_id(), tree_key, source).await?;
    match source_header.transition() {
        PartitionTransition::DrainingSplit { left, right } => {
            split_family_bodies(
                reader,
                manifest,
                tree_key,
                source,
                source_header,
                [left, right],
                level,
            )
            .await
        }
        _ => Err(Error::new(ErrorKind::Corruption)),
    }
}

/// Appends the update-protected validation key (the leaf `Header`) of every
/// distinct routed leaf into `out` so the caller can combine route validation
/// and membership prefetch into one snapshot round trip.
pub(crate) fn collect_write_validation_keys(
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    routes: &[Route],
    out: &mut Vec<LogicalKey>,
) {
    let index = manifest.logical_index_id();
    let leaves: BTreeSet<PartitionKey> = routes.iter().map(|route| route.leaf).collect();
    out.extend(leaves.into_iter().map(|partition| LogicalKey::Header {
        index,
        tree_key: tree_key.clone(),
        partition,
    }));
}

/// Validates every distinct routed leaf for the mutation that applies next, in
/// one batched update-protected read (served from `txn.read_cache` with zero
/// backend round trips when already warmed via
/// [`collect_write_validation_keys`]).
///
/// Protecting each leaf Header is the complete conflict set that keeps the
/// routed membership legal. The Header must still accept writes (`Ready` or
/// `ReceivingSplit`), and every transition that changes that or retires the
/// leaf (exposure, `begin_merge`, split and merge completion, atomic split and
/// merge, root promotion) rewrites or clears it; the leaf's `LeafCenter` is
/// immutable until that retirement. An ancestor split or merge that moves the
/// leaf's incoming Child Entry leaves the leaf reachable, so the Child Entry is
/// not protected (ADR 0007). A drain-redirected route additionally checks the
/// target's inline `ReceivingSplit { source }` without locking `Header(source)`
/// (see [`Route`]).
pub(crate) async fn validate_routes_for_write<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    routes: &[Route],
) -> Result<()> {
    let index = manifest.logical_index_id();
    let mut leaves: BTreeMap<PartitionKey, BTreeSet<PartitionKey>> = BTreeMap::new();
    for route in routes {
        let sources = leaves.entry(route.leaf).or_default();
        sources.extend(route.drain_source);
    }
    let keys = leaves
        .keys()
        .map(|&partition| LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
        })
        .collect();
    let values = txn.batch_get_for_update(keys).await?;
    if values.len() != leaves.len() {
        // The typed batch read returns exactly one value per input key.
        return Err(Error::new(ErrorKind::Backend));
    }
    for (sources, value) in leaves.values().zip(values) {
        let Some(PersistentValue::PartitionHeader(header)) = value else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        if header.level() != 1 || !header.state().accepts_writes() {
            return Err(Error::new(ErrorKind::Corruption));
        }
        for &source in sources {
            if header.transition() != (PartitionTransition::ReceivingSplit { source }) {
                return Err(Error::new(ErrorKind::Corruption));
            }
        }
    }
    Ok(())
}

/// Reads one visited partition's authoritative view (its `Header` with, for a
/// leaf, its `LeafCounter`).
async fn read_routing_header<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<PartitionHeader> {
    topology::read_header(reader, index, tree_key, partition).await
}

/// Reads authoritative views for one distinct partition wave in one batch.
async fn read_routing_header_batch<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partitions: &[PartitionKey],
) -> Result<Vec<PartitionHeader>> {
    topology::read_headers(reader, index, tree_key, partitions)
        .await?
        .into_iter()
        .map(|header| header.ok_or_else(|| Error::new(ErrorKind::Corruption)))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::api::{
        Error, ErrorKind, IndexConfig, LocalGraphConfig, LogicalIndexId, MAX_DIMENSION, Metric,
        PartitionKey, Result,
    };
    use crate::runtime::routing_graph::RoutingExecution;
    use crate::search::cache::{
        CacheKey, CachedBody, InternalBody, PartitionCache, PartitionKind, visit_internal_bodies,
    };
    use crate::search::local_hnsw::persistence::{GraphSource, build_records};
    use crate::search::numeric::MetricKernel;
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::{self, LogicalKey, MAX_TREE_KEY_BYTES, TreeKey};
    use crate::storage::test_support::{MockReadTxn, pk};
    use crate::storage::values::{
        ChildEntry, IndexLifecycle, IndexManifest, PartitionHeader, PartitionTransition,
        PersistentValue, TreeManifest, ValueCodec,
    };

    use super::{
        CHILD_SCAN_PAGE, GRAPH_MIN_NODES, GroupedDescent, child_scan_limits,
        descend_grouped_with_beam,
    };

    #[test]
    fn child_scan_limits_covers_all_supported_dimensions() {
        for dimension in [1, 128, 768, 1_536, MAX_DIMENSION] {
            let limits = child_scan_limits(dimension).expect("valid scan limits");
            assert_eq!(limits.item_limit, CHILD_SCAN_PAGE);
            assert_eq!(CHILD_SCAN_PAGE, 256);
            let min_per_item = 28 + MAX_TREE_KEY_BYTES + 32 + 8 + dimension;
            assert_eq!(limits.byte_limit, min_per_item * CHILD_SCAN_PAGE);
        }
    }

    #[tokio::test]
    async fn visit_internal_bodies_checks_cancellation_on_cached_body_every_64_entries() {
        let index = LogicalIndexId::new(7).expect("nonzero index");
        let config = IndexConfig::new(1, Metric::L2).expect("valid config");
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, index, config, [7; 32]).expect("manifest");
        let tree = TreeKey::encode(&[], &[]).expect("empty tree key");
        let cache = PartitionCache::new(1 << 20);
        let entries: Vec<(crate::api::PartitionKey, ChildEntry)> = (0..130_u64)
            .map(|i| (pk(i + 2), ChildEntry::new(vec![i as f32])))
            .collect();
        let body = InternalBody::try_from_child_entries(&entries, 1, &|| Ok(())).unwrap();
        let header = PartitionHeader::new_internal(
            2,
            entries.len() as u32,
            5,
            None,
            PartitionTransition::Ready,
            entries.len() as u64,
            0,
            0,
            body.child_digest(),
        )
        .expect("header");
        cache.install(
            CacheKey::new(index, tree.clone(), pk(1), PartitionKind::Internal),
            Arc::new(CachedBody::from_internal_body(5, 2, body)),
        );

        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(BTreeMap::new()), &manifest);
        let limits = child_scan_limits(1).expect("limits");
        let checks = AtomicUsize::new(0);
        let mut visited = 0_usize;
        let error = visit_internal_bodies(
            &mut reader,
            &manifest,
            &tree,
            &[(pk(1), header)],
            Some(&cache),
            limits,
            &|| {
                if checks.fetch_add(1, Ordering::Relaxed) >= 1 {
                    Err(Error::new(ErrorKind::Cancelled))
                } else {
                    Ok(())
                }
            },
            &mut |_, _, _| {
                visited += 1;
                Ok(())
            },
        )
        .await
        .expect_err("second checkpoint at entry 64 must cancel cached scan");
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(visited, 64);

        // Even an empty cached body checks cancellation once.
        let empty_header =
            PartitionHeader::new(2, 0, 1, Some(pk(1)), PartitionTransition::Ready).expect("header");
        cache.install(
            CacheKey::new(index, tree.clone(), pk(99), PartitionKind::Internal),
            Arc::new(CachedBody::from_internal_body(
                1,
                2,
                InternalBody::try_from_child_entries(&Vec::new(), 1, &|| Ok(())).unwrap(),
            )),
        );
        let error = visit_internal_bodies(
            &mut reader,
            &manifest,
            &tree,
            &[(pk(99), empty_header)],
            Some(&cache),
            limits,
            &|| Err(Error::new(ErrorKind::Cancelled)),
            &mut |_, _, _| Ok(()),
        )
        .await
        .expect_err("empty cached body must still poll check");
        assert_eq!(error.kind(), ErrorKind::Cancelled);
    }

    #[tokio::test]
    async fn hnsw_write_routing_checks_selected_child_ownership_without_scanning_unselected_siblings()
     {
        let index = LogicalIndexId::new(7).expect("nonzero index");
        let n = GRAPH_MIN_NODES;
        let config = IndexConfig::new(1, Metric::L2)
            .expect("config")
            .with_internal_partition_entries(1, n)
            .expect("internal entries")
            .with_local_graph(LocalGraphConfig::new(4, 16, [9; 32]).expect("graph config"));
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, index, config, [7; 32]).expect("manifest");
        let tree = TreeKey::encode(&[], &[]).expect("empty tree key");
        let codec = ValueCodec::for_index(&manifest);
        let kernel = manifest.vector_kernel().expect("kernel");
        let metric_kernel = MetricKernel::new(1, Metric::L2).expect("metric kernel");

        let mut data = BTreeMap::new();
        let mut put = |key: Vec<u8>, value: PersistentValue| {
            let encoded = codec.encode(&value).expect("encode");
            data.insert(key, encoded);
        };

        // Level-3 root -> two 1024-node level-2 parents pk(2) and pk(3).
        let root_children = [
            (pk(2), ChildEntry::new(vec![0.0])),
            (pk(3), ChildEntry::new(vec![1.0])),
        ];
        let root_body =
            InternalBody::try_from_child_entries(&root_children, 1, &|| Ok(())).expect("root body");
        for (key, value) in crate::storage::topology::header_entries(
            index,
            &tree,
            pk(1),
            PartitionHeader::new_internal(
                3,
                2,
                1,
                None,
                PartitionTransition::Ready,
                2,
                0,
                0,
                root_body.child_digest(),
            )
            .expect("root header"),
        ) {
            put(keys::encode_key(&key).expect("key"), value);
        }
        for (child, entry) in root_children {
            put(
                keys::child_entry_key(index, &tree, pk(1), child),
                PersistentValue::ChildEntry(entry),
            );
        }

        // Both level-2 parents own disjoint near leaves plus one shared
        // duplicate far-away child pk(99_999) at centroid 10_000.0.
        let shared_child = pk(99_999);
        let leaf_a = pk(1_000);
        for (parent, base, near_centroid) in [(pk(2), 1_000_u64, 0.0_f32), (pk(3), 3_000, 10.0)] {
            let mut children = Vec::with_capacity(n as usize);
            children.push((pk(base), ChildEntry::new(vec![near_centroid])));
            for offset in 1..u64::from(n - 1) {
                children.push((
                    pk(base + offset),
                    ChildEntry::new(vec![100.0 + offset as f32]),
                ));
            }
            children.push((shared_child, ChildEntry::new(vec![10_000.0])));

            let body =
                InternalBody::try_from_child_entries(&children, 1, &|| Ok(())).expect("body");
            let header = PartitionHeader::new_internal(
                2,
                n,
                1,
                Some(pk(1)),
                PartitionTransition::Ready,
                u64::from(n),
                1,
                u64::from(n),
                body.child_digest(),
            )
            .expect("header");
            let records = build_records(
                &body,
                metric_kernel,
                GraphSource {
                    index,
                    tree: &tree,
                    parent,
                    header,
                    parameters: manifest.config().local_graph().expect("graph").parameters(),
                },
                64 * 1024 * 1024,
                &|| Ok(()),
            )
            .expect("build graph")
            .records;

            for (key, value) in
                crate::storage::topology::header_entries(index, &tree, parent, header)
            {
                put(keys::encode_key(&key).expect("key"), value);
            }
            let leaf_header =
                PartitionHeader::new(1, 0, 1, Some(parent), PartitionTransition::Ready)
                    .expect("leaf header");
            for (child, entry) in children {
                put(
                    keys::child_entry_key(index, &tree, parent, child),
                    PersistentValue::ChildEntry(entry),
                );
                for (key, value) in
                    crate::storage::topology::header_entries(index, &tree, child, leaf_header)
                {
                    put(keys::encode_key(&key).expect("key"), value);
                }
            }
            put(
                keys::graph_descriptor_key(index, &tree, parent),
                PersistentValue::GraphDescriptor(records.descriptor.clone()),
            );
            for (ordinal, chunk) in records.chunks() {
                put(
                    keys::graph_chunk_key(index, &tree, parent, ordinal),
                    PersistentValue::GraphChunk(chunk),
                );
            }
        }

        let cache = PartitionCache::new(64 * 1024 * 1024);
        let control = RoutingExecution::for_tests(64 * 1024 * 1024);

        // With `write_beam_size = 4`, `write_beam_width(4, level = 2) == 2`, so both
        // 1024-node HNSW parents are visited in the same wave. Query near 0.0:
        // neither HNSW parent selects the far-away duplicate sibling
        // `shared_child`, so hot write routing succeeds without an O(N)
        // unselected-sibling scan (ADR 0019).
        let near_query = kernel.preprocess(&[0.0]).expect("preprocess");
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(data.clone()), &manifest);
        let GroupedDescent::Routed(routes) = descend_grouped_with_beam(
            &mut reader,
            &manifest,
            kernel,
            &tree,
            pk(1),
            &[&near_query],
            4,
            Some(&cache),
            Some(&control),
        )
        .await
        .expect("unselected duplicate sibling is deferred to Index::verify") else {
            panic!("expected routed result");
        };
        assert_eq!(routes.len(), 1);
        assert_eq!(routes[0].leaf(), leaf_a);

        // Query near 10_000.0: both HNSW parents select `shared_child`, and
        // `incoming_owners` fails closed with Corruption.
        let far_query = kernel.preprocess(&[10_000.0]).expect("preprocess");
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let error = descend_grouped_with_beam(
            &mut reader,
            &manifest,
            kernel,
            &tree,
            pk(1),
            &[&far_query],
            4,
            Some(&cache),
            Some(&control),
        )
        .await
        .err()
        .expect("HNSW-selected duplicate child must fail closed");
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }

    #[tokio::test]
    async fn select_merge_targets_bounds_header_reads_to_top_k_and_falls_back_cleanly() {
        use std::sync::Mutex;

        use bytes::Bytes;

        use crate::storage::backend::{ReadOps, ReadTxn, ScanLimits, ScanPage};
        use crate::storage::keys::KeyRange;

        struct CountingReadTxn {
            inner: MockReadTxn,
            read_keys: Arc<Mutex<Vec<Bytes>>>,
        }

        impl ReadOps for CountingReadTxn {
            async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
                self.read_keys.lock().unwrap().push(key.clone());
                self.inner.get(key).await
            }

            async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
                self.read_keys.lock().unwrap().extend(keys.iter().cloned());
                self.inner.batch_get(keys).await
            }

            async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
                self.inner.scan(range, limits).await
            }

            async fn batch_scan(
                &mut self,
                ranges: &[KeyRange],
                limits: ScanLimits,
            ) -> Result<Vec<ScanPage>> {
                self.inner.batch_scan(ranges, limits).await
            }
        }

        impl ReadTxn for CountingReadTxn {}

        let index = LogicalIndexId::new(12).unwrap();
        let config = IndexConfig::new(1, Metric::L2).unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, index, config, [5; 32]).unwrap();
        let kernel = manifest.vector_kernel().unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let codec = ValueCodec::for_index(&manifest);

        // 1 internal root with 64 leaves at centroids 0.0..63.0; pk(10) is Merging source.
        let mut data = BTreeMap::new();
        data.insert(
            keys::encode_key(&LogicalKey::TreeManifest {
                index,
                tree_key: tree.clone(),
            })
            .unwrap(),
            codec
                .encode(&PersistentValue::TreeManifest(TreeManifest::new(pk(1))))
                .unwrap(),
        );
        let mut children = Vec::new();
        let source = pk(10);
        let root_header = PartitionHeader::new(2, 64, 4, None, PartitionTransition::Ready).unwrap();
        for (key, value) in
            crate::storage::topology::header_entries(index, &tree, pk(1), root_header)
        {
            data.insert(
                keys::encode_key(&key).unwrap(),
                codec.encode(&value).unwrap(),
            );
        }
        for i in 0..64_u64 {
            let leaf = pk(10 + i);
            let entry = ChildEntry::new(vec![i as f32]);
            children.push((leaf, entry.clone()));
            data.insert(
                keys::child_entry_key(index, &tree, pk(1), leaf),
                codec.encode(&PersistentValue::ChildEntry(entry)).unwrap(),
            );
            let transition = if leaf == source {
                PartitionTransition::Merging
            } else {
                PartitionTransition::Ready
            };
            for (key, value) in crate::storage::topology::header_entries(
                index,
                &tree,
                leaf,
                PartitionHeader::new(1, 2, 1, Some(pk(1)), transition).unwrap(),
            ) {
                data.insert(
                    keys::encode_key(&key).unwrap(),
                    codec.encode(&value).unwrap(),
                );
            }
        }

        let root_body = InternalBody::try_from_child_entries(&children, 1, &|| Ok(())).unwrap();
        for (key, value) in crate::storage::topology::header_entries(
            index,
            &tree,
            pk(1),
            PartitionHeader::new_internal(
                2,
                children.len() as u32,
                4,
                None,
                PartitionTransition::Ready,
                children.len() as u64,
                0,
                0,
                root_body.child_digest(),
            )
            .unwrap(),
        ) {
            data.insert(
                keys::encode_key(&key).unwrap(),
                codec.encode(&value).unwrap(),
            );
        }
        let cache = PartitionCache::new(1 << 20);
        cache.install(
            CacheKey::new(index, tree.clone(), pk(1), PartitionKind::Internal),
            Arc::new(CachedBody::from_internal_body(4, 2, root_body)),
        );

        // Case 1: Normal top-K selection reads only root Header + <= 16 leaf Headers (not 64!).
        let read_keys = Arc::new(Mutex::new(Vec::new()));
        let mut reader = ReadLogicalTxn::for_index(
            CountingReadTxn {
                inner: MockReadTxn::new(data.clone()),
                read_keys: Arc::clone(&read_keys),
            },
            &manifest,
        );
        let query = vec![0.2_f32];
        let targets = super::select_merge_targets(
            &mut reader,
            &manifest,
            kernel,
            &tree,
            1,
            source,
            &[&query],
            super::TargetUse::Merge,
            Some(&cache),
            None,
        )
        .await
        .unwrap()
        .expect("ready target found");
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].partition, pk(11));
        // TreeManifest (1) + root view (1) + top-K (16) leaf views = 1 + 17*2.
        assert_eq!(
            read_keys.lock().unwrap().len(),
            1 + 2 * (1 + super::MERGE_TARGET_TOP_K)
        );

        // Case 2: All top-16 nearest peers (pk(11)..=pk(26)) are non-Ready;
        // falls back to `find_first_ready_peer` and finds pk(27).
        let mut fallback_data = data.clone();
        for i in 1..=super::MERGE_TARGET_TOP_K as u64 {
            let leaf = pk(10 + i);
            for (key, value) in crate::storage::topology::header_entries(
                index,
                &tree,
                leaf,
                PartitionHeader::new(1, 2, 1, Some(pk(1)), PartitionTransition::Merging).unwrap(),
            ) {
                fallback_data.insert(
                    keys::encode_key(&key).unwrap(),
                    codec.encode(&value).unwrap(),
                );
            }
        }
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(fallback_data), &manifest);
        let targets = super::select_merge_targets(
            &mut reader,
            &manifest,
            kernel,
            &tree,
            1,
            source,
            &[&query],
            super::TargetUse::Merge,
            Some(&cache),
            None,
        )
        .await
        .unwrap()
        .expect("fallback finds Ready peer outside top-K");
        assert_eq!(
            targets[0].partition,
            pk(10 + super::MERGE_TARGET_TOP_K as u64 + 1)
        );

        // Case 3: Zero Ready peers exist -> returns Ok(None) (exact NoReadyTarget).
        let mut none_data = data;
        for i in 1..64_u64 {
            let leaf = pk(10 + i);
            for (key, value) in crate::storage::topology::header_entries(
                index,
                &tree,
                leaf,
                PartitionHeader::new(1, 2, 1, Some(pk(1)), PartitionTransition::Merging).unwrap(),
            ) {
                none_data.insert(
                    keys::encode_key(&key).unwrap(),
                    codec.encode(&value).unwrap(),
                );
            }
        }
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(none_data), &manifest);
        assert!(
            super::select_merge_targets(
                &mut reader,
                &manifest,
                kernel,
                &tree,
                1,
                source,
                &[&query],
                super::TargetUse::Merge,
                Some(&cache),
                None,
            )
            .await
            .unwrap()
            .is_none()
        );
    }

    #[tokio::test]
    async fn steady_state_ensure_tree_skips_tree_manifest_and_descent_keeps_headers_unlocked() {
        use std::sync::Mutex;

        use bytes::Bytes;

        use crate::storage::WriteLogicalTxn;
        use crate::storage::backend::{
            AdmissionBudget, CommitStart, HardLimits, Mutation, ReadOps, ScanLimits, ScanPage,
            WriteTxn,
        };
        use crate::storage::keys::KeyRange;

        struct TrackingWriteTxn {
            inner: MockReadTxn,
            plain_reads: Arc<Mutex<Vec<Bytes>>>,
            locked_reads: Arc<Mutex<Vec<Bytes>>>,
        }

        impl ReadOps for TrackingWriteTxn {
            async fn get(&mut self, key: Bytes) -> Result<Option<Bytes>> {
                self.plain_reads.lock().unwrap().push(key.clone());
                self.inner.get(key).await
            }

            async fn batch_get(&mut self, keys: Vec<Bytes>) -> Result<Vec<Option<Bytes>>> {
                self.plain_reads
                    .lock()
                    .unwrap()
                    .extend(keys.iter().cloned());
                self.inner.batch_get(keys).await
            }

            async fn scan(&mut self, range: &KeyRange, limits: ScanLimits) -> Result<ScanPage> {
                self.inner.scan(range, limits).await
            }

            async fn batch_scan(
                &mut self,
                ranges: &[KeyRange],
                limits: ScanLimits,
            ) -> Result<Vec<ScanPage>> {
                self.inner.batch_scan(ranges, limits).await
            }
        }

        impl WriteTxn for TrackingWriteTxn {
            fn protect(&mut self, keys: &[Bytes]) -> Result<()> {
                self.locked_reads
                    .lock()
                    .unwrap()
                    .extend(keys.iter().cloned());
                Ok(())
            }

            async fn get_for_update(&mut self, key: Bytes) -> Result<Option<Bytes>> {
                self.locked_reads.lock().unwrap().push(key.clone());
                self.inner.get(key).await
            }

            async fn batch_get_for_update(
                &mut self,
                keys: Vec<Bytes>,
            ) -> Result<Vec<Option<Bytes>>> {
                self.locked_reads
                    .lock()
                    .unwrap()
                    .extend(keys.iter().cloned());
                self.inner.batch_get(keys).await
            }

            async fn put(&mut self, _k: Bytes, _v: Bytes) -> Result<()> {
                Ok(())
            }

            async fn delete(&mut self, _k: Bytes) -> Result<()> {
                Ok(())
            }

            async fn batch_mutate(&mut self, _m: Vec<Mutation>) -> Result<()> {
                Ok(())
            }

            async fn clear_range(&mut self, _r: &KeyRange) -> Result<()> {
                Ok(())
            }

            async fn commit_with(self, _start: CommitStart) -> Result<()> {
                Ok(())
            }

            async fn rollback(self) {}
        }

        let index = LogicalIndexId::new(13).unwrap();
        let config = IndexConfig::new(1, Metric::L2).unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, index, config, [9; 32]).unwrap();
        let kernel = manifest.vector_kernel().unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let root_children = [
            (pk(2), ChildEntry::new(vec![0.0_f32])),
            (pk(3), ChildEntry::new(vec![10.0_f32])),
        ];
        let root_body =
            InternalBody::try_from_child_entries(&root_children, 1, &|| Ok(())).unwrap();
        let mut data = BTreeMap::new();
        for (key, value) in crate::storage::topology::header_entries(
            index,
            &tree,
            pk(1),
            PartitionHeader::new_internal(
                2,
                2,
                1,
                None,
                PartitionTransition::Ready,
                2,
                0,
                0,
                root_body.child_digest(),
            )
            .unwrap(),
        ) {
            data.insert(
                keys::encode_key(&key).unwrap(),
                codec.encode(&value).unwrap(),
            );
        }
        for (leaf, child) in root_children {
            data.insert(
                keys::child_entry_key(index, &tree, pk(1), leaf),
                codec.encode(&PersistentValue::ChildEntry(child)).unwrap(),
            );
            for (key, value) in crate::storage::topology::header_entries(
                index,
                &tree,
                leaf,
                PartitionHeader::new(1, 1, 1, Some(pk(1)), PartitionTransition::Ready).unwrap(),
            ) {
                data.insert(
                    keys::encode_key(&key).unwrap(),
                    codec.encode(&value).unwrap(),
                );
            }
        }
        let cache = PartitionCache::new(0);
        let query = kernel.preprocess(&[0.1]).unwrap();
        let tree_manifest_key = Bytes::from(keys::tree_manifest_key(index, &tree));
        let limits = HardLimits {
            max_key_bytes: 4096,
            max_value_bytes: 4096,
        };
        let budget = AdmissionBudget {
            max_mutations: 64,
            max_mutation_bytes: 65536,
            mutation_key_overhead_bytes: 0,
        };

        // Both beam = 2 and beam = 1 keep ALL descent authority reads plain
        // (`Snapshot`) and never read TreeManifest in steady state, preserving
        // ADR 0014 `DrainingSplit` conflict isolation until the chosen target
        // is locked in `warm_combined_for_update`.
        for beam in [2_u32, 1_u32] {
            let plain = Arc::new(Mutex::new(Vec::new()));
            let locked = Arc::new(Mutex::new(Vec::new()));
            let mut txn = WriteLogicalTxn::for_index(
                TrackingWriteTxn {
                    inner: MockReadTxn::new(data.clone()),
                    plain_reads: Arc::clone(&plain),
                    locked_reads: Arc::clone(&locked),
                },
                &manifest,
                limits,
                budget,
            );
            let (_, GroupedDescent::Routed(routes)) = super::descend_leaves_for_write_preprocessed(
                &mut txn,
                &tree,
                kernel,
                &[&query],
                beam,
                pk(1),
                &cache,
                None,
            )
            .await
            .unwrap() else {
                panic!("routed");
            };
            assert_eq!(routes[0].leaf(), pk(2));
            assert!(
                !plain.lock().unwrap().contains(&tree_manifest_key),
                "steady-state ensure_tree must not read TreeManifest (beam={beam})"
            );
            assert!(
                locked.lock().unwrap().is_empty(),
                "descent must keep all authority reads plain (beam={beam})"
            );
            txn.rollback().await;
        }

        // DrainingSplit redirect validation locks ONLY `Header(target)` and
        // NEVER locks `Header(source)`, preserving conflict isolation against
        // concurrent `relocate_split_raw_leaf_entries` batches (ADR 0014).
        // Under Invariant 3, `pk(1)` is a level-2 Ready root parenting `pk(2)`
        // (DrainingSplit { left: 3, right: 4 }) and its two ReceivingSplit targets.
        let mut draining_data = BTreeMap::new();
        let root_children = [
            (pk(2), ChildEntry::new(vec![0.0_f32])),
            (pk(3), ChildEntry::new(vec![5.0_f32])),
            (pk(4), ChildEntry::new(vec![10.0_f32])),
        ];
        let root_body =
            InternalBody::try_from_child_entries(&root_children, 1, &|| Ok(())).unwrap();
        let root_hdr = PartitionHeader::new_internal(
            2,
            3,
            1,
            None,
            PartitionTransition::Ready,
            3,
            0,
            0,
            root_body.child_digest(),
        )
        .unwrap();
        for (key, value) in crate::storage::topology::header_entries(index, &tree, pk(1), root_hdr)
        {
            draining_data.insert(
                keys::encode_key(&key).unwrap(),
                codec.encode(&value).unwrap(),
            );
        }
        for (child, entry) in &root_children {
            draining_data.insert(
                keys::child_entry_key(index, &tree, pk(1), *child),
                codec
                    .encode(&PersistentValue::ChildEntry(entry.clone()))
                    .unwrap(),
            );
        }
        for (key, value) in crate::storage::topology::header_entries(
            index,
            &tree,
            pk(2),
            PartitionHeader::new(
                1,
                4,
                2,
                Some(pk(1)),
                PartitionTransition::DrainingSplit {
                    left: pk(3),
                    right: pk(4),
                },
            )
            .unwrap(),
        ) {
            draining_data.insert(
                keys::encode_key(&key).unwrap(),
                codec.encode(&value).unwrap(),
            );
        }
        for (target, centroid) in [(pk(3), 0.0_f32), (pk(4), 10.0_f32)] {
            for (key, value) in crate::storage::topology::header_entries(
                index,
                &tree,
                target,
                PartitionHeader::new(
                    1,
                    0,
                    1,
                    Some(pk(1)),
                    PartitionTransition::ReceivingSplit { source: pk(2) },
                )
                .unwrap(),
            ) {
                draining_data.insert(
                    keys::encode_key(&key).unwrap(),
                    codec.encode(&value).unwrap(),
                );
            }
            draining_data.insert(
                keys::leaf_center_key(index, &tree, target),
                codec
                    .encode(&PersistentValue::LeafCenter(
                        crate::storage::values::LeafCenterValue::new(
                            crate::search::rabitq::LeafCenter::quantize(&[centroid]).unwrap(),
                        ),
                    ))
                    .unwrap(),
            );
        }
        let plain = Arc::new(Mutex::new(Vec::new()));
        let locked = Arc::new(Mutex::new(Vec::new()));
        let mut txn = WriteLogicalTxn::for_index(
            TrackingWriteTxn {
                inner: MockReadTxn::new(draining_data),
                plain_reads: Arc::clone(&plain),
                locked_reads: Arc::clone(&locked),
            },
            &manifest,
            limits,
            budget,
        );
        let (_, GroupedDescent::Routed(routes)) = super::descend_leaves_for_write_preprocessed(
            &mut txn,
            &tree,
            kernel,
            &[&query],
            1,
            pk(1),
            &cache,
            None,
        )
        .await
        .unwrap() else {
            panic!("routed");
        };
        assert_eq!(routes[0].leaf(), pk(3));
        let mut validation_keys = Vec::new();
        super::collect_write_validation_keys(&manifest, &tree, &routes, &mut validation_keys);
        assert_eq!(
            validation_keys,
            vec![crate::storage::keys::LogicalKey::Header {
                index,
                tree_key: tree.clone(),
                partition: pk(3),
            }]
        );
        super::validate_routes_for_write(&mut txn, &manifest, &tree, &routes)
            .await
            .expect("target ReceivingSplit header validates without locking source");
        let locked_bytes = locked.lock().unwrap().clone();
        assert_eq!(
            locked_bytes.as_slice(),
            &[Bytes::from(keys::header_key(index, &tree, pk(3)))]
        );
        assert!(
            !locked_bytes.contains(&Bytes::from(keys::header_key(index, &tree, pk(2)))),
            "DrainingSplit redirect must never lock Header(source)"
        );
        txn.rollback().await;
    }

    #[tokio::test]
    async fn single_body_wave_skips_incoming_owners_map_and_still_rejects_root_cycles() {
        let index = LogicalIndexId::new(14).unwrap();
        let config = IndexConfig::new(1, Metric::L2).unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, index, config, [3; 32]).unwrap();
        let kernel = manifest.vector_kernel().unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let codec = ValueCodec::for_index(&manifest);

        let children = [
            (pk(2), ChildEntry::new(vec![0.0_f32])),
            (pk(3), ChildEntry::new(vec![10.0_f32])),
            (pk(4), ChildEntry::new(vec![20.0_f32])),
        ];
        let body = InternalBody::try_from_child_entries(&children, 1, &|| Ok(())).unwrap();
        let root_header = PartitionHeader::new_internal(
            2,
            children.len() as u32,
            1,
            None,
            PartitionTransition::Ready,
            children.len() as u64,
            0,
            0,
            body.child_digest(),
        )
        .unwrap();
        let mut data = BTreeMap::new();
        for (child, entry) in &children {
            data.insert(
                keys::child_entry_key(index, &tree, pk(1), *child),
                codec
                    .encode(&PersistentValue::ChildEntry(entry.clone()))
                    .unwrap(),
            );
        }

        let query = kernel.preprocess(&[9.5]).unwrap();
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let mut incoming_owners = std::collections::HashMap::new();
        let mut ws = super::QueryWorkspace::default();
        let mut nearest = vec![super::NearestChildren::new(2)];
        super::score_wave_bodies(
            &mut reader,
            &manifest,
            kernel,
            &tree,
            pk(1),
            &[(pk(1), root_header)],
            &[vec![0]],
            &[&query],
            None,
            None,
            None,
            &mut ws,
            &mut incoming_owners,
            &mut nearest,
        )
        .await
        .expect("single-body wave succeeds");
        assert!(
            incoming_owners.is_empty(),
            "single-body wave must skip populating incoming_owners HashMap"
        );
        let best: Vec<_> = nearest.pop().unwrap().into_best().collect();
        assert_eq!(best[0].1, pk(3));

        // Corrupt child pointing back to ROOT still fails closed on the fast path.
        let cyclic = [(pk(1), ChildEntry::new(vec![0.0_f32]))];
        let cyclic_body = InternalBody::try_from_child_entries(&cyclic, 1, &|| Ok(())).unwrap();
        let cyclic_header = PartitionHeader::new_internal(
            2,
            1,
            1,
            None,
            PartitionTransition::Ready,
            1,
            0,
            0,
            cyclic_body.child_digest(),
        )
        .unwrap();
        let mut cyclic_data = BTreeMap::new();
        cyclic_data.insert(
            keys::child_entry_key(index, &tree, pk(1), pk(1)),
            codec
                .encode(&PersistentValue::ChildEntry(cyclic[0].1.clone()))
                .unwrap(),
        );
        let mut cyclic_reader = ReadLogicalTxn::for_index(MockReadTxn::new(cyclic_data), &manifest);
        let mut nearest = vec![super::NearestChildren::new(2)];
        let err = super::score_wave_bodies(
            &mut cyclic_reader,
            &manifest,
            kernel,
            &tree,
            pk(1),
            &[(pk(1), cyclic_header)],
            &[vec![0]],
            &[&query],
            None,
            None,
            None,
            &mut ws,
            &mut incoming_owners,
            &mut nearest,
        )
        .await
        .expect_err("root cycle must fail closed on single-body fast path");
        assert_eq!(err.kind(), ErrorKind::Corruption);
    }

    #[tokio::test]
    async fn hnsw_bookkeeping_does_not_overcharge_unselected_entries() {
        let index = LogicalIndexId::new(15).unwrap();
        let n = GRAPH_MIN_NODES;
        let config = IndexConfig::new(1, Metric::L2)
            .unwrap()
            .with_internal_partition_entries(1, n)
            .unwrap()
            .with_local_graph(LocalGraphConfig::new(4, 16, [5; 32]).unwrap());
        let manifest = IndexManifest::new(IndexLifecycle::Active, index, config, [7; 32]).unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let codec = ValueCodec::for_index(&manifest);
        let kernel = manifest.vector_kernel().unwrap();
        let metric_kernel = MetricKernel::new(1, Metric::L2).unwrap();

        let children: Vec<_> = (0..u64::from(n))
            .map(|i| (pk(100 + i), ChildEntry::new(vec![i as f32])))
            .collect();
        let body = InternalBody::try_from_child_entries(&children, 1, &|| Ok(())).unwrap();
        let header = PartitionHeader::new_internal(
            2,
            n,
            1,
            None,
            PartitionTransition::Ready,
            u64::from(n),
            1,
            u64::from(n),
            body.child_digest(),
        )
        .unwrap();
        let built = build_records(
            &body,
            metric_kernel,
            GraphSource {
                index,
                tree: &tree,
                parent: pk(1),
                header,
                parameters: manifest.config().local_graph().unwrap().parameters(),
            },
            64 * 1024 * 1024,
            &|| Ok(()),
        )
        .unwrap();

        let mut data = BTreeMap::new();
        for (key, value) in crate::storage::topology::header_entries(index, &tree, pk(1), header) {
            data.insert(
                keys::encode_key(&key).unwrap(),
                codec.encode(&value).unwrap(),
            );
        }
        let leaf_header =
            PartitionHeader::new(1, 0, 1, Some(pk(1)), PartitionTransition::Ready).unwrap();
        for (child, entry) in &children {
            data.insert(
                keys::child_entry_key(index, &tree, pk(1), *child),
                codec
                    .encode(&PersistentValue::ChildEntry(entry.clone()))
                    .unwrap(),
            );
            for (key, value) in
                crate::storage::topology::header_entries(index, &tree, *child, leaf_header)
            {
                data.insert(
                    keys::encode_key(&key).unwrap(),
                    codec.encode(&value).unwrap(),
                );
            }
        }
        data.insert(
            keys::graph_descriptor_key(index, &tree, pk(1)),
            codec
                .encode(&PersistentValue::GraphDescriptor(
                    built.records.descriptor.clone(),
                ))
                .unwrap(),
        );
        for (ordinal, chunk) in built.records.chunks() {
            data.insert(
                keys::graph_chunk_key(index, &tree, pk(1), ordinal),
                codec.encode(&PersistentValue::GraphChunk(chunk)).unwrap(),
            );
        }

        // Pre-warm the graph in PartitionCache, then route with a working-byte
        // ceiling strictly smaller than a full `128 * n` (131 KiB) + graph
        // bookkeeping charge on a cached hit: the fixed selected-candidate /
        // single-body bookkeeping fits cleanly.
        let cache = PartitionCache::new(64 * 1024 * 1024);
        let warm_control = RoutingExecution::for_tests(64 * 1024 * 1024);
        let query = kernel.preprocess(&[0.0]).unwrap();
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(data.clone()), &manifest);
        let _ = descend_grouped_with_beam(
            &mut reader,
            &manifest,
            kernel,
            &tree,
            pk(1),
            &[&query],
            1,
            Some(&cache),
            Some(&warm_control),
        )
        .await
        .expect("warm HNSW graph");

        // Tight ceiling below `128 * 1024` (131,072 bytes) fails under old
        // `128 * entry_count` over-charge even before loading the graph body!
        let old_overcharge = (n as usize) * 128;
        let tight_control = RoutingExecution::for_tests(old_overcharge - 1);
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let GroupedDescent::Routed(routes) = descend_grouped_with_beam(
            &mut reader,
            &manifest,
            kernel,
            &tree,
            pk(1),
            &[&query],
            1,
            Some(&cache),
            Some(&tight_control),
        )
        .await
        .expect("fixed HNSW bookkeeping succeeds under tight working-byte ceiling") else {
            panic!("expected routed result");
        };
        assert_eq!(routes[0].leaf(), pk(100));
    }

    /// A committed write-routing tree of `height` levels whose root holds two
    /// empty `Ready` internal partitions (pk 2 and pk 3, centroids 0 and 1)
    /// beside a chain of single-child internal partitions (pk 10, pk 11, ...;
    /// centroid 10) that ends at one leaf, returned with that leaf.
    fn empty_internal_sibling_tree(
        manifest: &IndexManifest,
        tree: &TreeKey,
        height: u32,
    ) -> (BTreeMap<Vec<u8>, Vec<u8>>, PartitionKey) {
        let index = manifest.logical_index_id();
        let codec = ValueCodec::for_index(manifest);
        let mut data = BTreeMap::new();
        let mut put = |key: &LogicalKey, value: &PersistentValue| {
            data.insert(keys::encode_key(key).unwrap(), codec.encode(value).unwrap());
        };
        put(
            &LogicalKey::TreeManifest {
                index,
                tree_key: tree.clone(),
            },
            &PersistentValue::TreeManifest(TreeManifest::new(pk(1))),
        );
        let mut internal = |partition, level, parent_hint, children: &[(PartitionKey, f32)]| {
            let children: Vec<_> = children
                .iter()
                .map(|&(child, centroid)| (child, ChildEntry::new(vec![centroid])))
                .collect();
            let body = InternalBody::try_from_child_entries(&children, 1, &|| Ok(())).unwrap();
            let header = PartitionHeader::new_internal(
                level,
                children.len() as u32,
                1,
                parent_hint,
                PartitionTransition::Ready,
                children.len() as u64,
                0,
                0,
                body.child_digest(),
            )
            .unwrap();
            for (key, value) in
                crate::storage::topology::header_entries(index, tree, partition, header)
            {
                put(&key, &value);
            }
            for (child, entry) in children {
                put(
                    &LogicalKey::ChildEntry {
                        index,
                        tree_key: tree.clone(),
                        partition,
                        child,
                    },
                    &PersistentValue::ChildEntry(entry),
                );
            }
        };
        internal(
            pk(1),
            height,
            None,
            &[(pk(2), 0.0), (pk(3), 1.0), (pk(10), 10.0)],
        );
        for empty in [pk(2), pk(3)] {
            internal(empty, height - 1, Some(pk(1)), &[]);
        }
        let (mut parent, mut child) = (pk(1), pk(10));
        for level in (2..height).rev() {
            let grandchild = pk(child.get() + 1);
            internal(child, level, Some(parent), &[(grandchild, 10.0)]);
            (parent, child) = (child, grandchild);
        }
        let leaf = PartitionHeader::new(1, 0, 1, Some(parent), PartitionTransition::Ready).unwrap();
        for (key, value) in crate::storage::topology::header_entries(index, tree, child, leaf) {
            put(&key, &value);
        }
        (data, child)
    }

    #[tokio::test]
    async fn write_descent_reroutes_around_an_empty_ready_internal_partition() {
        let index = LogicalIndexId::new(15).unwrap();
        let config = IndexConfig::new(1, Metric::L2).unwrap();
        let manifest = IndexManifest::new(IndexLifecycle::Active, index, config, [3; 32]).unwrap();
        let kernel = manifest.vector_kernel().unwrap();
        let tree = TreeKey::encode(&[], &[]).unwrap();
        let query = kernel.preprocess(&[0.0]).unwrap();

        // The beam at the empty partitions' level keeps only the nearest
        // child: `write_beam_width(1, 2) == 1` and `write_beam_width(4, 3) == 1`. The
        // reroute skips the other, nearer empty peer instead of bouncing
        // between the two.
        for (height, write_beam_size) in [(3, 1), (4, 4)] {
            let (data, leaf) = empty_internal_sibling_tree(&manifest, &tree, height);
            let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
            let GroupedDescent::Routed(routes) = descend_grouped_with_beam(
                &mut reader,
                &manifest,
                kernel,
                &tree,
                pk(1),
                &[&query],
                write_beam_size,
                None,
                None,
            )
            .await
            .unwrap() else {
                panic!("expected routed result");
            };
            assert_eq!(routes.len(), 1);
            assert_eq!(routes[0].leaf(), leaf, "height {height}");
        }

        // A root without children contradicts the merge-start witness fence.
        let codec = ValueCodec::for_index(&manifest);
        let mut data = BTreeMap::new();
        data.insert(
            keys::encode_key(&LogicalKey::TreeManifest {
                index,
                tree_key: tree.clone(),
            })
            .unwrap(),
            codec
                .encode(&PersistentValue::TreeManifest(TreeManifest::new(pk(1))))
                .unwrap(),
        );
        for (key, value) in crate::storage::topology::header_entries(
            index,
            &tree,
            pk(1),
            PartitionHeader::new(2, 0, 1, None, PartitionTransition::Ready).unwrap(),
        ) {
            data.insert(
                keys::encode_key(&key).unwrap(),
                codec.encode(&value).unwrap(),
            );
        }
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let error = descend_grouped_with_beam(
            &mut reader,
            &manifest,
            kernel,
            &tree,
            pk(1),
            &[&query],
            4,
            None,
            None,
        )
        .await
        .err()
        .expect("an empty root fails closed");
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }

    #[test]
    fn write_beam_width_caps_upper_levels() {
        use super::write_beam_width;
        assert_eq!(write_beam_width(0, 1), 1);
        assert_eq!(write_beam_width(1, 1), 1);
        assert_eq!(write_beam_width(1, 2), 1);
        assert_eq!(write_beam_width(2, 2), 1);
        assert_eq!(write_beam_width(4, 1), 4);
        assert_eq!(write_beam_width(4, 2), 2);
        assert_eq!(write_beam_width(4, 3), 1);
        assert_eq!(write_beam_width(8, 2), 2);
        assert_eq!(write_beam_width(8, 3), 2);
        assert_eq!(write_beam_width(8, 4), 1);
        for beam in [16_u32, 64, 192, 16_384] {
            assert_eq!(write_beam_width(beam, 1), beam);
            assert_eq!(write_beam_width(beam, 2), 2);
            assert_eq!(write_beam_width(beam, 3), 2);
            assert_eq!(write_beam_width(beam, 32), 1);
        }
    }
}
