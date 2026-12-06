//! Tree routing through stable and split-intermediate topology states.
//!
//! Routing descends one tree of a Logical Index from its stable root
//! Partition Key 1 to the Leaf Partition nearest to a preprocessed routing
//! vector. The expose-then-drain split protocol (ADR 0014) keeps every
//! committed state routable: a `Splitting` source still holds its complete
//! entry set, each `ReceivingSplit` target participates through its own
//! incoming reference, and a `DrainingSplit` source is covered by the exact
//! union of its body and its two persisted targets. The write path routes a
//! whole batch at once: one grouped descent per Tree Key shares the Tree
//! Manifest read and every visited internal partition's reads across all of
//! the batch's records, and one level's Child Entry bodies are scanned in
//! batched lockstep rounds rather than one serialized page stream per body.
//!
//! # Contract
//!
//! - **Empty-root growth.** A foreground write route lazily installs the
//!   tree's Tree Manifest and initial leaf root through
//!   [`tree_manifest::create_tree`]; concurrent first inserts race through the
//!   unique directory insertion, and the loser retries and observes the
//!   winner's tree. Reads never create a tree and route an absent tree to
//!   `None`.
//! - **Observed parents, no reverse pointers.** The descent carries the
//!   parent it observed for the routed leaf. Partitions persist no reverse
//!   parent pointer (ADR 0007), so the write route validates the carried
//!   observation by update-protecting the leaf Header and the incoming Child
//!   Entry before the mutation applies. A concurrent topology change to
//!   either key aborts the commit; the retried attempt reroutes from a fresh
//!   snapshot, which is deterministic because descent is a pure function of
//!   the snapshot and the canonical tie-breakers.
//! - **Split states.** A write-accepting leaf is `Ready`, `Splitting`, or
//!   `ReceivingSplit`. A `DrainingSplit` leaf accepts no writes: the route
//!   redirects to the nearer of the two persisted target centroids with the
//!   Partition Key tie-break, and the source's `DrainingSplit` state slot
//!   naming the target is update-protected instead of any parent edge —
//!   adjacent-level maintenance may hold the two edges in different parents,
//!   and a root split's targets have no parent edge until completion.
//!   A `DrainingSplit` internal partition is descended through the union of
//!   its own remaining Child Entries and both targets', whose exact ownership
//!   is disjoint and complete. An internal `ReceivingSplit` partition is
//!   never descended alone: its source still owns the unmigrated children,
//!   so routing resolves the split family through the target's persisted
//!   source reference.
//! - **Merge state.** A `Merging` partition never accepts a write descent:
//!   the route reselects the nearest `Ready` same-level candidate with the
//!   Partition Key tie-break — the merge drain's own target rule (ADR 0008) —
//!   and redirects a leaf descent or re-descends an internal hop there, so no
//!   insert enters the source and an upsert whose Record Location names the
//!   source relocates atomically. The reselected partition's own incoming
//!   edge at its observed parent is the validated reference. When no `Ready`
//!   candidate exists the grouped write descent reports it, and the
//!   operation retries under its bounded policy before surfacing
//!   `ContentionExhausted`. Search traversal instead visits the `Merging`
//!   source as an ordinary body (ADR 0006).
//! - **Bounded depth and work.** The root Header's level bounds the descent:
//!   every hop must descend exactly one level and a leaf is exactly level 1
//!   (ADR 0006), so hop count is bounded by the persisted root level and a
//!   level that fails to decrement — including any cycle — is Corruption.
//!   Each internal body scanned contributes its exact Header count of Child
//!   Entries in bounded pages; a count mismatch is Corruption. A merge
//!   reroute hop adds one bounded same-level candidate enumeration,
//!   proportional to that level's partition count and paged like the
//!   incoming-edge rediscovery (ADR 0007).
//! - **Fail closed.** A missing Header or centroid, a missing or disagreeing
//!   State on a non-`Ready` partition, a wrong-kind value, a level mismatch, an
//!   incomplete split family, or a malformed centroid is Corruption; malformed
//!   caller vectors are InvalidArgument. Under ADR 0019, steady-state `Ready`
//!   partitions trust their Header without reading `LogicalKey::State`, and
//!   HNSW-routed internal bodies validate unique parent ownership only for
//!   selected children; `Ready` Header/State consistency and tree-wide unique
//!   parent/child ownership are audited offline by `Index::verify`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::api::{Error, ErrorKind, LogicalIndexId, PartitionKey, Result};
use crate::runtime::routing_graph::RoutingExecution;
use crate::search::beam_width;
use crate::search::cache::graph::{BatchMemory, GraphBatch, QueryWorkspace, read_graph};
use crate::search::cache::{BodyRequest, PartitionCache, visit_internal_bodies};
use crate::search::numeric::{VectorKernel, compare_finite};
#[cfg(any(test, feature = "test-support"))]
use crate::storage::ReadLogicalTxn;
#[cfg(any(test, feature = "test-support"))]
use crate::storage::backend::ReadOps;
use crate::storage::backend::{ScanLimits, WriteTxn};
use crate::storage::keys::{LogicalKey, MAX_TREE_KEY_BYTES, TreeKey};
use crate::storage::values::{
    IndexManifest, PartitionCentroid, PartitionHeader, PartitionState, PartitionTransition,
    PersistentValue, TreeManifest, expect_centroid, expect_header, expect_state,
};
use crate::storage::{LogicalReader, WriteLogicalTxn, topology, tree_manifest};

/// The number of Child Entry candidates scanned per page during descent.
const CHILD_SCAN_PAGE: usize = 256;

/// The stable-topology route of one routing vector through one tree.
///
/// A Route is the observed descent outcome: the Leaf Partition the vector
/// routes to, its observed Header, and the observed parent whose Child Entry
/// is the leaf's one incoming topology reference. The carried parent
/// substitutes for a persistent reverse pointer (ADR 0007).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Route {
    leaf: PartitionKey,
    leaf_header: PartitionHeader,
    parent: Option<PartitionKey>,
    incoming: Incoming,
}

/// The incoming topology reference a write route update-protects.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Incoming {
    /// The leaf's Child Entry at the observed parent.
    ParentEdge,
    /// The draining source's persisted `DrainingSplit` state slot naming this
    /// leaf as a target.
    ///
    /// A drain redirect must not pin the target's Child Entry at a specific
    /// parent: adjacent-level maintenance may have moved the source edge and
    /// the target edge to different parents (ADR 0014). While the source
    /// drains, its state is the authoritative family reference, and
    /// completion deletes or converts it — aborting the write and forcing a
    /// fresh reroute. This also covers a root split, whose targets have no
    /// parent edge at all until root completion.
    SourceSlot(PartitionKey),
}

impl Route {
    /// Returns the Leaf Partition the vector routes to.
    #[must_use]
    pub const fn leaf(self) -> PartitionKey {
        self.leaf
    }

    /// Returns the observed leaf Header.
    #[must_use]
    pub const fn leaf_header(self) -> PartitionHeader {
        self.leaf_header
    }

    /// Returns the observed parent of the leaf, or `None` when the leaf is
    /// the tree root.
    #[must_use]
    pub const fn parent(self) -> Option<PartitionKey> {
        self.parent
    }

    /// Returns the draining split source whose state slot is this route's
    /// incoming reference, when the descent redirected around one.
    ///
    /// The mutation path offers the source to demand-driven maintenance: a
    /// write stream rerouted around a `DrainingSplit` leaf is exactly the
    /// relevant access that resumes its drain.
    #[must_use]
    pub(crate) const fn draining_source(self) -> Option<PartitionKey> {
        match self.incoming {
            Incoming::SourceSlot(source) => Some(source),
            Incoming::ParentEdge => None,
        }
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
    let kernel = kernel_for(manifest)?;
    let routing = kernel.preprocess(vector)?;
    let Some(tree) = tree_manifest::read_tree_manifest(txn, tree_key).await? else {
        return Ok(None);
    };
    Ok(Some(
        descend_one(txn, manifest, &kernel, tree_key, tree.root(), &routing, 1).await?,
    ))
}

/// Routes one caller vector through one tree for a foreground write.
///
/// The tree is created lazily when absent (empty-root growth). The returned
/// Route is validated for the mutation: the leaf Header and, for a non-root
/// leaf, the carried parent edge are update-protected, so a concurrent
/// topology change makes the commit fail with a retryable conflict and the
/// whole attempt reroutes from a fresh snapshot. A descent rerouted by a
/// `Merging` partition fails with `ContentionExhausted` when no `Ready`
/// same-level target exists — the single-vector shape has no retry layer,
/// unlike the grouped write path.
///
/// `started_at_unix_millis` seeds the persisted state-start time when this
/// route creates the tree; it is unused when the tree already exists.
#[cfg(any(test, feature = "test-support"))]
pub async fn route_leaf_for_write<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    vector: &[f32],
    started_at_unix_millis: u64,
) -> Result<Route> {
    route_leaf_for_write_with_beam(txn, tree_key, vector, started_at_unix_millis, 1).await
}

/// Routes one caller vector with an explicit write beam.
///
/// A beam wider than one explores several child paths at every internal level
/// and chooses the nearest terminal leaf among those paths. The vector is
/// still assigned to one leaf, and the same observed Header and incoming-edge
/// validation as [`route_leaf_for_write`] applies.
#[cfg(any(test, feature = "test-support"))]
pub async fn route_leaf_for_write_with_beam<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    vector: &[f32],
    started_at_unix_millis: u64,
    write_beam_size: u32,
) -> Result<Route> {
    if write_beam_size == 0 {
        return Err(Error::invalid_argument());
    }
    let manifest = txn.require_manifest()?;
    let kernel = kernel_for(manifest)?;
    let routing = kernel.preprocess(vector)?;
    let root = ensure_tree(txn, tree_key, started_at_unix_millis).await?;
    let route = descend_one(
        txn,
        manifest,
        &kernel,
        tree_key,
        root,
        &routing,
        write_beam_size,
    )
    .await?;
    validate_for_write(txn, manifest, tree_key, std::slice::from_ref(&route)).await?;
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

/// Routes one batch of preprocessed routing vectors through one tree for a
/// foreground write.
///
/// The batch shares one Tree Manifest read and one authority batch per visited
/// tree level instead of re-descending per record. On [`GroupedDescent::Routed`]
/// the returned Routes correspond to the input vectors by index, and every
/// *distinct* routed leaf is validated once in one batched update-protected
/// read: its Header and incoming reference are update-protected, so a
/// concurrent topology change aborts the commit and the whole attempt
/// reroutes from a fresh snapshot. [`GroupedDescent::NoReadyMergeTarget`]
/// carries no routes and validates nothing.
///
/// Every routing vector must be the exact output of
/// [`VectorKernel::preprocess`] under `kernel` for the bound Logical Index.
/// This is the foreground pre-mutation phase: internal bodies must still be
/// committed snapshot data. Only lazy creation of a new leaf root may have
/// staged writes. Never use this entry point after staging internal changes.
#[expect(
    clippy::too_many_arguments,
    reason = "snapshot routing inputs and operation control"
)]
pub(crate) async fn route_leaves_for_write_preprocessed<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    kernel: &VectorKernel,
    routings: &[&[f32]],
    started_at_unix_millis: u64,
    write_beam_size: u32,
    cache: &PartitionCache,
    control: Option<&RoutingExecution<'_>>,
) -> Result<GroupedDescent> {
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
        return Ok(GroupedDescent::Routed(Vec::new()));
    }
    let root = ensure_tree(txn, tree_key, started_at_unix_millis).await?;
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
    if let GroupedDescent::Routed(routes) = &descent {
        validate_for_write(txn, manifest, tree_key, routes).await?;
    }
    Ok(descent)
}

/// Returns the root of `tree_key`'s tree, lazily installing the tree when the
/// first foreground write discovers its absence.
async fn ensure_tree<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
    started_at_unix_millis: u64,
) -> Result<PartitionKey> {
    if let Some(tree) = read_tree_manifest_plain(txn, tree_key).await? {
        return Ok(tree.root());
    }
    tree_manifest::create_tree(txn, tree_key, started_at_unix_millis).await?;
    // Read-your-writes makes the just-installed directory entry visible. Its
    // absence would mean the transaction snapshot contradicts the unique
    // insertion this transaction just performed, which is a backend-contract
    // violation rather than a routing outcome.
    read_tree_manifest_plain(txn, tree_key)
        .await?
        .map(|tree| tree.root())
        .ok_or_else(|| Error::new(ErrorKind::Corruption))
}

/// Reads one Tree Manifest from a write transaction without establishing a
/// conflict on the directory key.
///
/// Foreground routes must not update-protect the allocator key: reserving
/// Partition Keys for a split update-protects the same key, and locking it on
/// every mutation would serialize unrelated foreground writes against
/// maintenance. Tree identity is instead protected by the leaf Header and
/// incoming-edge conflicts established during validation.
async fn read_tree_manifest_plain<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    tree_key: &TreeKey,
) -> Result<Option<TreeManifest>> {
    let index = txn.require_manifest()?.logical_index_id();
    // Every tree starts at the same Partition Key. Read the directory and the
    // root Header together; descent reuses the transaction's read cache and
    // skips `LogicalKey::State` while the root is `Ready` (ADR 0019).
    let partition = topology::root_partition();
    let values = txn
        .batch_get(vec![
            LogicalKey::TreeManifest {
                index,
                tree_key: tree_key.clone(),
            },
            LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition,
            },
        ])
        .await?;
    match values
        .into_iter()
        .next()
        .ok_or_else(|| Error::new(ErrorKind::Backend))?
    {
        Some(PersistentValue::TreeManifest(tree)) => Ok(Some(tree)),
        // The codec decodes a directory key only as a Tree Manifest, so a
        // different value kind is unreachable but must stay fail-closed.
        Some(_) => Err(Error::new(ErrorKind::Corruption)),
        None => Ok(None),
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

/// Validates that the root partition carries a legal root state.
///
/// The root is the one searchable entry point: it is never a split target
/// and never merges, matching the search traversal contract.
fn check_root_state(
    root: PartitionKey,
    partition: PartitionKey,
    state: PartitionTransition,
) -> Result<()> {
    if partition == root
        && matches!(
            state,
            PartitionTransition::ReceivingSplit { .. } | PartitionTransition::Merging { .. }
        )
    {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok(())
}

/// Descends from `root` to the write-accepting leaf nearest to `routing`,
/// carrying the observed parent.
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
    parent: Option<PartitionKey>,
    distance: f64,
}

// Select per internal body's snapshot-authoritative node count, not index records.
const WRITE_HNSW_MIN_NODES: u32 = 1024;
const _: () = assert!(WRITE_HNSW_MIN_NODES >= crate::storage::values::GRAPH_MIN_NODES);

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
                parent: None,
                distance: 0.0,
            })
            .collect(),
    )]);
    let mut expected_level: Option<u32> = None;
    // Track the owner of every child reference observed during the descent
    // (all scanned children on exact bodies and HNSW-selected children on
    // graph-routed bodies; unselected sibling ownership is audited offline by
    // `Index::verify`, ADR 0019). The same edge may be revisited through a
    // split-family sideways hop, but a child referenced by two different bodies
    // violates the tree invariant.
    let mut incoming_owners = HashMap::from([(root, root)]);
    let mut write_workspace = QueryWorkspace::default();

    while !pending.is_empty() {
        // Process one level as a wave. Descent is inductively level-uniform:
        // `pending` starts at `(root, None)` and `Hop::Children` enforces that
        // every internal hop in a wave descends to the same `next_level`.
        let mut wave = std::mem::take(&mut pending);

        let mut nearest = None;
        let mut child_level = None;
        // Every Child Entry body the wave's resolved hops ask for, collected
        // during resolution and then scanned in batched lockstep rounds, so
        // one level's bodies share each backend round trip. Split-family
        // hops can overlap: each body retains all requesting hop slots but
        // is scanned only once. Members stay grouped by hop without copying
        // their vectors or changing the candidates contributed by each path.
        let mut bodies: BTreeMap<PartitionKey, (PartitionHeader, Vec<usize>)> = BTreeMap::new();
        let mut scan_members: Vec<Vec<PendingBeamMember>> = Vec::new();
        // Read the complete current wave before doing any routing work. This
        // keeps authority reads proportional to tree depth while skipping
        // `LogicalKey::State` for `Ready` partitions (ADR 0019), and the
        // transaction-local cache handles a partition revisited by a
        // split-family sideways hop.
        let partitions: Vec<PartitionKey> = wave.keys().copied().collect();
        let mut authorities: HashMap<PartitionKey, (PartitionHeader, PartitionTransition)> =
            read_routing_authority_batch(
                reader,
                manifest.logical_index_id(),
                tree_key,
                &partitions,
            )
            .await?
            .into_iter()
            .zip(&partitions)
            .map(|(authority, partition)| (*partition, authority))
            .collect();
        while let Some((partition, members)) = wave.pop_first() {
            // A partition re-added by a sideways or merge hop during this wave
            // was not in its batch and is read on demand.
            let (header, state) = match authorities.remove(&partition) {
                Some(authority) => authority,
                None => {
                    read_routing_authority(reader, manifest.logical_index_id(), tree_key, partition)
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
                (header, state),
            )
            .await?
            {
                Hop::Leaf(header) => {
                    for member in members {
                        consider_write_route(
                            &mut routes,
                            member.member,
                            member.distance,
                            Route {
                                leaf: partition,
                                leaf_header: header,
                                parent: member.parent,
                                incoming: Incoming::ParentEdge,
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
                            &mut routes,
                            member.member,
                            distance,
                            Route {
                                leaf: target.partition,
                                leaf_header: target.header,
                                parent: member.parent,
                                incoming: Incoming::SourceSlot(source),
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
                                usize::try_from(beam_width(write_beam_size, next_level))
                                    .unwrap_or(usize::MAX),
                            );
                            routings.len()
                        ]
                    });
                    // Scanning is deferred until the wave is fully resolved;
                    // the nearest candidates are then accumulated across every
                    // collected body of the level in batched lockstep rounds.
                    let slot = scan_members.len();
                    scan_members.push(members);
                    for (partition, header) in hop_bodies {
                        bodies
                            .entry(partition)
                            .or_insert_with(|| (header, Vec::new()))
                            .1
                            .push(slot);
                    }
                    debug_assert!(
                        expected_level.is_none_or(|level| level > next_level),
                        "child level must descend"
                    );
                }
                Hop::Sideways(source) => {
                    wave.entry(source).or_default().extend(members);
                }
                Hop::MergeReroute { level, candidates } => {
                    for member in members {
                        let Some((distance, candidate)) = nearest_ready_candidate(
                            kernel,
                            routings[member.member],
                            partition,
                            &candidates,
                        )?
                        else {
                            return Ok(GroupedDescent::NoReadyMergeTarget);
                        };
                        if level == 1 {
                            consider_write_route(
                                &mut routes,
                                member.member,
                                distance,
                                Route {
                                    leaf: candidate.partition(),
                                    leaf_header: *candidate.header(),
                                    parent: Some(candidate.parent()),
                                    incoming: Incoming::ParentEdge,
                                },
                            );
                        } else {
                            debug_assert_eq!(expected_level, Some(level));
                            wave.entry(candidate.partition()).or_default().push(
                                PendingBeamMember {
                                    member: member.member,
                                    parent: Some(candidate.parent()),
                                    distance,
                                },
                            );
                        }
                    }
                }
            }
        }

        // The wave's hops are resolved; now every collected Child Entry body
        // is scanned in batched lockstep rounds, feeding the shared per-vector
        // beams and the dual-ownership check exactly as a sequential scan did.
        if !bodies.is_empty() {
            let (bodies, body_slots): (Vec<_>, Vec<_>) = bodies
                .into_iter()
                .map(|(partition, (header, slots))| ((partition, header), slots))
                .unzip();
            // Overlapping split-family hops can request the same body for
            // one record more than once. Score each record once per entry,
            // retaining its multiplicity in the beam's candidate multiset.
            let body_members: Vec<Vec<(usize, usize)>> = body_slots
                .into_iter()
                .map(|slots| {
                    let mut members: Vec<usize> = slots
                        .into_iter()
                        .flat_map(|slot| scan_members[slot].iter().map(|member| member.member))
                        .collect();
                    members.sort_unstable();
                    members
                        .chunk_by(|a, b| a == b)
                        .map(|group| (group[0], group.len()))
                        .collect()
                })
                .collect();
            drop(scan_members);
            let nearest = nearest
                .as_mut()
                .ok_or_else(|| Error::new(ErrorKind::Backend))?;
            let graph_route = cache.zip(control).filter(|_| {
                manifest.config().local_graph().is_some()
                    && bodies
                        .iter()
                        .any(|(_, header)| header.entry_count() >= WRITE_HNSW_MIN_NODES)
            });
            // Keep the ordinary exact arm allocation-free beyond its existing
            // wave state. Mixed waves batch all exact-scored bodies (including
            // empty split-family bodies) together in one lockstep scan.
            let mut exact_indices = None;
            let mut exact_bodies = None;
            if let Some((cache, control)) = graph_route {
                control.checkpoint()?;
                // Charge borrowed query vectors and wave bookkeeping in addition
                // to the one graph body/scratch admitted by read_graph.
                let limit = || Error::new(ErrorKind::LimitExceeded);
                let dimension = manifest.config().dimension();
                let per_query = dimension
                    .checked_mul(size_of::<f32>())
                    .and_then(|bytes| {
                        (write_beam_size as usize)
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
                let bookkeeping = bodies.iter().try_fold(query_bytes, |bytes, (_, header)| {
                    (header.entry_count() as usize)
                        .checked_mul(128)
                        .and_then(|entry_bytes| bytes.checked_add(entry_bytes))
                        .ok_or_else(limit)
                })?;
                control
                    .working_byte_limit()
                    .checked_sub(bookkeeping)
                    .ok_or_else(limit)?;

                // Read committed pre-mutation inputs only; validate ownership
                // of HNSW-selected children and retain normal final validation
                // (unselected sibling ownership is audited offline, ADR 0019).
                let mut exact_idx = Vec::new();
                let mut exact_body = Vec::new();
                let mut graph_indices = Vec::new();
                for (index, &(partition, header)) in bodies.iter().enumerate() {
                    if header.entry_count() >= WRITE_HNSW_MIN_NODES {
                        graph_indices.push(index);
                    } else {
                        exact_idx.push(index);
                        exact_body.push((partition, header));
                    }
                }
                exact_indices = Some(exact_idx);
                exact_bodies = Some(exact_body);

                let check = || control.checkpoint();
                let body_req = |index: usize| BodyRequest {
                    tree_key,
                    partition: bodies[index].0,
                    header: &bodies[index].1,
                };
                let mut graph_batch = if graph_indices.len() >= 2 {
                    let requests: Vec<_> = graph_indices.iter().map(|&i| body_req(i)).collect();
                    Some(
                        GraphBatch::prepare(
                            reader,
                            cache,
                            manifest,
                            &requests,
                            control.working_byte_limit(),
                            bookkeeping,
                            &check,
                        )
                        .await?,
                    )
                } else {
                    None
                };
                for &index in &graph_indices {
                    let body = bodies[index].0;
                    let members = &body_members[index];
                    let beam = members
                        .first()
                        .map_or(1, |&(member, _)| nearest[member].beam);
                    let read = if let Some(batch) = &mut graph_batch {
                        let mem = BatchMemory::fixed(
                            control.working_byte_limit(),
                            bookkeeping,
                            write_workspace.allocated_bytes(),
                        );
                        batch.next_read(reader, mem, &check).await?
                    } else {
                        read_graph(
                            reader,
                            cache,
                            manifest,
                            body_req(index),
                            control.working_byte_limit(),
                            bookkeeping,
                            &check,
                        )
                        .await?
                    };
                    let mut duplicate_owner = false;
                    let (_graph, returned_workspace) = control
                        .route_write_graph_read(
                            cache,
                            dimension,
                            read,
                            routings,
                            members,
                            beam,
                            std::mem::take(&mut write_workspace),
                            |member, repetitions, child, distance| {
                                if incoming_owners
                                    .insert(child, body)
                                    .is_some_and(|owner| owner != body)
                                {
                                    duplicate_owner = true;
                                }
                                for _ in 0..repetitions {
                                    nearest[member].consider(distance, child, body);
                                }
                            },
                        )
                        .await?;
                    write_workspace = returned_workspace;
                    if duplicate_owner {
                        return Err(Error::new(ErrorKind::Corruption));
                    }
                }
            }
            let scan = exact_bodies.as_deref().unwrap_or(&bodies);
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
                        if incoming_owners
                            .insert(child, body)
                            .is_some_and(|owner| owner != body)
                        {
                            return Err(Error::new(ErrorKind::Corruption));
                        }
                        // Queries came from preprocess; Child Entry decoding checked
                        // centroid dimensions and finite components before either
                        // streaming them or filling the epoch-validated body cache.
                        // Reuse those invariants across all distances in this body.
                        for &(member, repetitions) in &body_members[index] {
                            let distance =
                                kernel.placement_distance_validated(routings[member], centroid);
                            for _ in 0..repetitions {
                                nearest[member].consider(distance, child, body);
                            }
                        }
                        Ok(())
                    },
                )
                .await?;
            }
        }

        // Child candidates from this wave become the next wave only after the
        // global per-vector beam has been selected.
        if let Some(next_level) = child_level {
            let nearest = nearest.ok_or_else(|| Error::new(ErrorKind::Backend))?;
            for (member, slot) in nearest.into_iter().enumerate() {
                for (distance, child, owner) in slot.into_best() {
                    pending.entry(child).or_default().push(PendingBeamMember {
                        member,
                        parent: Some(owner),
                        distance,
                    });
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

    fn consider(&mut self, distance: f64, child: PartitionKey, owner: PartitionKey) {
        let candidate = WriteChildCandidate {
            distance,
            child,
            owner,
        };
        if self.best.len() < self.beam {
            self.best.push(candidate);
        } else if let Some(mut worst) = self.best.peek_mut()
            && candidate < *worst
        {
            *worst = candidate;
        }
    }

    fn into_best(self) -> impl Iterator<Item = (f64, PartitionKey, PartitionKey)> {
        self.best
            .into_sorted_vec()
            .into_iter()
            .map(|candidate| (candidate.distance, candidate.child, candidate.owner))
    }
}

/// One candidate retained by the bounded write beam. The heap's greatest
/// element is the worst candidate, so a better candidate can replace it in
/// logarithmic time without shifting a sorted vector on every scan.
#[derive(Clone, Copy, Debug)]
struct WriteChildCandidate {
    distance: f64,
    child: PartitionKey,
    owner: PartitionKey,
}

impl Ord for WriteChildCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        compare_finite(self.distance, other.distance)
            .then_with(|| self.child.cmp(&other.child))
            .then_with(|| self.owner.cmp(&other.owner))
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
    /// A write-accepting leaf — `Ready`, `Splitting`, or `ReceivingSplit` —
    /// ends the descent here.
    Leaf(PartitionHeader),
    /// A draining leaf accepts no writes: each vector redirects to its nearer
    /// persisted target, sharing the source's observed parent or root target
    /// slot. Both targets' authority values were read in one batch.
    DrainRedirect {
        /// The draining source whose state slot is the redirect's incoming
        /// reference.
        source: PartitionKey,
        /// The left target's validated authority values.
        left: DrainTarget,
        /// The right target's validated authority values.
        right: DrainTarget,
    },
    /// Descend one level across the exact Child Entry union of these
    /// candidate bodies: the partition itself for stable or splitting
    /// descent, or its whole draining split family, source first.
    Children {
        /// The bodies whose Child Entry union covers this hop.
        bodies: Vec<(PartitionKey, PartitionHeader)>,
        /// The level every child of this hop must sit at.
        next_level: u32,
    },
    /// An internal `ReceivingSplit` target is never descended alone while its
    /// source still holds every entry: re-descend from the source at the same
    /// level.
    Sideways(PartitionKey),
    /// A `Merging` partition is never descended into for writes: each vector
    /// reselects the nearest `Ready` same-level candidate — the merge drain's
    /// own target rule (ADR 0008) — and redirects (leaf) or re-descends
    /// (internal) there. Carries every same-level candidate, including the
    /// source itself and non-Ready partitions, both excluded at selection.
    MergeReroute {
        /// The level the merging partition and its candidates sit at.
        level: u32,
        /// Every same-level candidate under the descent's snapshot.
        candidates: Vec<topology::LevelCandidate>,
    },
}

/// One draining leaf's redirect target with its validated authority values.
struct DrainTarget {
    partition: PartitionKey,
    header: PartitionHeader,
    centroid: PartitionCentroid,
}

/// Resolves one split-aware hop from an authority pair already read by the
/// caller. This state-machine body serves both the single-vector read descent
/// and the grouped write descent; batching changes only how the snapshot pair
/// arrives.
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
    authority: (PartitionHeader, PartitionTransition),
) -> Result<Hop> {
    let (header, state) = authority;
    let index = manifest.logical_index_id();
    check_level(&header, expected_level)?;
    check_root_state(root, partition, state)?;
    // A write-accepting leaf — Ready, Splitting, or ReceivingSplit — is the
    // descent's end.
    if header.level() == 1 && header.state().accepts_writes() {
        return Ok(Hop::Leaf(header));
    }
    match state {
        PartitionTransition::Ready { .. } | PartitionTransition::Splitting { .. } => {
            // A Splitting source still holds its complete child set; its
            // empty targets are correctly skipped until draining starts.
            Ok(Hop::Children {
                bodies: vec![(partition, header)],
                next_level: header.level() - 1,
            })
        }
        PartitionTransition::ReceivingSplit { source, .. } => {
            // An internal target is never descended alone: its source still
            // owns the unmigrated children, so the split family is resolved
            // through the persisted source reference. A `Ready` source Header
            // synthesizes `Ready` without reading `State` and fails closed
            // immediately below.
            let (source_header, source_state) =
                read_routing_authority(reader, index, tree_key, source).await?;
            match source_state {
                PartitionTransition::Splitting { .. } => {
                    // The source still holds every entry; the target is empty
                    // and contributes nothing.
                    Ok(Hop::Sideways(source))
                }
                PartitionTransition::DrainingSplit { left, right, .. } => Ok(Hop::Children {
                    bodies: split_family_bodies(
                        reader,
                        manifest,
                        tree_key,
                        source,
                        source_header,
                        [left, right],
                        header.level(),
                    )
                    .await?,
                    next_level: header.level() - 1,
                }),
                _ => Err(Error::new(ErrorKind::Corruption)),
            }
        }
        PartitionTransition::DrainingSplit { left, right, .. } => {
            if header.level() == 1 {
                return drain_redirect(reader, manifest, tree_key, partition, left, right).await;
            }
            // The exact union of the source body and both targets covers the
            // source's original children.
            Ok(Hop::Children {
                bodies: split_family_bodies(
                    reader,
                    manifest,
                    tree_key,
                    partition,
                    header,
                    [left, right],
                    header.level(),
                )
                .await?,
                next_level: header.level() - 1,
            })
        }
        PartitionTransition::Merging { .. } => {
            // A Merging partition accepts no write descent: its entries are
            // leaving for reselected Ready targets, so the route reselects
            // under current topology — the merge drain's own rule (ADR 0008).
            let candidates =
                topology::same_level_candidates(reader, manifest, tree_key, header.level()).await?;
            Ok(Hop::MergeReroute {
                level: header.level(),
                candidates,
            })
        }
    }
}

/// Resolves one draining leaf's redirect, reading both targets' Centroids and
/// Headers in one batched call and validating the complete split family.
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
            LogicalKey::Centroid {
                index,
                tree_key: tree_key.clone(),
                partition: left,
            },
            LogicalKey::Centroid {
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
    let (Some(left_centroid), Some(right_centroid), Some(left_header), Some(right_header)) =
        (values.next(), values.next(), values.next(), values.next())
    else {
        // The typed batch read returns exactly one value per input key.
        return Err(Error::new(ErrorKind::Backend));
    };
    let read_target = |partition, centroid, header| -> Result<DrainTarget> {
        let centroid =
            expect_centroid(centroid)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let header = expect_header(header)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        if header.level() != 1 || header.state() != PartitionState::ReceivingSplit {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(DrainTarget {
            partition,
            header,
            centroid,
        })
    };
    Ok(Hop::DrainRedirect {
        source,
        left: read_target(left, left_centroid, left_header)?,
        right: read_target(right, right_centroid, right_header)?,
    })
}

/// Chooses the nearer of one draining leaf's two persisted targets, returning
/// its routing distance with the target.
///
/// The persisted target centroids are routing models learned at exposure;
/// exact movement, not centroid freshness, preserves membership (ADR 0014).
fn nearer_redirect_target<'a>(
    kernel: &VectorKernel,
    routing: &[f32],
    left: &'a DrainTarget,
    right: &'a DrainTarget,
) -> Result<(f64, &'a DrainTarget)> {
    let dim = kernel.dimension();
    if routing.len() != dim
        || left.centroid.components().len() != dim
        || right.centroid.components().len() != dim
    {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let left_distance = kernel.placement_distance_validated(routing, left.centroid.components());
    let right_distance = kernel.placement_distance_validated(routing, right.centroid.components());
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
    let mut values = reader
        .batch_get(
            targets
                .map(|target| LogicalKey::Header {
                    index,
                    tree_key: tree_key.clone(),
                    partition: target,
                })
                .into(),
        )
        .await?
        .into_iter();
    let mut bodies = Vec::with_capacity(3);
    bodies.push((source, source_header));
    for target in targets {
        let Some(value) = values.next() else {
            // The typed batch read returns exactly one value per input key.
            return Err(Error::new(ErrorKind::Backend));
        };
        let header = expect_header(value)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        if header.level() != level || header.state() != PartitionState::ReceivingSplit {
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
/// `begin_split` reserves the left target first.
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

/// Selects the nearest legal merge target for one routing-space vector: a
/// `Ready` candidate other than the source, nearer routing distance first
/// with the Partition Key tie-break — ADR 0008's canonical reselection rule,
/// shared by the merge drain and the write descent's merge redirect.
/// Returns the selected routing distance with the candidate.
///
/// Persisted candidate centroids are routing models, so kernel errors here
/// are fail-closed Corruption rather than caller error.
pub(crate) fn nearest_ready_candidate<'c>(
    kernel: &VectorKernel,
    routing: &[f32],
    source: PartitionKey,
    candidates: &'c [topology::LevelCandidate],
) -> Result<Option<(f64, &'c topology::LevelCandidate)>> {
    let dim = kernel.dimension();
    if routing.len() != dim {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let mut best: Option<(f64, PartitionKey, &topology::LevelCandidate)> = None;
    for candidate in candidates {
        if !candidate.is_legal_merge_target(source) {
            continue;
        }
        let centroid = candidate.centroid();
        if centroid.len() != dim {
            return Err(Error::new(ErrorKind::Corruption));
        }
        let distance = kernel.placement_distance_validated(routing, centroid);
        if best
            .as_ref()
            .is_none_or(|&(best_distance, best_partition, _)| {
                beats(
                    distance,
                    candidate.partition(),
                    (best_distance, best_partition),
                )
            })
        {
            best = Some((distance, candidate.partition(), candidate));
        }
    }
    Ok(best.map(|(distance, _, candidate)| (distance, candidate)))
}

/// Builds the page bounds for a Child Entry scan during descent.
///
/// The byte limit covers one page of worst-case entries at the index
/// dimension — 28 fixed key bytes plus the canonical Tree Key, and 8 + 4
/// payload bytes plus value framing per entry — so a legal page is never
/// byte-truncated before its item limit.
fn child_scan_limits(dimension: usize) -> Result<ScanLimits> {
    let vector_bytes = dimension
        .checked_mul(4)
        .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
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

/// Validates every distinct carried route observation for the mutation that
/// applies next, in one batched update-protected read.
///
/// The update-protected reads establish exactly the conflicts that keep the
/// observed membership legal: each leaf Header, whose count and epoch the
/// mutation changes and whose state must still accept writes (`Ready`,
/// `Splitting`, or `ReceivingSplit`), and the leaf's incoming reference. A
/// directly routed leaf protects its Child Entry at the observed parent (ADR
/// 0007). A drain-redirected leaf instead protects the source's
/// `DrainingSplit` state slot naming it: adjacent-level maintenance may have
/// moved the source edge and the target edge to different parents, so no
/// single parent edge is authoritative for the redirect (ADR 0014). Either
/// way, a concurrent topology change aborts the commit and the retried
/// attempt reroutes from a fresh snapshot. The values still match the carried
/// observations because both were read from this transaction's snapshot; the
/// fail-closed checks guard that contract.
///
/// One snapshot gives each leaf exactly one incoming reference, but a split
/// target is reachable both through its own parent edge and through a
/// draining source's redirect; each distinct reference is validated once, in
/// first-appearance route order.
async fn validate_for_write<T: WriteTxn>(
    txn: &mut WriteLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    tree_key: &TreeKey,
    routes: &[Route],
) -> Result<()> {
    let index = manifest.logical_index_id();
    let mut validated = BTreeSet::new();
    let mut distinct = Vec::new();
    for route in routes {
        if validated.insert((route.leaf(), route.incoming)) {
            distinct.push(route);
        }
    }
    let mut keys = Vec::with_capacity(2 * distinct.len());
    for route in &distinct {
        keys.push(LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition: route.leaf(),
        });
        match route.incoming {
            Incoming::ParentEdge => {
                // The tree root has no incoming edge.
                if let Some(parent) = route.parent {
                    keys.push(LogicalKey::ChildEntry {
                        index,
                        tree_key: tree_key.clone(),
                        partition: parent,
                        child: route.leaf(),
                    });
                }
            }
            Incoming::SourceSlot(source) => keys.push(LogicalKey::State {
                index,
                tree_key: tree_key.clone(),
                partition: source,
            }),
        }
    }
    let mut values = txn.batch_get_for_update(keys).await?.into_iter();
    for route in distinct {
        let Some(header_value) = values.next() else {
            // The typed batch read returns exactly one value per input key.
            return Err(Error::new(ErrorKind::Backend));
        };
        match header_value {
            Some(PersistentValue::PartitionHeader(header))
                if header.level() == 1 && header.state().accepts_writes() => {}
            _ => return Err(Error::new(ErrorKind::Corruption)),
        }
        match route.incoming {
            Incoming::ParentEdge => {
                // The tree root has no incoming edge.
                if route.parent.is_some() {
                    let Some(edge_value) = values.next() else {
                        // The typed batch read returns one value per input key.
                        return Err(Error::new(ErrorKind::Backend));
                    };
                    match edge_value {
                        Some(PersistentValue::ChildEntry(entry))
                            if entry.child() == route.leaf() => {}
                        _ => return Err(Error::new(ErrorKind::Corruption)),
                    }
                }
            }
            Incoming::SourceSlot(_) => {
                let Some(state_value) = values.next() else {
                    // The typed batch read returns one value per input key.
                    return Err(Error::new(ErrorKind::Backend));
                };
                match state_value {
                    Some(PersistentValue::PartitionState(PartitionTransition::DrainingSplit {
                        left,
                        right,
                        ..
                    })) if route.leaf() == left || route.leaf() == right => {}
                    _ => return Err(Error::new(ErrorKind::Corruption)),
                }
            }
        }
    }
    Ok(())
}

/// Builds the vector kernel for the bound Logical Index.
pub(crate) fn kernel_for(manifest: &IndexManifest) -> Result<VectorKernel> {
    VectorKernel::new(
        manifest.config().dimension(),
        manifest.config().metric(),
        *manifest.rotation_seed(),
    )
}

/// Decodes one `LogicalKey::State` value and fails closed if missing or
/// disagreeing with `expected`.
fn decode_matching_state(
    value: Option<PersistentValue>,
    expected: PartitionState,
) -> Result<PartitionTransition> {
    let state = expect_state(value)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    if state.state() != expected {
        return Err(Error::new(ErrorKind::Corruption));
    }
    Ok(state)
}

/// Reads and validates one non-`Ready` partition's `LogicalKey::State`.
async fn read_matching_state<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
    expected: PartitionState,
) -> Result<PartitionTransition> {
    let value = reader
        .get(LogicalKey::State {
            index,
            tree_key: tree_key.clone(),
            partition,
        })
        .await?;
    decode_matching_state(value, expected)
}

/// Reads one visited partition's routing authority on demand, skipping
/// `LogicalKey::State` when the Header reports steady-state `Ready` (ADR 0019).
///
/// Any non-`Ready` Header fetches `LogicalKey::State` and validates
/// `state.state() == header.state()` fail-closed as `Corruption`.
async fn read_routing_authority<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partition: PartitionKey,
) -> Result<(PartitionHeader, PartitionTransition)> {
    let header = expect_header(
        reader
            .get(LogicalKey::Header {
                index,
                tree_key: tree_key.clone(),
                partition,
            })
            .await?,
    )?
    .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
    if header.state() == PartitionState::Ready {
        return Ok((
            header,
            PartitionTransition::Ready {
                started_at_unix_millis: 0,
            },
        ));
    }
    let state = read_matching_state(reader, index, tree_key, partition, header.state()).await?;
    Ok((header, state))
}

/// Reads routing authorities for one distinct partition wave, skipping
/// `LogicalKey::State` for steady-state `Ready` partitions (ADR 0019).
///
/// Reads only `LogicalKey::Header` for every partition in the wave first
/// (`get` for a single partition, `batch_get` for multi-partition waves), then
/// reads `LogicalKey::State` only for partitions whose Header is non-`Ready`
/// and validates `state.state() == header.state()` fail-closed as `Corruption`.
async fn read_routing_authority_batch<R: LogicalReader>(
    reader: &mut R,
    index: LogicalIndexId,
    tree_key: &TreeKey,
    partitions: &[PartitionKey],
) -> Result<Vec<(PartitionHeader, PartitionTransition)>> {
    match partitions {
        [] => return Ok(Vec::new()),
        &[partition] => {
            return Ok(vec![
                read_routing_authority(reader, index, tree_key, partition).await?,
            ]);
        }
        _ => {}
    }
    let header_keys: Vec<LogicalKey> = partitions
        .iter()
        .map(|&partition| LogicalKey::Header {
            index,
            tree_key: tree_key.clone(),
            partition,
        })
        .collect();
    let header_values = reader.batch_get(header_keys).await?;
    if header_values.len() != partitions.len() {
        return Err(Error::new(ErrorKind::Backend));
    }
    let mut authorities = Vec::with_capacity(partitions.len());
    let mut non_ready = Vec::new();
    for (slot, (&partition, value)) in partitions.iter().zip(header_values).enumerate() {
        let header = expect_header(value)?.ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        if header.state() != PartitionState::Ready {
            non_ready.push((slot, partition, header.state()));
        }
        authorities.push((
            header,
            PartitionTransition::Ready {
                started_at_unix_millis: 0,
            },
        ));
    }
    match non_ready.as_slice() {
        [] => {}
        &[(slot, partition, expected_state)] => {
            authorities[slot].1 =
                read_matching_state(reader, index, tree_key, partition, expected_state).await?;
        }
        _ => {
            let state_keys: Vec<LogicalKey> = non_ready
                .iter()
                .map(|&(_, partition, _)| LogicalKey::State {
                    index,
                    tree_key: tree_key.clone(),
                    partition,
                })
                .collect();
            let state_values = reader.batch_get(state_keys).await?;
            if state_values.len() != non_ready.len() {
                return Err(Error::new(ErrorKind::Backend));
            }
            for ((slot, _, expected_state), value) in non_ready.into_iter().zip(state_values) {
                authorities[slot].1 = decode_matching_state(value, expected_state)?;
            }
        }
    }
    Ok(authorities)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::api::{
        Error, ErrorKind, IndexConfig, LocalGraphConfig, LogicalIndexId, MAX_DIMENSION, Metric,
    };
    use crate::runtime::routing_graph::RoutingExecution;
    use crate::search::cache::{
        CacheKey, CachedBody, InternalBody, PartitionCache, PartitionKind, visit_internal_bodies,
    };
    use crate::search::local_hnsw::persistence::{GraphSource, build_records};
    use crate::search::numeric::MetricKernel;
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::{self, MAX_TREE_KEY_BYTES, TreeKey};
    use crate::storage::test_support::{MockReadTxn, pk};
    use crate::storage::values::{
        ChildEntry, IndexLifecycle, IndexManifest, PartitionHeader, PartitionState,
        PersistentValue, ValueCodec,
    };

    use super::{
        CHILD_SCAN_PAGE, GroupedDescent, WRITE_HNSW_MIN_NODES, child_scan_limits,
        descend_grouped_with_beam, kernel_for,
    };

    #[test]
    fn child_scan_limits_covers_all_supported_dimensions() {
        for dimension in [1, 128, 768, 1_536, MAX_DIMENSION] {
            let limits = child_scan_limits(dimension).expect("valid scan limits");
            assert_eq!(limits.item_limit, CHILD_SCAN_PAGE);
            assert_eq!(CHILD_SCAN_PAGE, 256);
            let min_per_item = 28 + MAX_TREE_KEY_BYTES + 32 + 4 * dimension;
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
        let entries: Vec<ChildEntry> = (0..130_u64)
            .map(|i| ChildEntry::new(pk(i + 2), vec![i as f32]))
            .collect();
        let header = PartitionHeader::new(2, entries.len() as u32, 5, PartitionState::Ready)
            .expect("header");
        cache.install(
            CacheKey::new(index, tree.clone(), pk(1), PartitionKind::Internal),
            Arc::new(CachedBody::internal(5, entries)),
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
        let empty_header = PartitionHeader::new(2, 0, 1, PartitionState::Ready).expect("header");
        cache.install(
            CacheKey::new(index, tree.clone(), pk(99), PartitionKind::Internal),
            Arc::new(CachedBody::internal(1, Vec::new())),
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
        let n = WRITE_HNSW_MIN_NODES;
        let config = IndexConfig::new(1, Metric::L2)
            .expect("config")
            .with_internal_partition_entries(1, n)
            .expect("internal entries")
            .with_local_graph(LocalGraphConfig::new(4, 16, [9; 32]).expect("graph config"));
        let manifest =
            IndexManifest::new(IndexLifecycle::Active, index, config, [7; 32]).expect("manifest");
        let tree = TreeKey::encode(&[], &[]).expect("empty tree key");
        let codec = ValueCodec::for_index(&manifest);
        let kernel = kernel_for(&manifest).expect("kernel");
        let metric_kernel = MetricKernel::new(1, Metric::L2).expect("metric kernel");

        let mut data = BTreeMap::new();
        let mut put = |key: Vec<u8>, value: PersistentValue| {
            let encoded = codec.encode(&value).expect("encode");
            data.insert(key, encoded);
        };

        // Level-3 root -> two 1024-node level-2 parents pk(2) and pk(3).
        put(
            keys::header_key(index, &tree, pk(1)),
            PersistentValue::PartitionHeader(
                PartitionHeader::new(3, 2, 1, PartitionState::Ready).expect("root header"),
            ),
        );
        put(
            keys::child_entry_key(index, &tree, pk(1), pk(2)),
            PersistentValue::ChildEntry(ChildEntry::new(pk(2), vec![0.0])),
        );
        put(
            keys::child_entry_key(index, &tree, pk(1), pk(3)),
            PersistentValue::ChildEntry(ChildEntry::new(pk(3), vec![1.0])),
        );

        // Both level-2 parents own disjoint near leaves plus one shared
        // duplicate far-away child pk(99_999) at centroid 10_000.0.
        let shared_child = pk(99_999);
        let leaf_a = pk(1_000);
        let leaf_header = PersistentValue::PartitionHeader(
            PartitionHeader::new(1, 0, 1, PartitionState::Ready).expect("leaf header"),
        );
        for (parent, base, near_centroid) in [(pk(2), 1_000_u64, 0.0_f32), (pk(3), 3_000, 10.0)] {
            let header = PartitionHeader::new(2, n, 1, PartitionState::Ready).expect("header");
            let mut children = Vec::with_capacity(n as usize);
            children.push(ChildEntry::new(pk(base), vec![near_centroid]));
            for offset in 1..u64::from(n - 1) {
                children.push(ChildEntry::new(
                    pk(base + offset),
                    vec![100.0 + offset as f32],
                ));
            }
            children.push(ChildEntry::new(shared_child, vec![10_000.0]));

            let body =
                InternalBody::try_from_child_entries(&children, 1, &|| Ok(())).expect("body");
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

            put(
                keys::header_key(index, &tree, parent),
                PersistentValue::PartitionHeader(header),
            );
            for entry in children {
                let child = entry.child();
                put(
                    keys::child_entry_key(index, &tree, parent, child),
                    PersistentValue::ChildEntry(entry),
                );
                put(keys::header_key(index, &tree, child), leaf_header.clone());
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
        let control = RoutingExecution::inline_for_tests(64 * 1024 * 1024);

        // With `write_beam_size = 4`, `beam_width(4, level = 2) == 2`, so both
        // 1024-node HNSW parents are visited in the same wave. Query near 0.0:
        // neither HNSW parent selects the far-away duplicate sibling
        // `shared_child`, so hot write routing succeeds without an O(N)
        // unselected-sibling scan (ADR 0019).
        let near_query = kernel.preprocess(&[0.0]).expect("preprocess");
        let mut reader = ReadLogicalTxn::for_index(MockReadTxn::new(data.clone()), &manifest);
        let GroupedDescent::Routed(routes) = descend_grouped_with_beam(
            &mut reader,
            &manifest,
            &kernel,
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
            &kernel,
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
}
