//! Owns deterministic beam selection, selected-edge uniqueness, and internal routing.
//!
//! Ordinary searches use bounded top-B beams; filtered Exact searches retain
//! branches until each tree reaches its effective-leaf target. Per ADR 0019,
//! incoming-edge uniqueness and cycle detection run fail-closed on partitions
//! selected into the active frontier (roots, injected root-split targets, and
//! promoted children) without scanning thousands of unvisited siblings.

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::num::NonZeroU32;
use std::sync::Arc;

use crate::api::{Error, ErrorKind, PartitionKey, Result};
use crate::search::cache::graph::{GraphRoutingRequest, QueryWorkspace};
use crate::search::cache::{BodyEntries, BodyRequest, CachedBody};
use crate::search::numeric::compare_finite;
use crate::search::{CoopBudget, beam_width};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::ReadOps;
use crate::storage::keys::TreeKey;
use crate::storage::topology;
use crate::storage::values::PartitionHeader;

use super::VisitContext;
use super::partition::PreparedVisit;

/// One queued frontier partition.
///
/// The active frontier order key is `(routing distance, tree, partition)`.
///
/// `expected_level` is the persistent level the referencing edge established —
/// `None` for a tree root — and the visited Header must agree. The active
/// frontier contains only the selected beam for one depth. Roots and injected
/// root-split targets bypass the beam.
#[derive(Clone, Copy, Debug)]
pub(super) struct FrontierEntry {
    pub(super) distance: f64,
    pub(super) partition: PartitionKey,
    pub(super) tree: u32,
    pub(super) expected_level: Option<NonZeroU32>,
}

const _: () = assert!(size_of::<FrontierEntry>() == 24);

impl FrontierEntry {
    /// Returns whether this entry represents a tree root without an incoming edge.
    #[inline]
    pub(super) const fn is_root(self) -> bool {
        self.expected_level.is_none()
    }

    /// Returns whether the referencing edge proves this entry is a level-1 leaf.
    #[inline]
    pub(super) const fn is_leaf(self) -> bool {
        match self.expected_level {
            Some(level) => level.get() == 1,
            None => false,
        }
    }
}

impl Ord for FrontierEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Every queued distance is validated finite, so IEEE comparison with
        // the -0.0/+0.0 tie falling through to the stable keys is total.
        compare_finite(self.distance, other.distance)
            .then_with(|| self.tree.cmp(&other.tree))
            .then_with(|| self.partition.cmp(&other.partition))
    }
}

impl PartialOrd for FrontierEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for FrontierEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for FrontierEntry {}

/// Roots and local-HNSW internal bodies are read serially; eligible non-root
/// partitions batch their metadata and cache-miss scans.
pub(super) enum VisitBatch {
    Single(FrontierEntry),
    Prefetch(Vec<FrontierEntry>),
}

/// Pending traversal work and the identities of every frontier-admitted partition.
pub(super) struct Frontier {
    /// The already-selected beam at the current tree depth.
    frontier: BinaryHeap<Reverse<FrontierEntry>>,
    /// Pending children grouped by `(level, tree)` for either top-B or
    /// filtered-Exact effective-leaf promotion.
    pending: PendingLevels,
    /// Every `(tree, partition)` admitted into the active frontier: roots,
    /// injected root-split targets, and promoted children. A second incoming
    /// edge to any admitted partition (or a cycle back to an ancestor) is
    /// `Corruption`.
    referenced: HashSet<(u32, PartitionKey)>,
    /// Query-owned reusable native HNSW scratch shared across internal visits.
    workspace: QueryWorkspace,
}

impl Frontier {
    /// Seeds the frontier with every eligible tree's root (`PartitionKey::ROOT`).
    pub(super) fn seed(trees: &[TreeKey]) -> Result<Self> {
        let mut state = Self {
            frontier: BinaryHeap::new(),
            pending: PendingLevels::top_b(),
            referenced: HashSet::new(),
            workspace: QueryWorkspace::default(),
        };
        let root = topology::root_partition();
        for ordinal in 0..trees.len() {
            let ordinal =
                u32::try_from(ordinal).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            // Tree ordinals are unique within one enumeration, so the root
            // reference is always new.
            state.referenced.insert((ordinal, root));
            state.frontier.push(Reverse(FrontierEntry {
                distance: 0.0,
                partition: root,
                tree: ordinal,
                expected_level: None,
            }));
        }
        Ok(state)
    }

    /// Selects the next funded batch in deterministic order.
    ///
    /// Each admitted batch completes before more pending work is selected.
    /// Roots can inject split targets ahead of later roots, and local-HNSW
    /// internal bodies require serial admission; neither may be crossed by a
    /// non-root metadata prefetch batch.
    pub(super) fn next_batch(
        &mut self,
        remaining: u32,
        use_local_graph: bool,
    ) -> Result<Option<VisitBatch>> {
        if remaining == 0 {
            return Ok(None);
        }
        if self.frontier.is_empty() {
            self.pending
                .promote(&mut self.frontier, &mut self.referenced)?;
        }
        let Some(first) = self.frontier.peek().map(|entry| entry.0) else {
            return Ok(None);
        };
        let can_prefetch =
            |entry: &FrontierEntry| !entry.is_root() && (!use_local_graph || entry.is_leaf());
        if remaining == 1 || self.frontier.len() == 1 || !can_prefetch(&first) {
            return Ok(self
                .frontier
                .pop()
                .map(|Reverse(entry)| VisitBatch::Single(entry)));
        }
        let limit = super::PARTITION_METADATA_BATCH.min(remaining as usize);
        let mut entries = Vec::with_capacity(limit.min(self.frontier.len()));
        while entries.len() < limit
            && self
                .frontier
                .peek()
                .is_some_and(|Reverse(entry)| can_prefetch(entry))
        {
            if let Some(Reverse(entry)) = self.frontier.pop() {
                entries.push(entry);
            }
        }
        Ok(Some(if entries.len() == 1 {
            VisitBatch::Single(entries[0])
        } else {
            VisitBatch::Prefetch(entries)
        }))
    }

    /// Includes selected children not yet promoted to the active depth.
    pub(super) fn has_pending(&self) -> bool {
        !self.frontier.is_empty() || self.pending.has_work()
    }

    /// Enables predicate-aware branch retention before the first visit.
    pub(super) fn enable_continuation(
        &mut self,
        leaf_beam: u32,
        trees: usize,
        visits: u32,
    ) -> Result<()> {
        self.pending = PendingLevels::effective_leaves(leaf_beam, trees, visits)?;
        Ok(())
    }

    /// Whether leaf eligibility controls continued exploration for each tree.
    pub(super) fn retains_branches(&self) -> bool {
        self.pending.retains_branches()
    }

    /// Counts an admitted leaf with exact predicate matches, before rough scoring.
    pub(super) fn record_effective_leaf(&mut self, tree: u32) {
        self.pending.record_effective_leaf(tree);
    }

    /// Checks unique incoming edges and reserves retained identity storage.
    fn reference(&mut self, tree: u32, partition: PartitionKey) -> Result<()> {
        self.referenced.try_reserve(1).map_err(|_| limit())?;
        if !self.referenced.insert((tree, partition)) {
            return Err(Error::new(ErrorKind::Corruption));
        }
        Ok(())
    }

    /// Bounds retained routing and candidate state against `routing_working_bytes`,
    /// independently of Partition Cache retention.
    pub(super) fn check_retained(
        &self,
        context: &VisitContext<'_>,
        children: usize,
        cap: usize,
        candidate_bytes: usize,
        extra: usize,
    ) -> Result<()> {
        let bytes = self
            .routing_bytes(children, cap)?
            .checked_add(candidate_bytes)
            .and_then(|bytes| bytes.checked_add(context.input_bytes))
            .and_then(|bytes| bytes.checked_add(extra))
            .ok_or_else(limit)?;
        if bytes > context.execution.working_byte_limit() {
            return Err(limit());
        }
        Ok(())
    }

    /// Injects a root-split target into the frontier, bypassing the beam.
    pub(super) fn inject(&mut self, tree: u32, partition: PartitionKey, level: u32) -> Result<()> {
        let expected_level =
            NonZeroU32::new(level).ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        // A split target is exclusively referenced by the root transition
        // state before exposure; any second reference is Corruption.
        self.reference(tree, partition)?;
        self.frontier.push(Reverse(FrontierEntry {
            distance: 0.0,
            partition,
            tree,
            expected_level: Some(expected_level),
        }));
        Ok(())
    }

    /// Exposes one internal partition's local-HNSW candidates to the next depth.
    ///
    /// Reads and consumes one complete graph body through the runtime CPU
    /// boundary without transferring the query's reference set across
    /// `spawn_blocking`.
    pub(super) async fn visit_graph<T: ReadOps>(
        &mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        context: &VisitContext<'_>,
        visit: &PreparedVisit<'_>,
        ef_search: usize,
        candidate_bytes: usize,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let entry = visit.entry;
        let header = &visit.header;
        let child_level = header
            .level()
            .checked_sub(1)
            .and_then(NonZeroU32::new)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let beam = beam_width(context.request.leaf_beam, child_level.get()) as usize;
        let cap = self
            .pending
            .cap_for(child_level.get(), context.request.leaf_beam);
        let retained = self
            .routing_bytes(header.entry_count() as usize, cap)?
            .checked_add(candidate_bytes)
            .and_then(|bytes| bytes.checked_add(context.input_bytes))
            .ok_or_else(limit)?;
        let output = context
            .execution
            .route_graph(
                txn,
                context.cache,
                context.manifest,
                GraphRoutingRequest {
                    body: BodyRequest {
                        tree_key: &context.request.trees[entry.tree as usize],
                        partition: entry.partition,
                        header,
                    },
                    retained_bytes: retained,
                    query: Arc::clone(&context.request.routing),
                    beam,
                    ef_search,
                },
                std::mem::take(&mut self.workspace),
            )
            .await?;
        self.workspace = output.workspace;
        if output.candidates.is_empty() {
            return Ok(());
        }
        let bucket = self.pending.bucket_mut(child_level.get(), entry.tree);
        let mut uncharged = 0_usize;
        for (child, distance) in output.candidates {
            if uncharged >= 64 {
                coop.consume(uncharged * 64, &|| context.execution.checkpoint())
                    .await?;
                uncharged = 0;
            }
            bucket.push_bounded(
                FrontierEntry {
                    distance,
                    partition: child,
                    tree: entry.tree,
                    expected_level: Some(child_level),
                },
                cap,
            )?;
            uncharged += 1;
        }
        if uncharged > 0 {
            coop.consume(uncharged * 64, &|| context.execution.checkpoint())
                .await?;
        }
        Ok(())
    }

    /// Exact routing over contiguous SoA Child Entries; reuses cached
    /// `InternalGraph` projections on warm hits without touching graph records.
    pub(super) async fn visit_internal(
        &mut self,
        context: &VisitContext<'_>,
        tree: u32,
        header: &PartitionHeader,
        body: &CachedBody,
        candidate_bytes: usize,
        coop: &mut CoopBudget,
    ) -> Result<()> {
        let child_level = header
            .level()
            .checked_sub(1)
            .and_then(NonZeroU32::new)
            .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
        let entries = match body.entries() {
            BodyEntries::Internal(entries) => {
                if entries.len() != header.entry_count() as usize
                    || entries.dimension() != context.kernel.dimension()
                {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                entries
            }
            BodyEntries::InternalGraph(graph) => {
                if !graph.matches_header(*header)
                    || graph.body().dimension() != context.kernel.dimension()
                {
                    return Err(Error::new(ErrorKind::Corruption));
                }
                graph.body()
            }
            BodyEntries::Leaf { .. } => return Err(Error::new(ErrorKind::Corruption)),
        };
        let n = entries.len();
        let cap = self
            .pending
            .cap_for(child_level.get(), context.request.leaf_beam);
        self.check_retained(context, n, cap, candidate_bytes, 0)?;
        #[cfg(feature = "benchmark")]
        ::metrics::counter!("ktann.routing.distances").increment(n as u64);
        if n == 0 {
            return Ok(());
        }
        let keys = entries.keys();
        let query = &context.request.routing;
        let kernel = context.kernel;
        let child_work = 64 + kernel.dimension().saturating_mul(2);
        let bucket = self.pending.bucket_mut(child_level.get(), tree);
        let mut idx = 0;
        let mut uncharged = 0_usize;
        while idx < n {
            if uncharged >= 64 {
                coop.consume(uncharged * child_work, &|| context.execution.checkpoint())
                    .await?;
                uncharged = 0;
            }
            let remaining = n - idx;
            if remaining >= 4 {
                let distances = kernel.routing_distances_validated(
                    [
                        entries.centroid(idx),
                        entries.centroid(idx + 1),
                        entries.centroid(idx + 2),
                        entries.centroid(idx + 3),
                    ],
                    query,
                );
                for (lane, distance) in distances.into_iter().enumerate() {
                    let ordinal = idx + lane;
                    bucket.push_bounded(
                        FrontierEntry {
                            distance: kernel
                                .leaf_routing_score(distance, entries.dispersion(ordinal)),
                            partition: keys[ordinal],
                            tree,
                            expected_level: Some(child_level),
                        },
                        cap,
                    )?;
                }
                idx += 4;
                uncharged += 4;
            } else {
                let distance =
                    kernel.routing_distances_validated([entries.centroid(idx)], query)[0];
                bucket.push_bounded(
                    FrontierEntry {
                        distance: kernel.leaf_routing_score(distance, entries.dispersion(idx)),
                        partition: keys[idx],
                        tree,
                        expected_level: Some(child_level),
                    },
                    cap,
                )?;
                idx += 1;
                uncharged += 1;
            }
        }
        if uncharged > 0 {
            coop.consume(uncharged * child_work, &|| context.execution.checkpoint())
                .await?;
        }
        Ok(())
    }

    /// Accurate working-memory bound for retained frontier, pending buckets,
    /// selected-edge reference set, and growth for up to `min(children, cap)`
    /// newly admitted candidates.
    fn routing_bytes(&self, children: usize, cap: usize) -> Result<usize> {
        let admitted = children.min(cap);
        let identities = self
            .referenced
            .len()
            .checked_add(admitted)
            .ok_or_else(limit)?
            .max(self.referenced.capacity())
            .checked_next_power_of_two()
            .ok_or_else(limit)?;
        // HashSet slot payload + 1 control byte, doubled for transient growth.
        let referenced_bytes = identities
            .checked_mul(2 * (size_of::<(u32, PartitionKey)>() + 1))
            .ok_or_else(limit)?;
        let existing_entries = self
            .pending
            .buckets
            .values()
            .try_fold(self.frontier.capacity(), |n, bucket| {
                n.checked_add(bucket.capacity())
            })
            .ok_or_else(limit)?;
        // Account for up to 2x transient buffer coexistence while one bucket grows.
        let entry_bytes = admitted
            .checked_mul(2)
            .and_then(|growth| existing_entries.checked_add(growth))
            .and_then(|entries| entries.checked_mul(size_of::<FrontierEntry>()))
            .ok_or_else(limit)?;
        let bucket_overhead = self
            .pending
            .buckets
            .len()
            .checked_add(1)
            .and_then(|buckets| buckets.checked_mul(size_of::<((u32, u32), PendingBucket)>() + 32))
            .ok_or_else(limit)?;
        referenced_bytes
            .checked_add(entry_bytes)
            .and_then(|bytes| bytes.checked_add(bucket_overhead))
            .and_then(|bytes| bytes.checked_add(self.pending.policy_bytes()))
            .ok_or_else(limit)
    }
}

/// Selection policy controlling how pending `(level, tree)` buckets are bounded
/// and promoted into the active frontier.
enum SelectionPolicy {
    /// Level-scaled top-B beam: each `(level, tree)` bucket retains up to
    /// `beam_width(leaf_beam, level)` nearest children, and all buckets promote
    /// together when the active frontier drains.
    TopB,
    /// Filtered Exact continuation: each `(level, tree)` bucket retains up to
    /// `visit_limit` nearest children; promotion consumes the deepest level
    /// across unfinished trees until each tree hits `leaf_beam` effective leaves.
    EffectiveLeaves {
        effective: Vec<u32>,
        leaf_beam: u32,
        visit_limit: usize,
    },
}

/// Unified pending-child storage keyed by `(level, tree)` and backed by
/// contiguous min-max heap buckets.
struct PendingLevels {
    policy: SelectionPolicy,
    buckets: BTreeMap<(u32, u32), PendingBucket>,
}

impl PendingLevels {
    fn top_b() -> Self {
        Self {
            policy: SelectionPolicy::TopB,
            buckets: BTreeMap::new(),
        }
    }

    fn effective_leaves(leaf_beam: u32, trees: usize, visit_limit: u32) -> Result<Self> {
        let mut effective = Vec::new();
        effective.try_reserve_exact(trees).map_err(|_| limit())?;
        effective.resize(trees, 0);
        Ok(Self {
            policy: SelectionPolicy::EffectiveLeaves {
                effective,
                leaf_beam,
                visit_limit: visit_limit as usize,
            },
            buckets: BTreeMap::new(),
        })
    }

    const fn retains_branches(&self) -> bool {
        matches!(self.policy, SelectionPolicy::EffectiveLeaves { .. })
    }

    fn cap_for(&self, level: u32, leaf_beam: u32) -> usize {
        match self.policy {
            SelectionPolicy::TopB => beam_width(leaf_beam, level) as usize,
            SelectionPolicy::EffectiveLeaves { visit_limit, .. } => visit_limit,
        }
    }

    fn bucket_mut(&mut self, level: u32, tree: u32) -> &mut PendingBucket {
        self.buckets.entry((level, tree)).or_default()
    }

    fn record_effective_leaf(&mut self, tree: u32) {
        if let SelectionPolicy::EffectiveLeaves { effective, .. } = &mut self.policy {
            effective[tree as usize] += 1;
        }
    }

    fn has_work(&self) -> bool {
        match &self.policy {
            SelectionPolicy::TopB => !self.buckets.is_empty(),
            SelectionPolicy::EffectiveLeaves {
                effective,
                leaf_beam,
                ..
            } => self
                .buckets
                .keys()
                .any(|(_, tree)| effective[*tree as usize] < *leaf_beam),
        }
    }

    fn policy_bytes(&self) -> usize {
        match &self.policy {
            SelectionPolicy::TopB => 0,
            SelectionPolicy::EffectiveLeaves { effective, .. } => {
                effective.capacity().saturating_mul(size_of::<u32>())
            }
        }
    }

    /// Promotes selected children into `frontier`, checking incoming-edge
    /// uniqueness and cycle freedom on every admitted partition.
    fn promote(
        &mut self,
        frontier: &mut BinaryHeap<Reverse<FrontierEntry>>,
        referenced: &mut HashSet<(u32, PartitionKey)>,
    ) -> Result<()> {
        match &self.policy {
            SelectionPolicy::TopB => {
                for (_, mut bucket) in std::mem::take(&mut self.buckets) {
                    for entry in bucket.drain_all() {
                        referenced.try_reserve(1).map_err(|_| limit())?;
                        if !referenced.insert((entry.tree, entry.partition)) {
                            return Err(Error::new(ErrorKind::Corruption));
                        }
                        frontier.push(Reverse(entry));
                    }
                }
            }
            SelectionPolicy::EffectiveLeaves {
                effective,
                leaf_beam,
                ..
            } => {
                let Some(level) = self
                    .buckets
                    .keys()
                    .find(|(_, tree)| effective[*tree as usize] < *leaf_beam)
                    .map(|(level, _)| *level)
                else {
                    return Ok(());
                };
                let mut empty_trees = Vec::new();
                for (&(_, tree), bucket) in self.buckets.range_mut((level, 0)..=(level, u32::MAX)) {
                    let done = effective[tree as usize];
                    if done >= *leaf_beam {
                        empty_trees.push(tree);
                        continue;
                    }
                    let width = if level == 1 {
                        *leaf_beam - done
                    } else {
                        beam_width(*leaf_beam, level)
                    };
                    for _ in 0..width {
                        let Some(entry) = bucket.pop_min() else {
                            break;
                        };
                        referenced.try_reserve(1).map_err(|_| limit())?;
                        if !referenced.insert((entry.tree, entry.partition)) {
                            return Err(Error::new(ErrorKind::Corruption));
                        }
                        frontier.push(Reverse(entry));
                    }
                    if bucket.is_empty() {
                        empty_trees.push(tree);
                    }
                }
                for tree in empty_trees {
                    self.buckets.remove(&(level, tree));
                }
            }
        }
        Ok(())
    }
}

/// Contiguous bounded min-max heap over `FrontierEntry`.
///
/// Retains the nearest `cap` entries in a single `Vec<FrontierEntry>` (24 B per
/// entry) with O(1) rejection of non-qualifying children, O(log cap) bounded
/// insertion, O(log cap) nearest-first extraction, and O(len) full drain.
/// Unlike a set, equal entries are preserved so duplicate incoming edges from
/// distinct parents fail closed when promoted.
#[derive(Default)]
struct PendingBucket {
    data: Vec<FrontierEntry>,
}

impl PendingBucket {
    #[inline]
    fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.data.capacity()
    }

    /// Inserts `entry`, keeping only the nearest `cap` elements without
    /// eagerly allocating `cap` slots for tiny trees.
    fn push_bounded(&mut self, entry: FrontierEntry, cap: usize) -> Result<()> {
        if cap == 0 {
            return Ok(());
        }
        if self.data.len() < cap {
            if self.data.len() == self.data.capacity() {
                let target = cap.min(self.data.capacity().saturating_mul(2).max(4));
                self.data
                    .try_reserve_exact(target - self.data.len())
                    .map_err(|_| limit())?;
            }
            let idx = self.data.len();
            self.data.push(entry);
            self.sift_up(idx);
            return Ok(());
        }
        let Some(max_idx) = self.max_index() else {
            return Ok(());
        };
        let worst = self.data[max_idx];
        match entry.cmp(&worst) {
            Ordering::Greater => Ok(()),
            Ordering::Equal => {
                // Distinct parents exposing the exact same `(tree, partition)`
                // at the tie boundary is a proven duplicate incoming edge.
                if entry.partition == worst.partition {
                    Err(Error::new(ErrorKind::Corruption))
                } else {
                    Ok(())
                }
            }
            Ordering::Less => {
                self.data[max_idx] = entry;
                if max_idx > 0 && self.data[max_idx] < self.data[0] {
                    self.data.swap(max_idx, 0);
                }
                self.sift_down(max_idx);
                Ok(())
            }
        }
    }

    /// Extracts the nearest (smallest) entry in O(log n).
    fn pop_min(&mut self) -> Option<FrontierEntry> {
        if self.data.is_empty() {
            return None;
        }
        let min = self.data.swap_remove(0);
        if !self.data.is_empty() {
            self.sift_down_min(0);
        }
        Some(min)
    }

    /// Drains every retained entry for unordered transfer into the active frontier.
    fn drain_all(&mut self) -> std::vec::Drain<'_, FrontierEntry> {
        self.data.drain(..)
    }

    #[inline]
    fn max_index(&self) -> Option<usize> {
        match self.data.len() {
            0 => None,
            1 => Some(0),
            2 => Some(1),
            _ => Some(if self.data[1] >= self.data[2] { 1 } else { 2 }),
        }
    }

    #[inline]
    const fn is_min_level(idx: usize) -> bool {
        (idx + 1).ilog2() & 1 == 0
    }

    fn sift_up(&mut self, idx: usize) {
        if idx == 0 {
            return;
        }
        let parent = (idx - 1) / 2;
        if Self::is_min_level(idx) {
            if self.data[idx] > self.data[parent] {
                self.data.swap(idx, parent);
                self.sift_up_max(parent);
            } else {
                self.sift_up_min(idx);
            }
        } else if self.data[idx] < self.data[parent] {
            self.data.swap(idx, parent);
            self.sift_up_min(parent);
        } else {
            self.sift_up_max(idx);
        }
    }

    fn sift_up_min(&mut self, mut idx: usize) {
        while idx >= 3 {
            let gp = (idx - 3) / 4;
            if self.data[idx] < self.data[gp] {
                self.data.swap(idx, gp);
                idx = gp;
            } else {
                break;
            }
        }
    }

    fn sift_up_max(&mut self, mut idx: usize) {
        while idx >= 3 {
            let gp = (idx - 3) / 4;
            if self.data[idx] > self.data[gp] {
                self.data.swap(idx, gp);
                idx = gp;
            } else {
                break;
            }
        }
    }

    fn sift_down(&mut self, idx: usize) {
        if Self::is_min_level(idx) {
            self.sift_down_min(idx);
        } else {
            self.sift_down_max(idx);
        }
    }

    fn sift_down_min(&mut self, mut idx: usize) {
        let len = self.data.len();
        loop {
            let left = idx.saturating_mul(2).saturating_add(1);
            if left >= len {
                break;
            }
            let mut best = left;
            let mut is_grandchild = false;
            let right = left.saturating_add(1);
            if right < len && self.data[right] < self.data[best] {
                best = right;
            }
            let gc_start = left.saturating_mul(2).saturating_add(1);
            if gc_start < len {
                let gc_end = gc_start.saturating_add(4).min(len);
                for gc in gc_start..gc_end {
                    if self.data[gc] < self.data[best] {
                        best = gc;
                        is_grandchild = true;
                    }
                }
            }
            if is_grandchild {
                if self.data[best] < self.data[idx] {
                    self.data.swap(best, idx);
                    let parent = (best - 1) / 2;
                    if self.data[best] > self.data[parent] {
                        self.data.swap(best, parent);
                    }
                    idx = best;
                } else {
                    break;
                }
            } else {
                if self.data[best] < self.data[idx] {
                    self.data.swap(best, idx);
                }
                break;
            }
        }
    }

    fn sift_down_max(&mut self, mut idx: usize) {
        let len = self.data.len();
        loop {
            let left = idx.saturating_mul(2).saturating_add(1);
            if left >= len {
                break;
            }
            let mut best = left;
            let mut is_grandchild = false;
            let right = left.saturating_add(1);
            if right < len && self.data[right] > self.data[best] {
                best = right;
            }
            let gc_start = left.saturating_mul(2).saturating_add(1);
            if gc_start < len {
                let gc_end = gc_start.saturating_add(4).min(len);
                for gc in gc_start..gc_end {
                    if self.data[gc] > self.data[best] {
                        best = gc;
                        is_grandchild = true;
                    }
                }
            }
            if is_grandchild {
                if self.data[best] > self.data[idx] {
                    self.data.swap(best, idx);
                    let parent = (best - 1) / 2;
                    if self.data[best] < self.data[parent] {
                        self.data.swap(best, parent);
                    }
                    idx = best;
                } else {
                    break;
                }
            } else {
                if self.data[best] > self.data[idx] {
                    self.data.swap(best, idx);
                }
                break;
            }
        }
    }
}

fn limit() -> Error {
    Error::new(ErrorKind::LimitExceeded)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, BinaryHeap, HashSet};
    use std::num::NonZeroU32;

    use super::{ErrorKind, Frontier, FrontierEntry, PartitionKey, PendingBucket, PendingLevels};
    use crate::storage::test_support::pk;

    fn entry(tree: u32, level: u32, partition: u64, distance: f64) -> FrontierEntry {
        FrontierEntry {
            distance,
            partition: pk(partition),
            tree,
            expected_level: NonZeroU32::new(level),
        }
    }

    #[test]
    fn bounded_merge_matches_full_exposure_without_full_beam_allocation() {
        let mut state = Frontier::seed(&[]).unwrap();
        // A very wide request over many tiny trees must grow with actual entries.
        for tree in 0..4096 {
            let cap = state.pending.cap_for(1, 16_384);
            state
                .pending
                .bucket_mut(1, tree)
                .push_bounded(entry(tree, 1, 1, 0.0), cap)
                .unwrap();
        }
        assert_eq!(
            state
                .pending
                .buckets
                .values()
                .map(|bucket| bucket.data.len())
                .sum::<usize>(),
            4096
        );
        assert!(
            state
                .pending
                .buckets
                .values()
                .all(|bucket| bucket.capacity() <= 4)
        );

        for width in [1, 4, 17, 128] {
            let mut state = Frontier::seed(&[]).unwrap();
            let mut all = Vec::new();
            // Deliberately interleave parents and ties; the independent oracle
            // materializes every candidate and sorts once after full exposure.
            for ordinal in 1_u32..1000 {
                let distance = f64::from((ordinal * 37) % 53);
                let partition = pk(u64::from(ordinal));
                let cap = state.pending.cap_for(1, width);
                state
                    .pending
                    .bucket_mut(1, 0)
                    .push_bounded(entry(0, 1, u64::from(ordinal), distance), cap)
                    .unwrap();
                all.push((distance, partition));
                let bucket = &state.pending.buckets[&(1, 0)];
                assert!(bucket.data.len() <= width as usize);
                assert!(bucket.capacity() <= width as usize);
            }
            all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
            all.truncate(width as usize);
            let mut bucket = state.pending.buckets.remove(&(1, 0)).unwrap();
            let mut actual = Vec::new();
            while let Some(item) = bucket.pop_min() {
                actual.push((item.distance, item.partition));
            }
            assert_eq!(actual, all);
        }
    }

    #[test]
    fn min_max_bucket_matches_oracle_under_interleaved_push_pop_and_duplicates() {
        for cap in [1_usize, 2, 3, 4, 7, 16, 64] {
            let mut bucket = PendingBucket::default();
            let mut oracle: Vec<FrontierEntry> = Vec::new();
            let mut seed = 0x517c_c1b7_2722_0a95_u64;
            for step in 1_u64..=400 {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let dist = ((seed >> 48) % 29) as f64;
                let item = entry(0, 1, step, dist);
                bucket.push_bounded(item, cap).unwrap();
                oracle.push(item);
                oracle.sort();
                oracle.truncate(cap);
                assert_eq!(bucket.data.len(), oracle.len());
                assert!(bucket.capacity() <= cap);
                if step % 5 == 0 && !oracle.is_empty() {
                    let popped = bucket.pop_min().unwrap();
                    let expected = oracle.remove(0);
                    assert_eq!(popped, expected);
                }
            }
            while !oracle.is_empty() {
                assert_eq!(bucket.pop_min().unwrap(), oracle.remove(0));
            }
            assert!(bucket.pop_min().is_none());
        }

        // Exact-tie duplicate at cap=1 fails closed immediately.
        let mut bucket = PendingBucket::default();
        bucket.push_bounded(entry(0, 1, 4, 1.0), 1).unwrap();
        assert_eq!(
            bucket
                .push_bounded(entry(0, 1, 4, 1.0), 1)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn visit_bound_preserves_every_funded_candidate() {
        for budget in 1..=16 {
            for beam in [1, 3, 20] {
                let mut state = PendingLevels::effective_leaves(beam, 1, budget).unwrap();
                let mut all = Vec::new();
                let cap = state.cap_for(1, beam);
                for ordinal in 1..=64 {
                    let item = FrontierEntry {
                        tree: 0,
                        expected_level: NonZeroU32::new(1),
                        partition: PartitionKey::new(ordinal).unwrap(),
                        distance: ((ordinal * 37) % 23) as f64,
                    };
                    state.bucket_mut(1, 0).push_bounded(item, cap).unwrap();
                    all.push(item);
                }
                all.sort();
                let mut frontier = BinaryHeap::new();
                let mut referenced = HashSet::new();
                // The parent has already consumed one visit. All leaves here
                // reject the predicate, so the effective target never stops us.
                for expected in all.iter().take(budget as usize - 1) {
                    if frontier.is_empty() {
                        state.promote(&mut frontier, &mut referenced).unwrap();
                    }
                    assert_eq!(frontier.pop().unwrap().0, *expected);
                }
                // If entries were omitted, eligible retained work still exposes
                // budget exhaustion; the queue cannot falsely claim completion.
                assert!(!frontier.is_empty() || state.has_work());
            }
        }
    }

    #[test]
    fn later_parents_preserve_the_remaining_funded_prefix() {
        let budget = 20;
        let mut state = PendingLevels::effective_leaves(1, 1, budget).unwrap();
        let mut reference = BTreeSet::new();
        let mut referenced = HashSet::new();
        let cap = state.cap_for(1, 1);
        for round in 0..2 {
            // A parent visit precedes discovery. The second parent is expanded
            // after some of the first parent's candidates have been consumed.
            for ordinal in 1..=64 {
                let item = FrontierEntry {
                    tree: 0,
                    expected_level: NonZeroU32::new(1),
                    partition: PartitionKey::new(round * 64 + ordinal).unwrap(),
                    distance: ((ordinal * 37 + round * 13) % 71) as f64,
                };
                state.bucket_mut(1, 0).push_bounded(item, cap).unwrap();
                reference.insert(item);
            }
            let leaves = if round == 0 { 5 } else { budget - 2 - 5 };
            for _ in 0..leaves {
                let mut frontier = BinaryHeap::new();
                state.promote(&mut frontier, &mut referenced).unwrap();
                assert_eq!(frontier.pop().unwrap().0, reference.pop_first().unwrap());
            }
        }
        assert!(state.has_work());
    }

    #[test]
    fn promote_rejects_duplicate_selected_edge_and_ancestor_cycle() {
        let mut state = PendingLevels::top_b();
        state
            .bucket_mut(1, 0)
            .push_bounded(entry(0, 1, 4, 0.0), 8)
            .unwrap();
        state
            .bucket_mut(1, 0)
            .push_bounded(entry(0, 1, 4, 0.0), 8)
            .unwrap();
        let mut frontier = BinaryHeap::new();
        let mut referenced = HashSet::new();
        assert_eq!(
            state
                .promote(&mut frontier, &mut referenced)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // A child edge pointing back to an already-admitted root fails closed.
        let mut state = PendingLevels::top_b();
        state
            .bucket_mut(1, 0)
            .push_bounded(entry(0, 1, 1, 0.0), 8)
            .unwrap();
        let mut frontier = BinaryHeap::new();
        let mut referenced = HashSet::from([(0, pk(1))]);
        assert_eq!(
            state
                .promote(&mut frontier, &mut referenced)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }
}
