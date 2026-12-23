//! Conservative Tree Key planning and bounded directory enumeration.
//!
//! Planning extracts a bounded DNF of per-field single-interval conjunctions
//! (capped at [`MAX_TREE_KEY_SCAN_RANGES`]) directly from the compiled NNF
//! [`CompiledFilter`]. Correlated multi-field disjunctions such as
//! `(a = 1 AND b = 'us') OR ... OR (a = 33 AND b = 'xx')` stay as exact
//! complete tuples without Cartesian blowup, while `NotEq` and `NotIn` stay
//! unbounded in range derivation (avoiding `O(N)` serial directory range
//! fragmentation) and remain enforced exactly during key acceptance.
//!
//! When every DNF branch resolves to a complete exact Tree Key, planning emits
//! [`TreeKeyPlan::ExactKeys`] and enumeration uses bounded `batch_get`
//! chunks. Otherwise planning emits ordered disjoint directory ranges and
//! enumeration pages them together in bounded waves ([`DirectoryScan`]).
//! Non-mixed filters reuse a single `TreePredicates::Shared` residual without
//! per-tree AST cloning.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fmt;
use std::num::NonZeroU8;
use std::ops::{Bound, RangeInclusive};

use bytes::Bytes;

use crate::api::{
    CompareOp, DataType, Error, ErrorKind, LogicalIndexId, MAX_FIELDS, PartitionKey, Result, TreeId,
};
use crate::runtime::reads::{open_validated_read, validate_raw_active_manifest};
use crate::storage::backend::{Backend, ReadOps, ScanLimits};
use crate::storage::keys::{self, KeyRange, TreeKey};
use crate::storage::values::{IndexManifest, TreeManifest, TypedScalarRef};
use crate::storage::{RawScanPage, ReadLogicalTxn, validate_raw_scan_page};

use super::predicate::{
    CompiledExpression, CompiledFilter, CompiledPredicate, TypedLiteral, tree_ordinal,
};

/// Internal cap on expanded Tree Key points or directory scan ranges.
///
/// Matches the public `MAX_IN_VALUES` ceiling; wider expansions conservatively
/// collapse via bounding-box hull without altering filter exactness.
const MAX_TREE_KEY_SCAN_RANGES: u32 = 1_024;

/// Fewest and most directory ranges one wave aims to read together
/// ([`DirectoryScan::next_wave`]).
const DIRECTORY_WAVE_LEGS: RangeInclusive<usize> = 32..=256;

/// Rows and bytes one directory wave reads, shared evenly by its ranges.
///
/// The scanned Tree Key budget bounds the whole enumeration; these limits bound
/// memory and the rows read beyond that budget.
const DIRECTORY_WAVE_LIMITS: ScanLimits = ScanLimits {
    item_limit: 8_192,
    byte_limit: 16 * 1_024 * 1_024,
};

/// Fewest and most exact Tree Keys read in one `batch_get`. The minimum avoids
/// 1-key serial RPC loops when the remaining budget is small and leading keys
/// are absent; larger batches than the maximum save round trips but cost
/// concurrent searches throughput on RocksDB.
const EXACT_KEY_BATCH: RangeInclusive<usize> = 16..=256;

/// Residual per-leaf filter(s) after specializing the query filter for every
/// enumerated Tree Key.
#[derive(Clone, Default)]
pub(crate) enum TreePredicates<'a> {
    /// Every surviving tree needs no per-leaf filtering (unfiltered query,
    /// tautology, or every Tree Key specialized the filter to `MatchAll`).
    #[default]
    None,
    /// Every surviving tree shares one residual predicate (borrowed directly
    /// from the query filter when no Tree Key terms were stripped, or owned
    /// after stripping pure Tree Key conjuncts).
    Shared(Cow<'a, CompiledPredicate>),
    /// Multiple surviving trees specialized to distinct per-tree residuals,
    /// aligned one-to-one with [`TreeKeyEnumeration::trees`].
    PerTree(Vec<Option<CompiledPredicate>>),
}

impl<'a> TreePredicates<'a> {
    /// Builds the shared leaf predicate for a non-mixed `filter`, borrowing
    /// directly when no Tree Key terms need stripping.
    fn from_shared_filter(filter: &'a CompiledFilter) -> Self {
        if !filter.references_tree_key() {
            match filter {
                CompiledFilter::Expr(predicate) => Self::Shared(Cow::Borrowed(predicate)),
                CompiledFilter::Unsatisfiable | CompiledFilter::MatchAll => Self::None,
            }
        } else {
            match filter.clone().into_shared_leaf_predicate() {
                Some(predicate) => Self::Shared(Cow::Owned(predicate)),
                None => Self::None,
            }
        }
    }

    /// Returns whether any surviving tree still requires per-leaf filtering.
    #[must_use]
    pub(crate) fn has_leaf_predicate(&self) -> bool {
        match self {
            Self::None => false,
            Self::Shared(_) => true,
            Self::PerTree(predicates) => predicates.iter().any(Option::is_some),
        }
    }

    /// Returns the residual leaf predicate active for `tree`, if any.
    #[must_use]
    pub(crate) fn for_tree(&self, tree: u32) -> Option<&CompiledPredicate> {
        match self {
            Self::None => None,
            Self::Shared(predicate) => Some(predicate.as_ref()),
            Self::PerTree(per_tree) => per_tree.get(tree as usize).and_then(Option::as_ref),
        }
    }

    /// Collapses a per-tree vector into the cheapest representation.
    fn from_per_tree(per_tree: Vec<Option<CompiledPredicate>>) -> Self {
        if per_tree.iter().all(Option::is_none) {
            return Self::None;
        }
        let all_equal_some = per_tree
            .first()
            .and_then(Option::as_ref)
            .is_some_and(|first| {
                per_tree[1..]
                    .iter()
                    .all(|other| other.as_ref() == Some(first))
            });
        if all_equal_some {
            return match per_tree.into_iter().next() {
                Some(Some(single)) => Self::Shared(Cow::Owned(single)),
                _ => Self::None,
            };
        }
        Self::PerTree(per_tree)
    }
}

/// The result of bounded directory enumeration and per-tree filter specialization.
pub(crate) struct TreeKeyEnumeration<'a> {
    trees: Vec<TreeId>,
    roots: Vec<PartitionKey>,
    predicates: TreePredicates<'a>,
    scanned_tree_keys: u32,
    scanned_tree_key_budget_exhausted: bool,
}

impl fmt::Debug for TreeKeyEnumeration<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Raw Tree Keys and filter literals stay redacted in diagnostic output.
        formatter
            .debug_struct("TreeKeyEnumeration")
            .field("trees", &self.trees.len())
            .field("has_leaf_predicate", &self.predicates.has_leaf_predicate())
            .field("scanned_tree_keys", &self.scanned_tree_keys)
            .field(
                "scanned_tree_key_budget_exhausted",
                &self.scanned_tree_key_budget_exhausted,
            )
            .finish()
    }
}

impl<'a> TreeKeyEnumeration<'a> {
    /// Constructs an empty enumeration (zero trees, zero budget used).
    pub(crate) const fn empty() -> Self {
        Self {
            trees: Vec::new(),
            roots: Vec::new(),
            predicates: TreePredicates::None,
            scanned_tree_keys: 0,
            scanned_tree_key_budget_exhausted: false,
        }
    }

    /// Constructs the enumeration of one Tree Key whose `TreeManifest` a
    /// coalesced startup read already found present with `(tree_id, root)`,
    /// charging one scanned Tree Key and specializing `filter` exactly as
    /// [`open_coalesced_enumeration`] does for an exact key.
    pub(crate) fn from_present_tree(
        manifest: &IndexManifest,
        tree: &TreeKey,
        tree_id: TreeId,
        root: PartitionKey,
        filter: &'a CompiledFilter,
    ) -> Result<Self> {
        if matches!(filter, CompiledFilter::Unsatisfiable) {
            return Ok(Self::empty());
        }
        let mut acc = EnumeratedTrees::new(manifest, filter, true, 1);
        acc.try_accept(tree, tree_id, root)?;
        Ok(acc.finish())
    }

    /// Returns the materialized Tree IDs in canonical Tree Key order.
    #[must_use]
    pub(crate) fn trees(&self) -> &[TreeId] {
        &self.trees
    }

    /// Returns each enumerated tree's authoritative root Partition Key,
    /// aligned one-to-one with [`Self::trees`].
    #[must_use]
    pub(crate) fn roots(&self) -> &[PartitionKey] {
        &self.roots
    }

    /// Returns the specialized per-leaf predicate assignment for [`Self::trees`].
    #[must_use]
    pub(crate) const fn predicates(&self) -> &TreePredicates<'a> {
        &self.predicates
    }

    /// Returns the number of Tree Keys decoded and checked.
    #[must_use]
    pub(crate) const fn scanned_tree_keys(&self) -> u32 {
        self.scanned_tree_keys
    }

    /// Returns whether the scanned-Tree-Key budget prevented eligible work.
    #[must_use]
    pub(crate) const fn scanned_tree_key_budget_exhausted(&self) -> bool {
        self.scanned_tree_key_budget_exhausted
    }
}

/// One conservative, ordered Tree Manifest directory plan.
#[derive(Clone, Debug)]
pub(crate) enum TreeKeyPlan {
    /// Statically proven impossible; requires zero KV reads.
    Empty,
    /// Ordered, deduplicated exact complete Tree Keys resolved via point
    /// `get` or `batch_get`.
    ExactKeys(Vec<TreeKey>),
    /// Ordered, disjoint KV directory ranges resolved via bounded scans.
    Ranges(Vec<KeyRange>),
}

impl TreeKeyPlan {
    /// Returns whether the plan can match no Tree Key at all.
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Returns the sole planned exact Tree Key when this plan targets exactly
    /// one complete Tree Key without directory scanning.
    #[must_use]
    pub(crate) fn single_exact_key(&self) -> Option<&TreeKey> {
        match self {
            Self::ExactKeys(keys) => match keys.as_slice() {
                [single] => Some(single),
                _ => None,
            },
            Self::Empty | Self::Ranges(_) => None,
        }
    }

    /// Returns the planned exact keys when this is an exact-key plan.
    #[cfg(test)]
    pub(crate) fn exact_keys(&self) -> Option<&[TreeKey]> {
        match self {
            Self::ExactKeys(keys) => Some(keys),
            _ => None,
        }
    }

    /// Returns the planned byte ranges when this is a range-scan plan.
    #[cfg(test)]
    pub(crate) fn ranges(&self) -> &[KeyRange] {
        match self {
            Self::Ranges(ranges) => ranges,
            Self::Empty | Self::ExactKeys(_) => &[],
        }
    }
}

/// Plans Tree Manifest directory access for a compiled NNF [`CompiledFilter`].
///
/// Uses the fixed internal [`MAX_TREE_KEY_SCAN_RANGES`] cap, widening
/// conservatively without dropping alternatives. Zero-Tree-Key and
/// non-Tree-Key-referencing filters bypass DNF derivation in O(1).
pub(crate) fn plan_tree_keys(
    manifest: &IndexManifest,
    filter: &CompiledFilter,
) -> Result<TreeKeyPlan> {
    plan_tree_keys_with_limit(manifest, filter, MAX_TREE_KEY_SCAN_RANGES)
}

/// Internal planner parameterized by `range_limit` so unit tests can exercise
/// conservative widening deterministically.
fn plan_tree_keys_with_limit(
    manifest: &IndexManifest,
    filter: &CompiledFilter,
    range_limit: u32,
) -> Result<TreeKeyPlan> {
    if range_limit == 0 {
        return Err(Error::invalid_argument());
    }
    if matches!(filter, CompiledFilter::Unsatisfiable) {
        return Ok(TreeKeyPlan::Empty);
    }
    // Zero-Tree-Key indexes have exactly one possible Tree Key (empty tuple).
    if manifest.config().tree_key_fields().is_empty() {
        let empty = TreeKey::encode(&[], &[])?;
        return Ok(TreeKeyPlan::ExactKeys(vec![empty]));
    }
    let index = manifest.logical_index_id();
    // Fast-path unfiltered queries and pure non-Tree-Key predicates straight to
    // the full directory range without allocating planner state.
    if !filter.references_tree_key() {
        return Ok(TreeKeyPlan::Ranges(vec![keys::tree_manifest_range(index)]));
    }
    let CompiledFilter::Expr(compiled) = filter else {
        return Ok(TreeKeyPlan::Empty);
    };

    let (tree_types_buf, field_count) = manifest.tree_key_types();
    let tree_types = &tree_types_buf[..field_count];
    let ordinals = manifest.tree_key_ordinals();
    let limit = usize::try_from(range_limit).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;

    let (tree_only, mixed) = compiled.tree_plan_expressions();
    if mixed.is_none()
        && let Some(tree_expr) = tree_only
        && let Some(plan) = try_fast_exact_plan(tree_expr, &ordinals, tree_types, limit)?
    {
        return Ok(plan);
    }

    let dnf = match (tree_only, mixed) {
        (Some(t), Some(m)) => {
            let left = extract_dnf(t, &ordinals, field_count, limit);
            if left.is_empty() {
                left
            } else {
                let right = extract_dnf(m, &ordinals, field_count, limit);
                dnf_and(left, right, limit)
            }
        }
        (Some(expr), None) | (None, Some(expr)) => extract_dnf(expr, &ordinals, field_count, limit),
        (None, None) => Dnf::Full,
    };

    let branches = match dnf {
        Dnf::Full => return Ok(TreeKeyPlan::Ranges(vec![keys::tree_manifest_range(index)])),
        Dnf::Branches(branches) if branches.is_empty() => return Ok(TreeKeyPlan::Empty),
        Dnf::Branches(branches) => branches,
    };

    if branches.iter().all(Conjunction::is_complete_point) {
        let mut exact_keys = Vec::with_capacity(branches.len());
        let mut scalars = [TypedScalarRef::Bool(false); MAX_FIELDS];
        for branch in &branches {
            for (dst, interval) in scalars.iter_mut().zip(&branch.fields) {
                *dst = interval
                    .as_point()
                    .ok_or_else(Error::invalid_argument)?
                    .as_scalar_ref();
            }
            let row = &scalars[..field_count];
            // Exact filter check prunes `NotEq`/`NotIn` exclusions and
            // hull-widened `Or` intersections before issuing any KV lookup.
            if filter.can_match_tree_scalars(&ordinals, row)? {
                exact_keys.push(TreeKey::encode_scalars(tree_types, row.iter().copied())?);
            }
        }
        exact_keys.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
        exact_keys.dedup_by(|left, right| left.as_bytes() == right.as_bytes());
        return Ok(if exact_keys.is_empty() {
            TreeKeyPlan::Empty
        } else {
            TreeKeyPlan::ExactKeys(exact_keys)
        });
    }

    let mut ranges = Vec::with_capacity(branches.len());
    let mut scratch = RangeScratch::default();
    for branch in &branches {
        if let Some(range) = materialize_range(index, branch, &mut scratch)? {
            ranges.push(range);
        }
    }
    ranges.sort_unstable_by(|left, right| {
        left.start()
            .cmp(right.start())
            .then_with(|| left.end().cmp(right.end()))
    });
    ranges = merge_ranges(ranges);
    Ok(if ranges.is_empty() {
        TreeKeyPlan::Empty
    } else {
        TreeKeyPlan::Ranges(ranges)
    })
}

/// How [`open_coalesced_enumeration`] handles each discovered present Tree Key.
#[derive(Clone, Copy)]
enum EnumFilterMode {
    /// No Tree Key terms remain or `ExactKeys` already proved every key matches
    /// the pure Tree Key conjuncts; accept present keys with zero decoding.
    AcceptDirectly,
    /// Non-mixed Tree Key conjuncts on a range scan: evaluate boolean predicate
    /// per key with zero AST cloning and share one leaf predicate.
    FilterTreeOnly,
    /// Mixed Tree-Key + non-Tree-Key disjunction: specialize per surviving tree.
    SpecializeMixed,
}

/// Opens a validated read snapshot and enumerates Tree Manifests under `plan`,
/// coalescing Active Manifest validation into the first `batch_get` (for
/// multi-key [`TreeKeyPlan::ExactKeys`]) or `batch_get_and_scan` (for
/// [`TreeKeyPlan::Ranges`]) round trip.
///
/// Validates the persisted Manifest first via zero-allocation `memcmp`
/// (falling back to full decode on mismatch) before decoding or surfacing any
/// directory key so lifecycle and corruption errors keep strict precedence.
pub(crate) async fn open_coalesced_enumeration<'b, 'm, 'a, B: Backend>(
    backend: &'b B,
    manifest: &'m IndexManifest,
    plan: &TreeKeyPlan,
    filter: &'a CompiledFilter,
    budget: u32,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<(ReadLogicalTxn<'m, B::ReadTxn<'b>>, TreeKeyEnumeration<'a>)> {
    let limits = DIRECTORY_WAVE_LIMITS;
    open_coalesced_enumeration_with_limits(backend, manifest, plan, filter, budget, limits, check)
        .await
}

/// Internal enumeration parameterized by `wave_limits` so unit tests can
/// exercise paging with small directories.
async fn open_coalesced_enumeration_with_limits<'b, 'm, 'a, B: Backend>(
    backend: &'b B,
    manifest: &'m IndexManifest,
    plan: &TreeKeyPlan,
    filter: &'a CompiledFilter,
    budget: u32,
    wave_limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<(ReadLogicalTxn<'m, B::ReadTxn<'b>>, TreeKeyEnumeration<'a>)> {
    if matches!(plan, TreeKeyPlan::Empty) || matches!(filter, CompiledFilter::Unsatisfiable) {
        let txn = open_validated_read(backend, manifest).await?;
        return Ok((txn, TreeKeyEnumeration::empty()));
    }

    let mut acc = EnumeratedTrees::new(
        manifest,
        filter,
        matches!(plan, TreeKeyPlan::ExactKeys(_)),
        budget,
    );
    if budget == 0 {
        let txn = open_validated_read(backend, manifest).await?;
        acc.exhausted = match plan {
            TreeKeyPlan::Empty => false,
            TreeKeyPlan::ExactKeys(keys) => !keys.is_empty(),
            TreeKeyPlan::Ranges(ranges) => !ranges.is_empty(),
        };
        return Ok((txn, acc.finish()));
    }

    match plan {
        TreeKeyPlan::Empty => unreachable!("handled above"),
        TreeKeyPlan::ExactKeys(keys) => {
            check()?;
            let index = manifest.logical_index_id();
            let mut sparse_floor = *EXACT_KEY_BATCH.start();
            let first_len = (budget as usize)
                .clamp(sparse_floor, *EXACT_KEY_BATCH.end())
                .min(keys.len());
            let mut batch_keys = Vec::with_capacity(1 + first_len);
            batch_keys.push(manifest.manifest_key());
            for tree_key in &keys[..first_len] {
                batch_keys.push(keys::tree_manifest_key(index, tree_key).into());
            }
            let expected_len = batch_keys.len();

            let mut raw = backend.begin_read().await?;
            let mut values = raw.batch_get(batch_keys).await?;
            if values.len() != expected_len {
                return Err(Error::new(ErrorKind::Backend));
            }
            let manifest_raw = values.remove(0);
            validate_raw_active_manifest(manifest_raw, manifest)?;
            let mut txn = ReadLogicalTxn::for_index(raw, manifest);

            let decoded = values
                .into_iter()
                .map(|raw| raw.map(|b| TreeManifest::decode(manifest, b)).transpose());
            if accept_exact_chunk(&keys[..first_len], decoded, &mut acc, &mut sparse_floor)? {
                enumerate_exact_keys_rest(
                    &mut txn,
                    manifest,
                    &keys[first_len..],
                    &mut acc,
                    sparse_floor,
                    check,
                )
                .await?;
            }
            Ok((txn, acc.finish()))
        }
        TreeKeyPlan::Ranges(ranges) => {
            check()?;
            let mut scan = DirectoryScan::new(ranges, wave_limits);
            let wave = scan.next_wave(budget);
            let first = &ranges[..wave.len()];

            let mut raw = backend.begin_read().await?;
            let (mut manifest_values, raw_pages) = raw
                .batch_get_and_scan(
                    vec![manifest.manifest_key()],
                    first,
                    scan.leg_limits(budget, wave.len()),
                )
                .await?;
            if manifest_values.len() != 1 || raw_pages.len() != first.len() {
                return Err(Error::new(ErrorKind::Backend));
            }
            validate_raw_active_manifest(manifest_values.remove(0), manifest)?;
            let mut txn = ReadLogicalTxn::for_index(raw, manifest);

            let pages = first
                .iter()
                .zip(raw_pages)
                .map(|(range, page)| validate_raw_scan_page(range, page))
                .collect::<Result<Vec<_>>>()?;
            scan.accept_wave(&wave, pages, &mut acc, check).await?;
            scan.finish(&mut txn, &mut acc, check).await?;
            Ok((txn, acc.finish()))
        }
    }
}

/// Resolves remaining exact Tree Manifest keys in adaptive `batch_get` chunks.
async fn enumerate_exact_keys_rest<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    keys: &[TreeKey],
    acc: &mut EnumeratedTrees<'_, '_>,
    mut sparse_floor: usize,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<()> {
    let index = manifest.logical_index_id();
    let mut cursor = 0_usize;

    while cursor < keys.len() {
        if acc.remaining == 0 {
            acc.exhausted = true;
            break;
        }
        super::cooperate(check).await?;

        let left = keys.len() - cursor;
        let chunk_len = (acc.remaining as usize)
            .clamp(sparse_floor, *EXACT_KEY_BATCH.end())
            .min(left);
        let chunk = &keys[cursor..cursor + chunk_len];
        cursor += chunk_len;

        let batch_keys = chunk
            .iter()
            .map(|tree_key| Bytes::from(keys::tree_manifest_key(index, tree_key)))
            .collect();
        let values = txn.batch_get_raw(batch_keys).await?;
        let decoded = values
            .into_iter()
            .map(|raw| raw.map(|b| TreeManifest::decode(manifest, b)).transpose());
        if !accept_exact_chunk(chunk, decoded, acc, &mut sparse_floor)? {
            break;
        }
    }
    Ok(())
}

/// Feeds one resolved chunk of exact `TreeManifest` lookups into `acc`,
/// doubling `sparse_floor` on empty chunks and returning `false` when the
/// budget stops enumeration.
fn accept_exact_chunk(
    chunk: &[TreeKey],
    values: impl IntoIterator<Item = Result<Option<TreeManifest>>>,
    acc: &mut EnumeratedTrees<'_, '_>,
    sparse_floor: &mut usize,
) -> Result<bool> {
    let mut present_in_chunk = 0_usize;
    for (tree_key, value) in chunk.iter().zip(values) {
        let Some(tree_manifest) = value? else {
            continue;
        };
        if !acc.try_accept(tree_key, tree_manifest.tree_id(), tree_manifest.root())? {
            break;
        }
        present_in_chunk += 1;
    }
    if acc.exhausted {
        return Ok(false);
    }
    if present_in_chunk == 0 {
        *sparse_floor = (*sparse_floor * 2).min(*EXACT_KEY_BATCH.end());
    }
    Ok(true)
}

/// One started directory range with its rows not yet accepted.
struct DirectoryLeg<'r> {
    range: &'r KeyRange,
    rows: Vec<(Bytes, Bytes)>,
    /// Where the next page starts; `None` before the first page.
    cursor: Option<Bytes>,
    complete: bool,
}

/// Ordered enumeration of disjoint directory ranges in lockstep waves.
///
/// Each wave reads the next page of several unfinished ranges in one round
/// trip, so ranges longer than their share of a wave continue together instead
/// of one after another. Rows are accepted strictly in range order; rows of
/// later ranges are held in their leg until every earlier range is finished.
struct DirectoryScan<'r> {
    /// Started ranges, from the first one not fully accepted.
    legs: VecDeque<DirectoryLeg<'r>>,
    /// Ranges not started yet. A block is always started as a whole, so ranges
    /// stay unread after the budget is spent only behind a full block.
    planned: std::slice::Chunks<'r, KeyRange>,
    /// Ranges started and rows read so far: the row density of the directory.
    started: usize,
    rows_read: usize,
    /// Key and value bytes of all rows held in `legs`.
    held_bytes: usize,
    /// Rows and bytes one wave reads, shared evenly by its legs.
    limits: ScanLimits,
}

impl<'r> DirectoryScan<'r> {
    fn new(ranges: &'r [KeyRange], limits: ScanLimits) -> Self {
        Self {
            legs: VecDeque::new(),
            planned: ranges.chunks(*DIRECTORY_WAVE_LEGS.start()),
            started: 0,
            rows_read: 0,
            held_bytes: 0,
            limits,
        }
    }

    /// Returns how many ranges the next wave should read: enough to use the
    /// remaining budget at the row density seen so far, while leaving each
    /// twice that many rows as its share of the wave.
    fn target_legs(&self, remaining: u32) -> usize {
        let wanted_rows = (remaining as usize).min(self.limits.item_limit / 2);
        let (min, max) = (*DIRECTORY_WAVE_LEGS.start(), *DIRECTORY_WAVE_LEGS.end());
        match (self.started, self.rows_read) {
            (0, _) => min,
            (_, 0) => max,
            (started, rows) => (wanted_rows * started / rows).clamp(min, max),
        }
    }

    /// Returns the bytes one leg of a minimum-sized wave reads.
    fn min_wave_leg_bytes(&self) -> usize {
        (self.limits.byte_limit / *DIRECTORY_WAVE_LEGS.start()).max(1)
    }

    /// Returns the bytes the next wave may read so that at most two waves'
    /// bytes are held, but always one leg's.
    fn wave_bytes(&self) -> usize {
        (2 * self.limits.byte_limit)
            .saturating_sub(self.held_bytes)
            .clamp(self.min_wave_leg_bytes(), self.limits.byte_limit)
    }

    /// Selects the unfinished legs to read next, starting planned ranges as
    /// needed. A leg behind more held rows than the budget can still accept is
    /// skipped. Once held rows exceed one wave's bytes, only the first
    /// unfinished legs that fit the rest are read, because finishing them
    /// releases held rows. The first leg never holds rows, so every wave makes
    /// progress.
    fn next_wave(&mut self, remaining: u32) -> Vec<usize> {
        let (target, max_legs) = if self.held_bytes > self.limits.byte_limit {
            (0, self.wave_bytes() / self.min_wave_leg_bytes())
        } else {
            (self.target_legs(remaining), usize::MAX)
        };
        let mut wave = Vec::new();
        let mut held_rows = 0;
        for index in 0.. {
            if wave.len() == max_legs || held_rows > remaining as usize {
                break;
            }
            if index == self.legs.len() {
                if wave.len() >= target {
                    break;
                }
                let Some(block) = self.planned.next() else {
                    break;
                };
                self.started += block.len();
                self.legs.extend(block.iter().map(|range| DirectoryLeg {
                    range,
                    rows: Vec::new(),
                    cursor: None,
                    complete: false,
                }));
            }
            let leg = &self.legs[index];
            held_rows += leg.rows.len();
            if !leg.complete {
                wave.push(index);
            }
        }
        wave
    }

    /// Page limits of each of `legs` ranges read in one wave: an even share of
    /// the wave, and never more rows than the budget can still accept. A lone
    /// leg is the first one, whose rows are accepted at once instead of held.
    fn leg_limits(&self, remaining: u32, legs: usize) -> ScanLimits {
        let bytes = if legs == 1 {
            self.limits.byte_limit
        } else {
            self.wave_bytes() / legs
        };
        ScanLimits {
            item_limit: (self.limits.item_limit / legs).clamp(1, remaining as usize),
            byte_limit: bytes.max(1),
        }
    }

    /// Stores one page per `wave` leg, then accepts rows in range order up to
    /// the first unfinished range or the end of the budget.
    async fn accept_wave(
        &mut self,
        wave: &[usize],
        pages: Vec<RawScanPage>,
        acc: &mut EnumeratedTrees<'_, '_>,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        const ROWS_PER_YIELD: usize = 256;

        for (&index, (rows, cursor)) in wave.iter().zip(pages) {
            let leg = &mut self.legs[index];
            self.rows_read += rows.len();
            self.held_bytes += row_bytes(&rows);
            leg.rows.extend(rows);
            leg.complete = cursor.is_none();
            leg.cursor = cursor;
        }
        let mut accepted = 0;
        while let Some(leg) = self.legs.front_mut() {
            self.held_bytes -= row_bytes(&leg.rows);
            for (key, value) in std::mem::take(&mut leg.rows) {
                if !acc.try_accept_raw(key, value)? {
                    return Ok(());
                }
                accepted += 1;
                if accepted % ROWS_PER_YIELD == 0 {
                    super::cooperate(check).await?;
                }
            }
            if !leg.complete {
                break;
            }
            self.legs.pop_front();
        }
        debug_assert!(self.held_bytes <= 2 * self.limits.byte_limit);
        Ok(())
    }

    /// Reads waves until every range is accepted or the budget stops
    /// enumeration. Ranges still unread when the budget is spent count as
    /// exhaustion.
    async fn finish<T: ReadOps>(
        mut self,
        txn: &mut ReadLogicalTxn<'_, T>,
        acc: &mut EnumeratedTrees<'_, '_>,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<()> {
        loop {
            super::cooperate(check).await?;
            if self.legs.is_empty() && self.planned.len() == 0 {
                return Ok(());
            }
            if acc.remaining == 0 {
                acc.exhausted = true;
                return Ok(());
            }
            let wave = self.next_wave(acc.remaining);
            let legs: Vec<_> = wave
                .iter()
                .map(|&index| (self.legs[index].range, self.legs[index].cursor.as_ref()))
                .collect();
            let limits = self.leg_limits(acc.remaining, legs.len());
            let pages = txn.batch_scan_raw(&legs, limits).await?;
            self.accept_wave(&wave, pages, acc, check).await?;
        }
    }
}

/// Returns the key and value bytes of `rows`.
fn row_bytes(rows: &[(Bytes, Bytes)]) -> usize {
    rows.iter()
        .map(|(key, value)| key.len() + value.len())
        .sum()
}

/// Decodes and validates one raw `TreeManifest` key/value pair fail-closed.
fn decode_raw_tree_manifest(
    manifest: &IndexManifest,
    tree_types: &[DataType],
    raw_key: Bytes,
    raw_value: Bytes,
) -> Result<(TreeKey, TreeId, PartitionKey)> {
    let tree_key =
        keys::parse_tree_manifest_key(manifest.logical_index_id(), tree_types, &raw_key)?;
    let tree_manifest = TreeManifest::decode(manifest, raw_value)?;
    Ok((tree_key, tree_manifest.tree_id(), tree_manifest.root()))
}

/// Bounded accumulator for present enumerated Tree Keys and optional residual
/// per-tree predicates across point-get, single-range, and batched-range reads.
struct EnumeratedTrees<'s, 'f> {
    manifest: &'s IndexManifest,
    filter: &'f CompiledFilter,
    mode: EnumFilterMode,
    tree_types_buf: [DataType; MAX_FIELDS],
    field_count: usize,
    ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    trees: Vec<TreeId>,
    roots: Vec<PartitionKey>,
    per_tree: Vec<Option<CompiledPredicate>>,
    budget: u32,
    remaining: u32,
    exhausted: bool,
}

impl<'s, 'f> EnumeratedTrees<'s, 'f> {
    /// Starts an accumulator charging at most `budget` present Tree Keys.
    /// `exact_keys` means every offered key came from an `ExactKeys` plan.
    fn new(
        manifest: &'s IndexManifest,
        filter: &'f CompiledFilter,
        exact_keys: bool,
        budget: u32,
    ) -> Self {
        let (tree_types_buf, field_count) = manifest.tree_key_types();
        let ordinals = manifest.tree_key_ordinals();
        let mode = if !filter.references_tree_key() {
            EnumFilterMode::AcceptDirectly
        } else if filter.has_mixed_tree_leaf() {
            EnumFilterMode::SpecializeMixed
        } else if exact_keys {
            // `plan_tree_keys` already filtered every exact key against the
            // pure-Tree-Key conjuncts, so no TreeKey decoding or AST cloning is needed.
            EnumFilterMode::AcceptDirectly
        } else {
            EnumFilterMode::FilterTreeOnly
        };
        Self {
            manifest,
            filter,
            mode,
            tree_types_buf,
            field_count,
            ordinals,
            trees: Vec::new(),
            roots: Vec::new(),
            per_tree: Vec::new(),
            budget,
            remaining: budget,
            exhausted: false,
        }
    }

    fn tree_types(&self) -> &[DataType] {
        &self.tree_types_buf[..self.field_count]
    }

    /// Finalizes the accepted trees and their residual leaf predicates.
    fn finish(self) -> TreeKeyEnumeration<'f> {
        let predicates = if self.trees.is_empty() {
            TreePredicates::None
        } else {
            match self.mode {
                EnumFilterMode::SpecializeMixed => TreePredicates::from_per_tree(self.per_tree),
                EnumFilterMode::AcceptDirectly | EnumFilterMode::FilterTreeOnly => {
                    TreePredicates::from_shared_filter(self.filter)
                }
            }
        };
        TreeKeyEnumeration {
            trees: self.trees,
            roots: self.roots,
            predicates,
            scanned_tree_keys: self.budget - self.remaining,
            scanned_tree_key_budget_exhausted: self.exhausted,
        }
    }

    fn push_accepted(&mut self, tree_id: TreeId, root: PartitionKey) {
        self.trees.push(tree_id);
        self.roots.push(root);
    }

    fn accept(&mut self, tree_key: &TreeKey, tree_id: TreeId, root: PartitionKey) -> Result<()> {
        match self.mode {
            EnumFilterMode::AcceptDirectly => {
                self.push_accepted(tree_id, root);
            }
            EnumFilterMode::FilterTreeOnly => {
                if self
                    .filter
                    .matches_tree_key(tree_key, self.tree_types(), &self.ordinals)?
                {
                    self.push_accepted(tree_id, root);
                }
            }
            EnumFilterMode::SpecializeMixed => {
                match self.filter.specialize_for_tree(
                    tree_key,
                    self.tree_types(),
                    &self.ordinals,
                )? {
                    CompiledFilter::Unsatisfiable => {}
                    CompiledFilter::MatchAll => {
                        self.push_accepted(tree_id, root);
                        self.per_tree.push(None);
                    }
                    CompiledFilter::Expr(residual) => {
                        self.push_accepted(tree_id, root);
                        self.per_tree.push(Some(residual));
                    }
                }
            }
        }
        Ok(())
    }

    fn try_accept(
        &mut self,
        tree_key: &TreeKey,
        tree_id: TreeId,
        root: PartitionKey,
    ) -> Result<bool> {
        if self.remaining == 0 {
            self.exhausted = true;
            return Ok(false);
        }
        self.remaining -= 1;
        self.accept(tree_key, tree_id, root)?;
        Ok(true)
    }

    /// Decodes and accepts one directory row, returning `false` without
    /// decoding it when the budget is spent.
    fn try_accept_raw(&mut self, raw_key: Bytes, raw_value: Bytes) -> Result<bool> {
        if self.remaining == 0 {
            self.exhausted = true;
            return Ok(false);
        }
        let (tree_key, tree_id, root) =
            decode_raw_tree_manifest(self.manifest, self.tree_types(), raw_key, raw_value)?;
        self.try_accept(&tree_key, tree_id, root)
    }
}

/// One typed interval `(lo, hi)` over a single non-NULL Tree Key field domain.
#[derive(Clone)]
struct FieldInterval {
    lo: Bound<TypedLiteral>,
    hi: Bound<TypedLiteral>,
}

impl FieldInterval {
    const fn unconstrained() -> Self {
        Self {
            lo: Bound::Unbounded,
            hi: Bound::Unbounded,
        }
    }

    fn point(value: TypedLiteral) -> Self {
        Self {
            lo: Bound::Included(value.clone()),
            hi: Bound::Included(value),
        }
    }

    const fn is_unconstrained(&self) -> bool {
        matches!((&self.lo, &self.hi), (Bound::Unbounded, Bound::Unbounded))
    }

    fn as_point(&self) -> Option<&TypedLiteral> {
        match (&self.lo, &self.hi) {
            (Bound::Included(lo), Bound::Included(hi))
                if literal_order(lo, hi) == Ordering::Equal =>
            {
                Some(lo)
            }
            _ => None,
        }
    }

    fn intersect(&self, other: &Self) -> Option<Self> {
        let candidate = Self {
            lo: pick_bound(&self.lo, &other.lo, true, true),
            hi: pick_bound(&self.hi, &other.hi, false, false),
        };
        (!interval_is_empty(&candidate)).then_some(candidate)
    }

    fn hull_with(&mut self, other: &Self) {
        self.lo = pick_bound(&self.lo, &other.lo, true, false);
        self.hi = pick_bound(&self.hi, &other.hi, false, true);
    }
}

/// One conjunction of single per-field intervals across all Tree Key fields.
#[derive(Clone)]
struct Conjunction {
    fields: Vec<FieldInterval>,
}

impl Conjunction {
    fn unconstrained(field_count: usize) -> Self {
        Self {
            fields: vec![FieldInterval::unconstrained(); field_count],
        }
    }

    fn with_field(field_count: usize, ordinal: usize, interval: FieldInterval) -> Self {
        let mut conj = Self::unconstrained(field_count);
        conj.fields[ordinal] = interval;
        conj
    }

    fn is_unconstrained(&self) -> bool {
        self.fields.iter().all(FieldInterval::is_unconstrained)
    }

    fn is_complete_point(&self) -> bool {
        self.fields
            .iter()
            .all(|interval| interval.as_point().is_some())
    }

    /// Returns the smallest Tree Key ordinal constrained by this conjunction.
    fn earliest_constrained(&self) -> usize {
        self.fields
            .iter()
            .position(|interval| !interval.is_unconstrained())
            .unwrap_or(self.fields.len())
    }

    fn intersect(&self, other: &Self) -> Option<Self> {
        let mut fields = Vec::with_capacity(self.fields.len());
        for (left, right) in self.fields.iter().zip(&other.fields) {
            fields.push(left.intersect(right)?);
        }
        Some(Self { fields })
    }

    fn widen_with(&mut self, other: &Self) {
        for (dst, src) in self.fields.iter_mut().zip(&other.fields) {
            dst.hull_with(src);
        }
    }

    /// Computes the tightest single bounding conjunction covering all `branches`.
    fn hull(branches: &[Self]) -> Self {
        let mut acc = branches[0].clone();
        for branch in &branches[1..] {
            acc.widen_with(branch);
        }
        acc
    }
}

/// Bounded Disjunctive Normal Form over Tree Key conjunctions (`len <= limit`).
enum Dnf {
    Full,
    Branches(Vec<Conjunction>),
}

impl Dnf {
    fn is_empty(&self) -> bool {
        matches!(self, Self::Branches(branches) if branches.is_empty())
    }

    fn from_single(conj: Conjunction) -> Self {
        if conj.is_unconstrained() {
            Self::Full
        } else {
            Self::Branches(vec![conj])
        }
    }
}

/// Extracts a sound bounded DNF (`<= limit` conjunctions) from an NNF
/// [`CompiledExpression`].
fn extract_dnf(
    expression: &CompiledExpression,
    ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
    field_count: usize,
    limit: usize,
) -> Dnf {
    match expression {
        CompiledExpression::And(children) => {
            let mut acc = Dnf::Full;
            for child in children.iter() {
                let child_dnf = extract_dnf(child, ordinals, field_count, limit);
                acc = dnf_and(acc, child_dnf, limit);
                if acc.is_empty() {
                    break;
                }
            }
            acc
        }
        CompiledExpression::Or(children) => {
            let mut combined: Vec<Conjunction> = Vec::new();
            let mut widened: Option<Conjunction> = None;
            for child in children.iter() {
                match extract_dnf(child, ordinals, field_count, limit) {
                    Dnf::Full => return Dnf::Full,
                    Dnf::Branches(branches) if branches.is_empty() => {}
                    Dnf::Branches(branches) => {
                        if widened.is_none()
                            && combined.len().saturating_add(branches.len()) <= limit
                        {
                            combined.extend(branches);
                            continue;
                        }
                        let hull = widened.get_or_insert_with(|| {
                            let base = if combined.is_empty() {
                                Conjunction::hull(&branches)
                            } else {
                                Conjunction::hull(&combined)
                            };
                            combined.clear();
                            base
                        });
                        for branch in &branches {
                            hull.widen_with(branch);
                        }
                        if hull.is_unconstrained() {
                            return Dnf::Full;
                        }
                    }
                }
            }
            widened.map_or(Dnf::Branches(combined), Dnf::from_single)
        }
        CompiledExpression::Compare {
            field, op, value, ..
        } => match tree_ordinal(ordinals, *field) {
            Some(ordinal) => {
                let interval = match op {
                    CompareOp::Eq => FieldInterval::point(value.clone()),
                    // Leave `NotEq` unbounded to prevent splitting directory scans
                    // into serial multi-range RPCs; exact filtering enforces it.
                    CompareOp::NotEq => return Dnf::Full,
                    CompareOp::Lt => FieldInterval {
                        lo: Bound::Unbounded,
                        hi: Bound::Excluded(value.clone()),
                    },
                    CompareOp::LessOrEqual => FieldInterval {
                        lo: Bound::Unbounded,
                        hi: Bound::Included(value.clone()),
                    },
                    CompareOp::Gt => FieldInterval {
                        lo: Bound::Excluded(value.clone()),
                        hi: Bound::Unbounded,
                    },
                    CompareOp::GreaterOrEqual => FieldInterval {
                        lo: Bound::Included(value.clone()),
                        hi: Bound::Unbounded,
                    },
                };
                if interval_is_empty(&interval) {
                    Dnf::Branches(Vec::new())
                } else {
                    Dnf::Branches(vec![Conjunction::with_field(
                        field_count,
                        ordinal,
                        interval,
                    )])
                }
            }
            None => Dnf::Full,
        },
        CompiledExpression::In {
            field,
            values,
            negated: false,
            ..
        } => match tree_ordinal(ordinals, *field) {
            Some(ordinal) => {
                let set = values.as_ref();
                if set.len() <= limit {
                    let mut branches = Vec::with_capacity(set.len());
                    for idx in 0..set.len() {
                        branches.push(Conjunction::with_field(
                            field_count,
                            ordinal,
                            FieldInterval::point(set.get(idx)),
                        ));
                    }
                    Dnf::Branches(branches)
                } else {
                    // Conservatively widen oversized `IN` lists to their tight
                    // `[min, max]` bounding range rather than a full scan.
                    let interval = FieldInterval {
                        lo: Bound::Included(set.first()),
                        hi: Bound::Included(set.last()),
                    };
                    Dnf::Branches(vec![Conjunction::with_field(
                        field_count,
                        ordinal,
                        interval,
                    )])
                }
            }
            None => Dnf::Full,
        },
        // Leave `NotIn` unbounded in range planning; `NullCheck` never
        // references non-nullable Tree Key fields after NNF compilation.
        CompiledExpression::In { negated: true, .. } | CompiledExpression::NullCheck { .. } => {
            Dnf::Full
        }
    }
}

/// Intersects two bounded DNFs in `O(limit)` time without Cartesian explosion.
fn dnf_and(left: Dnf, right: Dnf, limit: usize) -> Dnf {
    match (left, right) {
        (Dnf::Branches(b), _) | (_, Dnf::Branches(b)) if b.is_empty() => Dnf::Branches(Vec::new()),
        (Dnf::Full, other) | (other, Dnf::Full) => other,
        (Dnf::Branches(a), Dnf::Branches(b)) => {
            if a.len().saturating_mul(b.len()) <= limit {
                let mut result = Vec::with_capacity(a.len() * b.len());
                for x in &a {
                    for y in &b {
                        if let Some(inter) = x.intersect(y) {
                            result.push(inter);
                        }
                    }
                }
                return Dnf::Branches(result);
            }
            // Product exceeds `limit`: preserve the side constraining an earlier
            // Tree Key field and collapse the other side to its tight bounding hull.
            let a_earliest = a
                .iter()
                .map(Conjunction::earliest_constrained)
                .min()
                .unwrap_or(usize::MAX);
            let b_earliest = b
                .iter()
                .map(Conjunction::earliest_constrained)
                .min()
                .unwrap_or(usize::MAX);
            let (kept, to_hull) = if a_earliest <= b_earliest {
                (a, b)
            } else {
                (b, a)
            };
            let hull = Conjunction::hull(&to_hull);
            let mut result = Vec::with_capacity(kept.len());
            for branch in &kept {
                if let Some(inter) = branch.intersect(&hull) {
                    result.push(inter);
                }
            }
            Dnf::Branches(result)
        }
    }
}

/// Fast path for simple exclusion-free exact Tree Key plans (`Eq`, `In`, or
/// a flat conjunction of `Eq` pinning every Tree Key field), bypassing DNF /
/// `Conjunction` / `FieldInterval` allocations and redundant exact filtering.
fn try_fast_exact_plan(
    expr: &CompiledExpression,
    ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
    tree_types: &[DataType],
    limit: usize,
) -> Result<Option<TreeKeyPlan>> {
    if let CompiledExpression::In {
        field,
        values,
        negated: false,
        ..
    } = expr
        && tree_types.len() == 1
        && tree_ordinal(ordinals, *field) == Some(0)
        && values.len() <= limit
    {
        let mut keys = Vec::with_capacity(values.len());
        values.try_for_each_scalar(|scalar| {
            keys.push(TreeKey::encode_scalar(tree_types[0], scalar)?);
            Ok(())
        })?;
        debug_assert!(
            keys.windows(2)
                .all(|pair| pair[0].as_bytes() < pair[1].as_bytes()),
            "TypedSet canonical order must match memcomparable TreeKey byte order"
        );
        return Ok(Some(TreeKeyPlan::ExactKeys(keys)));
    }
    let conjuncts = match expr {
        CompiledExpression::And(children) => children.as_ref(),
        CompiledExpression::Compare {
            op: CompareOp::Eq, ..
        } => std::slice::from_ref(expr),
        _ => return Ok(None),
    };
    let mut pinned = [None::<TypedScalarRef<'_>>; MAX_FIELDS];
    let mut pinned_count = 0_usize;
    for child in conjuncts {
        let CompiledExpression::Compare {
            field,
            op: CompareOp::Eq,
            value,
            ..
        } = child
        else {
            return Ok(None);
        };
        let Some(ord) = tree_ordinal(ordinals, *field) else {
            return Ok(None);
        };
        let scalar = value.as_scalar_ref();
        match pinned[ord] {
            None => {
                pinned[ord] = Some(scalar);
                pinned_count += 1;
            }
            Some(existing) if existing.cmp_same_domain(scalar) == Some(Ordering::Equal) => {}
            Some(_) => return Ok(Some(TreeKeyPlan::Empty)),
        }
    }
    if pinned_count != tree_types.len() {
        return Ok(None);
    }
    let key = TreeKey::encode_scalars(
        tree_types,
        pinned[..tree_types.len()].iter().flatten().copied(),
    )?;
    Ok(Some(TreeKeyPlan::ExactKeys(vec![key])))
}

/// Reusable byte buffers for zero-churn directory range materialization.
#[derive(Default)]
struct RangeScratch {
    prefix: Vec<u8>,
    lo: Vec<u8>,
    hi: Vec<u8>,
}

fn encode_bound<'a>(bound: Bound<&TypedLiteral>, buf: &'a mut Vec<u8>) -> Bound<&'a [u8]> {
    buf.clear();
    match bound {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(value) => {
            TreeKey::push_scalar(value.as_scalar_ref(), buf);
            Bound::Included(buf.as_slice())
        }
        Bound::Excluded(value) => {
            TreeKey::push_scalar(value.as_scalar_ref(), buf);
            Bound::Excluded(buf.as_slice())
        }
    }
}

/// Materializes one DNF branch as a directory byte range directly from
/// [`TypedLiteral`] bytes without allocating intermediate `Value`s or `TreeKey`s.
///
/// Returns `None` when the resulting byte range is empty (`start >= end`).
fn materialize_range(
    index: LogicalIndexId,
    branch: &Conjunction,
    scratch: &mut RangeScratch,
) -> Result<Option<KeyRange>> {
    scratch.prefix.clear();
    let mut next_interval = None;
    for interval in &branch.fields {
        if let Some(point) = interval.as_point() {
            TreeKey::push_scalar(point.as_scalar_ref(), &mut scratch.prefix);
        } else {
            next_interval = Some(interval);
            break;
        }
    }
    if scratch.prefix.len() > keys::MAX_TREE_KEY_BYTES {
        return Err(Error::invalid_argument());
    }
    let (lo, hi) = match next_interval {
        Some(interval) => (
            encode_bound(interval.lo.as_ref(), &mut scratch.lo),
            encode_bound(interval.hi.as_ref(), &mut scratch.hi),
        ),
        None => (Bound::Unbounded, Bound::Unbounded),
    };
    Ok(keys::tree_manifest_plan_range(
        index,
        &scratch.prefix,
        lo,
        hi,
    ))
}

/// Merges overlapping or adjacent sorted byte ranges, preserving order.
fn merge_ranges(ranges: Vec<KeyRange>) -> Vec<KeyRange> {
    let mut merged: Vec<KeyRange> = Vec::with_capacity(ranges.len());
    for range in ranges {
        match merged.last_mut() {
            Some(last) if last.end() >= range.start() => {
                if range.end() > last.end() {
                    *last = KeyRange::new(last.start().to_vec(), range.end().to_vec());
                }
            }
            _ => merged.push(range),
        }
    }
    merged
}

fn interval_is_empty(interval: &FieldInterval) -> bool {
    if matches!(&interval.lo, Bound::Excluded(value) if value.is_domain_max())
        || matches!(&interval.hi, Bound::Excluded(value) if value.is_domain_min())
    {
        return true;
    }
    match (&interval.lo, &interval.hi) {
        (Bound::Included(lo), Bound::Included(hi)) => literal_order(lo, hi) == Ordering::Greater,
        (Bound::Included(lo), Bound::Excluded(hi)) | (Bound::Excluded(lo), Bound::Included(hi)) => {
            literal_order(lo, hi) != Ordering::Less
        }
        (Bound::Excluded(TypedLiteral::Bool(_)), Bound::Excluded(TypedLiteral::Bool(_))) => true,
        (Bound::Excluded(TypedLiteral::I64(lo)), Bound::Excluded(TypedLiteral::I64(hi))) => {
            lo.checked_add(1).is_none_or(|next| next >= *hi)
        }
        (Bound::Excluded(lo), Bound::Excluded(hi)) => literal_order(lo, hi) != Ordering::Less,
        (Bound::Unbounded, _) | (_, Bound::Unbounded) => false,
    }
}

/// Orders lower (`is_lower = true`: `Unbounded < Included < Excluded`) or upper
/// (`is_lower = false`: `Excluded < Included < Unbounded`) interval bounds.
fn cmp_bound(left: &Bound<TypedLiteral>, right: &Bound<TypedLiteral>, is_lower: bool) -> Ordering {
    let unbounded_ord = if is_lower {
        Ordering::Less
    } else {
        Ordering::Greater
    };
    match (left, right) {
        (Bound::Unbounded, Bound::Unbounded) => Ordering::Equal,
        (Bound::Unbounded, _) => unbounded_ord,
        (_, Bound::Unbounded) => unbounded_ord.reverse(),
        (Bound::Included(l), Bound::Included(r)) | (Bound::Excluded(l), Bound::Excluded(r)) => {
            literal_order(l, r)
        }
        (Bound::Included(l), Bound::Excluded(r)) => literal_order(l, r).then(unbounded_ord),
        (Bound::Excluded(l), Bound::Included(r)) => {
            literal_order(l, r).then(unbounded_ord.reverse())
        }
    }
}

fn pick_bound(
    left: &Bound<TypedLiteral>,
    right: &Bound<TypedLiteral>,
    is_lower: bool,
    want_greater: bool,
) -> Bound<TypedLiteral> {
    let prefer_right = if want_greater {
        Ordering::Less
    } else {
        Ordering::Greater
    };
    if cmp_bound(left, right, is_lower) == prefer_right {
        right.clone()
    } else {
        left.clone()
    }
}

/// Orders two validated same-domain literals from a [`CompiledFilter`].
fn literal_order(left: &TypedLiteral, right: &TypedLiteral) -> Ordering {
    left.cmp_same_domain(right).unwrap_or(Ordering::Equal)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use crate::api::{
        CompareOp, DataType, FieldId, FieldSchema, IndexConfig, LogicalIndexId, MAX_STRING_BYTES,
        Metric, Predicate, Value, typed_order,
    };
    use crate::storage::backend::ScanLimits;
    use crate::storage::keys::{self, KeyRange, TreeKey};
    use crate::storage::test_support::{MockBackend, MockReadTxn, id, pk};
    use crate::storage::values::{IndexLifecycle, IndexManifest, TreeManifest};

    use super::*;

    fn test_manifest(fields: Vec<FieldSchema>, tree_fields: Vec<FieldId>) -> IndexManifest {
        let config = IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .with_fields(fields)
            .expect("valid fields")
            .with_tree_key_fields(tree_fields)
            .expect("valid tree key fields");
        IndexManifest::new(IndexLifecycle::Active, id(1), config, [0; 32]).expect("valid manifest")
    }

    fn i64_field(name: &str) -> FieldSchema {
        FieldSchema::new(name, DataType::I64).expect("valid field")
    }

    fn string_field(name: &str) -> FieldSchema {
        FieldSchema::new(name, DataType::String).expect("valid field")
    }

    fn i64_value(value: i64) -> Value {
        Value::I64(value)
    }

    fn string_value(value: &str) -> Value {
        Value::String(value.to_owned())
    }

    fn compare(field: u16, op: CompareOp, value: Value) -> Predicate {
        Predicate::Compare {
            field: FieldId(field),
            op,
            value,
        }
    }

    fn compile(manifest: &IndexManifest, predicate: Option<&Predicate>) -> Result<CompiledFilter> {
        match predicate {
            Some(predicate) => CompiledFilter::compile(predicate.clone(), manifest),
            None => Ok(CompiledFilter::MatchAll),
        }
    }

    fn plan_for(
        manifest: &IndexManifest,
        predicate: Option<&Predicate>,
        range_limit: u32,
    ) -> Result<(TreeKeyPlan, CompiledFilter)> {
        let filter = compile(manifest, predicate)?;
        let plan = plan_tree_keys_with_limit(manifest, &filter, range_limit)?;
        Ok((plan, filter))
    }

    /// Returns whether `tree_key` is covered by `plan` and accepted by `filter`.
    fn plan_accepts(
        manifest: &IndexManifest,
        plan: &TreeKeyPlan,
        filter: &CompiledFilter,
        tree_key: &TreeKey,
    ) -> bool {
        let covered = match plan {
            TreeKeyPlan::Empty => false,
            TreeKeyPlan::ExactKeys(keys) => keys
                .binary_search_by(|key| key.as_bytes().cmp(tree_key.as_bytes()))
                .is_ok(),
            TreeKeyPlan::Ranges(ranges) => {
                let directory_key = keys::tree_manifest_key(manifest.logical_index_id(), tree_key);
                ranges.iter().any(|range| {
                    range.start() <= directory_key.as_slice()
                        && directory_key.as_slice() < range.end()
                })
            }
        };
        if !covered {
            return false;
        }
        let (types_buf, count) = manifest.tree_key_types();
        let ordinals = manifest.tree_key_ordinals();
        !matches!(
            filter
                .specialize_for_tree(tree_key, &types_buf[..count], &ordinals)
                .expect("specialize"),
            CompiledFilter::Unsatisfiable
        )
    }

    /// The expected directory range for one planned field expansion.
    fn expected_range(
        index: LogicalIndexId,
        types: &[DataType],
        prefix_values: &[Value],
        lo: Bound<&Value>,
        hi: Bound<&Value>,
    ) -> KeyRange {
        let prefix = TreeKey::encode(&types[..prefix_values.len()], prefix_values)
            .expect("canonical prefix");
        let ty = types.get(prefix_values.len()).copied();
        let encode = |bound: Bound<&Value>| match bound {
            Bound::Unbounded => Bound::Unbounded,
            Bound::Included(value) => Bound::Included(
                TreeKey::encode(
                    std::slice::from_ref(&ty.expect("bound implies a field type")),
                    std::slice::from_ref(value),
                )
                .expect("canonical bound")
                .as_bytes()
                .to_vec(),
            ),
            Bound::Excluded(value) => Bound::Excluded(
                TreeKey::encode(
                    std::slice::from_ref(&ty.expect("bound implies a field type")),
                    std::slice::from_ref(value),
                )
                .expect("canonical bound")
                .as_bytes()
                .to_vec(),
            ),
        };
        let lower = encode(lo);
        let upper = encode(hi);
        keys::tree_manifest_plan_range(
            index,
            prefix.as_bytes(),
            lower.as_ref().map(Vec::as_slice),
            upper.as_ref().map(Vec::as_slice),
        )
        .expect("non-empty expected range")
    }

    fn assert_ordered_and_disjoint(plan: &TreeKeyPlan) {
        match plan {
            TreeKeyPlan::Empty => {}
            TreeKeyPlan::ExactKeys(keys) => {
                for pair in keys.windows(2) {
                    assert!(
                        pair[0].as_bytes() < pair[1].as_bytes(),
                        "exact keys must be strictly ordered and deduplicated"
                    );
                }
            }
            TreeKeyPlan::Ranges(ranges) => {
                for pair in ranges.windows(2) {
                    assert!(
                        pair[0].end() <= pair[1].start(),
                        "ranges must be ordered and disjoint"
                    );
                }
            }
        }
    }

    // --- Planning ---

    #[test]
    fn no_predicate_and_no_tree_fields_plan_one_exact_empty_key() {
        let manifest = test_manifest(vec![], vec![]);
        let (plan, filter) = plan_for(&manifest, None, MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let empty = TreeKey::encode(&[], &[]).expect("empty key");
        assert_eq!(plan.exact_keys(), Some(std::slice::from_ref(&empty)));
        assert!(!plan.is_empty());
        assert!(plan_accepts(&manifest, &plan, &filter, &empty));
    }

    #[test]
    fn not_eq_and_not_in_stay_single_range_without_scan_fragmentation() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        // `NOT(a = 1 OR a = 2)` stays a single directory scan rather than
        // fragmenting into serial multi-range scans, while still rejecting 1 & 2.
        let predicate = Predicate::Not(Box::new(Predicate::Or(vec![
            compare(0, CompareOp::Eq, i64_value(1)),
            compare(0, CompareOp::Eq, i64_value(2)),
        ])));
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        assert_eq!(plan.ranges(), &[keys::tree_manifest_range(id(1))]);
        for (value, accepted) in [(0, true), (1, false), (2, false), (3, true)] {
            let tk = TreeKey::encode(&[DataType::I64], &[i64_value(value)]).expect("key");
            assert_eq!(plan_accepts(&manifest, &plan, &filter, &tk), accepted);
        }

        // `a IN (1, 2, 3) AND a != 2` still prunes `2` from ExactKeys before KV lookup.
        let in_minus = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(1), i64_value(2), i64_value(3)],
            },
            compare(0, CompareOp::NotEq, i64_value(2)),
        ]);
        let (exact_plan, _) =
            plan_for(&manifest, Some(&in_minus), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let tk1 = TreeKey::encode(&[DataType::I64], &[i64_value(1)]).unwrap();
        let tk3 = TreeKey::encode(&[DataType::I64], &[i64_value(3)]).unwrap();
        assert_eq!(exact_plan.exact_keys(), Some([tk1, tk3].as_slice()));
    }

    #[test]
    fn correlated_multi_field_or_stays_exact_keys_without_cartesian_blowup() {
        let manifest = test_manifest(
            vec![i64_field("a"), string_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        let types = [DataType::I64, DataType::String];
        // 40 correlated branches (`40 * 40 = 1600 > 1024`) stay 40 exact keys!
        let branches: Vec<Predicate> = (1..=40_i64)
            .map(|i| {
                Predicate::And(vec![
                    compare(0, CompareOp::Eq, i64_value(i)),
                    compare(1, CompareOp::Eq, string_value(&format!("r{i:02}"))),
                ])
            })
            .collect();
        let predicate = Predicate::Or(branches);
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let exact = plan
            .exact_keys()
            .expect("40 exact keys without range fallback");
        assert_eq!(exact.len(), 40);
        assert_ordered_and_disjoint(&plan);

        let present = TreeKey::encode(&types, &[i64_value(17), string_value("r17")]).unwrap();
        let cross_fp = TreeKey::encode(&types, &[i64_value(17), string_value("r18")]).unwrap();
        assert!(plan_accepts(&manifest, &plan, &filter, &present));
        assert!(!plan_accepts(&manifest, &plan, &filter, &cross_fp));
    }

    #[test]
    fn non_tree_leaf_conjunction_keeps_exact_key_while_disjunction_widens() {
        let manifest = test_manifest(
            vec![
                i64_field("a"),
                FieldSchema::new("other", DataType::I64)
                    .expect("field")
                    .nullable(),
            ],
            vec![FieldId(0)],
        );
        let conj = Predicate::And(vec![
            compare(0, CompareOp::Eq, i64_value(5)),
            Predicate::IsNull(FieldId(1)),
        ]);
        let (plan, _) = plan_for(&manifest, Some(&conj), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let expected = TreeKey::encode(&[DataType::I64], &[i64_value(5)]).expect("key");
        assert_eq!(plan.exact_keys(), Some(std::slice::from_ref(&expected)));

        for predicate in [
            Predicate::Or(vec![
                compare(0, CompareOp::Eq, i64_value(5)),
                Predicate::IsNull(FieldId(1)),
            ]),
            Predicate::Not(Box::new(conj)),
        ] {
            let (plan, _) =
                plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
            assert_eq!(plan.ranges(), &[keys::tree_manifest_range(id(1))]);
        }
    }

    #[test]
    fn zero_range_limit_fails_validation() {
        let manifest = test_manifest(
            vec![i64_field("a"), string_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        assert_eq!(
            plan_tree_keys_with_limit(&manifest, &CompiledFilter::MatchAll, 0)
                .expect_err("zero range limit")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn boundary_values_plan_emptily_or_precisely() {
        // Acceptance at `i64::MIN`/`i64::MAX` is covered by the small-domain
        // oracle; this pins that out-of-domain bounds cost no directory read
        // and that `>= i64::MAX` plans exactly one half-open range.
        let i64_manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        for (op, bound) in [(CompareOp::Gt, i64::MAX), (CompareOp::Lt, i64::MIN)] {
            let predicate = compare(0, op, i64_value(bound));
            let (plan, _) =
                plan_for(&i64_manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
            assert!(plan.is_empty(), "{op:?} {bound}");
        }
        let max = i64_value(i64::MAX);
        let predicate = compare(0, CompareOp::GreaterOrEqual, max.clone());
        let (plan, _) =
            plan_for(&i64_manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let expected = expected_range(
            id(1),
            &[DataType::I64],
            &[],
            Bound::Included(&max),
            Bound::Unbounded,
        );
        assert_eq!(plan.ranges(), &[expected]);

        let f64_manifest = test_manifest(
            vec![FieldSchema::new("a", DataType::F64).expect("field")],
            vec![FieldId(0)],
        );
        let (plan, filter) = plan_for(
            &f64_manifest,
            Some(&compare(0, CompareOp::Eq, Value::F64(1.0))),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let one = TreeKey::encode(&[DataType::F64], &[Value::F64(1.0)]).expect("canonical key");
        assert_eq!(plan.exact_keys(), Some(std::slice::from_ref(&one)));
        assert!(plan_accepts(&f64_manifest, &plan, &filter, &one));
        let next = Value::F64(f64::from_bits(1.0_f64.to_bits() + 1));
        let next_key = TreeKey::encode(&[DataType::F64], &[next]).expect("canonical key");
        assert!(!plan_accepts(&f64_manifest, &plan, &filter, &next_key));

        let adjacent_ulps = Predicate::And(vec![
            compare(0, CompareOp::Gt, Value::F64(1.0)),
            compare(0, CompareOp::Lt, Value::F64(1.0_f64.next_up())),
        ]);
        assert!(
            plan_for(
                &f64_manifest,
                Some(&adjacent_ulps),
                MAX_TREE_KEY_SCAN_RANGES
            )
            .expect("plan")
            .0
            .is_empty()
        );

        let str_manifest = test_manifest(vec![string_field("a")], vec![FieldId(0)]);
        let (str_plan, str_filter) = plan_for(
            &str_manifest,
            Some(&compare(0, CompareOp::Lt, string_value("b"))),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let expected = expected_range(
            id(1),
            &[DataType::String],
            &[],
            Bound::Unbounded,
            Bound::Excluded(&string_value("b")),
        );
        assert_eq!(str_plan.ranges(), std::slice::from_ref(&expected));
        for value in ["", "a", "a\u{0}", "aa"] {
            let tree_key = TreeKey::encode(&[DataType::String], &[string_value(value)])
                .expect("canonical key");
            assert!(
                plan_accepts(&str_manifest, &str_plan, &str_filter, &tree_key),
                "{value:?}"
            );
        }
        for value in ["b", "b\u{0}", "c"] {
            let tree_key = TreeKey::encode(&[DataType::String], &[string_value(value)])
                .expect("canonical key");
            assert!(
                !plan_accepts(&str_manifest, &str_plan, &str_filter, &tree_key),
                "{value:?}"
            );
        }
    }

    #[test]
    fn adjacent_in_values_preserve_trailing_tree_key_expansion() {
        let manifest = test_manifest(
            vec![i64_field("tenant"), string_field("region")],
            vec![FieldId(0), FieldId(1)],
        );
        let types = [DataType::I64, DataType::String];

        let eq_pred = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(2), i64_value(1)],
            },
            compare(1, CompareOp::Eq, string_value("us")),
        ]);
        let (eq_plan, _) =
            plan_for(&manifest, Some(&eq_pred), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let tk1 = TreeKey::encode(&types, &[i64_value(1), string_value("us")]).unwrap();
        let tk2 = TreeKey::encode(&types, &[i64_value(2), string_value("us")]).unwrap();
        assert_eq!(eq_plan.exact_keys(), Some([tk1, tk2].as_slice()));

        let range_pred = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(1), i64_value(2)],
            },
            compare(1, CompareOp::GreaterOrEqual, string_value("m")),
            compare(1, CompareOp::Lt, string_value("p")),
        ]);
        let (range_plan, _) =
            plan_for(&manifest, Some(&range_pred), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let r1 = expected_range(
            id(1),
            &types,
            &[i64_value(1)],
            Bound::Included(&string_value("m")),
            Bound::Excluded(&string_value("p")),
        );
        let r2 = expected_range(
            id(1),
            &types,
            &[i64_value(2)],
            Bound::Included(&string_value("m")),
            Bound::Excluded(&string_value("p")),
        );
        assert_eq!(range_plan.ranges(), &[r1, r2]);
    }

    // --- Enumeration ---

    fn directory_item(
        manifest: &IndexManifest,
        types: &[DataType],
        values: &[Value],
    ) -> (Vec<u8>, Vec<u8>) {
        let tree_key = TreeKey::encode(types, values).expect("canonical key");
        let key = keys::tree_manifest_key(manifest.logical_index_id(), &tree_key);
        let value = TreeManifest::new(fixture_tree_id(&tree_key), pk(1)).encode();
        (key, value)
    }

    /// Deterministic fixture `TreeId` for a Tree Key, so assertions can name
    /// expected trees by their values.
    fn fixture_tree_id(tree_key: &TreeKey) -> TreeId {
        if tree_key.as_bytes().is_empty() {
            return TreeId::INITIAL;
        }
        TreeId::new(xxhash_rust::xxh3::xxh3_64(tree_key.as_bytes()).max(2))
            .expect("non-zero tree id")
    }

    /// Enumerates `plan` through the production coalesced entry point over a
    /// mock snapshot holding the Active Manifest and `data`, returning the raw
    /// snapshot (for call-shape counters) with the enumeration.
    async fn enumerate_checked<'a>(
        manifest: &IndexManifest,
        plan: &TreeKeyPlan,
        filter: &'a CompiledFilter,
        budget: u32,
        limits: ScanLimits,
        data: Vec<(Vec<u8>, Vec<u8>)>,
        check: &(impl Fn() -> Result<()> + Sync),
    ) -> Result<(MockReadTxn, TreeKeyEnumeration<'a>)> {
        let manifest_row = (
            manifest.manifest_key().to_vec(),
            manifest.encode().expect("canonical manifest"),
        );
        let backend = MockBackend::new().with_items(data.into_iter().chain([manifest_row]));
        let (txn, enumeration) = open_coalesced_enumeration_with_limits(
            &backend, manifest, plan, filter, budget, limits, check,
        )
        .await?;
        Ok((txn.into_raw(), enumeration))
    }

    async fn enumerate<'a>(
        manifest: &IndexManifest,
        plan: &TreeKeyPlan,
        filter: &'a CompiledFilter,
        budget: u32,
        data: Vec<(Vec<u8>, Vec<u8>)>,
    ) -> (MockReadTxn, TreeKeyEnumeration<'a>) {
        enumerate_checked(
            manifest,
            plan,
            filter,
            budget,
            DIRECTORY_WAVE_LIMITS,
            data,
            &|| Ok(()),
        )
        .await
        .expect("enumerate")
    }

    fn tree_ids(types: &[DataType], rows: Vec<Vec<Value>>) -> Vec<TreeId> {
        rows.iter()
            .map(|values| fixture_tree_id(&TreeKey::encode(types, values).expect("canonical key")))
            .collect()
    }

    #[tokio::test]
    async fn exact_key_enumeration_coalesces_manifest_into_batch_get_without_scanning() {
        let manifest = test_manifest(vec![i64_field("tenant")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=5)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        let (plan, filter) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(4), i64_value(1), i64_value(99)],
            }),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let (raw, enumeration) = enumerate(&manifest, &plan, &filter, 10, data).await;
        assert_eq!((raw.scans, raw.gets), (0, 0));
        // One round trip: the Active Manifest plus the three exact keys.
        assert_eq!(raw.batch_sizes, vec![4]);
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
        assert_eq!(
            enumeration.trees(),
            tree_ids(&types, vec![vec![i64_value(1)], vec![i64_value(4)]])
        );
        assert!(!enumeration.predicates().has_leaf_predicate());
    }

    #[tokio::test]
    async fn sparse_exact_keys_with_budget_one_batch_instead_of_serial_gets() {
        let manifest = test_manifest(vec![i64_field("tenant")], vec![FieldId(0)]);
        let types = [DataType::I64];
        // Only the very last key (200) exists out of 200 requested keys.
        let data = vec![directory_item(&manifest, &types, &[i64_value(200)])];
        let values: Vec<Value> = (1..=200_i64).map(i64_value).collect();
        let (plan, filter) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values,
            }),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let (raw, enumeration) = enumerate(&manifest, &plan, &filter, 1, data).await;
        assert_eq!(raw.gets, 0);
        assert!(
            raw.batch_sizes.len() <= 5,
            "expected adaptive batching, got {:?}",
            raw.batch_sizes
        );
        assert_eq!(enumeration.scanned_tree_keys(), 1);
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
        assert_eq!(
            enumeration.trees(),
            tree_ids(&types, vec![vec![i64_value(200)]])
        );
    }

    #[tokio::test]
    async fn multi_range_enumeration_uses_batch_scan_and_preserves_shared_leaf_predicate() {
        let manifest = test_manifest(
            vec![
                i64_field("tenant"),
                string_field("region"),
                i64_field("score"),
            ],
            vec![FieldId(0), FieldId(1)],
        );
        let types = [DataType::I64, DataType::String];
        let data = vec![
            directory_item(&manifest, &types, &[i64_value(1), string_value("m1")]),
            directory_item(&manifest, &types, &[i64_value(1), string_value("z1")]),
            directory_item(&manifest, &types, &[i64_value(2), string_value("n1")]),
            directory_item(&manifest, &types, &[i64_value(3), string_value("o1")]),
        ];
        let predicate = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(1), i64_value(2), i64_value(3)],
            },
            compare(1, CompareOp::GreaterOrEqual, string_value("m")),
            compare(1, CompareOp::Lt, string_value("p")),
            compare(2, CompareOp::Gt, i64_value(50)),
        ]);
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        assert_eq!(plan.ranges().len(), 3);

        let (raw, enumeration) = enumerate(&manifest, &plan, &filter, 10, data).await;
        // One round trip: the Active Manifest get pipelined with all three ranges.
        assert_eq!(raw.batch_get_and_scan_sizes, vec![(1, 3)]);
        assert_eq!((raw.batch_scan_sizes.as_slice(), raw.scans), (&[3][..], 3));
        assert_eq!(enumeration.scanned_tree_keys(), 3);
        assert!(matches!(
            enumeration.predicates(),
            TreePredicates::Shared(_)
        ));
        assert_eq!(
            enumeration.trees(),
            tree_ids(
                &types,
                vec![
                    vec![i64_value(1), string_value("m1")],
                    vec![i64_value(2), string_value("n1")],
                    vec![i64_value(3), string_value("o1")],
                ]
            )
        );
    }

    /// A `(tenant, region)` directory with `regions(tenant)` trees for each of
    /// `tenants` tenants, an `IN` plan over all of them, and the trees in Tree
    /// Key order. Tenants are not adjacent, so every tenant is its own range.
    #[expect(clippy::type_complexity, reason = "one-off fixture tuple")]
    fn tenant_region_fixture(
        tenants: i64,
        regions: impl Fn(i64) -> i64,
    ) -> (
        IndexManifest,
        TreeKeyPlan,
        CompiledFilter,
        Vec<(Vec<u8>, Vec<u8>)>,
        Vec<TreeId>,
    ) {
        let manifest = test_manifest(
            vec![i64_field("tenant"), i64_field("region")],
            vec![FieldId(0), FieldId(1)],
        );
        let types = [DataType::I64, DataType::I64];
        let rows: Vec<Vec<Value>> = (0..tenants)
            .flat_map(|tenant| {
                (0..regions(tenant))
                    .map(move |region| vec![i64_value(tenant * 2), i64_value(region)])
            })
            .collect();
        let data = rows
            .iter()
            .map(|row| directory_item(&manifest, &types, row))
            .collect();
        let predicate = Predicate::In {
            field: FieldId(0),
            values: (0..tenants).map(|tenant| i64_value(tenant * 2)).collect(),
        };
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        assert_eq!(plan.ranges().len(), tenants as usize);
        let trees = tree_ids(&types, rows);
        (manifest, plan, filter, data, trees)
    }

    #[tokio::test]
    async fn wide_plans_enumerate_in_few_round_trips() {
        const BUDGET: u32 = 4_096;

        let manifest = test_manifest(vec![i64_field("tenant")], vec![FieldId(0)]);
        let types = [DataType::I64];

        // 1,000 exact Tree Keys: four batches, the first with the Active Manifest.
        let predicate = Predicate::In {
            field: FieldId(0),
            values: (0..1_000).map(i64_value).collect(),
        };
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let (raw, _) = enumerate(&manifest, &plan, &filter, BUDGET, Vec::new()).await;
        assert_eq!(raw.batch_sizes, [257, 256, 256, 232]);
        assert_eq!(raw.scans, 0);

        // The whole directory: one scan with the Active Manifest.
        let rows: Vec<_> = (0..4_096).map(|value| vec![i64_value(value)]).collect();
        let data = rows
            .iter()
            .map(|row| directory_item(&manifest, &types, row))
            .collect();
        let (plan, filter) = plan_for(&manifest, None, MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let (raw, enumeration) = enumerate(&manifest, &plan, &filter, BUDGET, data).await;
        assert_eq!((raw.batch_sizes.as_slice(), raw.scans), (&[1][..], 1));
        assert_eq!(enumeration.trees(), tree_ids(&types, rows));
        assert!(!enumeration.scanned_tree_key_budget_exhausted());

        // 1,000 directory ranges: the first wave also reads the Active Manifest
        // and shows how few trees a range holds.
        let (manifest, plan, filter, data, trees) = tenant_region_fixture(1_000, |_| 4);
        let (raw, enumeration) = enumerate(&manifest, &plan, &filter, BUDGET, data).await;
        assert_eq!(raw.batch_sizes, [1]);
        assert_eq!(raw.batch_scan_sizes, [32, 256, 256, 256, 200]);
        assert_eq!(enumeration.trees(), trees);
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn dense_ranges_read_only_what_the_budget_can_accept() {
        // Ranges the budget cannot reach are not read ahead: at most two waves,
        // each within its row allowance.
        for (regions, waves) in [(200, 1), (100, 2), (60, 2)] {
            let (manifest, plan, filter, data, trees) = tenant_region_fixture(300, |_| regions);
            let row_bytes = data[0].0.len() + data[0].1.len();
            let (raw, enumeration) = enumerate(&manifest, &plan, &filter, 4_096, data).await;
            assert_eq!(raw.batch_scan_sizes.len(), waves, "{regions} per range");
            assert!(
                raw.batch_scan_bytes
                    .iter()
                    .all(|&bytes| bytes <= DIRECTORY_WAVE_LIMITS.item_limit * row_bytes)
            );
            assert_eq!(enumeration.trees(), &trees[..4_096]);
            assert!(enumeration.scanned_tree_key_budget_exhausted());
        }

        // A small budget starts one block of ranges.
        let (manifest, plan, filter, data, trees) = tenant_region_fixture(300, |_| 5);
        let (raw, enumeration) = enumerate(&manifest, &plan, &filter, 2, data).await;
        assert_eq!(raw.batch_scan_sizes, [32]);
        assert_eq!(enumeration.trees(), &trees[..2]);
        assert!(enumeration.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn ranges_longer_than_their_wave_share_continue_together() {
        // Each of 30 ranges holds 100 trees and pages 60 of them per wave.
        let (manifest, plan, filter, data, trees) = tenant_region_fixture(30, |_| 100);
        let limits = ScanLimits {
            item_limit: 30 * 60,
            ..DIRECTORY_WAVE_LIMITS
        };
        let (raw, enumeration) =
            enumerate_checked(&manifest, &plan, &filter, 4_096, limits, data, &|| Ok(()))
                .await
                .expect("enumerate");
        assert_eq!(raw.batch_scan_sizes, [30, 30]);
        assert_eq!(enumeration.trees(), trees);

        // Rows so wide that bytes limit each wave to 85 rows per range, as with
        // 6 KiB Tree Keys: held rows stay within two waves' bytes (asserted by
        // `DirectoryScan`), and waves keep reading several ranges.
        for (ranges, first, others) in [(200, 100, 100), (100, 200, 200), (32, 3_000, 300)] {
            let regions = |tenant| if tenant == 0 { first } else { others };
            let (manifest, plan, filter, data, trees) = tenant_region_fixture(ranges, regions);
            let limits = ScanLimits {
                byte_limit: 32 * 85 * (data[0].0.len() + data[0].1.len()),
                ..DIRECTORY_WAVE_LIMITS
            };
            let (raw, enumeration) =
                enumerate_checked(&manifest, &plan, &filter, 65_536, limits, data, &|| Ok(()))
                    .await
                    .expect("enumerate");
            assert!(
                raw.batch_scan_bytes
                    .iter()
                    .all(|&bytes| bytes <= limits.byte_limit)
            );
            // `scans` counts every range read; those outside a batch ran alone.
            let lone = raw.scans - raw.batch_scan_sizes.iter().sum::<usize>();
            let waves = raw.batch_scan_sizes.len() + lone;
            assert!(waves <= 16, "{waves} waves for {ranges} ranges");
            assert_eq!(enumeration.trees(), trees);
        }

        // A long first range does not hide that the others are sparse.
        let regions = |tenant| if tenant == 0 { 3_000 } else { 1 };
        let (manifest, plan, filter, data, trees) = tenant_region_fixture(1_000, regions);
        let (raw, enumeration) = enumerate(&manifest, &plan, &filter, 4_096, data).await;
        assert!(
            raw.batch_scan_sizes.len() <= 8,
            "{:?}",
            raw.batch_scan_sizes
        );
        assert_eq!(enumeration.trees(), trees);
    }

    #[tokio::test]
    async fn every_budget_enumerates_the_same_ordered_prefix() {
        // Empty, short, and long ranges, so budgets end inside a page, inside a
        // later page of a long range, and between ranges.
        let regions = |tenant: i64| [0, 1, 3, 0, 40, 2, 7][tenant as usize % 7];
        let (manifest, plan, filter, data, trees) = tenant_region_fixture(70, regions);
        let small_wave = ScanLimits {
            item_limit: 256,
            ..DIRECTORY_WAVE_LIMITS
        };
        let total = trees.len();
        for limits in [small_wave, DIRECTORY_WAVE_LIMITS] {
            for budget in (1..total).step_by(3).chain([total - 1, total, total + 1]) {
                let (_, enumeration) = enumerate_checked(
                    &manifest,
                    &plan,
                    &filter,
                    budget as u32,
                    limits,
                    data.clone(),
                    &|| Ok(()),
                )
                .await
                .expect("enumerate");
                let scanned = budget.min(total);
                assert_eq!(enumeration.trees(), &trees[..scanned], "budget {budget}");
                assert_eq!(enumeration.scanned_tree_keys() as usize, scanned);
                assert_eq!(
                    enumeration.scanned_tree_key_budget_exhausted(),
                    budget < total,
                    "budget {budget}"
                );
            }
        }
    }

    #[tokio::test]
    async fn budget_spent_before_empty_ranges_is_exhausted_only_if_some_stay_unread() {
        // All trees sit in one range; the budget accepts exactly all of them.
        for (ranges, occupied, exhausted) in [(300, 290, false), (30, 0, false), (40, 0, true)] {
            let regions = |tenant| if tenant == occupied { 73 } else { 0 };
            let (manifest, plan, filter, data, trees) = tenant_region_fixture(ranges, regions);
            let (_, enumeration) = enumerate(&manifest, &plan, &filter, 73, data).await;
            assert_eq!(enumeration.trees(), trees);
            assert_eq!(
                enumeration.scanned_tree_key_budget_exhausted(),
                exhausted,
                "{ranges} ranges"
            );
        }
    }

    #[tokio::test]
    async fn exclusive_bounds_do_not_scan_boundary_trees() {
        let i64_manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let i64_types = [DataType::I64];
        let i64_data: Vec<(Vec<u8>, Vec<u8>)> = (1..=5)
            .map(|value| directory_item(&i64_manifest, &i64_types, &[i64_value(value)]))
            .collect();
        let (plan, filter) = plan_for(
            &i64_manifest,
            Some(&Predicate::And(vec![
                compare(0, CompareOp::Gt, i64_value(1)),
                compare(0, CompareOp::Lt, i64_value(4)),
            ])),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let (_, enumeration) = enumerate(&i64_manifest, &plan, &filter, 10, i64_data).await;
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert_eq!(
            enumeration.trees(),
            tree_ids(&i64_types, vec![vec![i64_value(2)], vec![i64_value(3)]])
        );
        assert!(!enumeration.predicates().has_leaf_predicate());
    }

    #[tokio::test]
    async fn adjacent_in_with_trailing_field_skips_unmatched_trees() {
        let manifest = test_manifest(
            vec![i64_field("tenant"), string_field("region")],
            vec![FieldId(0), FieldId(1)],
        );
        let types = [DataType::I64, DataType::String];
        let data = vec![
            directory_item(&manifest, &types, &[i64_value(1), string_value("ap")]),
            directory_item(&manifest, &types, &[i64_value(1), string_value("eu")]),
            directory_item(&manifest, &types, &[i64_value(1), string_value("us")]),
            directory_item(&manifest, &types, &[i64_value(2), string_value("eu")]),
            directory_item(&manifest, &types, &[i64_value(2), string_value("us")]),
            directory_item(&manifest, &types, &[i64_value(3), string_value("us")]),
        ];
        let predicate = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(1), i64_value(2)],
            },
            compare(1, CompareOp::Eq, string_value("us")),
        ]);
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let (_, enumeration) = enumerate(&manifest, &plan, &filter, 10, data).await;
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert_eq!(
            enumeration.trees(),
            tree_ids(
                &types,
                vec![
                    vec![i64_value(1), string_value("us")],
                    vec![i64_value(2), string_value("us")],
                ]
            )
        );
        assert!(!enumeration.predicates().has_leaf_predicate());
    }

    #[tokio::test]
    async fn enumeration_checked_observes_cancellation_between_pages_and_ranges() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=4)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        // Passes the opening check, then fails every later cooperative check.
        let fail_after_first = |kind| {
            let calls = AtomicUsize::new(0);
            move || {
                if calls.fetch_add(1, AtomicOrdering::Relaxed) >= 1 {
                    Err(Error::new(kind))
                } else {
                    Ok(())
                }
            }
        };

        // Multi-page cancellation on a single range.
        let one_row = ScanLimits {
            item_limit: 1,
            ..DIRECTORY_WAVE_LIMITS
        };
        let (plan, filter) = plan_for(&manifest, None, MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let check = fail_after_first(ErrorKind::Cancelled);
        let Err(error) =
            enumerate_checked(&manifest, &plan, &filter, 10, one_row, data.clone(), &check).await
        else {
            panic!("cancelled between pages");
        };
        assert_eq!(error.kind(), ErrorKind::Cancelled);

        // Multi-range deadline check across an empty first range (`a < 0 OR a > 10`).
        let (disjoint, disjoint_filter) = plan_for(
            &manifest,
            Some(&Predicate::Or(vec![
                compare(0, CompareOp::Lt, i64_value(0)),
                compare(0, CompareOp::Gt, i64_value(10)),
            ])),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        assert_eq!(disjoint.ranges().len(), 2);
        let check = fail_after_first(ErrorKind::DeadlineExceeded);
        let Err(error) = enumerate_checked(
            &manifest,
            &disjoint,
            &disjoint_filter,
            10,
            DIRECTORY_WAVE_LIMITS,
            data,
            &check,
        )
        .await
        else {
            panic!("deadline exceeded before second range");
        };
        assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);
    }

    #[tokio::test]
    async fn enumeration_counts_decoded_keys_against_one_global_budget() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=5)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        let (plan, filter) = plan_for(&manifest, None, MAX_TREE_KEY_SCAN_RANGES).expect("plan");

        let (_, short) = enumerate(&manifest, &plan, &filter, 2, data.clone()).await;
        assert_eq!(short.scanned_tree_keys(), 2);
        assert!(short.scanned_tree_key_budget_exhausted());
        assert_eq!(
            short.trees(),
            tree_ids(&types, vec![vec![i64_value(1)], vec![i64_value(2)]])
        );

        let (_, roomy) = enumerate(&manifest, &plan, &filter, 10, data.clone()).await;
        assert_eq!(roomy.scanned_tree_keys(), 5);
        assert!(!roomy.scanned_tree_key_budget_exhausted());

        let (_, exact) = enumerate(&manifest, &plan, &filter, 5, data).await;
        assert_eq!(exact.scanned_tree_keys(), 5);
        assert!(!exact.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn enumeration_exact_keys_respect_budget_truncation() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=4)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        let (plan, filter) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(3), i64_value(1)],
            }),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        assert_eq!(plan.exact_keys().map(<[TreeKey]>::len), Some(2));

        let (_, short) = enumerate(&manifest, &plan, &filter, 1, data.clone()).await;
        assert_eq!(short.scanned_tree_keys(), 1);
        assert!(short.scanned_tree_key_budget_exhausted());
        assert_eq!(short.trees(), tree_ids(&types, vec![vec![i64_value(1)]]));

        let (_, full) = enumerate(&manifest, &plan, &filter, 10, data).await;
        assert_eq!(
            full.trees(),
            tree_ids(&types, vec![vec![i64_value(1)], vec![i64_value(3)]])
        );
        assert_eq!(full.scanned_tree_keys(), 2);
        assert!(!full.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn widened_plans_still_filter_and_stay_bounded() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=3)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        // `IN (1, 3)` with `range_limit = 1` widens to `[1, 3]` (1 range), scans
        // `[1, 2, 3]`, and filters out `2`.
        let (plan, filter) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(1), i64_value(3)],
            }),
            1,
        )
        .expect("plan");
        assert_eq!(plan.ranges().len(), 1);
        let (_, enumeration) = enumerate(&manifest, &plan, &filter, 10, data).await;
        assert_eq!(enumeration.scanned_tree_keys(), 3);
        assert_eq!(
            enumeration.trees(),
            tree_ids(&types, vec![vec![i64_value(1)], vec![i64_value(3)]])
        );
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
        assert!(!enumeration.predicates().has_leaf_predicate());
    }

    #[tokio::test]
    async fn enumeration_fails_closed_on_malformed_key_or_value() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let (key, _) = directory_item(&manifest, &types, &[i64_value(1)]);
        let bad_key = keys::tree_manifest_range(id(1)).start().to_vec();
        let value = TreeManifest::new(TreeId::INITIAL, pk(1)).encode();
        let (plan, filter) = plan_for(&manifest, None, MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        for row in [(key, vec![0x00, 0x00]), (bad_key, value)] {
            let Err(error) = enumerate_checked(
                &manifest,
                &plan,
                &filter,
                10,
                DIRECTORY_WAVE_LIMITS,
                vec![row],
                &|| Ok(()),
            )
            .await
            else {
                panic!("malformed directory row must fail closed");
            };
            assert_eq!(error.kind(), ErrorKind::Corruption);
        }
    }

    // --- Property tests ---

    fn property_schema() -> Vec<FieldSchema> {
        vec![
            i64_field("a"),
            string_field("b"),
            FieldSchema::new("other", DataType::I64)
                .expect("field")
                .nullable(),
        ]
    }

    fn property_manifest() -> IndexManifest {
        test_manifest(property_schema(), vec![FieldId(0), FieldId(1)])
    }

    fn property_types() -> [DataType; 2] {
        [DataType::I64, DataType::String]
    }

    fn small_i64() -> impl Strategy<Value = Value> {
        prop::sample::select(vec![i64::MIN, -2, -1, 0, 1, 2, 7, i64::MAX]).prop_map(i64_value)
    }

    fn small_string() -> impl Strategy<Value = Value> {
        prop::sample::select(vec![
            String::new(),
            "a".to_owned(),
            "aa".to_owned(),
            "b".to_owned(),
            "z".to_owned(),
            "a\u{0}".to_owned(),
            "x".repeat(MAX_STRING_BYTES),
        ])
        .prop_map(|value| string_value(&value))
    }

    fn compare_op() -> impl Strategy<Value = CompareOp> {
        prop::sample::select(vec![
            CompareOp::Eq,
            CompareOp::NotEq,
            CompareOp::Lt,
            CompareOp::LessOrEqual,
            CompareOp::Gt,
            CompareOp::GreaterOrEqual,
        ])
    }

    fn atom() -> impl Strategy<Value = Predicate> {
        prop_oneof![
            (compare_op(), small_i64()).prop_map(|(op, value)| compare(0, op, value)),
            (compare_op(), small_string()).prop_map(|(op, value)| compare(1, op, value)),
            prop::collection::vec(small_i64(), 0..=3).prop_map(|values| Predicate::In {
                field: FieldId(0),
                values
            }),
            prop::collection::vec(small_string(), 0..=3).prop_map(|values| Predicate::In {
                field: FieldId(1),
                values
            }),
            prop::sample::select(vec![
                Predicate::IsNull(FieldId(0)),
                Predicate::IsNotNull(FieldId(0)),
                Predicate::IsNull(FieldId(1)),
                Predicate::IsNotNull(FieldId(1)),
            ]),
        ]
    }

    fn pure_predicate() -> impl Strategy<Value = Predicate> {
        let leaf = prop_oneof![
            atom(),
            atom().prop_map(|child| Predicate::Not(Box::new(child))),
        ];
        let inner = prop_oneof![
            leaf.clone(),
            prop::collection::vec(leaf, 0..=3).prop_map(Predicate::And),
        ];
        inner.prop_recursive(2, 8, 2, |deeper| {
            prop_oneof![
                deeper
                    .clone()
                    .prop_map(|child| Predicate::Not(Box::new(child))),
                prop::collection::vec(deeper.clone(), 0..=2).prop_map(Predicate::Or),
                prop::collection::vec(deeper, 0..=3).prop_map(Predicate::And),
            ]
        })
    }

    fn tree_key_values() -> impl Strategy<Value = Vec<Value>> {
        (small_i64(), small_string()).prop_map(|(a, b)| vec![a, b])
    }

    fn oracle(predicate: &Predicate, key_values: &[Value]) -> bool {
        match predicate {
            Predicate::And(children) => children.iter().all(|child| oracle(child, key_values)),
            Predicate::Or(children) => children.iter().any(|child| oracle(child, key_values)),
            Predicate::Not(child) => !oracle(child, key_values),
            Predicate::Compare { field, op, value } => {
                let stored = &key_values[usize::from(field.0)];
                let ordering = typed_order(stored, value).expect("same domain");
                match op {
                    CompareOp::Eq => ordering == Ordering::Equal,
                    CompareOp::NotEq => ordering != Ordering::Equal,
                    CompareOp::Lt => ordering == Ordering::Less,
                    CompareOp::LessOrEqual => ordering != Ordering::Greater,
                    CompareOp::Gt => ordering == Ordering::Greater,
                    CompareOp::GreaterOrEqual => ordering != Ordering::Less,
                }
            }
            Predicate::In { field, values } => values.iter().any(|candidate| {
                typed_order(&key_values[usize::from(field.0)], candidate) == Some(Ordering::Equal)
            }),
            Predicate::IsNull(_) => false,
            Predicate::IsNotNull(_) => true,
        }
    }

    proptest! {
        #[test]
        fn pure_plans_are_ordered_disjoint_and_agree_exactly_with_the_oracle(
            predicate in pure_predicate(),
            key in tree_key_values(),
        ) {
            let manifest = property_manifest();
            let (plan, filter) = plan_for(&manifest, Some(&predicate), 8).expect("plan");
            assert_ordered_and_disjoint(&plan);
            let tree_key = TreeKey::encode(&property_types(), &key).expect("canonical key");
            let expected = oracle(&predicate, &key);
            prop_assert_eq!(plan_accepts(&manifest, &plan, &filter, &tree_key), expected);
        }
    }

    #[test]
    fn small_domain_plans_match_oracle_exactly() {
        let manifest = property_manifest();
        let types = [DataType::I64, DataType::String];
        let i64_domain = [i64::MIN, -1, 0, 1, 2, i64::MAX];
        let string_domain = [
            String::new(),
            "a".to_owned(),
            "a\u{0}".to_owned(),
            "b".to_owned(),
            "z".to_owned(),
            "x".repeat(1024),
        ];

        let mut atoms = Vec::new();
        for value in i64_domain {
            let value = i64_value(value);
            for op in [
                CompareOp::Eq,
                CompareOp::NotEq,
                CompareOp::Lt,
                CompareOp::LessOrEqual,
                CompareOp::Gt,
                CompareOp::GreaterOrEqual,
            ] {
                atoms.push(compare(0, op, value.clone()));
            }
        }
        for value in &string_domain {
            let value = string_value(value);
            for op in [
                CompareOp::Eq,
                CompareOp::NotEq,
                CompareOp::Lt,
                CompareOp::LessOrEqual,
                CompareOp::Gt,
                CompareOp::GreaterOrEqual,
            ] {
                atoms.push(compare(1, op, value.clone()));
            }
        }
        for values in [
            vec![],
            vec![i64_value(0)],
            vec![i64_value(0), i64_value(1)],
            vec![i64_value(1), i64_value(2)],
        ] {
            atoms.push(Predicate::In {
                field: FieldId(0),
                values,
            });
        }
        for values in [
            vec![],
            vec![string_value("a")],
            vec![string_value("a"), string_value("a\u{0}")],
        ] {
            atoms.push(Predicate::In {
                field: FieldId(1),
                values,
            });
        }
        atoms.extend([
            Predicate::IsNull(FieldId(0)),
            Predicate::IsNotNull(FieldId(0)),
            Predicate::IsNull(FieldId(1)),
            Predicate::IsNotNull(FieldId(1)),
        ]);

        let mut leaves = atoms.clone();
        for atom in &atoms {
            leaves.push(Predicate::Not(Box::new(atom.clone())));
        }
        let mut predicates = leaves.clone();
        for left in &leaves {
            for right in &leaves {
                predicates.push(Predicate::And(vec![left.clone(), right.clone()]));
                predicates.push(Predicate::Or(vec![left.clone(), right.clone()]));
            }
        }

        let cases: Vec<(Vec<Value>, TreeKey)> = i64_domain
            .into_iter()
            .flat_map(|a| {
                string_domain.iter().map(move |s| {
                    let key = vec![i64_value(a), string_value(s)];
                    let tree_key = TreeKey::encode(&types, &key).expect("canonical key");
                    (key, tree_key)
                })
            })
            .collect();
        for predicate in &predicates {
            let (plan, filter) = plan_for(&manifest, Some(predicate), 8).expect("plan");
            assert_ordered_and_disjoint(&plan);
            for (key, tree_key) in &cases {
                let expected = oracle(predicate, key);
                let accepted = plan_accepts(&manifest, &plan, &filter, tree_key);
                assert_eq!(
                    accepted, expected,
                    "plan mismatch for {predicate:?} on key {key:?}"
                );
            }
        }
    }

    #[test]
    fn fast_exact_plan_matches_canonical_tree_key_encoding_across_types() {
        let single_cases: Vec<(DataType, Vec<Value>)> = vec![
            (DataType::Bool, vec![Value::Bool(true)]),
            (
                DataType::I64,
                vec![i64_value(42), i64_value(i64::MIN), i64_value(0)],
            ),
            (
                DataType::F64,
                vec![Value::F64(1.5), Value::F64(-0.0), Value::F64(-2.25)],
            ),
            (
                DataType::String,
                vec![
                    string_value("z"),
                    string_value("a\0b"),
                    string_value("a"),
                    string_value(""),
                ],
            ),
        ];
        let encode_canonical = |ty: DataType, v: &Value| {
            let v = match v {
                Value::F64(f) if *f == 0.0 => Value::F64(0.0),
                other => other.clone(),
            };
            TreeKey::encode(&[ty], &[v]).unwrap()
        };
        for (ty, values) in single_cases {
            let manifest =
                test_manifest(vec![FieldSchema::new("k", ty).unwrap()], vec![FieldId(0)]);
            let (eq_plan, _) = plan_for(
                &manifest,
                Some(&compare(0, CompareOp::Eq, values[0].clone())),
                MAX_TREE_KEY_SCAN_RANGES,
            )
            .unwrap();
            assert_eq!(
                eq_plan.exact_keys(),
                Some([encode_canonical(ty, &values[0])].as_slice())
            );

            let (in_plan, _) = plan_for(
                &manifest,
                Some(&Predicate::In {
                    field: FieldId(0),
                    values: values.clone(),
                }),
                MAX_TREE_KEY_SCAN_RANGES,
            )
            .unwrap();
            let mut expected: Vec<TreeKey> =
                values.iter().map(|v| encode_canonical(ty, v)).collect();
            expected.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
            expected.dedup_by(|a, b| a.as_bytes() == b.as_bytes());
            assert_eq!(in_plan.exact_keys(), Some(expected.as_slice()));
        }

        let multi = test_manifest(
            vec![i64_field("a"), string_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        let expected = TreeKey::encode(
            &[DataType::I64, DataType::String],
            &[i64_value(7), string_value("us\0east")],
        )
        .unwrap();
        let (plan, _) = plan_for(
            &multi,
            Some(&Predicate::And(vec![
                compare(1, CompareOp::Eq, string_value("us\0east")),
                compare(0, CompareOp::Eq, i64_value(7)),
                compare(0, CompareOp::Eq, i64_value(7)),
            ])),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .unwrap();
        assert_eq!(plan.exact_keys(), Some(std::slice::from_ref(&expected)));

        let (conflict, _) = plan_for(
            &multi,
            Some(&Predicate::And(vec![
                compare(0, CompareOp::Eq, i64_value(7)),
                compare(0, CompareOp::Eq, i64_value(8)),
                compare(1, CompareOp::Eq, string_value("us")),
            ])),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .unwrap();
        assert!(conflict.is_empty());
    }
}
