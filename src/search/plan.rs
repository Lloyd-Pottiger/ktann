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
//! [`TreeKeyPlan::ExactKeys`] and enumeration uses point `get` or bounded
//! `batch_get`. Otherwise planning emits ordered disjoint directory ranges and
//! enumeration uses `scan_raw_validated` (single range) or bounded
//! `batch_scan_raw_validated` waves (multi-range). Non-mixed filters reuse a
//! single `TreePredicates::Shared` residual without per-tree AST cloning.

use std::cmp::Ordering;
use std::fmt;
use std::num::NonZeroU8;
use std::ops::Bound;

use bytes::Bytes;

use crate::api::{CompareOp, DataType, Error, ErrorKind, LogicalIndexId, MAX_FIELDS, Result};
use crate::storage::backend::{ReadOps, ScanLimits};
use crate::storage::keys::{self, KeyRange, LogicalKey, TreeKey};
use crate::storage::values::{IndexManifest, PersistentValue, ValueCodec};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn};

use super::predicate::{
    CompiledExpression, CompiledFilter, CompiledPredicate, TypedLiteral, TypedSet,
};

/// High sign bit used by canonical memcomparable `I64`/`F64` Tree Key encoding.
const TREE_KEY_SIGN: u64 = 0x8000_0000_0000_0000;

/// Internal cap on expanded Tree Key points or directory scan ranges.
///
/// Matches the public `MAX_IN_VALUES` ceiling; wider expansions conservatively
/// collapse via bounding-box hull without altering filter exactness.
const MAX_TREE_KEY_SCAN_RANGES: u32 = 1_024;

/// Maximum disjoint ranges coalesced into one `batch_scan_raw_validated` wave.
const DIRECTORY_BATCH_SCAN: usize = 32;

/// Minimum `batch_get` chunk for multi-key `ExactKeys` when remaining budget is
/// small, avoiding 1-key serial RPC loops when leading keys are absent.
const SPARSE_EXACT_MIN_BATCH: usize = 16;

/// Residual per-leaf filter(s) after specializing the query filter for every
/// enumerated Tree Key.
#[derive(Clone)]
pub(crate) enum TreePredicates<'a> {
    /// Every surviving tree needs no per-leaf filtering (unfiltered query,
    /// tautology, or every Tree Key specialized the filter to `MatchAll`).
    None,
    /// Every surviving tree shares one borrowed residual predicate without cloning.
    Borrowed(&'a CompiledPredicate),
    /// Every surviving tree shares one owned residual predicate (pure Tree Key
    /// conjuncts stripped).
    Shared(CompiledPredicate),
    /// Multiple surviving trees specialized to distinct per-tree residuals,
    /// aligned one-to-one with [`TreeKeyEnumeration::trees`].
    PerTree(Vec<Option<CompiledPredicate>>),
}

impl TreePredicates<'_> {
    /// Returns whether any surviving tree still requires per-leaf filtering.
    #[must_use]
    pub(crate) const fn has_leaf_predicate(&self) -> bool {
        !matches!(self, Self::None)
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
                Some(Some(single)) => Self::Shared(single),
                _ => Self::None,
            };
        }
        Self::PerTree(per_tree)
    }
}

/// The result of bounded directory enumeration and per-tree filter specialization.
pub(crate) struct TreeKeyEnumeration<'a> {
    trees: Vec<TreeKey>,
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
            predicates: TreePredicates::None,
            scanned_tree_keys: 0,
            scanned_tree_key_budget_exhausted: false,
        }
    }

    /// Constructs a single-tree enumeration for a zero-Tree-Key index whose
    /// `TreeManifest` was already validated in the startup batch, borrowing
    /// `filter` directly with zero AST or `Arc` cloning.
    pub(crate) fn from_single_tree(tree: TreeKey, filter: &'a CompiledFilter) -> Self {
        let predicates = match filter {
            CompiledFilter::Unsatisfiable => return Self::empty(),
            CompiledFilter::MatchAll => TreePredicates::None,
            CompiledFilter::Expr(predicate) => TreePredicates::Borrowed(predicate),
        };
        Self {
            trees: vec![tree],
            predicates,
            scanned_tree_keys: 1,
            scanned_tree_key_budget_exhausted: false,
        }
    }

    /// Constructs a single-Tree-Key enumeration after a coalesced startup read
    /// validated that `tree` exists in the directory, preserving exact
    /// `scanned_tree_keys` accounting and mixed/pure-Tree-Key specialization
    /// parity with [`enumerate_tree_keys`].
    pub(crate) fn from_single_exact_tree(
        manifest: &IndexManifest,
        tree: TreeKey,
        filter: &'a CompiledFilter,
    ) -> Result<Self> {
        if matches!(filter, CompiledFilter::Unsatisfiable) {
            return Ok(Self::empty());
        }
        if !filter.references_tree_key() {
            return Ok(Self::from_single_tree(tree, filter));
        }
        if filter.has_mixed_tree_leaf() {
            let (tree_types_buf, field_count) = manifest.tree_key_types();
            let ordinals = manifest.tree_key_ordinals();
            let specialized =
                filter.specialize_for_tree(&tree, &tree_types_buf[..field_count], &ordinals)?;
            return Ok(match specialized {
                CompiledFilter::Unsatisfiable => Self {
                    trees: Vec::new(),
                    predicates: TreePredicates::None,
                    scanned_tree_keys: 1,
                    scanned_tree_key_budget_exhausted: false,
                },
                CompiledFilter::MatchAll => Self {
                    trees: vec![tree],
                    predicates: TreePredicates::None,
                    scanned_tree_keys: 1,
                    scanned_tree_key_budget_exhausted: false,
                },
                CompiledFilter::Expr(residual) => Self {
                    trees: vec![tree],
                    predicates: TreePredicates::Shared(residual),
                    scanned_tree_keys: 1,
                    scanned_tree_key_budget_exhausted: false,
                },
            });
        }
        // Non-mixed `ExactKeys([tree])`: `plan_tree_keys` already proved `tree`
        // matches all pure-Tree-Key conjuncts; strip them to retain only the
        // shared residual leaf predicate (or `None` for pure Tree-Key filters).
        let predicates = match filter.clone().into_shared_leaf_predicate() {
            Some(predicate) => TreePredicates::Shared(predicate),
            None => TreePredicates::None,
        };
        Ok(Self {
            trees: vec![tree],
            predicates,
            scanned_tree_keys: 1,
            scanned_tree_key_budget_exhausted: false,
        })
    }

    /// Returns the materialized Tree Keys in canonical order.
    #[must_use]
    pub(crate) fn trees(&self) -> &[TreeKey] {
        &self.trees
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
        let mut literals: Vec<&TypedLiteral> = Vec::with_capacity(field_count);
        for branch in &branches {
            literals.clear();
            for interval in &branch.fields {
                let Some(point) = interval.as_point() else {
                    return Err(Error::invalid_argument());
                };
                literals.push(point);
            }
            // Exact filter check prunes `NotEq`/`NotIn` exclusions and
            // hull-widened `Or` intersections before issuing any KV lookup.
            if filter.can_match_tree_literals(&ordinals, &literals)? {
                exact_keys.push(encode_literals_tree_key(
                    tree_types,
                    literals.iter().copied(),
                )?);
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

/// How [`enumerate_tree_keys`] handles each discovered present Tree Key.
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

/// Enumerates Tree Manifests under `plan`, global `budget`, and `check`, while
/// specializing `filter` per surviving Tree Key when required.
///
/// - [`TreeKeyPlan::Empty`] performs zero KV reads.
/// - [`TreeKeyPlan::ExactKeys`] resolves exact Tree Manifests via point `get`
///   (single key) or adaptive bounded `batch_get` chunks (multiple keys),
///   counting only present decoded `TreeManifest`s against `budget`.
/// - [`TreeKeyPlan::Ranges`] uses `scan_raw_validated` (single range) or
///   bounded `batch_scan_raw_validated` waves (multi-range) in canonical order,
///   charging every present decoded directory key against `budget`.
pub(crate) async fn enumerate_tree_keys<'a, T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    plan: &TreeKeyPlan,
    filter: &'a CompiledFilter,
    budget: u32,
    page_limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<TreeKeyEnumeration<'a>> {
    if matches!(plan, TreeKeyPlan::Empty) || matches!(filter, CompiledFilter::Unsatisfiable) {
        return Ok(TreeKeyEnumeration::empty());
    }

    let (tree_types_buf, field_count) = manifest.tree_key_types();
    let tree_types = &tree_types_buf[..field_count];
    let ordinals = manifest.tree_key_ordinals();
    let mode = if !filter.references_tree_key() {
        EnumFilterMode::AcceptDirectly
    } else if filter.has_mixed_tree_leaf() {
        EnumFilterMode::SpecializeMixed
    } else if matches!(plan, TreeKeyPlan::ExactKeys(_)) {
        // `plan_tree_keys` already filtered every exact key against the
        // pure-Tree-Key conjuncts, so no TreeKey decoding or AST cloning is needed.
        EnumFilterMode::AcceptDirectly
    } else {
        EnumFilterMode::FilterTreeOnly
    };

    let mut acc = EnumeratedTrees {
        manifest,
        filter,
        mode,
        tree_types,
        ordinals: &ordinals,
        trees: Vec::new(),
        per_tree: Vec::new(),
        remaining: budget,
        exhausted: false,
    };

    match plan {
        TreeKeyPlan::Empty => {}
        TreeKeyPlan::ExactKeys(keys) => {
            let index = manifest.logical_index_id();
            let batch_cap = page_limits.item_limit.max(1);
            let mut cursor = 0_usize;
            let mut first_batch = true;
            // Start multi-key batches at `max(remaining, SPARSE_EXACT_MIN_BATCH)`
            // and grow up to `batch_cap` on empty chunks so dense small-budget
            // queries avoid large over-reads while sparse `IN` lists never loop
            // one key at a time.
            let mut sparse_floor = SPARSE_EXACT_MIN_BATCH.min(batch_cap);
            while cursor < keys.len() {
                if acc.remaining == 0 {
                    acc.exhausted = true;
                    break;
                }
                if first_batch {
                    check()?;
                } else {
                    super::cooperate(check).await?;
                }
                first_batch = false;

                let left = keys.len() - cursor;
                let chunk_len = if left == 1 {
                    1
                } else {
                    (acc.remaining as usize)
                        .max(sparse_floor)
                        .min(batch_cap)
                        .min(left)
                };
                let chunk = &keys[cursor..cursor + chunk_len];
                cursor += chunk_len;

                if chunk.len() == 1 {
                    let tree_key = &chunk[0];
                    if let Some(value) = txn
                        .get(LogicalKey::TreeManifest {
                            index,
                            tree_key: tree_key.clone(),
                        })
                        .await?
                    {
                        let PersistentValue::TreeManifest(_) = value else {
                            return Err(Error::new(ErrorKind::Corruption));
                        };
                        acc.accept_checked(tree_key)?;
                    }
                } else {
                    let batch_keys = chunk
                        .iter()
                        .map(|tree_key| LogicalKey::TreeManifest {
                            index,
                            tree_key: tree_key.clone(),
                        })
                        .collect();
                    let values = txn.batch_get(batch_keys).await?;
                    if values.len() != chunk.len() {
                        return Err(Error::new(ErrorKind::Backend));
                    }
                    let mut present_in_chunk = 0_usize;
                    for (tree_key, value) in chunk.iter().zip(values) {
                        let Some(value) = value else {
                            continue;
                        };
                        let PersistentValue::TreeManifest(_) = value else {
                            return Err(Error::new(ErrorKind::Corruption));
                        };
                        if !acc.try_accept(tree_key)? {
                            break;
                        }
                        present_in_chunk += 1;
                    }
                    if acc.exhausted {
                        break;
                    }
                    if present_in_chunk == 0 {
                        sparse_floor = sparse_floor.saturating_mul(2).min(batch_cap);
                    }
                }
            }
        }
        TreeKeyPlan::Ranges(ranges) if ranges.len() == 1 => {
            let range = LogicalRange::tree_manifest_plan(manifest, ranges[0].clone());
            let mut cursor: Option<LogicalScanCursor> = None;
            let mut first_page = true;
            loop {
                if acc.remaining == 0 {
                    acc.exhausted = true;
                    break;
                }
                if first_page {
                    check()?;
                } else {
                    super::cooperate(check).await?;
                }
                first_page = false;
                let (items, next_cursor) = txn
                    .scan_raw_validated(
                        &range,
                        cursor.as_ref(),
                        ScanLimits {
                            item_limit: page_limits.item_limit.min(acc.remaining as usize),
                            byte_limit: page_limits.byte_limit,
                        },
                    )
                    .await?;
                acc.accept_raw_page_checked(items)?;
                match next_cursor {
                    Some(next) => cursor = Some(next),
                    None => break,
                }
            }
        }
        TreeKeyPlan::Ranges(ranges) => {
            let mut first_step = true;
            'waves: for wave in ranges.chunks(DIRECTORY_BATCH_SCAN) {
                if acc.remaining == 0 {
                    acc.exhausted = true;
                    break 'waves;
                }
                if first_step {
                    check()?;
                } else {
                    super::cooperate(check).await?;
                }
                first_step = false;

                let logical_ranges: Vec<LogicalRange> = wave
                    .iter()
                    .map(|raw| LogicalRange::tree_manifest_plan(manifest, raw.clone()))
                    .collect();
                let legs: Vec<(&LogicalRange, Option<&LogicalScanCursor>)> =
                    logical_ranges.iter().map(|range| (range, None)).collect();
                let pages = txn
                    .batch_scan_raw_validated(
                        &legs,
                        ScanLimits {
                            item_limit: page_limits.item_limit.min(acc.remaining as usize),
                            byte_limit: page_limits.byte_limit,
                        },
                    )
                    .await?;
                if pages.len() != logical_ranges.len() {
                    return Err(Error::new(ErrorKind::Backend));
                }

                for (range_idx, (range, (items, mut next_cursor))) in
                    logical_ranges.iter().zip(pages).enumerate()
                {
                    if range_idx > 0 {
                        super::cooperate(check).await?;
                    }
                    if !acc.accept_raw_page_bounded(items)? {
                        break 'waves;
                    }
                    while let Some(cursor) = next_cursor {
                        if acc.remaining == 0 {
                            acc.exhausted = true;
                            break 'waves;
                        }
                        super::cooperate(check).await?;
                        let (cont_items, cont_cursor) = txn
                            .scan_raw_validated(
                                range,
                                Some(&cursor),
                                ScanLimits {
                                    item_limit: page_limits.item_limit.min(acc.remaining as usize),
                                    byte_limit: page_limits.byte_limit,
                                },
                            )
                            .await?;
                        acc.accept_raw_page_checked(cont_items)?;
                        next_cursor = cont_cursor;
                    }
                }
            }
        }
    }

    let EnumeratedTrees {
        trees,
        per_tree,
        remaining,
        exhausted,
        ..
    } = acc;

    let predicates = if trees.is_empty() {
        TreePredicates::None
    } else {
        match mode {
            EnumFilterMode::SpecializeMixed => TreePredicates::from_per_tree(per_tree),
            EnumFilterMode::AcceptDirectly | EnumFilterMode::FilterTreeOnly => {
                if !filter.references_tree_key() {
                    match filter {
                        CompiledFilter::Expr(predicate) => TreePredicates::Borrowed(predicate),
                        CompiledFilter::Unsatisfiable | CompiledFilter::MatchAll => {
                            TreePredicates::None
                        }
                    }
                } else {
                    match filter.clone().into_shared_leaf_predicate() {
                        Some(predicate) => TreePredicates::Shared(predicate),
                        None => TreePredicates::None,
                    }
                }
            }
        }
    };

    Ok(TreeKeyEnumeration {
        trees,
        predicates,
        scanned_tree_keys: budget - remaining,
        scanned_tree_key_budget_exhausted: exhausted,
    })
}

/// Decodes and validates one raw `TreeManifest` key/value pair fail-closed
/// without allocating intermediate `LogicalScanItem` wrappers.
fn decode_raw_tree_manifest(
    manifest: &IndexManifest,
    tree_types: &[DataType],
    raw_key: Bytes,
    raw_value: Bytes,
) -> Result<TreeKey> {
    let logical_key = keys::decode_key(tree_types, &raw_key)?;
    let LogicalKey::TreeManifest { index, .. } = &logical_key else {
        return Err(Error::new(ErrorKind::Corruption));
    };
    if *index != manifest.logical_index_id() {
        return Err(Error::new(ErrorKind::Corruption));
    }
    let PersistentValue::TreeManifest(_) =
        ValueCodec::for_index(manifest).decode(&logical_key, raw_value)?
    else {
        return Err(Error::new(ErrorKind::Corruption));
    };
    let LogicalKey::TreeManifest { tree_key, .. } = logical_key else {
        return Err(Error::new(ErrorKind::Corruption));
    };
    Ok(tree_key)
}

/// Bounded accumulator for present enumerated Tree Keys and optional residual
/// per-tree predicates across point-get, single-range, and batched-range reads.
struct EnumeratedTrees<'a> {
    manifest: &'a IndexManifest,
    filter: &'a CompiledFilter,
    mode: EnumFilterMode,
    tree_types: &'a [DataType],
    ordinals: &'a [Option<NonZeroU8>; MAX_FIELDS],
    trees: Vec<TreeKey>,
    per_tree: Vec<Option<CompiledPredicate>>,
    remaining: u32,
    exhausted: bool,
}

impl EnumeratedTrees<'_> {
    fn accept(&mut self, tree_key: &TreeKey) -> Result<()> {
        match self.mode {
            EnumFilterMode::AcceptDirectly => {
                self.trees.push(tree_key.clone());
            }
            EnumFilterMode::FilterTreeOnly => {
                if self
                    .filter
                    .matches_tree_key(tree_key, self.tree_types, self.ordinals)?
                {
                    self.trees.push(tree_key.clone());
                }
            }
            EnumFilterMode::SpecializeMixed => {
                match self
                    .filter
                    .specialize_for_tree(tree_key, self.tree_types, self.ordinals)?
                {
                    CompiledFilter::Unsatisfiable => {}
                    CompiledFilter::MatchAll => {
                        self.trees.push(tree_key.clone());
                        self.per_tree.push(None);
                    }
                    CompiledFilter::Expr(residual) => {
                        self.trees.push(tree_key.clone());
                        self.per_tree.push(Some(residual));
                    }
                }
            }
        }
        Ok(())
    }

    fn accept_checked(&mut self, tree_key: &TreeKey) -> Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or_else(|| Error::new(ErrorKind::Backend))?;
        self.accept(tree_key)
    }

    fn try_accept(&mut self, tree_key: &TreeKey) -> Result<bool> {
        if self.remaining == 0 {
            self.exhausted = true;
            return Ok(false);
        }
        self.remaining -= 1;
        self.accept(tree_key)?;
        Ok(true)
    }

    fn accept_raw_page_checked(&mut self, items: Vec<(Bytes, Bytes)>) -> Result<()> {
        for (raw_key, raw_value) in items {
            let tree_key =
                decode_raw_tree_manifest(self.manifest, self.tree_types, raw_key, raw_value)?;
            self.accept_checked(&tree_key)?;
        }
        Ok(())
    }

    fn accept_raw_page_bounded(&mut self, items: Vec<(Bytes, Bytes)>) -> Result<bool> {
        for (raw_key, raw_value) in items {
            if self.remaining == 0 {
                self.exhausted = true;
                return Ok(false);
            }
            let tree_key =
                decode_raw_tree_manifest(self.manifest, self.tree_types, raw_key, raw_value)?;
            self.remaining -= 1;
            self.accept(&tree_key)?;
        }
        Ok(true)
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
            lo: max_lo(&self.lo, &other.lo),
            hi: min_hi(&self.hi, &other.hi),
        };
        (!interval_is_empty(&candidate)).then_some(candidate)
    }

    fn hull_with(&mut self, other: &Self) {
        self.lo = min_lo(&self.lo, &other.lo);
        self.hi = max_hi(&self.hi, &other.hi);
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

fn tree_ordinal(ordinals: &[Option<NonZeroU8>; MAX_FIELDS], field: usize) -> Option<usize> {
    ordinals
        .get(field)
        .copied()
        .flatten()
        .map(|ord| usize::from(ord.get() - 1))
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
                        if let Some(hull) = &mut widened {
                            for branch in &branches {
                                hull.widen_with(branch);
                            }
                            if hull.is_unconstrained() {
                                return Dnf::Full;
                            }
                        } else if combined.len().saturating_add(branches.len()) > limit {
                            let hull = if combined.is_empty() {
                                Conjunction::hull(&branches)
                            } else {
                                let mut base = Conjunction::hull(&combined);
                                for branch in &branches {
                                    base.widen_with(branch);
                                }
                                base
                            };
                            combined.clear();
                            if hull.is_unconstrained() {
                                return Dnf::Full;
                            }
                            // Collapse once to a tight single bounding box.
                            widened = Some(hull);
                        } else {
                            combined.extend(branches);
                        }
                    }
                }
            }
            if let Some(hull) = widened {
                Dnf::from_single(hull)
            } else {
                Dnf::Branches(combined)
            }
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
        CompiledExpression::In { field, values, .. } => match tree_ordinal(ordinals, *field) {
            Some(ordinal) => {
                let set = values.values();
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
        // Leave `NotIn` unbounded in range planning; `IsNull`/`IsNotNull` never
        // reference non-nullable Tree Key fields after NNF compilation.
        CompiledExpression::NotIn { .. }
        | CompiledExpression::IsNull { .. }
        | CompiledExpression::IsNotNull { .. } => Dnf::Full,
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
    let field_count = tree_types.len();
    match expr {
        CompiledExpression::Compare {
            field,
            op: CompareOp::Eq,
            value,
            ..
        } if field_count == 1 && tree_ordinal(ordinals, *field) == Some(0) => {
            let key = encode_literals_tree_key(tree_types, [value])?;
            Ok(Some(TreeKeyPlan::ExactKeys(vec![key])))
        }
        CompiledExpression::In { field, values, .. }
            if field_count == 1
                && tree_ordinal(ordinals, *field) == Some(0)
                && values.values().len() <= limit =>
        {
            let keys = encode_single_field_set_keys(tree_types, values.values())?;
            Ok(Some(TreeKeyPlan::ExactKeys(keys)))
        }
        CompiledExpression::And(children) => {
            let mut pinned: [Option<&TypedLiteral>; MAX_FIELDS] = [None; MAX_FIELDS];
            let mut pinned_count = 0_usize;
            for child in children.iter() {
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
                match pinned[ord] {
                    None => {
                        pinned[ord] = Some(value);
                        pinned_count += 1;
                    }
                    Some(existing) if literal_order(existing, value) == Ordering::Equal => {}
                    Some(_) => return Ok(Some(TreeKeyPlan::Empty)),
                }
            }
            if pinned_count != field_count {
                return Ok(None);
            }
            let key = encode_literals_tree_key(
                tree_types,
                pinned[..field_count].iter().flatten().copied(),
            )?;
            Ok(Some(TreeKeyPlan::ExactKeys(vec![key])))
        }
        _ => Ok(None),
    }
}

/// Encodes one canonical sorted, deduplicated single-field [`TypedSet`] directly
/// into ordered [`TreeKey`] values without cloning strings or sorting again.
fn encode_single_field_set_keys(tree_types: &[DataType], set: &TypedSet) -> Result<Vec<TreeKey>> {
    let mut keys = Vec::with_capacity(set.len());
    let mut push = |buf: Vec<u8>| -> Result<()> {
        keys.push(finish_tree_key(tree_types, buf)?);
        Ok(())
    };
    match set {
        TypedSet::Bool(vs) => vs.iter().try_for_each(|&v| push(vec![u8::from(v)]))?,
        TypedSet::I64(vs) => vs
            .iter()
            .try_for_each(|&v| push(((v as u64) ^ TREE_KEY_SIGN).to_be_bytes().to_vec()))?,
        TypedSet::F64(vs) => vs
            .iter()
            .try_for_each(|&v| push(encode_canonical_f64_bytes(v).to_vec()))?,
        TypedSet::String(vs) => vs.iter().try_for_each(|v| {
            let mut buf = Vec::with_capacity(v.len().saturating_add(2));
            keys::push_escaped_terminated(&mut buf, v.as_bytes());
            push(buf)
        })?,
    }
    debug_assert!(
        keys.windows(2)
            .all(|pair| pair[0].as_bytes() < pair[1].as_bytes()),
        "TypedSet canonical order must match memcomparable TreeKey byte order"
    );
    Ok(keys)
}

fn finish_tree_key(tree_types: &[DataType], buf: Vec<u8>) -> Result<TreeKey> {
    if buf.len() > keys::MAX_TREE_KEY_BYTES {
        return Err(Error::invalid_argument());
    }
    TreeKey::from_encoded(tree_types, Bytes::from(buf))
}

fn encode_canonical_f64_bytes(value: f64) -> [u8; 8] {
    debug_assert!(value.is_finite() && !(value == 0.0 && value.is_sign_negative()));
    let bits = value.to_bits();
    let encoded = if bits & TREE_KEY_SIGN != 0 {
        !bits
    } else {
        bits | TREE_KEY_SIGN
    };
    encoded.to_be_bytes()
}

/// Appends the canonical memcomparable Tree Key bytes of one validated literal.
fn push_literal_tree_bytes(literal: &TypedLiteral, out: &mut Vec<u8>) {
    match literal {
        TypedLiteral::Bool(v) => out.push(u8::from(*v)),
        TypedLiteral::I64(v) => {
            out.extend_from_slice(&((*v as u64) ^ TREE_KEY_SIGN).to_be_bytes());
        }
        TypedLiteral::F64(v) => {
            out.extend_from_slice(&encode_canonical_f64_bytes(*v));
        }
        TypedLiteral::String(v) => keys::push_escaped_terminated(out, v.as_bytes()),
    }
}

/// Encodes ordered validated literals directly into a canonical [`TreeKey`]
/// without round-tripping through [`crate::api::Value`].
fn encode_literals_tree_key<'a>(
    tree_types: &[DataType],
    literals: impl IntoIterator<Item = &'a TypedLiteral>,
) -> Result<TreeKey> {
    let mut buf = Vec::with_capacity(tree_types.len().saturating_mul(8));
    for literal in literals {
        push_literal_tree_bytes(literal, &mut buf);
    }
    finish_tree_key(tree_types, buf)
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
            push_literal_tree_bytes(value, buf);
            Bound::Included(buf.as_slice())
        }
        Bound::Excluded(value) => {
            push_literal_tree_bytes(value, buf);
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
            push_literal_tree_bytes(point, &mut scratch.prefix);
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

/// Orders lower bounds, where `Unbounded` is below every value and
/// `Included(v)` precedes `Excluded(v)`.
fn cmp_lower(left: &Bound<TypedLiteral>, right: &Bound<TypedLiteral>) -> Ordering {
    match (left, right) {
        (Bound::Unbounded, Bound::Unbounded) => Ordering::Equal,
        (Bound::Unbounded, _) => Ordering::Less,
        (_, Bound::Unbounded) => Ordering::Greater,
        (Bound::Included(left), Bound::Included(right))
        | (Bound::Excluded(left), Bound::Excluded(right)) => literal_order(left, right),
        (Bound::Included(left), Bound::Excluded(right)) => {
            literal_order(left, right).then(Ordering::Less)
        }
        (Bound::Excluded(left), Bound::Included(right)) => {
            literal_order(left, right).then(Ordering::Greater)
        }
    }
}

/// Orders upper bounds, where `Unbounded` is above every value and
/// `Excluded(v)` precedes `Included(v)`.
fn cmp_upper(left: &Bound<TypedLiteral>, right: &Bound<TypedLiteral>) -> Ordering {
    match (left, right) {
        (Bound::Unbounded, Bound::Unbounded) => Ordering::Equal,
        (Bound::Unbounded, _) => Ordering::Greater,
        (_, Bound::Unbounded) => Ordering::Less,
        (Bound::Included(left), Bound::Included(right))
        | (Bound::Excluded(left), Bound::Excluded(right)) => literal_order(left, right),
        (Bound::Excluded(left), Bound::Included(right)) => {
            literal_order(left, right).then(Ordering::Less)
        }
        (Bound::Included(left), Bound::Excluded(right)) => {
            literal_order(left, right).then(Ordering::Greater)
        }
    }
}

/// Returns the more restrictive (greater) lower bound.
fn max_lo(left: &Bound<TypedLiteral>, right: &Bound<TypedLiteral>) -> Bound<TypedLiteral> {
    if cmp_lower(left, right) == Ordering::Less {
        right.clone()
    } else {
        left.clone()
    }
}

/// Returns the less restrictive (lesser) lower bound for conservative hulls.
fn min_lo(left: &Bound<TypedLiteral>, right: &Bound<TypedLiteral>) -> Bound<TypedLiteral> {
    if cmp_lower(left, right) == Ordering::Greater {
        right.clone()
    } else {
        left.clone()
    }
}

/// Returns the more restrictive (lesser) upper bound.
fn min_hi(left: &Bound<TypedLiteral>, right: &Bound<TypedLiteral>) -> Bound<TypedLiteral> {
    if cmp_upper(left, right) == Ordering::Greater {
        right.clone()
    } else {
        left.clone()
    }
}

/// Returns the less restrictive (greater) upper bound for conservative hulls.
fn max_hi(left: &Bound<TypedLiteral>, right: &Bound<TypedLiteral>) -> Bound<TypedLiteral> {
    if cmp_upper(left, right) == Ordering::Less {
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
    use crate::storage::ReadLogicalTxn;
    use crate::storage::backend::ScanLimits;
    use crate::storage::keys::{self, KeyRange, TreeKey};
    use crate::storage::test_support::{MockReadTxn, id, pk};
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, PersistentValue, TreeManifest, ValueCodec,
    };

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
    fn equality_derives_one_exact_string_key() {
        let manifest = test_manifest(vec![string_field("a")], vec![FieldId(0)]);
        let (plan, filter) = plan_for(
            &manifest,
            Some(&compare(0, CompareOp::Eq, string_value("x"))),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let expected =
            TreeKey::encode(&[DataType::String], &[string_value("x")]).expect("canonical key");
        assert_eq!(plan.exact_keys(), Some(std::slice::from_ref(&expected)));
        assert_ordered_and_disjoint(&plan);
        for (value, accepted) in [
            ("x", true),
            ("xy", false),
            ("y", false),
            ("", false),
            ("x\u{0}", false),
        ] {
            let tree_key = TreeKey::encode(&[DataType::String], &[string_value(value)])
                .expect("canonical key");
            assert_eq!(
                plan_accepts(&manifest, &plan, &filter, &tree_key),
                accepted,
                "{value:?}"
            );
        }
    }

    #[test]
    fn in_emits_ordered_deduplicated_exact_keys() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let (plan, filter) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(2), i64_value(1), i64_value(3), i64_value(2)],
            }),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let expected: Vec<TreeKey> = [1, 2, 3]
            .into_iter()
            .map(|v| TreeKey::encode(&[DataType::I64], &[i64_value(v)]).expect("key"))
            .collect();
        assert_eq!(plan.exact_keys(), Some(expected.as_slice()));
        for value in [1, 2, 3] {
            let tree_key =
                TreeKey::encode(&[DataType::I64], &[i64_value(value)]).expect("canonical key");
            assert!(plan_accepts(&manifest, &plan, &filter, &tree_key));
        }
        let tree_key = TreeKey::encode(&[DataType::I64], &[i64_value(4)]).expect("canonical key");
        assert!(!plan_accepts(&manifest, &plan, &filter, &tree_key));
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
    fn bounded_range_on_the_next_field_narrows_a_point_prefix() {
        let manifest = test_manifest(
            vec![i64_field("a"), i64_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        let predicate = Predicate::And(vec![
            compare(0, CompareOp::Eq, i64_value(5)),
            compare(1, CompareOp::GreaterOrEqual, i64_value(10)),
            compare(1, CompareOp::Lt, i64_value(20)),
        ]);
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let expected = expected_range(
            id(1),
            &[DataType::I64, DataType::I64],
            &[i64_value(5)],
            Bound::Included(&i64_value(10)),
            Bound::Excluded(&i64_value(20)),
        );
        assert_eq!(plan.ranges(), &[expected]);
        assert_ordered_and_disjoint(&plan);
        for (key, accepted) in [
            ([5, 10], true),
            ([5, 19], true),
            ([5, 20], false),
            ([4, 10], false),
            ([6, 15], false),
            ([5, 9], false),
        ] {
            let values = key.map(i64_value).to_vec();
            let tree_key =
                TreeKey::encode(&[DataType::I64, DataType::I64], &values).expect("canonical key");
            assert_eq!(
                plan_accepts(&manifest, &plan, &filter, &tree_key),
                accepted,
                "{key:?}"
            );
        }
    }

    #[test]
    fn a_range_on_an_earlier_field_blocks_later_narrowing() {
        let manifest = test_manifest(
            vec![i64_field("a"), i64_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        let predicate = Predicate::And(vec![
            compare(0, CompareOp::GreaterOrEqual, i64_value(1)),
            compare(0, CompareOp::Lt, i64_value(10)),
            compare(1, CompareOp::Eq, i64_value(7)),
        ]);
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let expected = expected_range(
            id(1),
            &[DataType::I64, DataType::I64],
            &[],
            Bound::Included(&i64_value(1)),
            Bound::Excluded(&i64_value(10)),
        );
        assert_eq!(plan.ranges(), &[expected]);
        for (key, accepted) in [
            ([1, 7], true),
            ([9, 7], true),
            ([1, 8], false),
            ([10, 7], false),
            ([0, 7], false),
        ] {
            let values = key.map(i64_value).to_vec();
            let tree_key =
                TreeKey::encode(&[DataType::I64, DataType::I64], &values).expect("canonical key");
            assert_eq!(
                plan_accepts(&manifest, &plan, &filter, &tree_key),
                accepted,
                "{key:?}"
            );
        }
    }

    #[test]
    fn is_null_and_empty_in_plan_nothing_while_is_not_null_plans_full_range() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let (null_plan, _) = plan_for(
            &manifest,
            Some(&Predicate::IsNull(FieldId(0))),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        assert!(null_plan.is_empty());

        let (not_null_plan, _) = plan_for(
            &manifest,
            Some(&Predicate::IsNotNull(FieldId(0))),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        assert_eq!(not_null_plan.ranges(), &[keys::tree_manifest_range(id(1))]);

        let (empty_in_plan, _) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![],
            }),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        assert!(empty_in_plan.is_empty());
    }

    #[test]
    fn a_conjunction_with_a_non_tree_leaf_keeps_the_pure_exact_key() {
        let manifest = test_manifest(
            vec![
                i64_field("a"),
                FieldSchema::new("other", DataType::I64)
                    .expect("field")
                    .nullable(),
            ],
            vec![FieldId(0)],
        );
        let predicate = Predicate::And(vec![
            compare(0, CompareOp::Eq, i64_value(5)),
            Predicate::IsNull(FieldId(1)),
        ]);
        let (plan, _) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let expected = TreeKey::encode(&[DataType::I64], &[i64_value(5)]).expect("key");
        assert_eq!(plan.exact_keys(), Some(std::slice::from_ref(&expected)));
    }

    #[test]
    fn a_disjunction_or_negated_conjunction_with_a_non_tree_leaf_widens() {
        let manifest = test_manifest(
            vec![
                i64_field("a"),
                FieldSchema::new("other", DataType::I64)
                    .expect("field")
                    .nullable(),
            ],
            vec![FieldId(0)],
        );
        for predicate in [
            Predicate::Or(vec![
                compare(0, CompareOp::Eq, i64_value(5)),
                Predicate::IsNull(FieldId(1)),
            ]),
            Predicate::Not(Box::new(Predicate::And(vec![
                compare(0, CompareOp::Eq, i64_value(5)),
                Predicate::IsNull(FieldId(1)),
            ]))),
        ] {
            let (plan, _) =
                plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
            assert_eq!(plan.ranges(), &[keys::tree_manifest_range(id(1))]);
        }
    }

    #[test]
    fn invalid_field_references_wrong_types_and_zero_limit_fail_validation() {
        let manifest = test_manifest(
            vec![i64_field("a"), string_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        assert_eq!(
            plan_for(
                &manifest,
                Some(&compare(7, CompareOp::Eq, i64_value(1))),
                MAX_TREE_KEY_SCAN_RANGES,
            )
            .expect_err("unknown field")
            .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            plan_for(
                &manifest,
                Some(&compare(1, CompareOp::Eq, i64_value(1))),
                MAX_TREE_KEY_SCAN_RANGES,
            )
            .expect_err("wrong type")
            .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            plan_tree_keys_with_limit(&manifest, &CompiledFilter::MatchAll, 0)
                .expect_err("zero range limit")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn extreme_integer_bounds_plan_emptily_or_exactly() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        assert!(
            plan_for(
                &manifest,
                Some(&compare(0, CompareOp::Gt, i64_value(i64::MAX))),
                MAX_TREE_KEY_SCAN_RANGES,
            )
            .expect("plan")
            .0
            .is_empty()
        );
        assert!(
            plan_for(
                &manifest,
                Some(&compare(0, CompareOp::Lt, i64_value(i64::MIN))),
                MAX_TREE_KEY_SCAN_RANGES,
            )
            .expect("plan")
            .0
            .is_empty()
        );
        let (plan, filter) = plan_for(
            &manifest,
            Some(&compare(0, CompareOp::GreaterOrEqual, i64_value(i64::MAX))),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let expected = expected_range(
            id(1),
            &[DataType::I64],
            &[],
            Bound::Included(&i64_value(i64::MAX)),
            Bound::Unbounded,
        );
        assert_eq!(plan.ranges(), &[expected]);
        let tree_key =
            TreeKey::encode(&[DataType::I64], &[i64_value(i64::MAX)]).expect("canonical key");
        assert!(plan_accepts(&manifest, &plan, &filter, &tree_key));
        let tree_key =
            TreeKey::encode(&[DataType::I64], &[i64_value(i64::MAX - 1)]).expect("canonical key");
        assert!(!plan_accepts(&manifest, &plan, &filter, &tree_key));
    }

    #[test]
    fn boolean_all_values_in_folds_to_match_all() {
        let manifest = test_manifest(
            vec![FieldSchema::new("a", DataType::Bool).expect("field")],
            vec![FieldId(0)],
        );
        let (plan, filter) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![Value::Bool(true), Value::Bool(false)],
            }),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        assert!(matches!(filter, CompiledFilter::MatchAll));
        assert_eq!(plan.ranges().len(), 1);
        for value in [false, true] {
            let tree_key =
                TreeKey::encode(&[DataType::Bool], &[Value::Bool(value)]).expect("canonical key");
            assert!(plan_accepts(&manifest, &plan, &filter, &tree_key));
        }
    }

    #[test]
    fn f64_boundaries_and_string_upper_bounds_plan_precisely() {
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
    fn empty_intersections_and_discrete_empty_ranges_plan_nothing() {
        let manifest = test_manifest(
            vec![
                i64_field("a"),
                FieldSchema::new("b", DataType::Bool).expect("field"),
            ],
            vec![FieldId(0), FieldId(1)],
        );
        for predicate in [
            Predicate::And(vec![
                compare(0, CompareOp::Gt, i64_value(5)),
                compare(0, CompareOp::Lt, i64_value(5)),
            ]),
            Predicate::And(vec![
                compare(0, CompareOp::GreaterOrEqual, i64_value(5)),
                compare(0, CompareOp::Lt, i64_value(5)),
            ]),
            Predicate::And(vec![
                compare(0, CompareOp::Gt, i64_value(5)),
                compare(0, CompareOp::LessOrEqual, i64_value(5)),
            ]),
            Predicate::And(vec![
                compare(0, CompareOp::Gt, i64_value(1)),
                compare(0, CompareOp::Lt, i64_value(2)),
            ]),
            Predicate::Not(Box::new(Predicate::In {
                field: FieldId(1),
                values: vec![Value::Bool(false), Value::Bool(true)],
            })),
            Predicate::IsNull(FieldId(1)),
        ] {
            let (plan, _) =
                plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
            assert!(
                plan.is_empty(),
                "expected empty plan for {}",
                format_predicate(&predicate)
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
        let value = ValueCodec::for_index(manifest)
            .encode(&PersistentValue::TreeManifest(TreeManifest::new(pk(1))))
            .expect("encode");
        (key, value)
    }

    async fn enumerate<'a>(
        manifest: &IndexManifest,
        plan: &TreeKeyPlan,
        filter: &'a CompiledFilter,
        budget: u32,
        data: Vec<(Vec<u8>, Vec<u8>)>,
    ) -> TreeKeyEnumeration<'a> {
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), manifest);
        enumerate_tree_keys(
            &mut txn,
            manifest,
            plan,
            filter,
            budget,
            ScanLimits {
                item_limit: 1_024,
                byte_limit: 1 << 20,
            },
            &|| Ok(()),
        )
        .await
        .expect("enumerate")
    }

    fn tree_values(enumeration: &TreeKeyEnumeration<'_>, types: &[DataType]) -> Vec<Vec<Value>> {
        enumeration
            .trees()
            .iter()
            .map(|tree_key| tree_key.values(types).expect("canonical values"))
            .collect()
    }

    #[tokio::test]
    async fn exact_key_enumeration_uses_point_get_and_batch_get_without_scanning() {
        let manifest = test_manifest(vec![i64_field("tenant")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=5)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();

        let (eq_plan, eq_filter) = plan_for(
            &manifest,
            Some(&compare(0, CompareOp::Eq, i64_value(3))),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let mut txn = ReadLogicalTxn::for_index(
            MockReadTxn::new(data.clone()).with_failing_scans(),
            &manifest,
        );
        let enumeration = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &eq_plan,
            &eq_filter,
            10,
            ScanLimits {
                item_limit: 256,
                byte_limit: 1 << 20,
            },
            &|| Ok(()),
        )
        .await
        .expect("exact get succeeds without scans");
        let raw = txn.into_raw();
        assert_eq!(raw.scans, 0);
        assert_eq!(raw.gets, 1);
        assert!(raw.batch_sizes.is_empty());
        assert_eq!(enumeration.scanned_tree_keys(), 1);
        assert_eq!(tree_values(&enumeration, &types), vec![vec![i64_value(3)]]);
        assert!(!enumeration.predicates().has_leaf_predicate());

        let (in_plan, in_filter) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(4), i64_value(1), i64_value(99)],
            }),
            MAX_TREE_KEY_SCAN_RANGES,
        )
        .expect("plan");
        let mut txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(data).with_failing_scans(), &manifest);
        let enumeration = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &in_plan,
            &in_filter,
            10,
            ScanLimits {
                item_limit: 256,
                byte_limit: 1 << 20,
            },
            &|| Ok(()),
        )
        .await
        .expect("exact batch_get succeeds without scans");
        let raw = txn.into_raw();
        assert_eq!(raw.scans, 0);
        assert_eq!(raw.gets, 0);
        assert_eq!(raw.batch_sizes, vec![3]);
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![vec![i64_value(1)], vec![i64_value(4)]]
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
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let enumeration = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            &filter,
            1,
            ScanLimits {
                item_limit: 256,
                byte_limit: 1 << 20,
            },
            &|| Ok(()),
        )
        .await
        .expect("enumerate");
        let raw = txn.into_raw();
        assert_eq!(raw.gets, 0);
        assert!(
            raw.batch_sizes.len() <= 5,
            "expected adaptive batching, got {:?}",
            raw.batch_sizes
        );
        assert_eq!(enumeration.scanned_tree_keys(), 1);
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![vec![i64_value(200)]]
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

        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let enumeration = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            &filter,
            10,
            ScanLimits {
                item_limit: 256,
                byte_limit: 1 << 20,
            },
            &|| Ok(()),
        )
        .await
        .expect("enumerate");
        let raw = txn.into_raw();
        assert_eq!(raw.batch_scan_sizes, vec![3]);
        assert_eq!(enumeration.scanned_tree_keys(), 3);
        assert!(matches!(
            enumeration.predicates(),
            TreePredicates::Shared(_) | TreePredicates::Borrowed(_)
        ));
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![
                vec![i64_value(1), string_value("m1")],
                vec![i64_value(2), string_value("n1")],
                vec![i64_value(3), string_value("o1")],
            ]
        );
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
        let enumeration = enumerate(&i64_manifest, &plan, &filter, 10, i64_data).await;
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert_eq!(
            tree_values(&enumeration, &i64_types),
            vec![vec![i64_value(2)], vec![i64_value(3)]]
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
        let enumeration = enumerate(&manifest, &plan, &filter, 10, data).await;
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![
                vec![i64_value(1), string_value("us")],
                vec![i64_value(2), string_value("us")],
            ]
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

        // Multi-page cancellation on a single range.
        let (plan, filter) = plan_for(&manifest, None, MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data.clone()), &manifest);
        let calls = AtomicUsize::new(0);
        let error = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            &filter,
            10,
            ScanLimits {
                item_limit: 1,
                byte_limit: 1 << 20,
            },
            &|| {
                if calls.fetch_add(1, AtomicOrdering::Relaxed) >= 1 {
                    Err(Error::new(ErrorKind::Cancelled))
                } else {
                    Ok(())
                }
            },
        )
        .await
        .expect_err("cancelled between pages");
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
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let calls = AtomicUsize::new(0);
        let error = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &disjoint,
            &disjoint_filter,
            10,
            ScanLimits {
                item_limit: 1_024,
                byte_limit: 1 << 20,
            },
            &|| {
                if calls.fetch_add(1, AtomicOrdering::Relaxed) >= 1 {
                    Err(Error::new(ErrorKind::DeadlineExceeded))
                } else {
                    Ok(())
                }
            },
        )
        .await
        .expect_err("deadline exceeded before second range");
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

        let short = enumerate(&manifest, &plan, &filter, 2, data.clone()).await;
        assert_eq!(short.scanned_tree_keys(), 2);
        assert!(short.scanned_tree_key_budget_exhausted());
        assert_eq!(
            tree_values(&short, &types),
            vec![vec![i64_value(1)], vec![i64_value(2)]]
        );

        let roomy = enumerate(&manifest, &plan, &filter, 10, data.clone()).await;
        assert_eq!(roomy.scanned_tree_keys(), 5);
        assert!(!roomy.scanned_tree_key_budget_exhausted());

        let exact = enumerate(&manifest, &plan, &filter, 5, data).await;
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

        let short = enumerate(&manifest, &plan, &filter, 1, data.clone()).await;
        assert_eq!(short.scanned_tree_keys(), 1);
        assert!(short.scanned_tree_key_budget_exhausted());
        assert_eq!(tree_values(&short, &types), vec![vec![i64_value(1)]]);

        let full = enumerate(&manifest, &plan, &filter, 10, data).await;
        assert_eq!(
            tree_values(&full, &types),
            vec![vec![i64_value(1)], vec![i64_value(3)]]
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
        let enumeration = enumerate(&manifest, &plan, &filter, 10, data).await;
        assert_eq!(enumeration.scanned_tree_keys(), 3);
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![vec![i64_value(1)], vec![i64_value(3)]]
        );
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
        assert!(!enumeration.predicates().has_leaf_predicate());
    }

    #[tokio::test]
    async fn enumeration_fails_closed_on_malformed_key_or_value() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let (key, _) = directory_item(&manifest, &types, &[i64_value(1)]);
        let garbage = vec![0x00, 0x00];
        let (plan, filter) = plan_for(&manifest, None, MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(vec![(key, garbage)]), &manifest);
        let error = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            &filter,
            10,
            ScanLimits {
                item_limit: 1_024,
                byte_limit: 1 << 20,
            },
            &|| Ok(()),
        )
        .await
        .expect_err("garbage value");
        assert_eq!(error.kind(), ErrorKind::Corruption);

        let bad_key = keys::tree_manifest_range(id(1)).start().to_vec();
        let value = ValueCodec::for_index(&manifest)
            .encode(&PersistentValue::TreeManifest(TreeManifest::new(pk(1))))
            .expect("encode");
        let mut txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(vec![(bad_key, value)]), &manifest);
        let error = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            &filter,
            10,
            ScanLimits {
                item_limit: 1_024,
                byte_limit: 1 << 20,
            },
            &|| Ok(()),
        )
        .await
        .expect_err("malformed key");
        assert_eq!(error.kind(), ErrorKind::Corruption);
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

    fn format_predicate(predicate: &Predicate) -> String {
        match predicate {
            Predicate::And(children) => format!(
                "And[{}]",
                children
                    .iter()
                    .map(format_predicate)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Predicate::Or(children) => format!(
                "Or[{}]",
                children
                    .iter()
                    .map(format_predicate)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Predicate::Not(child) => format!("Not({})", format_predicate(child)),
            Predicate::Compare { field, op, value } => {
                format!(
                    "Compare(field {}, {op:?}, {})",
                    field.0,
                    format_value(value)
                )
            }
            Predicate::In { field, values } => format!(
                "In(field {}, [{}])",
                field.0,
                values
                    .iter()
                    .map(format_value)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Predicate::IsNull(field) => format!("IsNull({})", field.0),
            Predicate::IsNotNull(field) => format!("IsNotNull({})", field.0),
        }
    }

    fn format_value(value: &Value) -> String {
        match value {
            Value::Null => "NULL".to_owned(),
            Value::Bool(value) => format!("bool({value})"),
            Value::I64(value) => format!("i64({value})"),
            Value::F64(value) => format!("f64({value})"),
            Value::String(value) => format!("str({value:?})"),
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
                    accepted,
                    expected,
                    "plan mismatch for {} on key {:?}",
                    format_predicate(predicate),
                    key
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
                vec![Value::I64(42), Value::I64(i64::MIN), Value::I64(0)],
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
        for (ty, values) in single_cases {
            let manifest =
                test_manifest(vec![FieldSchema::new("k", ty).unwrap()], vec![FieldId(0)]);
            // Single Eq fast path
            let (plan, _) = plan_for(
                &manifest,
                Some(&compare(0, CompareOp::Eq, values[0].clone())),
                MAX_TREE_KEY_SCAN_RANGES,
            )
            .unwrap();
            let expected_single = TreeKey::encode(&[ty], &[values[0].clone()]).unwrap();
            assert_eq!(
                plan.exact_keys(),
                Some(std::slice::from_ref(&expected_single))
            );

            // Single In fast path (canonical sorted order matching TreeKey byte order)
            let (plan, _) = plan_for(
                &manifest,
                Some(&Predicate::In {
                    field: FieldId(0),
                    values: values.clone(),
                }),
                MAX_TREE_KEY_SCAN_RANGES,
            )
            .unwrap();
            let mut expected_in: Vec<TreeKey> = values
                .iter()
                .map(|v| {
                    let canonical = match v {
                        Value::F64(f) if *f == 0.0 => Value::F64(0.0),
                        other => other.clone(),
                    };
                    TreeKey::encode(&[ty], &[canonical]).unwrap()
                })
                .collect();
            expected_in.sort_unstable_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
            expected_in.dedup_by(|a, b| a.as_bytes() == b.as_bytes());
            assert_eq!(plan.exact_keys(), Some(expected_in.as_slice()));
        }

        // Multi-field flat And of Eq fast path (duplicate equal -> exact key, conflicting -> Empty).
        let multi = test_manifest(
            vec![i64_field("a"), string_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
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
        let expected = TreeKey::encode(
            &[DataType::I64, DataType::String],
            &[i64_value(7), string_value("us\0east")],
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
