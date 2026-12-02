//! Conservative Tree Key planning and bounded directory enumeration.
//!
//! Leading point constraints extend byte prefixes; when every Tree Key field
//! resolves to discrete points within [`MAX_TREE_KEY_SCAN_RANGES`], planning
//! emits [`TreeKeyPlan::ExactKeys`] and enumeration uses point `get`/`batch_get`
//! instead of range scans. Otherwise planning emits ordered disjoint byte
//! ranges (widening conservatively above [`MAX_TREE_KEY_SCAN_RANGES`]).
//!
//! Enumeration specializes the compiled NNF [`CompiledFilter`] against each
//! enumerated `TreeKey` in canonical key order, dropping unsatisfiable trees
//! (including cross-field disjunction mismatches) and collapsing pure Tree Key
//! predicates to `MatchAll` so traversal skips all leaf `Synopsis` reads.

use std::cmp::Ordering;
use std::fmt;
use std::ops::Bound;

use crate::api::{
    CompareOp, DataType, Error, ErrorKind, LogicalIndexId, Result, Value, typed_order,
};
use crate::storage::backend::{ReadOps, ScanLimits};
use crate::storage::keys::{self, KeyRange, LogicalKey, TreeKey};
use crate::storage::values::{IndexManifest, PersistentValue, TreeManifest};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn};

use super::predicate::{
    CompiledExpression, CompiledFilter, CompiledPredicate, is_domain_max, is_domain_min,
};

/// Internal cap on expanded Tree Key points or directory scan ranges.
///
/// Matches the public `MAX_IN_VALUES` ceiling; wider expansions conservatively
/// fall back to fewer broader ranges without altering filter exactness.
const MAX_TREE_KEY_SCAN_RANGES: u32 = 1_024;

/// One planned tree to traverse: its canonical Tree Key and Tree Manifest.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EnumeratedTree {
    tree_key: TreeKey,
    manifest: TreeManifest,
}

impl EnumeratedTree {
    /// Creates one planned tree from its canonical Tree Key and Tree Manifest.
    pub(crate) fn new(tree_key: TreeKey, manifest: TreeManifest) -> Self {
        Self { tree_key, manifest }
    }

    /// Returns the canonical Tree Key.
    #[must_use]
    pub(crate) fn tree_key(&self) -> &TreeKey {
        &self.tree_key
    }

    /// Returns the Tree Manifest directory entry.
    #[must_use]
    pub(crate) const fn manifest(&self) -> TreeManifest {
        self.manifest
    }
}

/// Residual per-leaf filter(s) after specializing the query filter for every
/// enumerated Tree Key.
#[derive(Clone)]
pub(crate) enum TreePredicates {
    /// Every surviving tree needs no per-leaf filtering (unfiltered query,
    /// tautology, or every Tree Key specialized the filter to `MatchAll`).
    None,
    /// Every surviving tree shares one residual predicate.
    Shared(CompiledPredicate),
    /// Multiple surviving trees specialized to distinct per-tree residuals,
    /// aligned one-to-one with [`TreeKeyEnumeration::trees`].
    PerTree(Vec<Option<CompiledPredicate>>),
}

impl TreePredicates {
    /// Returns whether any surviving tree still requires per-leaf filtering.
    #[must_use]
    pub(crate) const fn has_leaf_predicate(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Collapses a per-tree vector into the cheapest representation.
    fn from_per_tree(mut per_tree: Vec<Option<CompiledPredicate>>) -> Self {
        if per_tree.iter().all(Option::is_none) {
            return Self::None;
        }
        if per_tree.len() == 1
            && let Some(Some(single)) = per_tree.pop()
        {
            return Self::Shared(single);
        }
        Self::PerTree(per_tree)
    }
}

/// The result of bounded directory enumeration and per-tree filter specialization.
pub(crate) struct TreeKeyEnumeration {
    trees: Vec<EnumeratedTree>,
    predicates: TreePredicates,
    scanned_tree_keys: u32,
    scanned_tree_key_budget_exhausted: bool,
}

impl fmt::Debug for TreeKeyEnumeration {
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

impl TreeKeyEnumeration {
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
    /// `TreeManifest` was already fetched in the startup batch.
    pub(crate) fn from_single_tree(tree: EnumeratedTree, filter: CompiledFilter) -> Self {
        let predicates = match filter {
            CompiledFilter::Unsatisfiable => return Self::empty(),
            CompiledFilter::MatchAll => TreePredicates::None,
            CompiledFilter::Expr(predicate) => TreePredicates::Shared(predicate),
        };
        Self {
            trees: vec![tree],
            predicates,
            scanned_tree_keys: 1,
            scanned_tree_key_budget_exhausted: false,
        }
    }

    /// Returns the materialized trees in canonical Tree Key order.
    #[must_use]
    pub(crate) fn trees(&self) -> &[EnumeratedTree] {
        &self.trees
    }

    /// Returns the specialized per-leaf predicate assignment for [`Self::trees`].
    #[must_use]
    pub(crate) const fn predicates(&self) -> &TreePredicates {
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
/// conservatively without dropping alternatives. Zero-Tree-Key indexes bypass
/// AST derivation in O(1).
pub(crate) fn plan_tree_keys(
    manifest: &IndexManifest,
    filter: &CompiledFilter,
) -> Result<TreeKeyPlan> {
    plan_tree_keys_with_limit(manifest, filter, MAX_TREE_KEY_SCAN_RANGES)
}

/// Internal planner parameterized by `range_limit` so unit tests can exercise
/// conservative range widening deterministically.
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
    // Zero-Tree-Key indexes have exactly one possible Tree Key (empty tuple),
    // bypassing schema allocation and AST derivation in O(1).
    if manifest.config().tree_key_fields().is_empty() {
        let empty = TreeKey::encode(&[], &[])?;
        return Ok(TreeKeyPlan::ExactKeys(vec![empty]));
    }

    let schema = TreeSchema::new(manifest);
    let field_count = schema.types.len();
    let constraints = match filter {
        CompiledFilter::MatchAll => Constraints::full(field_count),
        CompiledFilter::Expr(compiled) if !filter.references_tree_key() => {
            let _ = compiled;
            Constraints::full(field_count)
        }
        CompiledFilter::Expr(compiled) => derive(compiled.expression(), &schema),
        CompiledFilter::Unsatisfiable => return Ok(TreeKeyPlan::Empty),
    };
    if constraints.is_impossible() {
        return Ok(TreeKeyPlan::Empty);
    }
    let index = manifest.logical_index_id();

    // Leading exact-point prefixes expanded so far; if every Tree Key field
    // expands to exact points within `range_limit`, emit `ExactKeys` for point
    // `get`/`batch_get` instead of range scans.
    let mut prefixes: Vec<Vec<Value>> = vec![Vec::new()];
    let mut expanded_fields = 0_usize;
    let mut ranges = Vec::new();
    for set in constraints.sets.iter().map_while(Option::as_ref) {
        let prefix_count =
            u64::try_from(prefixes.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let interval_count =
            u64::try_from(set.intervals.len()).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
        let product = prefix_count
            .checked_mul(interval_count)
            .ok_or_else(|| Error::new(ErrorKind::LimitExceeded))?;
        if product > u64::from(range_limit) {
            break;
        }
        let points = set
            .intervals
            .iter()
            .map(Interval::as_point)
            .collect::<Option<Vec<_>>>();
        if let Some(points) = points {
            let capacity =
                usize::try_from(product).map_err(|_| Error::new(ErrorKind::LimitExceeded))?;
            let mut next = Vec::with_capacity(capacity);
            for prefix in &prefixes {
                for value in &points {
                    let mut extended = prefix.clone();
                    extended.push((*value).clone());
                    next.push(extended);
                }
            }
            prefixes = next;
            expanded_fields += 1;
        } else {
            for prefix in &prefixes {
                for interval in &set.intervals {
                    if let Some(range) = materialize_range(
                        index,
                        &schema.types,
                        prefix,
                        interval.lo.as_ref(),
                        interval.hi.as_ref(),
                    )? {
                        ranges.push(range);
                    }
                }
            }
            prefixes.clear();
            break;
        }
    }

    if expanded_fields == field_count && !prefixes.is_empty() {
        let mut exact_keys = Vec::with_capacity(prefixes.len());
        for prefix in &prefixes {
            // Exact cross-field pruning before KV lookup (e.g. drops `(1,'eu')`
            // and `(2,'us')` for `(a=1 AND b='us') OR (a=2 AND b='eu')`).
            if filter.can_match_tree_values(&schema.ordinal_by_schema_pos, prefix)? {
                exact_keys.push(TreeKey::encode(&schema.types, prefix)?);
            }
        }
        debug_assert!(
            exact_keys
                .windows(2)
                .all(|pair| pair[0].as_bytes() < pair[1].as_bytes())
        );
        return Ok(if exact_keys.is_empty() {
            TreeKeyPlan::Empty
        } else {
            TreeKeyPlan::ExactKeys(exact_keys)
        });
    }

    for prefix in &prefixes {
        if let Some(range) = materialize_range(
            index,
            &schema.types,
            prefix,
            Bound::Unbounded,
            Bound::Unbounded,
        )? {
            ranges.push(range);
        }
    }
    ranges = merge_ranges(ranges);
    Ok(if ranges.is_empty() {
        TreeKeyPlan::Empty
    } else {
        TreeKeyPlan::Ranges(ranges)
    })
}

/// Enumerates Tree Manifests under `plan`, global `budget`, and `check`, while
/// specializing `filter` per surviving Tree Key.
///
/// - [`TreeKeyPlan::Empty`] performs zero KV reads.
/// - [`TreeKeyPlan::ExactKeys`] resolves exact Tree Manifests via point `get`
///   (single key) or bounded `batch_get` chunks (multiple keys), counting only
///   present decoded `TreeManifest`s against `budget`.
/// - [`TreeKeyPlan::Ranges`] pages forward in canonical key order, charging
///   every decoded directory key against `budget` and specializing `filter`
///   per Tree Key to drop unsatisfiable trees and fold Tree Key terms out.
pub(crate) async fn enumerate_tree_keys<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    plan: &TreeKeyPlan,
    filter: CompiledFilter,
    budget: u32,
    page_limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<TreeKeyEnumeration> {
    if matches!(plan, TreeKeyPlan::Empty) || matches!(filter, CompiledFilter::Unsatisfiable) {
        return Ok(TreeKeyEnumeration::empty());
    }

    let specialize = filter.references_tree_key();
    let schema = specialize.then(|| TreeSchema::new(manifest));
    let mut trees = Vec::new();
    let mut per_tree: Vec<Option<CompiledPredicate>> = Vec::new();
    let mut remaining = budget;
    let mut exhausted = false;

    match plan {
        TreeKeyPlan::Empty => {}
        TreeKeyPlan::ExactKeys(keys) => {
            let index = manifest.logical_index_id();
            let batch_cap = page_limits.item_limit.max(1);
            let mut cursor = 0_usize;
            let mut first_batch = true;
            while cursor < keys.len() {
                if remaining == 0 {
                    exhausted = true;
                    break;
                }
                if first_batch {
                    check()?;
                } else {
                    super::cooperate(check).await?;
                }
                first_batch = false;
                let chunk_len = batch_cap.min(remaining as usize).min(keys.len() - cursor);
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
                        let PersistentValue::TreeManifest(tree_manifest) = value else {
                            return Err(Error::new(ErrorKind::Corruption));
                        };
                        remaining = remaining
                            .checked_sub(1)
                            .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                        accept_enumerated_tree(
                            tree_key,
                            tree_manifest,
                            &filter,
                            schema.as_ref(),
                            &mut trees,
                            &mut per_tree,
                        )?;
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
                    for (tree_key, value) in chunk.iter().zip(values) {
                        let Some(value) = value else {
                            continue;
                        };
                        let PersistentValue::TreeManifest(tree_manifest) = value else {
                            return Err(Error::new(ErrorKind::Corruption));
                        };
                        remaining = remaining
                            .checked_sub(1)
                            .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                        accept_enumerated_tree(
                            tree_key,
                            tree_manifest,
                            &filter,
                            schema.as_ref(),
                            &mut trees,
                            &mut per_tree,
                        )?;
                    }
                }
            }
        }
        TreeKeyPlan::Ranges(ranges) => {
            let mut first_page = true;
            'ranges: for raw in ranges {
                let range = LogicalRange::tree_manifest_plan(manifest, raw.clone());
                let mut cursor: Option<LogicalScanCursor> = None;
                loop {
                    if remaining == 0 {
                        exhausted = true;
                        break 'ranges;
                    }
                    // A one-page directory is cheap; subsequent ready-only pages must
                    // let the owning task observe cancellation/deadline, including
                    // empty ranges.
                    if first_page {
                        check()?;
                    } else {
                        super::cooperate(check).await?;
                    }
                    first_page = false;
                    let page = txn
                        .scan(
                            &range,
                            cursor.as_ref(),
                            ScanLimits {
                                item_limit: page_limits.item_limit.min(remaining as usize),
                                byte_limit: page_limits.byte_limit,
                            },
                        )
                        .await?;
                    for item in page.items() {
                        let LogicalKey::TreeManifest { tree_key, .. } = item.key() else {
                            return Err(Error::new(ErrorKind::Corruption));
                        };
                        let PersistentValue::TreeManifest(tree_manifest) = item.value() else {
                            return Err(Error::new(ErrorKind::Corruption));
                        };
                        // A conforming backend never exceeds the requested item bound,
                        // so this underflow means the scan contract was violated.
                        remaining = remaining
                            .checked_sub(1)
                            .ok_or_else(|| Error::new(ErrorKind::Backend))?;
                        accept_enumerated_tree(
                            tree_key,
                            *tree_manifest,
                            &filter,
                            schema.as_ref(),
                            &mut trees,
                            &mut per_tree,
                        )?;
                    }
                    match page.into_next_cursor() {
                        Some(next) => cursor = Some(next),
                        None => break,
                    }
                }
            }
        }
    }

    let predicates = if trees.is_empty() {
        TreePredicates::None
    } else if specialize {
        TreePredicates::from_per_tree(per_tree)
    } else {
        match filter {
            CompiledFilter::Unsatisfiable | CompiledFilter::MatchAll => TreePredicates::None,
            CompiledFilter::Expr(predicate) => TreePredicates::Shared(predicate),
        }
    };

    Ok(TreeKeyEnumeration {
        trees,
        predicates,
        scanned_tree_keys: budget - remaining,
        scanned_tree_key_budget_exhausted: exhausted,
    })
}

/// Evaluates and specializes `filter` for one decoded Tree Key, pushing it into
/// `trees` (and `per_tree` when specializing) only when satisfiable.
fn accept_enumerated_tree(
    tree_key: &TreeKey,
    tree_manifest: TreeManifest,
    filter: &CompiledFilter,
    schema: Option<&TreeSchema>,
    trees: &mut Vec<EnumeratedTree>,
    per_tree: &mut Vec<Option<CompiledPredicate>>,
) -> Result<()> {
    if let Some(schema) = schema {
        match filter.specialize_for_tree(tree_key, &schema.types, &schema.ordinal_by_schema_pos)? {
            CompiledFilter::Unsatisfiable => {}
            CompiledFilter::MatchAll => {
                trees.push(EnumeratedTree::new(tree_key.clone(), tree_manifest));
                per_tree.push(None);
            }
            CompiledFilter::Expr(residual) => {
                trees.push(EnumeratedTree::new(tree_key.clone(), tree_manifest));
                per_tree.push(Some(residual));
            }
        }
    } else {
        trees.push(EnumeratedTree::new(tree_key.clone(), tree_manifest));
    }
    Ok(())
}

/// The ordered Tree Key schema of one Logical Index.
struct TreeSchema {
    types: Box<[DataType]>,
    ordinal_by_schema_pos: Vec<Option<usize>>,
}

impl TreeSchema {
    fn new(manifest: &IndexManifest) -> Self {
        let (types, field_count) = manifest.tree_key_types();
        let mut ordinal_by_schema_pos = vec![None; manifest.config().fields().len()];
        for (ordinal, field_id) in manifest.config().tree_key_fields().iter().enumerate() {
            ordinal_by_schema_pos[usize::from(field_id.0)] = Some(ordinal);
        }
        Self {
            types: types[..field_count].into(),
            ordinal_by_schema_pos,
        }
    }

    fn ordinal(&self, field: usize) -> Option<usize> {
        self.ordinal_by_schema_pos.get(field).copied().flatten()
    }
}

/// A conservative per-field Tree Key constraint map derived from an NNF
/// expression.
///
/// `None` means the full domain; `Some` holds a conservative superset of the
/// values that field can take in any matching Tree Key. Because the input is
/// already in Negation Normal Form, only intersection (`And`) and union (`Or`)
/// are required.
#[derive(Clone)]
struct Constraints {
    sets: Vec<Option<FieldSet>>,
}

impl Constraints {
    fn full(field_count: usize) -> Self {
        Self {
            sets: vec![None; field_count],
        }
    }

    /// No Tree Key can match: every field's set is empty.
    fn impossible(field_count: usize) -> Self {
        Self {
            sets: vec![Some(FieldSet::empty()); field_count],
        }
    }

    fn is_impossible(&self) -> bool {
        self.sets
            .iter()
            .any(|set| set.as_ref().is_some_and(|set| set.intervals.is_empty()))
    }

    fn intersect(&mut self, other: &Self) {
        if self.is_impossible() {
            return;
        }
        if other.is_impossible() {
            *self = Self::impossible(self.sets.len());
            return;
        }
        for (left, right) in self.sets.iter_mut().zip(&other.sets) {
            match (left.as_ref(), right.as_ref()) {
                (_, None) => {}
                (None, Some(set)) => *left = Some(set.clone()),
                (Some(left_set), Some(right_set)) => *left = Some(left_set.intersect(right_set)),
            }
        }
    }

    fn union(&mut self, other: &Self) {
        if other.is_impossible() {
            return;
        }
        if self.is_impossible() {
            *self = other.clone();
            return;
        }
        for (left, right) in self.sets.iter_mut().zip(&other.sets) {
            match (left.as_ref(), right.as_ref()) {
                (Some(left_set), Some(right_set)) => *left = Some(left_set.union(right_set)),
                _ => *left = None,
            }
        }
    }
}

/// Derives one sound per-field constraint map from an NNF [`CompiledExpression`].
fn derive(expression: &CompiledExpression, schema: &TreeSchema) -> Constraints {
    let field_count = schema.types.len();
    match expression {
        CompiledExpression::And(children) => {
            let mut result = Constraints::full(field_count);
            for child in children {
                let child_constraints = derive(child, schema);
                result.intersect(&child_constraints);
                if result.is_impossible() {
                    break;
                }
            }
            result
        }
        CompiledExpression::Or(children) => {
            let mut result = Constraints::impossible(field_count);
            for child in children {
                let child_constraints = derive(child, schema);
                result.union(&child_constraints);
            }
            result
        }
        CompiledExpression::Compare {
            field, op, value, ..
        } => match schema.ordinal(*field) {
            Some(ordinal) => {
                let mut constraints = Constraints::full(field_count);
                constraints.sets[ordinal] = Some(FieldSet::from_compare(*op, value));
                constraints
            }
            None => Constraints::full(field_count),
        },
        CompiledExpression::In { field, values } => match schema.ordinal(*field) {
            Some(ordinal) => {
                let mut constraints = Constraints::full(field_count);
                constraints.sets[ordinal] = Some(FieldSet::from_sorted_points(values.values()));
                constraints
            }
            None => Constraints::full(field_count),
        },
        CompiledExpression::NotIn { field, values } => match schema.ordinal(*field) {
            Some(ordinal) => {
                let mut constraints = Constraints::full(field_count);
                constraints.sets[ordinal] =
                    Some(FieldSet::from_sorted_points(values.values()).complement());
                constraints
            }
            None => Constraints::full(field_count),
        },
        CompiledExpression::IsNull(field) => match schema.ordinal(*field) {
            Some(_) => Constraints::impossible(field_count),
            None => Constraints::full(field_count),
        },
        CompiledExpression::IsNotNull(_) => Constraints::full(field_count),
    }
}

/// One typed interval `(lo, hi)` over one Tree Key field domain.
#[derive(Clone, Debug)]
struct Interval {
    lo: Bound<Value>,
    hi: Bound<Value>,
}

impl Interval {
    fn point(value: Value) -> Self {
        Self {
            lo: Bound::Included(value.clone()),
            hi: Bound::Included(value),
        }
    }

    fn as_point(&self) -> Option<&Value> {
        match (&self.lo, &self.hi) {
            (Bound::Included(lo), Bound::Included(hi))
                if bound_order(lo, hi) == Ordering::Equal =>
            {
                Some(lo)
            }
            _ => None,
        }
    }
}

/// A canonical sorted set of disjoint non-touching intervals over one domain.
///
/// Adjacent discrete points (such as `1` and `2` in `IN (1, 2)`) remain
/// separate point intervals rather than merging into one range, preserving
/// exact point-prefix expansion for trailing Tree Key fields.
#[derive(Clone, Debug)]
struct FieldSet {
    intervals: Vec<Interval>,
}

impl FieldSet {
    fn empty() -> Self {
        Self {
            intervals: Vec::new(),
        }
    }

    /// Builds a normalized set directly from sorted, deduplicated scalar values.
    fn from_sorted_points(values: &[Value]) -> Self {
        Self {
            intervals: values.iter().cloned().map(Interval::point).collect(),
        }
    }

    fn normalize(mut intervals: Vec<Interval>) -> Self {
        intervals.retain(|interval| !interval_is_empty(interval));
        intervals.sort_by(cmp_intervals);
        let mut merged: Vec<Interval> = Vec::with_capacity(intervals.len());
        for interval in intervals {
            match merged.last_mut() {
                Some(last) if overlaps_or_adjacent(last, &interval) => {
                    last.hi = max_hi(
                        std::mem::replace(&mut last.hi, Bound::Unbounded),
                        interval.hi,
                    );
                }
                _ => merged.push(interval),
            }
        }
        Self { intervals: merged }
    }

    /// Converts a typed comparison into the non-null value ranges where it can be true.
    fn from_compare(op: CompareOp, value: &Value) -> Self {
        let intervals = match op {
            CompareOp::Eq => vec![Interval::point(value.clone())],
            CompareOp::NotEq => vec![
                Interval {
                    lo: Bound::Unbounded,
                    hi: Bound::Excluded(value.clone()),
                },
                Interval {
                    lo: Bound::Excluded(value.clone()),
                    hi: Bound::Unbounded,
                },
            ],
            CompareOp::Lt => vec![Interval {
                lo: Bound::Unbounded,
                hi: Bound::Excluded(value.clone()),
            }],
            CompareOp::LessOrEqual => vec![Interval {
                lo: Bound::Unbounded,
                hi: Bound::Included(value.clone()),
            }],
            CompareOp::Gt => vec![Interval {
                lo: Bound::Excluded(value.clone()),
                hi: Bound::Unbounded,
            }],
            CompareOp::GreaterOrEqual => vec![Interval {
                lo: Bound::Included(value.clone()),
                hi: Bound::Unbounded,
            }],
        };
        Self::normalize(intervals)
    }

    /// Unions two normalized sets in O(N + M) via sorted two-pointer merge.
    fn union(&self, other: &Self) -> Self {
        let mut merged: Vec<Interval> =
            Vec::with_capacity(self.intervals.len() + other.intervals.len());
        let (mut i, mut j) = (0, 0);
        let push_merged = |merged: &mut Vec<Interval>, interval: Interval| match merged.last_mut() {
            Some(last) if overlaps_or_adjacent(last, &interval) => {
                last.hi = max_hi(
                    std::mem::replace(&mut last.hi, Bound::Unbounded),
                    interval.hi,
                );
            }
            _ => merged.push(interval),
        };
        while i < self.intervals.len() && j < other.intervals.len() {
            if cmp_intervals(&self.intervals[i], &other.intervals[j]) != Ordering::Greater {
                push_merged(&mut merged, self.intervals[i].clone());
                i += 1;
            } else {
                push_merged(&mut merged, other.intervals[j].clone());
                j += 1;
            }
        }
        while i < self.intervals.len() {
            push_merged(&mut merged, self.intervals[i].clone());
            i += 1;
        }
        while j < other.intervals.len() {
            push_merged(&mut merged, other.intervals[j].clone());
            j += 1;
        }
        Self { intervals: merged }
    }

    /// Intersects two normalized sets in O(N + M) via sorted two-pointer merge.
    fn intersect(&self, other: &Self) -> Self {
        let mut intervals = Vec::new();
        let (mut i, mut j) = (0, 0);
        while i < self.intervals.len() && j < other.intervals.len() {
            let left = &self.intervals[i];
            let right = &other.intervals[j];
            let candidate = Interval {
                lo: max_lo(&left.lo, &right.lo),
                hi: min_hi(&left.hi, &right.hi),
            };
            if !interval_is_empty(&candidate) {
                intervals.push(candidate);
            }
            // The interval ending first cannot intersect any subsequent
            // interval in the other normalized (disjoint, non-touching) list.
            match cmp_upper(&left.hi, &right.hi) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
            }
        }
        Self { intervals }
    }

    /// Complements normalized intervals within the non-null domain.
    fn complement(&self) -> Self {
        if self.intervals.is_empty() {
            return Self {
                intervals: vec![Interval {
                    lo: Bound::Unbounded,
                    hi: Bound::Unbounded,
                }],
            };
        }
        let mut intervals = Vec::with_capacity(self.intervals.len() + 1);
        let mut cursor = Some(Bound::Unbounded);
        for interval in &self.intervals {
            if !matches!(interval.lo, Bound::Unbounded)
                && let Some(lo) = cursor.take()
            {
                let piece = Interval {
                    lo,
                    hi: flip_bound(&interval.lo),
                };
                if !interval_is_empty(&piece) {
                    intervals.push(piece);
                }
            }
            cursor = if matches!(interval.hi, Bound::Unbounded) {
                None
            } else {
                Some(flip_bound(&interval.hi))
            };
        }
        if let Some(lo) = cursor {
            let piece = Interval {
                lo,
                hi: Bound::Unbounded,
            };
            if !interval_is_empty(&piece) {
                intervals.push(piece);
            }
        }
        Self { intervals }
    }
}

/// Materializes one expanded prefix and field interval as a directory byte range.
///
/// Returns `None` when the resulting byte range is empty (`start >= end`).
fn materialize_range(
    index: LogicalIndexId,
    types: &[DataType],
    prefix_values: &[Value],
    lo: Bound<&Value>,
    hi: Bound<&Value>,
) -> Result<Option<KeyRange>> {
    let prefix = TreeKey::encode(&types[..prefix_values.len()], prefix_values)?;
    let ty = types.get(prefix_values.len());
    let encode_bound = |bound: Bound<&Value>| -> Result<Bound<Vec<u8>>> {
        match bound {
            Bound::Unbounded => Ok(Bound::Unbounded),
            Bound::Included(value) => {
                let ty = ty.ok_or_else(Error::invalid_argument)?;
                Ok(Bound::Included(
                    TreeKey::encode(std::slice::from_ref(ty), std::slice::from_ref(value))?
                        .as_bytes()
                        .to_vec(),
                ))
            }
            Bound::Excluded(value) => {
                let ty = ty.ok_or_else(Error::invalid_argument)?;
                Ok(Bound::Excluded(
                    TreeKey::encode(std::slice::from_ref(ty), std::slice::from_ref(value))?
                        .as_bytes()
                        .to_vec(),
                ))
            }
        }
    };
    let lower = encode_bound(lo)?;
    let upper = encode_bound(hi)?;
    Ok(keys::tree_manifest_plan_range(
        index,
        prefix.as_bytes(),
        bound_as_slice(&lower),
        bound_as_slice(&upper),
    ))
}

fn bound_as_slice(bound: &Bound<Vec<u8>>) -> Bound<&[u8]> {
    match bound {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(bytes) => Bound::Included(bytes.as_slice()),
        Bound::Excluded(bytes) => Bound::Excluded(bytes.as_slice()),
    }
}

/// Merges overlapping or adjacent byte ranges, preserving order.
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

fn flip_bound(bound: &Bound<Value>) -> Bound<Value> {
    match bound {
        Bound::Unbounded => Bound::Unbounded,
        Bound::Included(value) => Bound::Excluded(value.clone()),
        Bound::Excluded(value) => Bound::Included(value.clone()),
    }
}

fn interval_is_empty(interval: &Interval) -> bool {
    if matches!(&interval.lo, Bound::Excluded(value) if is_domain_max(value))
        || matches!(&interval.hi, Bound::Excluded(value) if is_domain_min(value))
    {
        return true;
    }
    match (&interval.lo, &interval.hi) {
        (Bound::Included(lo), Bound::Included(hi)) => bound_order(lo, hi) == Ordering::Greater,
        (Bound::Included(lo), Bound::Excluded(hi)) | (Bound::Excluded(lo), Bound::Included(hi)) => {
            bound_order(lo, hi) != Ordering::Less
        }
        (Bound::Excluded(Value::Bool(_)), Bound::Excluded(Value::Bool(_))) => true,
        (Bound::Excluded(Value::I64(lo)), Bound::Excluded(Value::I64(hi))) => {
            lo.checked_add(1).is_none_or(|next| next >= *hi)
        }
        (Bound::Excluded(lo), Bound::Excluded(hi)) => bound_order(lo, hi) != Ordering::Less,
        (Bound::Unbounded, _) | (_, Bound::Unbounded) => false,
    }
}

fn cmp_intervals(left: &Interval, right: &Interval) -> Ordering {
    cmp_lower(&left.lo, &right.lo).then_with(|| cmp_upper(&left.hi, &right.hi))
}

/// Orders lower bounds, where `Unbounded` is below every value and
/// `Included(v)` precedes `Excluded(v)`.
fn cmp_lower(left: &Bound<Value>, right: &Bound<Value>) -> Ordering {
    match (left, right) {
        (Bound::Unbounded, Bound::Unbounded) => Ordering::Equal,
        (Bound::Unbounded, _) => Ordering::Less,
        (_, Bound::Unbounded) => Ordering::Greater,
        (Bound::Included(left), Bound::Included(right))
        | (Bound::Excluded(left), Bound::Excluded(right)) => bound_order(left, right),
        (Bound::Included(left), Bound::Excluded(right)) => {
            bound_order(left, right).then(Ordering::Less)
        }
        (Bound::Excluded(left), Bound::Included(right)) => {
            bound_order(left, right).then(Ordering::Greater)
        }
    }
}

/// Orders upper bounds, where `Unbounded` is above every value and
/// `Excluded(v)` precedes `Included(v)`.
fn cmp_upper(left: &Bound<Value>, right: &Bound<Value>) -> Ordering {
    match (left, right) {
        (Bound::Unbounded, Bound::Unbounded) => Ordering::Equal,
        (Bound::Unbounded, _) => Ordering::Greater,
        (_, Bound::Unbounded) => Ordering::Less,
        (Bound::Included(left), Bound::Included(right))
        | (Bound::Excluded(left), Bound::Excluded(right)) => bound_order(left, right),
        (Bound::Excluded(left), Bound::Included(right)) => {
            bound_order(left, right).then(Ordering::Less)
        }
        (Bound::Included(left), Bound::Excluded(right)) => {
            bound_order(left, right).then(Ordering::Greater)
        }
    }
}

/// Whether sorted intervals `last` and `next` overlap or touch with no gap.
fn overlaps_or_adjacent(last: &Interval, next: &Interval) -> bool {
    match (&last.hi, &next.lo) {
        (Bound::Unbounded, _) | (_, Bound::Unbounded) => true,
        (Bound::Included(hi), Bound::Included(lo))
        | (Bound::Included(hi), Bound::Excluded(lo))
        | (Bound::Excluded(hi), Bound::Included(lo)) => bound_order(lo, hi) != Ordering::Greater,
        (Bound::Excluded(hi), Bound::Excluded(lo)) => bound_order(lo, hi) == Ordering::Less,
    }
}

/// Returns the more restrictive (greater) lower bound.
fn max_lo(left: &Bound<Value>, right: &Bound<Value>) -> Bound<Value> {
    if cmp_lower(left, right) == Ordering::Less {
        right.clone()
    } else {
        left.clone()
    }
}

/// Returns the more restrictive (lesser) upper bound.
fn min_hi(left: &Bound<Value>, right: &Bound<Value>) -> Bound<Value> {
    if cmp_upper(left, right) == Ordering::Greater {
        right.clone()
    } else {
        left.clone()
    }
}

/// Returns the less restrictive (greater) upper bound.
fn max_hi(left: Bound<Value>, right: Bound<Value>) -> Bound<Value> {
    if cmp_upper(&left, &right) == Ordering::Less {
        right
    } else {
        left
    }
}

/// Orders two validated same-domain values from a [`CompiledFilter`].
fn bound_order(left: &Value, right: &Value) -> Ordering {
    typed_order(left, right).unwrap_or(Ordering::Equal)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use crate::api::{
        CompareOp, DataType, FieldId, FieldSchema, IndexConfig, LogicalIndexId, MAX_STRING_BYTES,
        Metric, Predicate, Value,
    };
    use crate::storage::ReadLogicalTxn;
    use crate::storage::backend::ScanLimits;
    use crate::storage::keys::{self, KeyRange, TreeKey};
    use crate::storage::test_support::{MockReadTxn, id, pk};
    use crate::storage::values::{
        BloomParameters, IndexLifecycle, IndexManifest, PersistentValue, TreeManifest, ValueCodec,
    };

    use super::*;

    fn test_manifest(fields: Vec<FieldSchema>, tree_fields: Vec<FieldId>) -> IndexManifest {
        let bloom = fields
            .iter()
            .map(|field| BloomParameters::derive(field.synopsis()).expect("valid synopsis"))
            .collect();
        let config = IndexConfig::new(1, Metric::L2)
            .expect("valid config")
            .with_fields(fields)
            .expect("valid fields")
            .with_tree_key_fields(tree_fields)
            .expect("valid tree key fields");
        IndexManifest::new(IndexLifecycle::Active, id(1), config, [0; 32], bloom)
            .expect("valid manifest")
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
        let schema = TreeSchema::new(manifest);
        !matches!(
            filter
                .specialize_for_tree(tree_key, &schema.types, &schema.ordinal_by_schema_pos)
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
            bound_as_slice(&lower),
            bound_as_slice(&upper),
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
    fn not_of_or_equality_plans_exact_excluded_ranges_instead_of_full_scan() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        // `NOT(a = 1 OR a = 2)` normalizes to `a != 1 AND a != 2`, planning
        // exactly `(-inf, 1)` and `(2, +inf)` rather than widening to full scan.
        let predicate = Predicate::Not(Box::new(Predicate::Or(vec![
            compare(0, CompareOp::Eq, i64_value(1)),
            compare(0, CompareOp::Eq, i64_value(2)),
        ])));
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        assert_eq!(
            plan.ranges(),
            &[
                expected_range(
                    id(1),
                    &[DataType::I64],
                    &[],
                    Bound::Unbounded,
                    Bound::Excluded(&i64_value(1)),
                ),
                expected_range(
                    id(1),
                    &[DataType::I64],
                    &[],
                    Bound::Excluded(&i64_value(2)),
                    Bound::Unbounded,
                ),
            ]
        );
        for (value, accepted) in [(0, true), (1, false), (2, false), (3, true)] {
            let tk = TreeKey::encode(&[DataType::I64], &[i64_value(value)]).expect("key");
            assert_eq!(plan_accepts(&manifest, &plan, &filter, &tk), accepted);
        }
    }

    #[test]
    fn cross_field_disjunction_prunes_false_positive_combinations() {
        let manifest = test_manifest(
            vec![i64_field("a"), string_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        let types = [DataType::I64, DataType::String];
        // `(a = 1 AND b = 'us') OR (a = 2 AND b = 'eu')` must emit ONLY the two
        // exact matching keys, never `(1, 'eu')` or `(2, 'us')`.
        let predicate = Predicate::Or(vec![
            Predicate::And(vec![
                compare(0, CompareOp::Eq, i64_value(1)),
                compare(1, CompareOp::Eq, string_value("us")),
            ]),
            Predicate::And(vec![
                compare(0, CompareOp::Eq, i64_value(2)),
                compare(1, CompareOp::Eq, string_value("eu")),
            ]),
        ]);
        let (plan, filter) =
            plan_for(&manifest, Some(&predicate), MAX_TREE_KEY_SCAN_RANGES).expect("plan");
        let tk_1_us = TreeKey::encode(&types, &[i64_value(1), string_value("us")]).unwrap();
        let tk_1_eu = TreeKey::encode(&types, &[i64_value(1), string_value("eu")]).unwrap();
        let tk_2_us = TreeKey::encode(&types, &[i64_value(2), string_value("us")]).unwrap();
        let tk_2_eu = TreeKey::encode(&types, &[i64_value(2), string_value("eu")]).unwrap();
        assert_eq!(
            plan.exact_keys(),
            Some([tk_1_us.clone(), tk_2_eu.clone()].as_slice())
        );
        assert!(plan_accepts(&manifest, &plan, &filter, &tk_1_us));
        assert!(!plan_accepts(&manifest, &plan, &filter, &tk_1_eu));
        assert!(!plan_accepts(&manifest, &plan, &filter, &tk_2_us));
        assert!(plan_accepts(&manifest, &plan, &filter, &tk_2_eu));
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

        // Adjacent ULPs drop via empty byte range (`start >= end`).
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

        // `tenant IN (1, 2) AND region == "us"` expands to two exact complete Tree Keys.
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

        // `tenant IN (1, 2) AND region >= "m" AND region < "p"` narrows both prefixes.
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

    #[test]
    fn fieldset_intersect_and_union_merge_large_sets_in_linear_time() {
        let evens: Vec<Interval> = (0..1_024_i64)
            .map(|i| Interval::point(i64_value(i * 2)))
            .collect();
        let odds: Vec<Interval> = (0..1_024_i64)
            .map(|i| Interval::point(i64_value(i * 2 + 1)))
            .collect();
        let multiples_of_six: Vec<Interval> = (0..1_024_i64)
            .map(|i| Interval::point(i64_value(i * 6)))
            .collect();

        let even_set = FieldSet::normalize(evens);
        let odd_set = FieldSet::normalize(odds);
        let six_set = FieldSet::normalize(multiples_of_six);

        assert!(even_set.intersect(&odd_set).intervals.is_empty());

        let overlap = even_set.intersect(&six_set);
        assert_eq!(overlap.intervals.len(), 342);
        assert_eq!(overlap.intervals[0].as_point(), Some(&i64_value(0)));
        assert_eq!(overlap.intervals[341].as_point(), Some(&i64_value(2046)));

        let union = even_set.union(&odd_set);
        assert_eq!(union.intervals.len(), 2_048);
        assert_eq!(union.intervals[0].as_point(), Some(&i64_value(0)));
        assert_eq!(union.intervals[2_047].as_point(), Some(&i64_value(2_047)));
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
            .encode(&PersistentValue::TreeManifest(
                TreeManifest::new(pk(1), pk(1)).expect("valid tree manifest"),
            ))
            .expect("encode");
        (key, value)
    }

    async fn enumerate(
        manifest: &IndexManifest,
        plan: &TreeKeyPlan,
        filter: CompiledFilter,
        budget: u32,
        data: Vec<(Vec<u8>, Vec<u8>)>,
    ) -> TreeKeyEnumeration {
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

    fn tree_values(enumeration: &TreeKeyEnumeration, types: &[DataType]) -> Vec<Vec<Value>> {
        enumeration
            .trees()
            .iter()
            .map(|tree| tree.tree_key().values(types).expect("canonical values"))
            .collect()
    }

    #[tokio::test]
    async fn exact_key_enumeration_uses_point_get_and_batch_get_without_scanning() {
        let manifest = test_manifest(vec![i64_field("tenant")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=5)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();

        // Single exact equality uses `get` and zero `scan`s, collapsing the filter to `None`.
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
            eq_filter,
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

        // Multi-tenant IN uses one `batch_get` and zero `scan`s; absent key 99 is not charged.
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
            in_filter,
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
        let enumeration = enumerate(&i64_manifest, &plan, filter, 10, i64_data).await;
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
        let enumeration = enumerate(&manifest, &plan, filter, 10, data).await;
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
            filter,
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

        // Multi-range deadline check across an empty first range (`a != 10`).
        let (disjoint, disjoint_filter) = plan_for(
            &manifest,
            Some(&compare(0, CompareOp::NotEq, i64_value(10))),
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
            disjoint_filter,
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

        let short = enumerate(&manifest, &plan, filter.clone(), 2, data.clone()).await;
        assert_eq!(short.scanned_tree_keys(), 2);
        assert!(short.scanned_tree_key_budget_exhausted());
        assert_eq!(
            tree_values(&short, &types),
            vec![vec![i64_value(1)], vec![i64_value(2)]]
        );

        let roomy = enumerate(&manifest, &plan, filter.clone(), 10, data.clone()).await;
        assert_eq!(roomy.scanned_tree_keys(), 5);
        assert!(!roomy.scanned_tree_key_budget_exhausted());

        let exact = enumerate(&manifest, &plan, filter, 5, data).await;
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

        let short = enumerate(&manifest, &plan, filter.clone(), 1, data.clone()).await;
        assert_eq!(short.scanned_tree_keys(), 1);
        assert!(short.scanned_tree_key_budget_exhausted());
        assert_eq!(tree_values(&short, &types), vec![vec![i64_value(1)]]);

        let full = enumerate(&manifest, &plan, filter, 10, data).await;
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
        let (plan, filter) = plan_for(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(1), i64_value(2)],
            }),
            1,
        )
        .expect("plan");
        let enumeration = enumerate(&manifest, &plan, filter, 10, data).await;
        assert_eq!(enumeration.scanned_tree_keys(), 3);
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![vec![i64_value(1)], vec![i64_value(2)]]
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
            filter.clone(),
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
            .encode(&PersistentValue::TreeManifest(
                TreeManifest::new(pk(1), pk(1)).expect("valid tree manifest"),
            ))
            .expect("encode");
        let mut txn =
            ReadLogicalTxn::for_index(MockReadTxn::new(vec![(bad_key, value)]), &manifest);
        let error = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            filter,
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
            // With NNF + per-tree specialization, EVERY pure Tree Key predicate
            // (including arbitrary cross-field OR and NOT) agrees exactly with
            // the oracle — zero missed matches AND zero false positives.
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
}
