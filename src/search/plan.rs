//! Conservative Tree Key range planning and bounded directory enumeration.
//!
//! Leading point constraints extend byte prefixes; one later interval may
//! narrow a range. Excess range expansion widens conservatively. Typed checks
//! remove false positives from widened plans and later field constraints.
//! Enumeration follows canonical key order and charges every decoded Tree Key
//! before materialization, bounding query memory and read-ahead.

use std::cmp::Ordering;
use std::ops::Bound;

use crate::api::{
    CompareOp, DataType, Error, ErrorKind, FieldId, LogicalIndexId, MAX_STRING_BYTES, Predicate,
    Result, Value, typed_order,
};
use crate::storage::backend::{ReadOps, ScanLimits};
use crate::storage::keys::{self, KeyRange, LogicalKey, TreeKey};
use crate::storage::values::{IndexManifest, PersistentValue, TreeManifest};
use crate::storage::{LogicalRange, LogicalScanCursor, ReadLogicalTxn};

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

/// The result of bounded directory enumeration.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TreeKeyEnumeration {
    trees: Vec<EnumeratedTree>,
    scanned_tree_keys: u32,
    scanned_tree_key_budget_exhausted: bool,
}

impl TreeKeyEnumeration {
    /// Returns the materialized trees in canonical Tree Key order.
    #[must_use]
    pub(crate) fn trees(&self) -> &[EnumeratedTree] {
        &self.trees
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

/// One conservative, ordered, disjoint Tree Manifest directory range plan.
#[derive(Clone, Debug)]
pub(crate) struct TreeKeyPlan {
    ranges: Vec<KeyRange>,
    checks: Vec<FieldCheck>,
    types: Box<[DataType]>,
}

impl TreeKeyPlan {
    /// Returns the ordered disjoint directory ranges to page.
    #[must_use]
    pub(crate) fn ranges(&self) -> &[KeyRange] {
        &self.ranges
    }

    /// Returns whether the predicate can match no Tree Key at all.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Returns whether `tree_key` lies inside every constrained field's set.
    ///
    /// Malformed or noncanonical encodings fail closed. A plan without ranges
    /// can match no Tree Key at all.
    pub(crate) fn accepts(&self, tree_key: &TreeKey) -> Result<bool> {
        if self.ranges.is_empty() {
            return Ok(false);
        }
        if self.checks.is_empty() {
            return Ok(true);
        }
        let values = tree_key.values(&self.types)?;
        for check in &self.checks {
            let value = values
                .get(check.ordinal)
                .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
            if !check.contains(value) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Plans the Tree Manifest directory ranges implied by a Filter Predicate.
///
/// `range_limit` bounds the disjoint range expansion; wider plans stay
/// conservative. A `None` predicate plans the complete directory. The
/// predicate must reference existing fields with matching typed values;
/// invalid references fail as [`ErrorKind::InvalidArgument`].
pub(crate) fn plan_tree_keys(
    manifest: &IndexManifest,
    predicate: Option<&Predicate>,
    range_limit: u32,
) -> Result<TreeKeyPlan> {
    if range_limit == 0 {
        return Err(Error::invalid_argument());
    }
    let schema = TreeSchema::new(manifest);
    let constraints = match predicate {
        Some(predicate) => derive(predicate, &schema)?,
        None => Constraints::full(schema.types.len()),
    };
    if constraints
        .sets
        .iter()
        .any(|set| set.as_ref().is_some_and(|set| set.intervals.is_empty()))
    {
        return Ok(TreeKeyPlan {
            ranges: Vec::new(),
            checks: Vec::new(),
            types: schema.types.clone(),
        });
    }
    let index = manifest.logical_index_id();

    // Leading exact-point prefixes expanded so far; the current field's typed
    // interval bounds ride on the expansion loop, not the prefix list.
    let mut prefixes: Vec<Vec<Value>> = vec![Vec::new()];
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
    // Adjacent point prefixes (for example `a IN (1, 2)` when no trailing field
    // splits them) become contiguous byte ranges; merging coalesces them into
    // minimal ordered disjoint KV scans without losing any key.
    ranges = merge_ranges(ranges);

    let checks = constraints
        .sets
        .iter()
        .enumerate()
        .filter_map(|(ordinal, set)| {
            set.as_ref().map(|set| FieldCheck {
                ordinal,
                intervals: set.intervals.clone(),
            })
        })
        .collect();
    Ok(TreeKeyPlan {
        ranges,
        checks,
        types: schema.types.clone(),
    })
}

/// Enumerates Tree Manifests under one plan and one global key budget.
///
/// Forwards to [`enumerate_tree_keys_checked`] with a no-op checkpoint until
/// integration wires `runtime::search` directly to the checked entry point.
pub(crate) async fn enumerate_tree_keys<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    plan: &TreeKeyPlan,
    budget: u32,
    page_limits: ScanLimits,
) -> Result<TreeKeyEnumeration> {
    enumerate_tree_keys_checked(txn, manifest, plan, budget, page_limits, &|| Ok(())).await
}

/// Enumerates Tree Manifests under one plan, global key budget, and operation
/// checkpoint.
///
/// Pages advance in canonical key order with an item bound of the remaining
/// key budget and the caller's byte bound, so no page reads beyond the
/// remaining budget. Every decoded directory key counts one against `budget`;
/// keys outside the plan's typed checks are counted but not materialized.
/// Materialization stops as soon as the budget reaches zero, and
/// [`TreeKeyEnumeration::scanned_tree_key_budget_exhausted`] reports whether
/// eligible work remained.
pub(crate) async fn enumerate_tree_keys_checked<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    manifest: &IndexManifest,
    plan: &TreeKeyPlan,
    budget: u32,
    page_limits: ScanLimits,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<TreeKeyEnumeration> {
    let mut trees = Vec::new();
    let mut remaining = budget;
    let mut exhausted = false;
    let mut first_page = true;
    'ranges: for raw in plan.ranges() {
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
            if !first_page {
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
                if plan.accepts(tree_key)? {
                    trees.push(EnumeratedTree::new(tree_key.clone(), *tree_manifest));
                }
            }
            match page.into_next_cursor() {
                Some(next) => cursor = Some(next),
                None => break,
            }
        }
    }
    Ok(TreeKeyEnumeration {
        trees,
        scanned_tree_keys: budget - remaining,
        scanned_tree_key_budget_exhausted: exhausted,
    })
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

    /// Returns the Tree Key ordinal of a schema field, after validating that
    /// the field exists.
    fn ordinal(&self, field: FieldId) -> Result<Option<usize>> {
        self.ordinal_by_schema_pos
            .get(usize::from(field.0))
            .copied()
            .ok_or_else(Error::invalid_argument)
    }
}

/// A conservative per-field constraint map plus soundness tracking.
///
/// `None` means the full domain; `Some` holds a conservative superset of the
/// values that field can take in a matching Tree Key. `exact` records whether
/// the possible Tree Key set equals the per-field product exactly, and
/// `tree_pure` records whether every leaf constrains Tree Key fields, so the
/// predicate's truth is a deterministic function of the Tree Key alone. A
/// negation can only complement when both hold, and even then only when the
/// product constrains at most one field.
struct Constraints {
    sets: Vec<Option<FieldSet>>,
    exact: bool,
    tree_pure: bool,
}

impl Constraints {
    fn full(field_count: usize) -> Self {
        Self {
            sets: vec![None; field_count],
            exact: true,
            tree_pure: true,
        }
    }

    /// The full domain for a leaf that references a non-Tree-Key field.
    fn non_tree(field_count: usize) -> Self {
        Self {
            tree_pure: false,
            ..Self::full(field_count)
        }
    }

    fn wide(field_count: usize) -> Self {
        Self {
            exact: false,
            tree_pure: false,
            ..Self::full(field_count)
        }
    }

    /// No Tree Key can match: every field's set is empty.
    fn impossible(field_count: usize) -> Self {
        Self {
            sets: vec![Some(FieldSet::empty()); field_count],
            exact: true,
            tree_pure: true,
        }
    }

    fn intersect(&mut self, other: &Self) {
        for (left, right) in self.sets.iter_mut().zip(&other.sets) {
            match (left.as_ref(), right.as_ref()) {
                (_, None) => {}
                (None, Some(set)) => *left = Some(set.clone()),
                (Some(left_set), Some(right_set)) => *left = Some(left_set.intersect(right_set)),
            }
        }
    }

    fn union(&mut self, other: &Self) {
        for (left, right) in self.sets.iter_mut().zip(&other.sets) {
            match (left.as_ref(), right.as_ref()) {
                (Some(left_set), Some(right_set)) => *left = Some(left_set.union(right_set)),
                _ => *left = None,
            }
        }
    }

    /// Complements one exact single-field tree-pure product, or widens.
    ///
    /// A per-field complement of a product constraining several fields
    /// excludes keys where only some fields fall outside their sets, so it is
    /// not sound; those negations widen to the full domain and rely on exact
    /// predicate evaluation later.
    fn negated(&self, field_count: usize) -> Self {
        let mut constrained = self
            .sets
            .iter()
            .enumerate()
            .filter_map(|(ordinal, set)| set.as_ref().map(|set| (ordinal, set)));
        match (constrained.next(), constrained.next()) {
            (None, _) => Self::impossible(field_count),
            (Some((ordinal, set)), None) => {
                let mut negated = Constraints::full(field_count);
                negated.sets[ordinal] = Some(set.complement());
                negated
            }
            _ => Self::wide(field_count),
        }
    }
}

/// Derives one sound per-field constraint map from a validated predicate.
fn derive(predicate: &Predicate, schema: &TreeSchema) -> Result<Constraints> {
    let field_count = schema.types.len();
    match predicate {
        Predicate::And(children) => {
            let mut result = Constraints::full(field_count);
            for child in children {
                let child_constraints = derive(child, schema)?;
                result.intersect(&child_constraints);
                result.exact &= child_constraints.exact;
                result.tree_pure &= child_constraints.tree_pure;
            }
            Ok(result)
        }
        Predicate::Or(children) => {
            let mut result = Constraints::impossible(field_count);
            for child in children {
                let child_constraints = derive(child, schema)?;
                result.union(&child_constraints);
                result.tree_pure &= child_constraints.tree_pure;
            }
            result.exact = false;
            Ok(result)
        }
        Predicate::Not(child) => {
            let child_constraints = derive(child, schema)?;
            if child_constraints.exact && child_constraints.tree_pure {
                Ok(child_constraints.negated(field_count))
            } else {
                Ok(Constraints::wide(field_count))
            }
        }
        Predicate::Compare { field, op, value } => {
            if let Some(ordinal) = schema.ordinal(*field)? {
                let ty = schema.types[ordinal];
                check_typed(ty, value)?;
                let mut constraints = Constraints::full(field_count);
                constraints.sets[ordinal] = Some(FieldSet::from_compare(*op, value));
                Ok(constraints)
            } else {
                // Any Tree Key admits a non-tree field assignment that can
                // make the comparison TRUE, so the possible set is the full
                // domain, exactly.
                Ok(Constraints::non_tree(field_count))
            }
        }
        Predicate::In { field, values } => {
            if let Some(ordinal) = schema.ordinal(*field)? {
                let ty = schema.types[ordinal];
                let mut intervals = Vec::with_capacity(values.len());
                for value in values {
                    check_typed(ty, value)?;
                    intervals.push(Interval::point(value.clone()));
                }
                let mut constraints = Constraints::full(field_count);
                constraints.sets[ordinal] = Some(FieldSet::normalize(intervals));
                Ok(constraints)
            } else {
                Ok(Constraints::non_tree(field_count))
            }
        }
        Predicate::IsNull(field) => {
            if let Some(ordinal) = schema.ordinal(*field)? {
                let mut constraints = Constraints::full(field_count);
                constraints.sets[ordinal] = Some(FieldSet::empty());
                Ok(constraints)
            } else {
                Ok(Constraints::non_tree(field_count))
            }
        }
        Predicate::IsNotNull(field) => {
            if schema.ordinal(*field)?.is_some() {
                Ok(Constraints::full(field_count))
            } else {
                Ok(Constraints::non_tree(field_count))
            }
        }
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

    fn above_lo(&self, value: &Value) -> bool {
        match &self.lo {
            Bound::Unbounded => true,
            Bound::Included(lo) => bound_order(value, lo) != Ordering::Less,
            Bound::Excluded(lo) => bound_order(value, lo) == Ordering::Greater,
        }
    }

    fn below_hi(&self, value: &Value) -> bool {
        match &self.hi {
            Bound::Unbounded => true,
            Bound::Included(hi) => bound_order(value, hi) != Ordering::Greater,
            Bound::Excluded(hi) => bound_order(value, hi) == Ordering::Less,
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

    fn union(&self, other: &Self) -> Self {
        Self::normalize(
            self.intervals
                .iter()
                .chain(&other.intervals)
                .cloned()
                .collect(),
        )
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

    /// Complements normalized intervals within the non-null domain; null truth is handled separately.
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

/// One constrained Tree Key field's typed membership check.
#[derive(Clone, Debug)]
struct FieldCheck {
    ordinal: usize,
    intervals: Vec<Interval>,
}

impl FieldCheck {
    fn contains(&self, value: &Value) -> bool {
        let index = self
            .intervals
            .partition_point(|interval| !interval.below_hi(value));
        self.intervals
            .get(index)
            .is_some_and(|interval| interval.above_lo(value))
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

fn is_domain_min(value: &Value) -> bool {
    match value {
        Value::Bool(false) | Value::I64(i64::MIN) => true,
        Value::F64(value) => *value == f64::MIN,
        Value::String(value) => value.is_empty(),
        _ => false,
    }
}

fn is_domain_max(value: &Value) -> bool {
    match value {
        Value::Bool(true) | Value::I64(i64::MAX) => true,
        Value::F64(value) => *value == f64::MAX,
        Value::String(value) => {
            value.len() == MAX_STRING_BYTES && value.chars().all(|ch| ch == '\u{10FFFF}')
        }
        _ => false,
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

/// Orders two validated same-domain values.
///
/// Constraint values pass [`check_typed`] against one field type, so
/// cross-domain or non-finite values never reach this helper.
fn bound_order(left: &Value, right: &Value) -> Ordering {
    typed_order(left, right).unwrap_or(Ordering::Equal)
}

/// Rejects predicate values outside a Tree Key field's canonical domain.
fn check_typed(ty: DataType, value: &Value) -> Result<()> {
    let valid = match (ty, value) {
        (DataType::Bool, Value::Bool(_)) | (DataType::I64, Value::I64(_)) => true,
        (DataType::F64, Value::F64(value)) => {
            value.is_finite() && (*value != 0.0 || value.to_bits() == 0.0_f64.to_bits())
        }
        (DataType::String, Value::String(value)) => value.len() <= MAX_STRING_BYTES,
        _ => false,
    };
    if valid {
        Ok(())
    } else {
        Err(Error::invalid_argument())
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use crate::api::{
        CompareOp, DataType, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric, Value,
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
        for pair in plan.ranges().windows(2) {
            assert!(
                pair[0].end() <= pair[1].start(),
                "ranges must be ordered and disjoint"
            );
        }
    }

    // --- Planning ---

    #[test]
    fn no_predicate_and_no_tree_fields_plan_the_complete_directory() {
        let manifest = test_manifest(vec![], vec![]);
        let plan = plan_tree_keys(&manifest, None, 1_024).expect("plan");
        assert_eq!(plan.ranges().len(), 1);
        assert_eq!(plan.ranges()[0], keys::tree_manifest_range(id(1)));
        assert!(!plan.is_empty());
        assert!(
            plan.accepts(&TreeKey::encode(&[], &[]).expect("empty key"))
                .expect("accepts")
        );
    }

    #[test]
    fn equality_derives_one_string_point_prefix() {
        let manifest = test_manifest(vec![string_field("a")], vec![FieldId(0)]);
        let plan = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::Eq, string_value("x"))),
            1_024,
        )
        .expect("plan");
        let expected =
            keys::tree_manifest_prefix_range(id(1), &[DataType::String], &[string_value("x")])
                .expect("prefix range");
        assert_eq!(plan.ranges(), &[expected]);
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
                plan.accepts(&tree_key).expect("accepts"),
                accepted,
                "{value:?}"
            );
        }
    }

    #[test]
    fn in_merges_adjacent_values_and_orders_points() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let plan = plan_tree_keys(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(2), i64_value(1), i64_value(3)],
            }),
            1_024,
        )
        .expect("plan");
        // Adjacent points stay distinct during prefix expansion, then coalesce
        // in `merge_ranges` into one contiguous KV byte range `[1, 4)` when no
        // trailing field splits them.
        let expected = expected_range(
            id(1),
            &[DataType::I64],
            &[],
            Bound::Included(&i64_value(1)),
            Bound::Excluded(&i64_value(4)),
        );
        assert_eq!(plan.ranges(), &[expected]);
        for value in [1, 2, 3] {
            let tree_key =
                TreeKey::encode(&[DataType::I64], &[i64_value(value)]).expect("canonical key");
            assert!(plan.accepts(&tree_key).expect("accepts"));
        }
        let tree_key = TreeKey::encode(&[DataType::I64], &[i64_value(4)]).expect("canonical key");
        assert!(!plan.accepts(&tree_key).expect("accepts"));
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
        let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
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
                plan.accepts(&tree_key).expect("accepts"),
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
        let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
        let expected = expected_range(
            id(1),
            &[DataType::I64, DataType::I64],
            &[],
            Bound::Included(&i64_value(1)),
            Bound::Excluded(&i64_value(10)),
        );
        assert_eq!(plan.ranges(), &[expected]);
        // The b == 7 constraint stays as a typed check on the widened range.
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
                plan.accepts(&tree_key).expect("accepts"),
                accepted,
                "{key:?}"
            );
        }
    }

    #[test]
    fn is_null_on_a_tree_field_plans_nothing() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let plan =
            plan_tree_keys(&manifest, Some(&Predicate::IsNull(FieldId(0))), 1_024).expect("plan");
        assert!(plan.is_empty());
        assert!(plan.ranges().is_empty());
    }

    #[test]
    fn is_not_null_on_a_tree_field_is_unbounded() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let plan = plan_tree_keys(&manifest, Some(&Predicate::IsNotNull(FieldId(0))), 1_024)
            .expect("plan");
        assert_eq!(plan.ranges(), &[keys::tree_manifest_range(id(1))]);
    }

    #[test]
    fn an_empty_in_plans_nothing() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let plan = plan_tree_keys(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![],
            }),
            1_024,
        )
        .expect("plan");
        assert!(plan.is_empty());
    }

    #[test]
    fn a_conjunction_with_a_non_tree_leaf_keeps_the_pure_part() {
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
        let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
        let expected = keys::tree_manifest_prefix_range(id(1), &[DataType::I64], &[i64_value(5)])
            .expect("prefix range");
        assert_eq!(plan.ranges(), &[expected]);
    }

    #[test]
    fn a_disjunction_with_a_non_tree_leaf_widens() {
        let manifest = test_manifest(
            vec![
                i64_field("a"),
                FieldSchema::new("other", DataType::I64)
                    .expect("field")
                    .nullable(),
            ],
            vec![FieldId(0)],
        );
        let predicate = Predicate::Or(vec![
            compare(0, CompareOp::Eq, i64_value(5)),
            Predicate::IsNull(FieldId(1)),
        ]);
        let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
        assert_eq!(plan.ranges(), &[keys::tree_manifest_range(id(1))]);
    }

    #[test]
    fn negation_of_an_impure_conjunction_widens() {
        let manifest = test_manifest(
            vec![
                i64_field("a"),
                FieldSchema::new("other", DataType::I64)
                    .expect("field")
                    .nullable(),
            ],
            vec![FieldId(0)],
        );
        let predicate = Predicate::Not(Box::new(Predicate::And(vec![
            compare(0, CompareOp::Eq, i64_value(5)),
            Predicate::IsNull(FieldId(1)),
        ])));
        let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
        assert_eq!(plan.ranges(), &[keys::tree_manifest_range(id(1))]);
    }

    #[test]
    fn invalid_field_references_and_wrong_types_fail_validation() {
        let manifest = test_manifest(
            vec![i64_field("a"), string_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        assert_eq!(
            plan_tree_keys(
                &manifest,
                Some(&compare(7, CompareOp::Eq, i64_value(1))),
                1_024,
            )
            .expect_err("unknown field")
            .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            plan_tree_keys(
                &manifest,
                Some(&compare(1, CompareOp::Eq, i64_value(1))),
                1_024,
            )
            .expect_err("wrong type")
            .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            plan_tree_keys(&manifest, None, 0)
                .expect_err("zero range limit")
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn extreme_integer_bounds_plan_emptily_or_exactly() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        assert!(
            plan_tree_keys(
                &manifest,
                Some(&compare(0, CompareOp::Gt, i64_value(i64::MAX))),
                1_024,
            )
            .expect("plan")
            .is_empty()
        );
        assert!(
            plan_tree_keys(
                &manifest,
                Some(&compare(0, CompareOp::Lt, i64_value(i64::MIN))),
                1_024,
            )
            .expect("plan")
            .is_empty()
        );
        let plan = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::GreaterOrEqual, i64_value(i64::MAX))),
            1_024,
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
        assert!(plan.accepts(&tree_key).expect("accepts"));
        let tree_key =
            TreeKey::encode(&[DataType::I64], &[i64_value(i64::MAX - 1)]).expect("canonical key");
        assert!(!plan.accepts(&tree_key).expect("accepts"));
    }

    #[test]
    fn boolean_points_cover_both_values_and_merge_to_full() {
        let manifest = test_manifest(
            vec![FieldSchema::new("a", DataType::Bool).expect("field")],
            vec![FieldId(0)],
        );
        let plan = plan_tree_keys(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![Value::Bool(true), Value::Bool(false)],
            }),
            1_024,
        )
        .expect("plan");
        // Adjacent Boolean points coalesce during byte-range merging into one
        // contiguous range covering both values.
        assert_eq!(plan.ranges().len(), 1);
        for value in [false, true] {
            let tree_key =
                TreeKey::encode(&[DataType::Bool], &[Value::Bool(value)]).expect("canonical key");
            assert!(plan.accepts(&tree_key).expect("accepts"));
        }
    }

    #[test]
    fn f64_boundaries_use_the_memcomparable_successor() {
        let manifest = test_manifest(
            vec![FieldSchema::new("a", DataType::F64).expect("field")],
            vec![FieldId(0)],
        );
        let plan = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::Eq, Value::F64(1.0))),
            1_024,
        )
        .expect("plan");
        // The equality point becomes a complete prefix range over the
        // memcomparable encoding of 1.0.
        let expected =
            keys::tree_manifest_prefix_range(id(1), &[DataType::F64], &[Value::F64(1.0)])
                .expect("prefix range");
        assert_eq!(plan.ranges(), &[expected]);
        let tree_key =
            TreeKey::encode(&[DataType::F64], &[Value::F64(1.0)]).expect("canonical key");
        assert!(plan.accepts(&tree_key).expect("accepts"));
        let next = Value::F64(f64::from_bits(1.0_f64.to_bits() + 1));
        let tree_key = TreeKey::encode(&[DataType::F64], &[next]).expect("canonical key");
        assert!(!plan.accepts(&tree_key).expect("accepts"));
    }

    #[test]
    fn string_upper_bounds_exclude_boundary_keys_exactly() {
        let manifest = test_manifest(vec![string_field("a")], vec![FieldId(0)]);
        let plan = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::Lt, string_value("b"))),
            1_024,
        )
        .expect("plan");
        let expected = expected_range(
            id(1),
            &[DataType::String],
            &[],
            Bound::Unbounded,
            Bound::Excluded(&string_value("b")),
        );
        assert_eq!(plan.ranges(), std::slice::from_ref(&expected));
        for value in ["", "a", "a\u{0}", "aa"] {
            let tree_key = TreeKey::encode(&[DataType::String], &[string_value(value)])
                .expect("canonical key");
            assert!(plan.accepts(&tree_key).expect("accepts"), "{value:?}");
            let dir_key = keys::tree_manifest_key(id(1), &tree_key);
            assert!(expected.start() <= dir_key.as_slice() && dir_key.as_slice() < expected.end());
        }
        for value in ["b", "b\u{0}", "c"] {
            let tree_key = TreeKey::encode(&[DataType::String], &[string_value(value)])
                .expect("canonical key");
            assert!(!plan.accepts(&tree_key).expect("accepts"), "{value:?}");
            let dir_key = keys::tree_manifest_key(id(1), &tree_key);
            assert!(dir_key.as_slice() >= expected.end());
        }
    }

    #[test]
    fn max_length_strings_have_no_successor_and_stay_exact_points() {
        let manifest = test_manifest(vec![string_field("a")], vec![FieldId(0)]);
        let long = "x".repeat(MAX_STRING_BYTES);
        let plan = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::Eq, string_value(&long))),
            1_024,
        )
        .expect("plan");
        let tree_key =
            TreeKey::encode(&[DataType::String], &[string_value(&long)]).expect("canonical key");
        assert!(plan.accepts(&tree_key).expect("accepts"));
        let shorter = "x".repeat(MAX_STRING_BYTES - 1);
        let tree_key =
            TreeKey::encode(&[DataType::String], &[string_value(&shorter)]).expect("canonical key");
        assert!(!plan.accepts(&tree_key).expect("accepts"));
    }

    #[test]
    fn equality_on_every_field_plans_one_complete_prefix() {
        let manifest = test_manifest(
            vec![i64_field("a"), i64_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        let predicate = Predicate::And(vec![
            compare(0, CompareOp::Eq, i64_value(1)),
            compare(1, CompareOp::Eq, i64_value(2)),
        ]);
        let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
        let expected = keys::tree_manifest_prefix_range(
            id(1),
            &[DataType::I64, DataType::I64],
            &[i64_value(1), i64_value(2)],
        )
        .expect("prefix range");
        assert_eq!(plan.ranges(), &[expected]);
        for (key, accepted) in [([1, 2], true), ([1, 3], false), ([2, 2], false)] {
            let values = key.map(i64_value).to_vec();
            let tree_key =
                TreeKey::encode(&[DataType::I64, DataType::I64], &values).expect("canonical key");
            assert_eq!(
                plan.accepts(&tree_key).expect("accepts"),
                accepted,
                "{key:?}"
            );
        }
    }

    #[test]
    fn i64_max_and_min_bounds_plan_exact_ranges_and_composite_prefixes() {
        let manifest = test_manifest(
            vec![i64_field("a"), i64_field("b")],
            vec![FieldId(0), FieldId(1)],
        );
        // `a == i64::MAX AND b == 5` expands both leading fields into one exact prefix.
        let predicate = Predicate::And(vec![
            compare(0, CompareOp::Eq, i64_value(i64::MAX)),
            compare(1, CompareOp::Eq, i64_value(5)),
        ]);
        let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
        let expected = keys::tree_manifest_prefix_range(
            id(1),
            &[DataType::I64, DataType::I64],
            &[i64_value(i64::MAX), i64_value(5)],
        )
        .expect("prefix range");
        assert_eq!(plan.ranges(), &[expected]);

        // `a != i64::MAX` drops the empty upper piece `(Excluded(i64::MAX), Unbounded)`.
        let not_max = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::NotEq, i64_value(i64::MAX))),
            1_024,
        )
        .expect("plan");
        assert_eq!(
            not_max.ranges(),
            &[expected_range(
                id(1),
                &[DataType::I64, DataType::I64],
                &[],
                Bound::Unbounded,
                Bound::Excluded(&i64_value(i64::MAX)),
            )]
        );

        // `a != i64::MIN` drops the empty lower piece `(Unbounded, Excluded(i64::MIN))`.
        let not_min = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::NotEq, i64_value(i64::MIN))),
            1_024,
        )
        .expect("plan");
        assert_eq!(
            not_min.ranges(),
            &[expected_range(
                id(1),
                &[DataType::I64, DataType::I64],
                &[],
                Bound::Excluded(&i64_value(i64::MIN)),
                Bound::Unbounded,
            )]
        );
    }

    #[test]
    fn negative_zero_rejected_and_zero_f64_boundaries_plan_correctly() {
        let manifest = test_manifest(
            vec![FieldSchema::new("a", DataType::F64).expect("field")],
            vec![FieldId(0)],
        );
        // Raw noncanonical -0.0 is rejected fail-closed.
        assert_eq!(
            plan_tree_keys(
                &manifest,
                Some(&compare(0, CompareOp::Eq, Value::F64(-0.0))),
                1_024,
            )
            .expect_err("-0.0 compare")
            .kind(),
            ErrorKind::InvalidArgument
        );
        assert_eq!(
            plan_tree_keys(
                &manifest,
                Some(&Predicate::In {
                    field: FieldId(0),
                    values: vec![Value::F64(-0.0)],
                }),
                1_024,
            )
            .expect_err("-0.0 in")
            .kind(),
            ErrorKind::InvalidArgument
        );

        // Extreme f64 open bounds plan emptily.
        assert!(
            plan_tree_keys(
                &manifest,
                Some(&compare(0, CompareOp::Gt, Value::F64(f64::MAX))),
                1_024,
            )
            .expect("plan")
            .is_empty()
        );
        assert!(
            plan_tree_keys(
                &manifest,
                Some(&compare(0, CompareOp::Lt, Value::F64(f64::MIN))),
                1_024,
            )
            .expect("plan")
            .is_empty()
        );

        // Canonical 0.0 and subnormals on either side of zero.
        let neg_sub = Value::F64(-f64::from_bits(1));
        let pos_sub = Value::F64(f64::from_bits(1));
        let lt_zero = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::Lt, Value::F64(0.0))),
            1_024,
        )
        .expect("plan");
        let zero_key = TreeKey::encode(&[DataType::F64], &[Value::F64(0.0)]).expect("zero");
        let neg_key =
            TreeKey::encode(&[DataType::F64], std::slice::from_ref(&neg_sub)).expect("neg sub");
        let pos_key =
            TreeKey::encode(&[DataType::F64], std::slice::from_ref(&pos_sub)).expect("pos sub");
        assert!(lt_zero.accepts(&neg_key).expect("accepts"));
        assert!(!lt_zero.accepts(&zero_key).expect("accepts"));
        assert!(!lt_zero.accepts(&pos_key).expect("accepts"));
        // Exclusive upper bound at 0.0 does not include 0.0's directory key.
        let zero_dir = keys::tree_manifest_key(id(1), &zero_key);
        assert!(zero_dir.as_slice() >= lt_zero.ranges()[0].end());

        // Strictly between -subnormal and +0.0 accepts nothing.
        let between = Predicate::And(vec![
            compare(0, CompareOp::Gt, neg_sub),
            compare(0, CompareOp::Lt, Value::F64(0.0)),
        ]);
        let between_plan = plan_tree_keys(&manifest, Some(&between), 1_024).expect("plan");
        assert!(!between_plan.accepts(&neg_key).expect("accepts"));
        assert!(!between_plan.accepts(&zero_key).expect("accepts"));
        assert!(!between_plan.accepts(&pos_key).expect("accepts"));

        // Strictly between adjacent positive ULPs drops via empty byte range (`start >= end`).
        let adjacent_ulps = Predicate::And(vec![
            compare(0, CompareOp::Gt, Value::F64(1.0)),
            compare(0, CompareOp::Lt, Value::F64(1.0_f64.next_up())),
        ]);
        let adjacent_plan = plan_tree_keys(&manifest, Some(&adjacent_ulps), 1_024).expect("plan");
        assert!(adjacent_plan.is_empty());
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
            // Discrete gap: `1 < a < 2` drops because `start == end`.
            Predicate::And(vec![
                compare(0, CompareOp::Gt, i64_value(1)),
                compare(0, CompareOp::Lt, i64_value(2)),
            ]),
            // Complement of all Boolean values drops because `start == end`.
            Predicate::Not(Box::new(Predicate::In {
                field: FieldId(1),
                values: vec![Value::Bool(false), Value::Bool(true)],
            })),
            // Empty constraint on a trailing field short-circuits to an empty plan.
            Predicate::IsNull(FieldId(1)),
        ] {
            let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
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

        // `tenant IN (1, 2) AND region == "us"` expands to two exact point prefixes.
        let eq_pred = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(2), i64_value(1)],
            },
            compare(1, CompareOp::Eq, string_value("us")),
        ]);
        let eq_plan = plan_tree_keys(&manifest, Some(&eq_pred), 1_024).expect("plan");
        let expected_1 =
            keys::tree_manifest_prefix_range(id(1), &types, &[i64_value(1), string_value("us")])
                .expect("prefix 1");
        let expected_2 =
            keys::tree_manifest_prefix_range(id(1), &types, &[i64_value(2), string_value("us")])
                .expect("prefix 2");
        assert_eq!(eq_plan.ranges(), &[expected_1, expected_2]);

        // `tenant IN (1, 2) AND region >= "m" AND region < "p"` narrows both prefixes.
        let range_pred = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(1), i64_value(2)],
            },
            compare(1, CompareOp::GreaterOrEqual, string_value("m")),
            compare(1, CompareOp::Lt, string_value("p")),
        ]);
        let range_plan = plan_tree_keys(&manifest, Some(&range_pred), 1_024).expect("plan");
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
    fn fieldset_intersect_merges_large_sets_in_linear_time() {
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
        // Multiples of 6 in 0..=2046 are 0, 6, ..., 2046 (342 values).
        assert_eq!(overlap.intervals.len(), 342);
        assert_eq!(overlap.intervals[0].as_point(), Some(&i64_value(0)));
        assert_eq!(overlap.intervals[341].as_point(), Some(&i64_value(2046)));
    }

    #[tokio::test]
    async fn exclusive_bounds_do_not_scan_boundary_trees() {
        // I64 exclusive upper and lower bounds.
        let i64_manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let i64_types = [DataType::I64];
        let i64_data: Vec<(Vec<u8>, Vec<u8>)> = (1..=5)
            .map(|value| directory_item(&i64_manifest, &i64_types, &[i64_value(value)]))
            .collect();
        let plan = plan_tree_keys(
            &i64_manifest,
            Some(&Predicate::And(vec![
                compare(0, CompareOp::Gt, i64_value(1)),
                compare(0, CompareOp::Lt, i64_value(4)),
            ])),
            1_024,
        )
        .expect("plan");
        let enumeration = enumerate(&i64_manifest, &plan, 10, i64_data).await;
        // Boundary trees 1 and 4 are excluded at the KV scan level and never decoded.
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert_eq!(
            tree_values(&enumeration, &i64_types),
            vec![vec![i64_value(2)], vec![i64_value(3)]]
        );

        // String exclusive bounds with NUL extensions and trailing Tree Key field.
        let composite_manifest = test_manifest(
            vec![string_field("s"), i64_field("n")],
            vec![FieldId(0), FieldId(1)],
        );
        let composite_types = [DataType::String, DataType::I64];
        let composite_data = vec![
            directory_item(
                &composite_manifest,
                &composite_types,
                &[string_value("a"), i64_value(1)],
            ),
            directory_item(
                &composite_manifest,
                &composite_types,
                &[string_value("a\0"), i64_value(1)],
            ),
            directory_item(
                &composite_manifest,
                &composite_types,
                &[string_value("ab"), i64_value(2)],
            ),
            directory_item(
                &composite_manifest,
                &composite_types,
                &[string_value("b"), i64_value(0)],
            ),
            directory_item(
                &composite_manifest,
                &composite_types,
                &[string_value("b\0"), i64_value(0)],
            ),
        ];
        let str_plan = plan_tree_keys(
            &composite_manifest,
            Some(&Predicate::And(vec![
                compare(0, CompareOp::Gt, string_value("a")),
                compare(0, CompareOp::Lt, string_value("b")),
            ])),
            1_024,
        )
        .expect("plan");
        let str_enum = enumerate(&composite_manifest, &str_plan, 10, composite_data).await;
        assert_eq!(str_enum.scanned_tree_keys(), 2);
        assert_eq!(
            tree_values(&str_enum, &composite_types),
            vec![
                vec![string_value("a\0"), i64_value(1)],
                vec![string_value("ab"), i64_value(2)],
            ]
        );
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
        let plan = plan_tree_keys(&manifest, Some(&predicate), 1_024).expect("plan");
        let enumeration = enumerate(&manifest, &plan, 10, data).await;
        // Only the two exact (tenant, region) trees are scanned.
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![
                vec![i64_value(1), string_value("us")],
                vec![i64_value(2), string_value("us")],
            ]
        );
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
        let plan = plan_tree_keys(&manifest, None, 1_024).expect("plan");
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data.clone()), &manifest);
        let calls = AtomicUsize::new(0);
        let error = enumerate_tree_keys_checked(
            &mut txn,
            &manifest,
            &plan,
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

        // Multi-range deadline check across an empty first range.
        let disjoint = plan_tree_keys(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(10), i64_value(20)],
            }),
            1_024,
        )
        .expect("plan");
        assert_eq!(disjoint.ranges().len(), 2);
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let error = enumerate_tree_keys_checked(
            &mut txn,
            &manifest,
            &disjoint,
            10,
            ScanLimits {
                item_limit: 1_024,
                byte_limit: 1 << 20,
            },
            &|| Err(Error::new(ErrorKind::DeadlineExceeded)),
        )
        .await
        .expect_err("deadline exceeded before second range");
        assert_eq!(error.kind(), ErrorKind::DeadlineExceeded);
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
        budget: u32,
        data: Vec<(Vec<u8>, Vec<u8>)>,
    ) -> TreeKeyEnumeration {
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), manifest);
        enumerate_tree_keys(
            &mut txn,
            manifest,
            plan,
            budget,
            ScanLimits {
                item_limit: 1_024,
                byte_limit: 1 << 20,
            },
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
    async fn enumeration_counts_decoded_keys_against_one_global_budget() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=5)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        let plan = plan_tree_keys(&manifest, None, 1_024).expect("plan");

        let short = enumerate(&manifest, &plan, 2, data.clone()).await;
        assert_eq!(short.scanned_tree_keys(), 2);
        assert!(short.scanned_tree_key_budget_exhausted());
        assert_eq!(
            tree_values(&short, &types),
            vec![vec![i64_value(1)], vec![i64_value(2)]]
        );
        for tree in short.trees() {
            assert_eq!(tree.manifest().root(), pk(1));
            assert_eq!(tree.manifest().partition_key_high_water(), pk(1));
        }

        let roomy = enumerate(&manifest, &plan, 10, data.clone()).await;
        assert_eq!(roomy.scanned_tree_keys(), 5);
        assert!(!roomy.scanned_tree_key_budget_exhausted());
        assert_eq!(
            tree_values(&roomy, &types),
            (1..=5)
                .map(|value| vec![i64_value(value)])
                .collect::<Vec<_>>()
        );

        let exact = enumerate(&manifest, &plan, 5, data).await;
        assert_eq!(exact.scanned_tree_keys(), 5);
        assert!(!exact.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn enumeration_exact_string_prefix_excludes_extended_values() {
        let manifest = test_manifest(vec![string_field("a")], vec![FieldId(0)]);
        let types = [DataType::String];
        let data = vec![
            directory_item(&manifest, &types, &[string_value("a")]),
            directory_item(&manifest, &types, &[string_value("a\u{0}")]),
            directory_item(&manifest, &types, &[string_value("ab")]),
        ];
        let plan = plan_tree_keys(
            &manifest,
            Some(&compare(0, CompareOp::Eq, string_value("a"))),
            1_024,
        )
        .expect("plan");
        let enumeration = enumerate(&manifest, &plan, 10, data).await;
        // Complete String framing excludes both the NUL-extended value and
        // "ab" from the byte prefix range; neither consumes scan budget.
        assert_eq!(enumeration.scanned_tree_keys(), 1);
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![vec![string_value("a")]]
        );
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn enumeration_orders_multiple_ranges_and_shares_the_budget() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=4)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        let plan = plan_tree_keys(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(3), i64_value(1)],
            }),
            1_024,
        )
        .expect("plan");
        assert_eq!(plan.ranges().len(), 2);
        // Exhausting the budget at the end of the first range must still
        // report truncation when another range remains.
        let short = enumerate(&manifest, &plan, 1, data.clone()).await;
        assert_eq!(short.scanned_tree_keys(), 1);
        assert!(short.scanned_tree_key_budget_exhausted());
        assert_eq!(tree_values(&short, &types), vec![vec![i64_value(1)]]);

        let enumeration = enumerate(&manifest, &plan, 10, data).await;
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![vec![i64_value(1)], vec![i64_value(3)]]
        );
        assert_eq!(enumeration.scanned_tree_keys(), 2);
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn widened_plans_still_filter_and_stay_bounded() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=3)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        let plan = plan_tree_keys(
            &manifest,
            Some(&Predicate::In {
                field: FieldId(0),
                values: vec![i64_value(1), i64_value(2)],
            }),
            1,
        )
        .expect("plan");
        let enumeration = enumerate(&manifest, &plan, 10, data).await;
        assert_eq!(enumeration.scanned_tree_keys(), 3);
        assert_eq!(
            tree_values(&enumeration, &types),
            vec![vec![i64_value(1)], vec![i64_value(2)]]
        );
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn enumeration_pages_forward_with_one_item_pages() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let data: Vec<(Vec<u8>, Vec<u8>)> = (1..=3)
            .map(|value| directory_item(&manifest, &types, &[i64_value(value)]))
            .collect();
        let plan = plan_tree_keys(&manifest, None, 1_024).expect("plan");
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(data), &manifest);
        let enumeration = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            10,
            ScanLimits {
                item_limit: 1,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect("enumerate");
        assert_eq!(
            tree_values(&enumeration, &types),
            (1..=3)
                .map(|value| vec![i64_value(value)])
                .collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn an_empty_directory_enumerates_nothing() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let plan = plan_tree_keys(&manifest, None, 1_024).expect("plan");
        let enumeration = enumerate(&manifest, &plan, 10, Vec::new()).await;
        assert_eq!(enumeration.scanned_tree_keys(), 0);
        assert!(enumeration.trees().is_empty());
        assert!(!enumeration.scanned_tree_key_budget_exhausted());
    }

    #[tokio::test]
    async fn enumeration_fails_closed_on_a_wrong_value_kind() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let types = [DataType::I64];
        let (key, _) = directory_item(&manifest, &types, &[i64_value(1)]);
        let garbage = vec![0x00, 0x00];
        let plan = plan_tree_keys(&manifest, None, 1_024).expect("plan");
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(vec![(key, garbage)]), &manifest);
        let error = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            10,
            ScanLimits {
                item_limit: 1_024,
                byte_limit: 1 << 20,
            },
        )
        .await
        .expect_err("garbage value");
        assert_eq!(error.kind(), ErrorKind::Corruption);
    }

    #[tokio::test]
    async fn enumeration_fails_closed_on_a_malformed_directory_key() {
        let manifest = test_manifest(vec![i64_field("a")], vec![FieldId(0)]);
        let plan = plan_tree_keys(&manifest, None, 1_024).expect("plan");
        // The bare directory prefix is not a canonical Tree Key for an I64
        // schema: the decoder must reject it rather than skip it.
        let key = keys::tree_manifest_range(id(1)).start().to_vec();
        let value = ValueCodec::for_index(&manifest)
            .encode(&PersistentValue::TreeManifest(
                TreeManifest::new(pk(1), pk(1)).expect("valid tree manifest"),
            ))
            .expect("encode");
        let mut txn = ReadLogicalTxn::for_index(MockReadTxn::new(vec![(key, value)]), &manifest);
        let error = enumerate_tree_keys(
            &mut txn,
            &manifest,
            &plan,
            10,
            ScanLimits {
                item_limit: 1_024,
                byte_limit: 1 << 20,
            },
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

    /// Conjunctive tree-pure predicates derive exact single-field products.
    fn conjunctive() -> impl Strategy<Value = Predicate> {
        let leaf = prop_oneof![
            atom(),
            atom().prop_map(|child| Predicate::Not(Box::new(child))),
        ];
        prop_oneof![
            leaf.clone(),
            prop::collection::vec(leaf, 0..=3).prop_map(Predicate::And),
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
        fn plans_are_ordered_disjoint_and_never_miss_a_match(
            predicate in pure_predicate(),
            key in tree_key_values(),
        ) {
            let manifest = property_manifest();
            let plan = plan_tree_keys(&manifest, Some(&predicate), 8).expect("plan");
            assert_ordered_and_disjoint(&plan);
            let tree_key = TreeKey::encode(&property_types(), &key).expect("canonical key");
            if oracle(&predicate, &key) {
                prop_assert!(plan.accepts(&tree_key).expect("accepts"));
                // Enumeration only scans the planned ranges, so every matching
                // Tree Key must byte-order inside at least one of them.
                let directory_key = keys::tree_manifest_key(manifest.logical_index_id(), &tree_key);
                let covered = plan.ranges().iter().any(|range| {
                    range.start() <= directory_key.as_slice()
                        && directory_key.as_slice() < range.end()
                });
                prop_assert!(covered, "matching key outside every planned range");
            }
        }

        #[test]
        fn conjunctive_plans_agree_exactly_with_the_oracle(
            predicate in conjunctive(),
            key in tree_key_values(),
        ) {
            let manifest = property_manifest();
            let plan = plan_tree_keys(&manifest, Some(&predicate), 8).expect("plan");
            let tree_key = TreeKey::encode(&property_types(), &key).expect("canonical key");
            prop_assert_eq!(plan.accepts(&tree_key).expect("accepts"), oracle(&predicate, &key));
        }
    }

    // --- Exhaustive and regression cases ---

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

    fn format_key(key: &[Value]) -> String {
        key.iter().map(format_value).collect::<Vec<_>>().join(", ")
    }

    #[test]
    fn small_domain_plans_never_miss_a_match() {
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

        let mut conjunctive = leaves.clone();
        for left in &leaves {
            for right in &leaves {
                conjunctive.push(Predicate::And(vec![left.clone(), right.clone()]));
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
        for predicate in &conjunctive {
            let plan = plan_tree_keys(&manifest, Some(predicate), 8).expect("plan");
            for (key, tree_key) in &cases {
                let expected = oracle(predicate, key);
                let accepted = plan.accepts(tree_key).expect("accepts");
                assert_eq!(
                    accepted,
                    expected,
                    "inexact conjunctive plan: {} for key [{}]",
                    format_predicate(predicate),
                    format_key(key)
                );
            }
        }
        for predicate in &predicates {
            let plan = plan_tree_keys(&manifest, Some(predicate), 8).expect("plan");
            for (key, tree_key) in &cases {
                let expected = oracle(predicate, key);
                let accepted = plan.accepts(tree_key).expect("accepts");
                assert!(
                    accepted || !expected,
                    "missed a match: {} for key [{}]",
                    format_predicate(predicate),
                    format_key(key)
                );
                if expected {
                    // Enumeration only scans the planned ranges, so every
                    // matching Tree Key must byte-order inside one of them.
                    let directory_key =
                        keys::tree_manifest_key(manifest.logical_index_id(), tree_key);
                    assert!(
                        plan.ranges().iter().any(|range| {
                            range.start() <= directory_key.as_slice()
                                && directory_key.as_slice() < range.end()
                        }),
                        "matching key outside every planned range: {} for key [{}]",
                        format_predicate(predicate),
                        format_key(key)
                    );
                }
            }
        }
    }

    /// The shrunk proptest failures persisted in
    /// `proptest-regressions/search/plan.txt`, written out explicitly so the
    /// scenarios stay readable and do not depend on the opaque seed stream:
    /// connectives nested three levels deep, an empty conjunction, and `In`
    /// points over extreme or ceiling-length values, all beyond the
    /// two-level sweep above.
    #[test]
    fn shrunk_proptest_regressions_hold() {
        let manifest = property_manifest();
        let types = [DataType::I64, DataType::String];
        let ceiling = "x".repeat(1024);

        // Conjunctive cases must agree with the oracle exactly.
        let exact_cases: Vec<(Predicate, Vec<Value>)> = vec![
            // An empty conjunction is a tautology and matches every key.
            (
                Predicate::And(vec![]),
                vec![i64_value(2), string_value("aa")],
            ),
            // Non-adjacent `In` points reaching i64::MAX, whose point
            // interval has no successor and extends to the domain end.
            (
                Predicate::In {
                    field: FieldId(0),
                    values: vec![i64_value(1), i64_value(i64::MAX)],
                },
                vec![i64_value(i64::MIN), string_value("a\u{0}")],
            ),
            // An `In` point at the string length ceiling has no successor
            // and stays an exact point.
            (
                Predicate::In {
                    field: FieldId(1),
                    values: vec![string_value(&ceiling)],
                },
                vec![i64_value(7), string_value("a")],
            ),
            // The complement of a NUL-extended string point.
            (
                Predicate::Not(Box::new(Predicate::In {
                    field: FieldId(1),
                    values: vec![string_value("a\u{0}")],
                })),
                vec![i64_value(i64::MIN), string_value(&ceiling)],
            ),
        ];

        // Non-conjunctive cases may over-accept but must never miss a match.
        let widened_cases: Vec<(Predicate, Vec<Value>)> = vec![
            // The complement of a disjunction over a conjunctive interval.
            (
                Predicate::Not(Box::new(Predicate::Or(vec![Predicate::And(vec![
                    compare(1, CompareOp::Lt, string_value("z")),
                    compare(1, CompareOp::Gt, string_value("aa")),
                ])]))),
                vec![i64_value(-1), string_value("a")],
            ),
            // An intersection whose second conjunct is a nested union of an
            // intersection.
            (
                Predicate::And(vec![
                    Predicate::And(vec![
                        Predicate::Not(Box::new(compare(0, CompareOp::LessOrEqual, i64_value(0)))),
                        Predicate::Not(Box::new(Predicate::In {
                            field: FieldId(1),
                            values: vec![string_value("a"), string_value("a"), string_value("b")],
                        })),
                        compare(0, CompareOp::Gt, i64_value(2)),
                    ]),
                    Predicate::Or(vec![Predicate::And(vec![Predicate::In {
                        field: FieldId(0),
                        values: vec![i64_value(7), i64_value(i64::MAX)],
                    }])]),
                ]),
                vec![i64_value(i64::MAX), string_value("")],
            ),
        ];

        // Every case plans ordered disjoint ranges; a matching key is
        // accepted and lies inside one of them.
        let check = |predicate: &Predicate, key: &[Value]| {
            let plan = plan_tree_keys(&manifest, Some(predicate), 8).expect("plan");
            assert_ordered_and_disjoint(&plan);
            let tree_key = TreeKey::encode(&types, key).expect("canonical key");
            let expected = oracle(predicate, key);
            let scenario = format!(
                "{} for key [{}]",
                format_predicate(predicate),
                format_key(key)
            );
            if expected {
                let directory_key = keys::tree_manifest_key(manifest.logical_index_id(), &tree_key);
                assert!(
                    plan.ranges().iter().any(|range| {
                        range.start() <= directory_key.as_slice()
                            && directory_key.as_slice() < range.end()
                    }),
                    "matching key outside every planned range: {scenario}"
                );
            }
            (
                plan.accepts(&tree_key).expect("accepts"),
                expected,
                scenario,
            )
        };

        for (predicate, key) in &exact_cases {
            let (accepted, expected, scenario) = check(predicate, key);
            assert_eq!(accepted, expected, "inexact conjunctive plan: {scenario}");
        }
        for (predicate, key) in &widened_cases {
            let (accepted, expected, scenario) = check(predicate, key);
            assert!(accepted || !expected, "missed a match: {scenario}");
        }
    }
}
