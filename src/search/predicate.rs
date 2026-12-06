//! Schema-compiled exact Filter Predicate evaluation in Negation Normal Form.
//!
//! Public [`Predicate`] trees are validated and normalized in a single pass
//! against an [`IndexManifest`] into SQL three-valued Negation Normal Form
//! (NNF), constant-folded into [`CompiledFilter`], decomposed at top-level
//! `And` into pure-Tree-Key, mixed, and pure-leaf conjuncts, and equipped with
//! precomputed multi-probe Bloom coordinates.
//!
//! Because validation rejects `Value::Null` inside comparisons and `IN` lists,
//! pushing `Not` down via De Morgan's laws, operator inversion, and
//! `NOT(IN(nonempty)) = NotIn` / `NOT(IN([])) = TRUE` preserves exact SQL
//! three-valued truth tables (`TRUE`, `FALSE`, `UNKNOWN`) for every record.
//!
//! Enumerated trees reuse pure-leaf conjuncts without cloning via
//! `TreePredicates::Shared`, and only genuinely mixed expressions specialize
//! per tree (sharing immutable `Arc` subtrees and `CompiledIn` sets).

use std::cmp::Ordering;
use std::fmt;
use std::num::NonZeroU8;
use std::sync::Arc;

use crate::api::{
    CompareOp, DataType, Error, ErrorKind, FieldSchema, MAX_FIELDS, MAX_STRING_BYTES, Predicate,
    Result, Value,
};
use crate::search::cache::{LeafColumn, LeafColumns};
use crate::storage::keys::TreeKey;
#[cfg(test)]
use crate::storage::values::canonical_f64;
use crate::storage::values::{
    BloomParameters, FieldExtrema, FieldSynopsis, IndexManifest, PartitionSynopsis, TypedScalarRef,
    append_bloom_probes,
};

/// One precomputed Bloom probe coordinate `(byte_idx, bit_mask)`.
pub(crate) type BloomProbe = (u16, u8);

/// A conservative pruning decision for one leaf partition.
#[expect(
    clippy::enum_variant_names,
    reason = "NoMatch, MayMatch, and AllMatch are the documented domain terms"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SynopsisClassification {
    /// No current entry can make the predicate TRUE.
    NoMatch,
    /// Some current entry may make the predicate TRUE.
    MayMatch,
    /// Every current entry makes the predicate TRUE.
    AllMatch,
}

/// Bound synopsis lookup slot resolved once at compile time for an atomic term.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SynopsisSlot {
    /// 0-based index into `PartitionSynopsis::fields()`.
    Slot(u8),
    /// Field carries no persisted synopsis (`SynopsisConfig::None` or an
    /// unspecialized Tree Key field). Tracks nullability for SQL 3VL soundness.
    Unindexed { nullable: bool },
}

/// One canonical non-NULL scalar literal bound to its field's static type.
///
/// `F64` values are guaranteed finite with `-0.0` canonicalized to `+0.0`.
/// `String` values use `Arc<str>` so planning and mixed-tree specialization
/// share literals without copying bytes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TypedLiteral {
    Bool(bool),
    I64(i64),
    F64(f64),
    String(Arc<str>),
}

impl TypedLiteral {
    /// Materializes an owned canonical literal from a validated [`TypedScalarRef`].
    fn from_scalar(scalar: TypedScalarRef<'_>) -> Self {
        match scalar {
            TypedScalarRef::Bool(v) => Self::Bool(v),
            TypedScalarRef::I64(v) => Self::I64(v),
            TypedScalarRef::F64(v) => Self::F64(v),
            TypedScalarRef::Str(v) => Self::String(Arc::from(v)),
        }
    }

    /// Borrows this literal as a canonical [`TypedScalarRef`].
    pub(crate) fn as_scalar_ref(&self) -> TypedScalarRef<'_> {
        match self {
            Self::Bool(v) => TypedScalarRef::Bool(*v),
            Self::I64(v) => TypedScalarRef::I64(*v),
            Self::F64(v) => TypedScalarRef::F64(*v),
            Self::String(v) => TypedScalarRef::Str(v),
        }
    }

    /// Orders two canonical literals from the same scalar domain.
    pub(crate) fn cmp_same_domain(&self, other: &Self) -> Option<Ordering> {
        self.as_scalar_ref().cmp_same_domain(other.as_scalar_ref())
    }

    /// Returns whether this literal is the minimum canonical scalar of its domain.
    pub(crate) fn is_domain_min(&self) -> bool {
        match self {
            Self::Bool(false) | Self::I64(i64::MIN) => true,
            Self::F64(v) => *v == f64::MIN,
            Self::String(v) => v.is_empty(),
            _ => false,
        }
    }

    /// Returns whether this literal is the maximum canonical scalar of its domain.
    pub(crate) fn is_domain_max(&self) -> bool {
        match self {
            Self::Bool(true) | Self::I64(i64::MAX) => true,
            Self::F64(v) => *v == f64::MAX,
            Self::String(v) => v.len() == MAX_STRING_BYTES && v.chars().all(|c| c == '\u{10FFFF}'),
            _ => false,
        }
    }

    /// Evaluates `column[start..start+len] <op> self` over non-null active rows
    /// after [`CompiledPredicate::validate_leaf_columns`].
    #[inline]
    fn eval_non_null_mask(
        &self,
        column: &LeafColumn,
        start: usize,
        len: usize,
        op: CompareOp,
        non_null: u64,
    ) -> u64 {
        match (column, self) {
            (LeafColumn::Bool { values, .. }, Self::Bool(r)) => {
                eval_cmp_slice_mask(&values[start..start + len], *r, op) & non_null
            }
            (LeafColumn::I64 { values, .. }, Self::I64(r)) => {
                eval_cmp_slice_mask(&values[start..start + len], *r, op) & non_null
            }
            (LeafColumn::F64 { values, .. }, Self::F64(r)) => {
                // Both column values and compiled literals are canonical finite f64 (+0.0).
                eval_cmp_slice_mask(&values[start..start + len], *r, op) & non_null
            }
            (LeafColumn::String { bytes, offsets, .. }, Self::String(r)) => {
                let target = r.as_bytes();
                eval_active_bits(non_null, |i| {
                    apply_op(col_str(bytes, offsets, start + i).cmp(target), op)
                })
            }
            _ => unreachable!("validate_leaf_columns guarantees matching column types"),
        }
    }

    /// Precomputes multi-probe Bloom coordinates for this literal when configured.
    fn compute_bloom_probes(
        &self,
        parameters: Option<BloomParameters>,
    ) -> Option<Arc<[BloomProbe]>> {
        let params = parameters?;
        let mut probes = Vec::with_capacity(usize::from(params.hash_count()));
        append_bloom_probes(self.as_scalar_ref(), params, &mut probes);
        Some(Arc::from(probes))
    }
}

/// Sorted, deduplicated non-empty typed scalar values for `IN` / `NOT IN`.
///
/// Storing monomorphic slices removes `Value` enum tag overhead (32B -> 8B for
/// `I64`/`F64`) and eliminates per-probe type/finiteness checks in binary search.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TypedSet {
    Bool(Box<[bool]>),
    I64(Box<[i64]>),
    F64(Box<[f64]>),
    String(Box<[Arc<str>]>),
}

impl TypedSet {
    /// Returns the number of distinct values in this non-empty set.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Bool(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::String(v) => v.len(),
        }
    }

    /// Returns the static scalar domain of this set.
    const fn data_type(&self) -> DataType {
        match self {
            Self::Bool(_) => DataType::Bool,
            Self::I64(_) => DataType::I64,
            Self::F64(_) => DataType::F64,
            Self::String(_) => DataType::String,
        }
    }

    /// Returns the smallest canonical literal in this non-empty set.
    pub(crate) fn first(&self) -> TypedLiteral {
        self.get(0)
    }

    /// Returns the largest canonical literal in this non-empty set.
    pub(crate) fn last(&self) -> TypedLiteral {
        self.get(self.len() - 1)
    }

    /// Returns the canonical literal at index `idx`.
    pub(crate) fn get(&self, idx: usize) -> TypedLiteral {
        match self {
            Self::Bool(v) => TypedLiteral::Bool(v[idx]),
            Self::I64(v) => TypedLiteral::I64(v[idx]),
            Self::F64(v) => TypedLiteral::F64(v[idx]),
            Self::String(v) => TypedLiteral::String(Arc::clone(&v[idx])),
        }
    }

    /// Visits every canonical element in ascending sorted order without cloning.
    pub(crate) fn try_for_each_scalar(
        &self,
        mut f: impl FnMut(TypedScalarRef<'_>) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Bool(s) => s.iter().try_for_each(|&v| f(TypedScalarRef::Bool(v))),
            Self::I64(s) => s.iter().try_for_each(|&v| f(TypedScalarRef::I64(v))),
            Self::F64(s) => s.iter().try_for_each(|&v| f(TypedScalarRef::F64(v))),
            Self::String(s) => s.iter().try_for_each(|v| f(TypedScalarRef::Str(v))),
        }
    }

    /// Evaluates `IN` / `NOT IN` over non-null active rows after
    /// [`CompiledPredicate::validate_leaf_columns`].
    #[inline]
    fn eval_non_null_mask(
        &self,
        column: &LeafColumn,
        start: usize,
        negated: bool,
        non_null: u64,
    ) -> u64 {
        let present = match (self, column) {
            (Self::Bool(set), LeafColumn::Bool { values, .. }) => {
                eval_active_bits(non_null, |i| set.contains(&values[start + i]))
            }
            (Self::I64(set), LeafColumn::I64 { values, .. }) => {
                eval_active_bits(non_null, |i| set.binary_search(&values[start + i]).is_ok())
            }
            (Self::F64(set), LeafColumn::F64 { values, .. }) => eval_active_bits(non_null, |i| {
                let val = values[start + i];
                set.binary_search_by(|cand| cand.total_cmp(&val)).is_ok()
            }),
            (Self::String(set), LeafColumn::String { bytes, offsets, .. }) => {
                eval_active_bits(non_null, |i| {
                    let s = col_str(bytes, offsets, start + i);
                    set.binary_search_by(|cand| cand.as_bytes().cmp(s)).is_ok()
                })
            }
            _ => unreachable!("validate_leaf_columns guarantees matching column types"),
        };
        if negated {
            non_null & !present
        } else {
            present
        }
    }

    /// Tests whether a canonical [`TypedScalarRef`] belongs to this sorted set.
    fn contains_scalar(&self, target: TypedScalarRef<'_>) -> Result<bool> {
        match (self, target) {
            (Self::Bool(s), TypedScalarRef::Bool(v)) => Ok(s.contains(&v)),
            (Self::I64(s), TypedScalarRef::I64(v)) => Ok(s.binary_search(&v).is_ok()),
            (Self::F64(s), TypedScalarRef::F64(v)) => {
                Ok(s.binary_search_by(|cand| cand.total_cmp(&v)).is_ok())
            }
            (Self::String(s), TypedScalarRef::Str(v)) => Ok(s
                .binary_search_by(|cand| cand.as_bytes().cmp(v.as_bytes()))
                .is_ok()),
            _ => Err(corrupt()),
        }
    }

    /// Computes `(start, end, is_singleton_certain)` of set elements falling
    /// within the typed extrema of `synopsis`, or `None` when empty.
    fn range_for_synopsis(&self, synopsis: &FieldSynopsis) -> Result<Option<(usize, usize, bool)>> {
        match (self, synopsis.extrema()) {
            (_, FieldExtrema::Empty) => Ok(None),
            (Self::Bool(s), FieldExtrema::Bool(lo, hi)) => {
                Ok(Some(bounds_range(s, lo, hi, Ord::cmp, lo == hi)))
            }
            (Self::I64(s), FieldExtrema::I64(lo, hi)) => {
                Ok(Some(bounds_range(s, lo, hi, Ord::cmp, lo == hi)))
            }
            (Self::F64(s), FieldExtrema::F64(lo, hi)) if lo.is_finite() && hi.is_finite() => {
                Ok(Some(bounds_range(
                    s,
                    lo,
                    hi,
                    f64::total_cmp,
                    lo.total_cmp(hi) == Ordering::Equal,
                )))
            }
            (Self::String(s), FieldExtrema::String(lo, hi)) => {
                let (lo_b, hi_b) = (lo.as_bytes(), hi.as_bytes());
                Ok(Some(bounds_range(
                    s,
                    lo_b,
                    hi_b,
                    |cand, bound| cand.as_bytes().cmp(bound),
                    lo_b == hi_b,
                )))
            }
            _ => Err(corrupt()),
        }
    }

    /// Precomputes flat multi-probe Bloom coordinates aligned with this set.
    fn compute_bloom_probes(
        &self,
        parameters: Option<BloomParameters>,
    ) -> Option<(Box<[BloomProbe]>, u8)> {
        let params = parameters?;
        let hash_count = params.hash_count();
        let mut probes = Vec::with_capacity(self.len() * usize::from(hash_count));
        let _ = self.try_for_each_scalar(|scalar| {
            append_bloom_probes(scalar, params, &mut probes);
            Ok(())
        });
        Some((probes.into_boxed_slice(), hash_count))
    }
}

fn bounds_range<T, K: ?Sized>(
    set: &[T],
    min: &K,
    max: &K,
    cmp: impl Fn(&T, &K) -> Ordering,
    min_eq_max: bool,
) -> (usize, usize, bool) {
    if cmp(&set[0], max) == Ordering::Greater || cmp(&set[set.len() - 1], min) == Ordering::Less {
        return (0, 0, false);
    }
    let start = set.partition_point(|cand| cmp(cand, min) == Ordering::Less);
    let end = start + set[start..].partition_point(|cand| cmp(cand, max) != Ordering::Greater);
    let certain = start < end && min_eq_max && cmp(&set[start], min) == Ordering::Equal;
    (start, end, certain)
}

/// A schema-validated, NNF-normalized, constant-folded Filter Predicate.
#[derive(Clone)]
pub(crate) enum CompiledFilter {
    /// No valid record can satisfy the predicate (allows 0 KV reads).
    Unsatisfiable,
    /// Every valid record satisfies the predicate (requires no synopsis or entry checks).
    MatchAll,
    /// A residual NNF predicate decomposed at top-level `And` for zero-clone
    /// tree specialization, synopsis pruning, and exact Leaf Entry evaluation.
    Expr(CompiledPredicate),
}

impl fmt::Debug for CompiledFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Filter literals stay redacted in diagnostic output.
        match self {
            Self::Unsatisfiable => formatter.write_str("CompiledFilter::Unsatisfiable"),
            Self::MatchAll => formatter.write_str("CompiledFilter::MatchAll"),
            Self::Expr(_) => formatter.write_str("CompiledFilter::Expr([REDACTED])"),
        }
    }
}

/// Validates structure, bounds, field bindings, `IN`-list size, and non-NULL
/// typed literals for `predicate` against `fields` without mutating or
/// allocating AST nodes.
///
/// Shares the exact same traversal and validation rules as
/// [`CompiledFilter::compile`].
pub(crate) fn validate_predicate(predicate: &Predicate, fields: &[FieldSchema]) -> Result<()> {
    let mut nodes = 0_usize;
    let _ = visit_predicate(predicate, false, 1, &mut nodes, fields, None)?;
    Ok(())
}

impl CompiledFilter {
    /// Validates, NNF-normalizes, constant-folds, splits top-level `And`
    /// conjuncts, and precomputes Bloom probes in a single pass against `manifest`.
    pub(crate) fn compile(predicate: Predicate, manifest: &IndexManifest) -> Result<Self> {
        let meta = CompileMeta {
            bloom_params: manifest.bloom_parameters(),
            synopsis_ordinals: manifest.synopsis_ordinals(),
            leaf_ordinals: manifest.leaf_field_ordinals(),
        };
        let mut nodes = 0_usize;
        match visit_predicate(
            &predicate,
            false,
            1,
            &mut nodes,
            manifest.config().fields(),
            Some(&meta),
        )? {
            NnfNode::Const(false) => Ok(Self::Unsatisfiable),
            NnfNode::Const(true) => Ok(Self::MatchAll),
            NnfNode::Expr(expression) => Ok(Self::Expr(CompiledPredicate::from_expression(
                expression, manifest,
            ))),
        }
    }

    /// Returns whether this filter references any Tree Key field.
    #[must_use]
    pub(crate) const fn references_tree_key(&self) -> bool {
        match self {
            Self::Unsatisfiable | Self::MatchAll => false,
            Self::Expr(predicate) => predicate.references_tree_key(),
        }
    }

    /// Returns whether this filter contains any mixed Tree-Key + non-Tree-Key
    /// conjunct requiring per-tree AST specialization.
    #[must_use]
    pub(crate) const fn has_mixed_tree_leaf(&self) -> bool {
        match self {
            Self::Unsatisfiable | Self::MatchAll => false,
            Self::Expr(predicate) => predicate.mixed.is_some(),
        }
    }

    /// Returns whether any referenced leaf field has a synopsis enabled
    /// (`MinMax` or `MinMaxBloom`, i.e., not `SynopsisConfig::None`).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn uses_synopsis(&self) -> bool {
        match self {
            Self::Unsatisfiable | Self::MatchAll => false,
            Self::Expr(predicate) => predicate.uses_synopsis(),
        }
    }

    /// Extracts the shared pure-leaf predicate when no mixed conjuncts exist,
    /// without cloning any AST nodes.
    pub(crate) fn into_shared_leaf_predicate(self) -> Option<CompiledPredicate> {
        match self {
            Self::Unsatisfiable | Self::MatchAll => None,
            Self::Expr(mut predicate) => {
                debug_assert!(predicate.mixed.is_none());
                let leaf = predicate.leaf_only.take()?;
                Some(predicate.with_leaf_only(Some(leaf)))
            }
        }
    }

    /// Returns whether some record in a tree with canonical `tree_values` could
    /// evaluate this filter to SQL `TRUE`, without allocating a specialized AST.
    pub(crate) fn can_match_tree_scalars(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[TypedScalarRef<'_>],
    ) -> Result<bool> {
        match self {
            Self::Unsatisfiable => Ok(false),
            Self::MatchAll => Ok(true),
            Self::Expr(predicate) => predicate.can_match_tree(ordinals, tree_values),
        }
    }

    /// Returns whether a canonical `TreeKey` satisfies the pure Tree Key
    /// conjuncts (for non-mixed filters during range enumeration, borrowing
    /// unescaped UTF-8 bytes directly without `Vec<Value>` or `String` allocations).
    pub(crate) fn matches_tree_key(
        &self,
        tree_key: &TreeKey,
        tree_key_types: &[DataType],
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
    ) -> Result<bool> {
        match self {
            Self::Unsatisfiable => Ok(false),
            Self::MatchAll => Ok(true),
            Self::Expr(predicate) if !predicate.references_tree_key() => Ok(true),
            Self::Expr(predicate) => tree_key.with_decoded(tree_key_types, |scalars| {
                predicate.can_match_tree(ordinals, scalars)
            }),
        }
    }

    /// Specializes this filter for one concrete enumerated `tree_key` by
    /// substituting every Tree Key field with its constant non-NULL value.
    ///
    /// Returns `Unsatisfiable` if no record in `tree_key` can match, `MatchAll`
    /// if every record in `tree_key` provably matches (eliminating all leaf
    /// `Synopsis` reads), or `Expr(residual)` with Tree Key terms folded out.
    pub(crate) fn specialize_for_tree(
        &self,
        tree_key: &TreeKey,
        tree_key_types: &[DataType],
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
    ) -> Result<Self> {
        match self {
            Self::Unsatisfiable => Ok(Self::Unsatisfiable),
            Self::MatchAll => Ok(Self::MatchAll),
            Self::Expr(predicate) if !predicate.references_tree_key() => {
                Ok(Self::Expr(predicate.clone()))
            }
            Self::Expr(predicate) => tree_key.with_decoded(tree_key_types, |tree_values| {
                if let Some(tree) = &predicate.tree_only
                    && !tree.can_match_tree(ordinals, tree_values)?
                {
                    return Ok(Self::Unsatisfiable);
                }
                let specialized_mixed = match &predicate.mixed {
                    None => None,
                    Some(mixed) => match mixed.specialize_tree_values(ordinals, tree_values)? {
                        NnfNode::Const(false) => return Ok(Self::Unsatisfiable),
                        NnfNode::Const(true) => None,
                        NnfNode::Expr(expr) => Some(expr),
                    },
                };
                let leaf_only = match (specialized_mixed, &predicate.leaf_only) {
                    (None, None) => return Ok(Self::MatchAll),
                    (None, Some(leaf)) => Some(Arc::clone(leaf)),
                    (Some(expr), None) => Some(Arc::new(expr)),
                    (Some(expr), Some(leaf)) => {
                        let mut combined = Vec::with_capacity(2);
                        push_junction_child(&mut combined, true, expr);
                        push_junction_child(&mut combined, true, (**leaf).clone());
                        Some(Arc::new(CompiledExpression::And(Arc::from(combined))))
                    }
                };
                Ok(Self::Expr(predicate.with_leaf_only(leaf_only)))
            }),
        }
    }
}

/// A schema-bound residual NNF Filter Predicate ready for Tree Key planning,
/// synopsis pruning, and exact Leaf Entry evaluation.
///
/// Top-level `And` conjuncts are partitioned into `tree_only`, `mixed`, and
/// `leaf_only` `Arc` subtrees so multi-tree fan-out shares `leaf_only` with
/// zero AST cloning, and every atomic node carries its resolved [`SynopsisSlot`].
#[derive(Clone, PartialEq)]
pub(crate) struct CompiledPredicate {
    tree_only: Option<Arc<CompiledExpression>>,
    mixed: Option<Arc<CompiledExpression>>,
    leaf_only: Option<Arc<CompiledExpression>>,
    #[cfg(test)]
    field_count: usize,
    leaf_field_count: usize,
    synopsis_field_count: usize,
    uses_synopsis: bool,
}

impl CompiledPredicate {
    /// Partitions a compiled NNF root expression at top-level `And` into pure
    /// Tree Key, mixed Tree Key + leaf, and pure leaf conjuncts.
    fn from_expression(expression: CompiledExpression, manifest: &IndexManifest) -> Self {
        let mut tree_key_mask = 0_u16;
        for field_id in manifest.config().tree_key_fields() {
            let bit = usize::from(field_id.0);
            if bit < MAX_FIELDS {
                tree_key_mask |= 1_u16 << bit;
            }
        }

        let (tree_only, mixed, leaf_only) = if tree_key_mask == 0 {
            (None, None, Some(Arc::new(expression)))
        } else {
            let (mut tree, mut mix, mut leaf) = (Vec::new(), Vec::new(), Vec::new());
            let mut push = |conjunct: CompiledExpression| {
                let mask = conjunct.field_mask();
                match ((mask & tree_key_mask) != 0, (mask & !tree_key_mask) != 0) {
                    (true, false) => tree.push(conjunct),
                    (true, true) => mix.push(conjunct),
                    (false, _) => leaf.push(conjunct),
                }
            };
            match expression {
                CompiledExpression::And(children) => {
                    for child in children.iter().cloned() {
                        push(child);
                    }
                }
                single => push(single),
            }
            (
                wrap_conjuncts(tree),
                wrap_conjuncts(mix),
                wrap_conjuncts(leaf),
            )
        };

        let uses_synopsis = [tree_only.as_deref(), mixed.as_deref(), leaf_only.as_deref()]
            .into_iter()
            .flatten()
            .any(CompiledExpression::uses_synopsis);

        Self {
            tree_only,
            mixed,
            leaf_only,
            #[cfg(test)]
            field_count: manifest.config().fields().len(),
            leaf_field_count: manifest.leaf_field_schemas().len(),
            synopsis_field_count: manifest.synopsis_field_indices().len(),
            uses_synopsis,
        }
    }

    fn with_leaf_only(&self, leaf_only: Option<Arc<CompiledExpression>>) -> Self {
        let uses_synopsis = leaf_only
            .as_deref()
            .is_some_and(CompiledExpression::uses_synopsis);
        Self {
            tree_only: None,
            mixed: None,
            leaf_only,
            #[cfg(test)]
            field_count: self.field_count,
            leaf_field_count: self.leaf_field_count,
            synopsis_field_count: self.synopsis_field_count,
            uses_synopsis,
        }
    }

    /// Returns whether this predicate still references any Tree Key field.
    #[must_use]
    pub(crate) const fn references_tree_key(&self) -> bool {
        self.tree_only.is_some() || self.mixed.is_some()
    }

    /// Returns whether any referenced leaf field has a synopsis enabled
    /// (`MinMax` or `MinMaxBloom`, i.e., not `SynopsisConfig::None`).
    #[must_use]
    pub(crate) const fn uses_synopsis(&self) -> bool {
        self.uses_synopsis
    }

    /// Returns the pure-Tree-Key and mixed subtrees relevant to Tree Key planning.
    #[must_use]
    pub(crate) fn tree_plan_expressions(
        &self,
    ) -> (Option<&CompiledExpression>, Option<&CompiledExpression>) {
        (self.tree_only.as_deref(), self.mixed.as_deref())
    }

    /// Validates once per leaf that `columns` matches the specialized leaf
    /// schema count and every referenced column's static scalar type.
    ///
    /// Calling this upfront before [`Self::eval_chunk_mask`] guarantees that
    /// `And`/`Or` chunk short-circuiting never hides fail-closed `Corruption`.
    pub(crate) fn validate_leaf_columns(&self, columns: &LeafColumns) -> Result<()> {
        if columns.len() != self.leaf_field_count
            || self.tree_only.is_some()
            || self.mixed.is_some()
        {
            return Err(corrupt());
        }
        if let Some(leaf) = &self.leaf_only {
            leaf.validate_leaf_columns(columns)?;
        }
        Ok(())
    }

    /// Evaluates up to 64 contiguous rows `[start..start + len]` (`len <= 64`)
    /// into a single `u64` bitmask where bit `i` is `1` iff row `start + i`
    /// evaluates to SQL `TRUE`.
    ///
    /// Callers must validate `columns` once per leaf with
    /// [`Self::validate_leaf_columns`] and ensure `len <= 64` and `start + len`
    /// is within the leaf's row count. Because `CompiledExpression` is in NNF
    /// (no `Not` nodes) and SQL `WHERE` maps `{False, Unknown} -> 0, {True} -> 1`,
    /// `AND` is bitwise `&` and `OR` is bitwise `|`.
    #[inline]
    #[must_use]
    pub(crate) fn eval_chunk_mask(&self, columns: &LeafColumns, start: usize, len: usize) -> u64 {
        debug_assert!(len <= 64);
        if len == 0 {
            return 0;
        }
        let active = u64::MAX >> (64 - len);
        let Some(leaf) = &self.leaf_only else {
            return active;
        };
        leaf.eval_chunk_mask(columns, start, len, active)
    }

    /// Evaluates whether row `row` of compact columnar non-Tree-Key fields
    /// satisfies this specialized residual leaf predicate.
    ///
    /// SQL `FALSE` and `UNKNOWN` both reject a record. A column count mismatch,
    /// column type mismatch, or unspecialized Tree Key reference fails closed
    /// as `Corruption`.
    #[cfg(test)]
    #[inline]
    pub(crate) fn matches_leaf_row(&self, columns: &LeafColumns, row: usize) -> Result<bool> {
        self.validate_leaf_columns(columns)?;
        Ok(self.eval_chunk_mask(columns, row, 1) != 0)
    }

    /// Classifies a leaf using its exact count and decoded conservative synopsis.
    pub(crate) fn classify(
        &self,
        synopsis: &PartitionSynopsis,
        entry_count: u32,
    ) -> Result<SynopsisClassification> {
        let fields = synopsis.fields();
        if fields.len() != self.synopsis_field_count {
            return Err(corrupt());
        }
        if entry_count == 0 {
            return Ok(SynopsisClassification::NoMatch);
        }
        if fields
            .iter()
            .any(|field| !field.has_null() && !field.has_non_null())
        {
            return Err(corrupt());
        }
        if !self.uses_synopsis() {
            return Ok(SynopsisClassification::MayMatch);
        }

        let mut possible = TruthSet::TRUE;
        for expr in self.conjuncts() {
            possible = possible.and(expr.possible_truths(fields)?);
            if !possible.contains(TruthValue::True) {
                return Ok(SynopsisClassification::NoMatch);
            }
        }
        Ok(if possible == TruthSet::TRUE {
            SynopsisClassification::AllMatch
        } else {
            SynopsisClassification::MayMatch
        })
    }

    fn can_match_tree(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[TypedScalarRef<'_>],
    ) -> Result<bool> {
        for expr in [self.tree_only.as_deref(), self.mixed.as_deref()]
            .into_iter()
            .flatten()
        {
            if !expr.can_match_tree(ordinals, tree_values)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn conjuncts(&self) -> impl Iterator<Item = &CompiledExpression> {
        [
            self.tree_only.as_deref(),
            self.mixed.as_deref(),
            self.leaf_only.as_deref(),
        ]
        .into_iter()
        .flatten()
    }
}

fn might_contain_probes(probes: &[BloomProbe], bloom_bytes: Option<&[u8]>) -> Result<bool> {
    let bytes = bloom_bytes.ok_or_else(corrupt)?;
    for &(byte_idx, mask) in probes {
        let byte = bytes.get(usize::from(byte_idx)).ok_or_else(corrupt)?;
        if *byte & mask == 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The bounded NNF expression AST after single-pass validation, De Morgan
/// push-down, constant folding, monomorphic literal binding, and Bloom probe
/// precomputation.
///
/// There is intentionally no `Not` variant: negation has been pushed completely
/// into atomic predicates under exact SQL three-valued logic.
#[derive(Clone, PartialEq)]
pub(crate) enum CompiledExpression {
    /// Non-empty conjunction (at least two children after flattening).
    And(Arc<[Self]>),
    /// Non-empty disjunction (at least two children after flattening).
    Or(Arc<[Self]>),
    /// Atomic comparison against a canonical typed non-NULL literal.
    Compare {
        field: usize,
        leaf_col: Option<NonZeroU8>,
        slot: SynopsisSlot,
        op: CompareOp,
        value: TypedLiteral,
        bloom_probes: Option<Arc<[BloomProbe]>>,
    },
    /// Non-empty membership test (`field IN (values)` or `field NOT IN (values)`).
    In {
        field: usize,
        leaf_col: Option<NonZeroU8>,
        slot: SynopsisSlot,
        values: Arc<CompiledIn>,
        negated: bool,
    },
    /// `field IS NULL` or `field IS NOT NULL` (only emitted for nullable non-Tree-Key fields).
    NullCheck {
        field: usize,
        leaf_col: Option<NonZeroU8>,
        slot: SynopsisSlot,
        is_null: bool,
    },
}

/// Intermediate result during NNF compilation and Tree Key specialization.
enum NnfNode {
    Const(bool),
    Expr(CompiledExpression),
}

struct CompileMeta<'a> {
    bloom_params: &'a [Option<BloomParameters>],
    synopsis_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    leaf_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
}

impl CompileMeta<'_> {
    fn synopsis_slot(&self, field: usize, nullable: bool) -> SynopsisSlot {
        match self.synopsis_ordinals.get(field).copied().flatten() {
            Some(ordinal) => SynopsisSlot::Slot(ordinal.get() - 1),
            None => SynopsisSlot::Unindexed { nullable },
        }
    }

    fn leaf_col(&self, field: usize) -> Option<NonZeroU8> {
        self.leaf_ordinals.get(field).copied().flatten()
    }
}

/// Validates a public [`Predicate`] against `fields`, and when `meta` is
/// `Some`, lowers it into constant-folded SQL-3VL NNF in the same pass.
///
/// Keeping validation and compilation on this single traversal ensures
/// [`Predicate::validate`] and [`CompiledFilter::compile`] enforce identical
/// node-count, depth, field-binding, `IN`-list, and scalar-value rules.
fn visit_predicate(
    predicate: &Predicate,
    negated: bool,
    depth: usize,
    nodes: &mut usize,
    fields: &[FieldSchema],
    meta: Option<&CompileMeta<'_>>,
) -> Result<NnfNode> {
    *nodes = nodes.checked_add(1).ok_or_else(Error::invalid_argument)?;
    if depth > Predicate::MAX_DEPTH || *nodes > Predicate::MAX_NODES {
        return Err(Error::invalid_argument());
    }
    match predicate {
        Predicate::Not(child) => visit_predicate(child, !negated, depth + 1, nodes, fields, meta),
        Predicate::And(children) => {
            visit_junction(children, !negated, negated, depth + 1, nodes, fields, meta)
        }
        Predicate::Or(children) => {
            visit_junction(children, negated, negated, depth + 1, nodes, fields, meta)
        }
        Predicate::IsNull(field) => visit_null_check(usize::from(field.0), !negated, fields, meta),
        Predicate::IsNotNull(field) => {
            visit_null_check(usize::from(field.0), negated, fields, meta)
        }
        Predicate::Compare { field, op, value } => {
            let idx = usize::from(field.0);
            let schema = fields.get(idx).ok_or_else(Error::invalid_argument)?;
            let scalar = TypedScalarRef::from_value(schema.data_type(), value)?;
            let Some(meta) = meta else {
                return Ok(NnfNode::Const(true));
            };
            let literal = TypedLiteral::from_scalar(scalar);
            let op = if negated { invert_op(*op) } else { *op };
            if !schema.is_nullable()
                && let Some(constant) = fold_non_null_compare(op, &literal)
            {
                return Ok(NnfNode::Const(constant));
            }
            Ok(NnfNode::Expr(compile_compare_node(
                idx,
                meta.leaf_col(idx),
                meta.synopsis_slot(idx, schema.is_nullable()),
                op,
                literal,
                meta.bloom_params[idx],
            )))
        }
        Predicate::In { field, values } => {
            let idx = usize::from(field.0);
            let schema = fields.get(idx).ok_or_else(Error::invalid_argument)?;
            if values.len() > Predicate::MAX_IN_VALUES {
                return Err(Error::invalid_argument());
            }
            if values.is_empty() {
                // SQL: `x IN ()` is FALSE even when `x` is NULL, so `NOT(x IN ())` is TRUE.
                return Ok(NnfNode::Const(negated));
            }
            let Some(meta) = meta else {
                for value in values {
                    let _ = TypedScalarRef::from_value(schema.data_type(), value)?;
                }
                return Ok(NnfNode::Const(true));
            };
            compile_in(idx, schema, values, negated, meta)
        }
    }
}

fn compile_compare_node(
    field: usize,
    leaf_col: Option<NonZeroU8>,
    slot: SynopsisSlot,
    op: CompareOp,
    value: TypedLiteral,
    bloom_params: Option<BloomParameters>,
) -> CompiledExpression {
    let bloom_probes = matches!(op, CompareOp::Eq | CompareOp::NotEq)
        .then(|| value.compute_bloom_probes(bloom_params))
        .flatten();
    CompiledExpression::Compare {
        field,
        leaf_col,
        slot,
        op,
        value,
        bloom_probes,
    }
}

fn compile_in(
    idx: usize,
    schema: &FieldSchema,
    values: &[Value],
    negated: bool,
    meta: &CompileMeta<'_>,
) -> Result<NnfNode> {
    let leaf_col = meta.leaf_col(idx);
    let slot = meta.synopsis_slot(idx, schema.is_nullable());
    let bloom_params = meta.bloom_params[idx];

    let single_or_set: Result<(Option<TypedLiteral>, Option<TypedSet>)> = match schema.data_type() {
        DataType::Bool => {
            let (mut has_false, mut has_true) = (false, false);
            for value in values {
                match TypedScalarRef::from_value(DataType::Bool, value)? {
                    TypedScalarRef::Bool(false) => has_false = true,
                    TypedScalarRef::Bool(true) => has_true = true,
                    _ => return Err(Error::invalid_argument()),
                }
            }
            if has_false && has_true {
                if !schema.is_nullable() {
                    return Ok(NnfNode::Const(!negated));
                }
                Ok((None, Some(TypedSet::Bool(Box::from([false, true])))))
            } else {
                Ok((Some(TypedLiteral::Bool(has_true)), None))
            }
        }
        DataType::I64 => {
            let sorted = collect_sorted_unique(
                values,
                |v| match TypedScalarRef::from_value(DataType::I64, v)? {
                    TypedScalarRef::I64(x) => Ok(x),
                    _ => Err(Error::invalid_argument()),
                },
                Ord::cmp,
            )?;
            Ok(match sorted.as_slice() {
                [only] => (Some(TypedLiteral::I64(*only)), None),
                _ => (None, Some(TypedSet::I64(sorted.into_boxed_slice()))),
            })
        }
        DataType::F64 => {
            let sorted = collect_sorted_unique(
                values,
                |v| match TypedScalarRef::from_value(DataType::F64, v)? {
                    TypedScalarRef::F64(x) => Ok(x),
                    _ => Err(Error::invalid_argument()),
                },
                f64::total_cmp,
            )?;
            Ok(match sorted.as_slice() {
                [only] => (Some(TypedLiteral::F64(*only)), None),
                _ => (None, Some(TypedSet::F64(sorted.into_boxed_slice()))),
            })
        }
        DataType::String => {
            let sorted = collect_sorted_unique(
                values,
                |v| match TypedScalarRef::from_value(DataType::String, v)? {
                    TypedScalarRef::Str(s) => Ok(s),
                    _ => Err(Error::invalid_argument()),
                },
                |l, r| l.as_bytes().cmp(r.as_bytes()),
            )?;
            Ok(match sorted.as_slice() {
                [only] => (Some(TypedLiteral::String(Arc::from(*only))), None),
                _ => {
                    let boxed: Box<[Arc<str>]> = sorted.into_iter().map(Arc::<str>::from).collect();
                    (None, Some(TypedSet::String(boxed)))
                }
            })
        }
    };

    match single_or_set? {
        (Some(literal), None) => Ok(NnfNode::Expr(compile_compare_node(
            idx,
            leaf_col,
            slot,
            if negated {
                CompareOp::NotEq
            } else {
                CompareOp::Eq
            },
            literal,
            bloom_params,
        ))),
        (None, Some(set)) => {
            let bloom = set.compute_bloom_probes(bloom_params);
            Ok(NnfNode::Expr(CompiledExpression::In {
                field: idx,
                leaf_col,
                slot,
                values: Arc::new(CompiledIn::from_parts(set, bloom)),
                negated,
            }))
        }
        _ => unreachable!("compile_in yields either a singleton literal or a multi-value set"),
    }
}

fn collect_sorted_unique<'a, T>(
    values: &'a [Value],
    mut extract: impl FnMut(&'a Value) -> Result<T>,
    mut cmp: impl FnMut(&T, &T) -> Ordering,
) -> Result<Vec<T>> {
    let mut sorted = Vec::with_capacity(values.len());
    for value in values {
        sorted.push(extract(value)?);
    }
    sorted.sort_unstable_by(&mut cmp);
    sorted.dedup_by(|a, b| cmp(a, b) == Ordering::Equal);
    Ok(sorted)
}

fn visit_junction(
    children: &[Predicate],
    is_and: bool,
    negated: bool,
    depth: usize,
    nodes: &mut usize,
    fields: &[FieldSchema],
    meta: Option<&CompileMeta<'_>>,
) -> Result<NnfNode> {
    if meta.is_none() {
        for child in children {
            let _ = visit_predicate(child, negated, depth, nodes, fields, None)?;
        }
        return Ok(NnfNode::Const(true));
    }
    let absorbing = !is_and;
    let mut flattened = Vec::with_capacity(children.len());
    let mut absorbed = false;
    for child in children {
        // Always compile every sibling so invalid dead branches still fail closed.
        match visit_predicate(child, negated, depth, nodes, fields, meta)? {
            NnfNode::Const(c) if c == absorbing => {
                absorbed = true;
                flattened.clear();
            }
            NnfNode::Const(_) => {}
            NnfNode::Expr(expr) if !absorbed => push_junction_child(&mut flattened, is_and, expr),
            NnfNode::Expr(_) => {}
        }
    }
    if absorbed {
        Ok(NnfNode::Const(absorbing))
    } else {
        Ok(finalize_junction(is_and, flattened))
    }
}

fn push_junction_child(out: &mut Vec<CompiledExpression>, is_and: bool, expr: CompiledExpression) {
    match (is_and, expr) {
        (true, CompiledExpression::And(nested)) | (false, CompiledExpression::Or(nested)) => {
            out.extend(nested.iter().cloned());
        }
        (_, other) => out.push(other),
    }
}

fn finalize_junction(is_and: bool, mut children: Vec<CompiledExpression>) -> NnfNode {
    match children.len() {
        0 => NnfNode::Const(is_and),
        1 => match children.pop() {
            Some(single) => NnfNode::Expr(single),
            None => NnfNode::Const(is_and),
        },
        _ if is_and => NnfNode::Expr(CompiledExpression::And(Arc::from(children))),
        _ => NnfNode::Expr(CompiledExpression::Or(Arc::from(children))),
    }
}

fn wrap_conjuncts(mut items: Vec<CompiledExpression>) -> Option<Arc<CompiledExpression>> {
    match items.len() {
        0 => None,
        1 => items.pop().map(Arc::new),
        _ => Some(Arc::new(CompiledExpression::And(Arc::from(items)))),
    }
}

fn visit_null_check(
    field: usize,
    is_null: bool,
    fields: &[FieldSchema],
    meta: Option<&CompileMeta<'_>>,
) -> Result<NnfNode> {
    let schema = fields.get(field).ok_or_else(Error::invalid_argument)?;
    let Some(meta) = meta else {
        return Ok(NnfNode::Const(true));
    };
    if !schema.is_nullable() {
        return Ok(NnfNode::Const(!is_null));
    }
    Ok(NnfNode::Expr(CompiledExpression::NullCheck {
        field,
        leaf_col: meta.leaf_col(field),
        slot: meta.synopsis_slot(field, true),
        is_null,
    }))
}

const fn invert_op(op: CompareOp) -> CompareOp {
    match op {
        CompareOp::Eq => CompareOp::NotEq,
        CompareOp::NotEq => CompareOp::Eq,
        CompareOp::Lt => CompareOp::GreaterOrEqual,
        CompareOp::LessOrEqual => CompareOp::Gt,
        CompareOp::Gt => CompareOp::LessOrEqual,
        CompareOp::GreaterOrEqual => CompareOp::Lt,
    }
}

/// Folds domain-extreme comparisons on non-nullable fields to exact constants.
///
/// Never called on nullable fields because comparing `NULL` against any literal
/// evaluates to SQL `UNKNOWN`, not `TRUE` or `FALSE`.
fn fold_non_null_compare(op: CompareOp, value: &TypedLiteral) -> Option<bool> {
    if value.is_domain_min() {
        match op {
            CompareOp::Lt => return Some(false),
            CompareOp::GreaterOrEqual => return Some(true),
            _ => {}
        }
    }
    if value.is_domain_max() {
        match op {
            CompareOp::Gt => return Some(false),
            CompareOp::LessOrEqual => return Some(true),
            _ => {}
        }
    }
    None
}

fn tree_ordinal(ordinals: &[Option<NonZeroU8>; MAX_FIELDS], field: usize) -> Option<usize> {
    ordinals
        .get(field)
        .copied()
        .flatten()
        .map(|ord| usize::from(ord.get() - 1))
}

const fn column_data_type(column: &LeafColumn) -> DataType {
    match column {
        LeafColumn::Bool { .. } => DataType::Bool,
        LeafColumn::I64 { .. } => DataType::I64,
        LeafColumn::F64 { .. } => DataType::F64,
        LeafColumn::String { .. } => DataType::String,
    }
}

#[inline]
fn col_str<'a>(bytes: &'a [u8], offsets: &[u32], row: usize) -> &'a [u8] {
    &bytes[offsets[row] as usize..offsets[row + 1] as usize]
}

#[inline]
fn leaf_column(columns: &LeafColumns, leaf_col: Option<NonZeroU8>) -> Result<&LeafColumn> {
    let col_idx = usize::from(leaf_col.ok_or_else(corrupt)?.get() - 1);
    if col_idx >= columns.len() {
        return Err(corrupt());
    }
    Ok(columns.column(col_idx))
}

#[inline]
fn leaf_column_validated(columns: &LeafColumns, leaf_col: Option<NonZeroU8>) -> &LeafColumn {
    let col_idx = usize::from(
        leaf_col
            .expect("validate_leaf_columns guarantees non-Tree-Key leaf column ordinal")
            .get()
            - 1,
    );
    columns.column(col_idx)
}

#[inline]
fn column_null_mask(column: &LeafColumn, start: usize, len: usize) -> u64 {
    match column {
        LeafColumn::Bool { nulls, .. }
        | LeafColumn::I64 { nulls, .. }
        | LeafColumn::F64 { nulls, .. }
        | LeafColumn::String { nulls, .. } => nulls.word_mask(start, len),
    }
}

#[inline]
fn eval_slice_mask<T>(slice: &[T], pred: impl Fn(&T) -> bool) -> u64 {
    let mut mask = 0_u64;
    for (i, val) in slice.iter().enumerate() {
        mask |= u64::from(pred(val)) << i;
    }
    mask
}

#[inline]
fn eval_cmp_slice_mask<T: Copy + PartialOrd>(slice: &[T], target: T, op: CompareOp) -> u64 {
    match op {
        CompareOp::Eq => eval_slice_mask(slice, |&v| v == target),
        CompareOp::NotEq => eval_slice_mask(slice, |&v| v != target),
        CompareOp::Lt => eval_slice_mask(slice, |&v| v < target),
        CompareOp::LessOrEqual => eval_slice_mask(slice, |&v| v <= target),
        CompareOp::Gt => eval_slice_mask(slice, |&v| v > target),
        CompareOp::GreaterOrEqual => eval_slice_mask(slice, |&v| v >= target),
    }
}

#[inline]
fn eval_active_bits(mut remaining: u64, mut pred: impl FnMut(usize) -> bool) -> u64 {
    let mut matched = 0_u64;
    while remaining != 0 {
        let i = remaining.trailing_zeros() as usize;
        remaining &= remaining - 1;
        matched |= u64::from(pred(i)) << i;
    }
    matched
}

fn synopsis_field(fields: &[FieldSynopsis], index: u8) -> Result<&FieldSynopsis> {
    fields.get(usize::from(index)).ok_or_else(corrupt)
}

impl CompiledExpression {
    /// Returns the bitmask of schema field positions referenced by this subtree.
    fn field_mask(&self) -> u16 {
        match self {
            Self::And(children) | Self::Or(children) => children
                .iter()
                .fold(0_u16, |mask, child| mask | child.field_mask()),
            Self::Compare { field, .. }
            | Self::In { field, .. }
            | Self::NullCheck { field, .. } => 1_u16 << (*field as u32),
        }
    }

    /// Returns whether any leaf atom in this subtree binds to a persisted synopsis slot.
    fn uses_synopsis(&self) -> bool {
        match self {
            Self::And(children) | Self::Or(children) => children.iter().any(Self::uses_synopsis),
            Self::Compare { slot, .. } | Self::In { slot, .. } | Self::NullCheck { slot, .. } => {
                matches!(slot, SynopsisSlot::Slot(_))
            }
        }
    }

    /// Validates presence and scalar type of every referenced column in this subtree.
    fn validate_leaf_columns(&self, columns: &LeafColumns) -> Result<()> {
        match self {
            Self::And(children) | Self::Or(children) => children
                .iter()
                .try_for_each(|child| child.validate_leaf_columns(columns)),
            Self::Compare {
                leaf_col, value, ..
            } => (column_data_type(leaf_column(columns, *leaf_col)?)
                == value.as_scalar_ref().data_type())
            .then_some(())
            .ok_or_else(corrupt),
            Self::In {
                leaf_col, values, ..
            } => (column_data_type(leaf_column(columns, *leaf_col)?) == values.values.data_type())
                .then_some(())
                .ok_or_else(corrupt),
            Self::NullCheck { leaf_col, .. } => {
                let _ = leaf_column(columns, *leaf_col)?;
                Ok(())
            }
        }
    }

    fn eval_tree_atom(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[TypedScalarRef<'_>],
    ) -> Result<Option<bool>> {
        match self {
            Self::Compare {
                field, op, value, ..
            } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = *tree_values.get(ordinal).ok_or_else(corrupt)?;
                    let ord = stored
                        .cmp_same_domain(value.as_scalar_ref())
                        .ok_or_else(corrupt)?;
                    Ok(Some(apply_op(ord, *op)))
                }
                None => Ok(None),
            },
            Self::In {
                field,
                values,
                negated,
                ..
            } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = *tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(Some(values.values.contains_scalar(stored)? ^ *negated))
                }
                None => Ok(None),
            },
            // Tree Key fields are non-nullable; `compile_null_check` already folded them away.
            Self::NullCheck { .. } => Ok(None),
            Self::And(_) | Self::Or(_) => Err(corrupt()),
        }
    }

    fn can_match_tree(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[TypedScalarRef<'_>],
    ) -> Result<bool> {
        match self {
            Self::And(children) => {
                for child in children.iter() {
                    if !child.can_match_tree(ordinals, tree_values)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Or(children) => {
                for child in children.iter() {
                    if child.can_match_tree(ordinals, tree_values)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            atom => Ok(atom.eval_tree_atom(ordinals, tree_values)?.unwrap_or(true)),
        }
    }

    fn specialize_tree_values(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[TypedScalarRef<'_>],
    ) -> Result<NnfNode> {
        match self {
            Self::And(children) | Self::Or(children) => {
                let is_and = matches!(self, Self::And(_));
                let absorbing = !is_and;
                let mut residual = Vec::with_capacity(children.len());
                for child in children.iter() {
                    match child.specialize_tree_values(ordinals, tree_values)? {
                        NnfNode::Const(c) if c == absorbing => {
                            return Ok(NnfNode::Const(absorbing));
                        }
                        NnfNode::Const(_) => {}
                        NnfNode::Expr(expr) => push_junction_child(&mut residual, is_and, expr),
                    }
                }
                Ok(finalize_junction(is_and, residual))
            }
            atom => match atom.eval_tree_atom(ordinals, tree_values)? {
                Some(constant) => Ok(NnfNode::Const(constant)),
                None => Ok(NnfNode::Expr(self.clone())),
            },
        }
    }

    /// Evaluates one validated NNF subtree across rows `[start..start + len]`
    /// into a single SQL-TRUE `u64` bitmask constrained to `active`.
    #[inline]
    fn eval_chunk_mask(&self, columns: &LeafColumns, start: usize, len: usize, active: u64) -> u64 {
        match self {
            Self::And(children) => {
                let mut mask = active;
                for child in children.iter() {
                    mask = child.eval_chunk_mask(columns, start, len, mask);
                    if mask == 0 {
                        return 0;
                    }
                }
                mask
            }
            Self::Or(children) => {
                let mut matched = 0_u64;
                let mut remaining = active;
                for child in children.iter() {
                    let hits = child.eval_chunk_mask(columns, start, len, remaining);
                    matched |= hits;
                    remaining &= !hits;
                    if remaining == 0 {
                        return matched;
                    }
                }
                matched
            }
            Self::Compare {
                leaf_col,
                op,
                value,
                ..
            } => {
                let col = leaf_column_validated(columns, *leaf_col);
                let non_null = active & !column_null_mask(col, start, len);
                if non_null == 0 {
                    0
                } else {
                    value.eval_non_null_mask(col, start, len, *op, non_null)
                }
            }
            Self::In {
                leaf_col,
                values,
                negated,
                ..
            } => {
                let col = leaf_column_validated(columns, *leaf_col);
                let non_null = active & !column_null_mask(col, start, len);
                if non_null == 0 {
                    0
                } else {
                    values
                        .values
                        .eval_non_null_mask(col, start, *negated, non_null)
                }
            }
            Self::NullCheck {
                leaf_col, is_null, ..
            } => {
                let nulls = column_null_mask(leaf_column_validated(columns, *leaf_col), start, len);
                active & if *is_null { nulls } else { !nulls }
            }
        }
    }

    /// Evaluates this NNF expression over every truth value allowed by `fields`,
    /// short-circuiting on SQL 3VL absorbing truth sets.
    fn possible_truths(&self, fields: &[FieldSynopsis]) -> Result<TruthSet> {
        match self {
            Self::And(children) => {
                let mut acc = TruthSet::TRUE;
                for child in children.iter() {
                    acc = acc.and(child.possible_truths(fields)?);
                    // In NNF without `Not`, once `TRUE` is impossible (`FALSE`,
                    // `UNKNOWN`, `FALSE|UNKNOWN`, or `EMPTY`), no sibling can
                    // restore `TRUE` or alter any ancestor `NoMatch`/`AllMatch`/`MayMatch`.
                    if !acc.contains(TruthValue::True) {
                        return Ok(acc);
                    }
                }
                Ok(acc)
            }
            Self::Or(children) => {
                let mut acc = TruthSet::FALSE;
                for child in children.iter() {
                    acc = acc.or(child.possible_truths(fields)?);
                    // `TRUE`-only absorbs every non-empty right operand; `EMPTY` absorbs all.
                    // Note: `TruthSet::ALL` is NOT absorbing (`ALL OR TRUE = TRUE`).
                    if acc == TruthSet::TRUE || acc == TruthSet::EMPTY {
                        return Ok(acc);
                    }
                }
                Ok(acc)
            }
            Self::Compare {
                slot,
                op,
                value,
                bloom_probes,
                ..
            } => match *slot {
                SynopsisSlot::Slot(index) => compare_truths(
                    synopsis_field(fields, index)?,
                    *op,
                    value,
                    bloom_probes.as_deref(),
                ),
                SynopsisSlot::Unindexed { nullable } => Ok(unindexed_compare_truths(nullable)),
            },
            Self::In {
                slot,
                values,
                negated,
                ..
            } => match *slot {
                SynopsisSlot::Slot(index) => {
                    in_truths(synopsis_field(fields, index)?, values, *negated)
                }
                SynopsisSlot::Unindexed { nullable } => Ok(unindexed_compare_truths(nullable)),
            },
            Self::NullCheck { slot, is_null, .. } => match *slot {
                SynopsisSlot::Slot(index) => {
                    let field = synopsis_field(fields, index)?;
                    let (has_null, has_non_null) = (field.has_null(), field.has_non_null());
                    Ok(if *is_null {
                        presence_truths(has_null, has_non_null)
                    } else {
                        presence_truths(has_non_null, has_null)
                    })
                }
                SynopsisSlot::Unindexed { .. } => Ok(TruthSet::TRUE_OR_FALSE),
            },
        }
    }
}

const fn unindexed_compare_truths(nullable: bool) -> TruthSet {
    if nullable {
        TruthSet::ALL
    } else {
        TruthSet::TRUE_OR_FALSE
    }
}

/// A non-empty, typed, sorted, deduplicated membership set with optional
/// flat precomputed multi-probe Bloom coordinates (`values.len() * bloom_hash_count`).
#[derive(Clone, PartialEq)]
pub(crate) struct CompiledIn {
    values: TypedSet,
    bloom_probes: Option<Box<[BloomProbe]>>,
    bloom_hash_count: u8,
}

impl CompiledIn {
    fn from_parts(values: TypedSet, bloom: Option<(Box<[BloomProbe]>, u8)>) -> Self {
        let (bloom_probes, bloom_hash_count) = match bloom {
            Some((probes, hash_count)) => (Some(probes), hash_count),
            None => (None, 0),
        };
        Self {
            values,
            bloom_probes,
            bloom_hash_count,
        }
    }

    /// Returns the sorted, deduplicated monomorphic scalar set.
    #[must_use]
    pub(crate) const fn values(&self) -> &TypedSet {
        &self.values
    }
}

/// Computes every comparison truth value still possible under `synopsis`.
/// Precomputed multi-probe Bloom lookups can rule equality out without re-hashing literals.
fn compare_truths(
    synopsis: &FieldSynopsis,
    op: CompareOp,
    value: &TypedLiteral,
    bloom_probes: Option<&[BloomProbe]>,
) -> Result<TruthSet> {
    let base = if synopsis.has_null() {
        TruthSet::UNKNOWN
    } else {
        TruthSet::EMPTY
    };
    let Some((min, max)) = synopsis.extrema().as_scalar_pair() else {
        return Ok(base);
    };
    if let FieldExtrema::F64(lo, hi) = synopsis.extrema()
        && (!lo.is_finite() || !hi.is_finite())
    {
        return Err(corrupt());
    }
    let target = value.as_scalar_ref();
    let minimum_order = min.cmp_same_domain(target).ok_or_else(corrupt)?;
    let maximum_order = max.cmp_same_domain(target).ok_or_else(corrupt)?;

    let (true_possible, false_possible) = match op {
        CompareOp::Eq | CompareOp::NotEq => {
            let in_bounds = minimum_order != Ordering::Greater && maximum_order != Ordering::Less;
            let equality_possible = in_bounds
                && match bloom_probes {
                    Some(probes) => might_contain_probes(probes, synopsis.bloom())?,
                    None => true,
                };
            let equality_certain =
                minimum_order == Ordering::Equal && maximum_order == Ordering::Equal;
            if op == CompareOp::Eq {
                (equality_possible, !equality_certain)
            } else {
                (!equality_certain, equality_possible)
            }
        }
        CompareOp::Lt => (
            minimum_order == Ordering::Less,
            maximum_order != Ordering::Less,
        ),
        CompareOp::LessOrEqual => (
            minimum_order != Ordering::Greater,
            maximum_order == Ordering::Greater,
        ),
        CompareOp::Gt => (
            maximum_order == Ordering::Greater,
            minimum_order != Ordering::Greater,
        ),
        CompareOp::GreaterOrEqual => (
            maximum_order != Ordering::Less,
            minimum_order == Ordering::Less,
        ),
    };
    Ok(base.union(presence_truths(true_possible, false_possible)))
}

/// Bounds non-empty `IN` / `NOT IN` results using null presence, `O(1)`
/// disjoint range rejection, `partition_point` binary search, and precomputed
/// Bloom probes without losing SQL `UNKNOWN`.
fn in_truths(synopsis: &FieldSynopsis, compiled: &CompiledIn, negated: bool) -> Result<TruthSet> {
    let base = if synopsis.has_null() {
        TruthSet::UNKNOWN
    } else {
        TruthSet::EMPTY
    };
    let Some((start, end, in_certain)) = compiled.values.range_for_synopsis(synopsis)? else {
        return Ok(base);
    };

    let in_possible = if start >= end {
        false
    } else if let Some(probes) = compiled.bloom_probes.as_deref() {
        let stride = usize::from(compiled.bloom_hash_count);
        let bloom_bytes = synopsis.bloom();
        let mut hit = false;
        for index in start..end {
            let literal_probes = &probes[index * stride..(index + 1) * stride];
            if might_contain_probes(literal_probes, bloom_bytes)? {
                hit = true;
                break;
            }
        }
        hit
    } else {
        true
    };

    let (true_possible, false_possible) = if negated {
        (!in_certain, in_possible)
    } else {
        (in_possible, !in_certain)
    };
    Ok(base.union(presence_truths(true_possible, false_possible)))
}

const fn presence_truths(true_possible: bool, false_possible: bool) -> TruthSet {
    let mut bits = 0_u8;
    if true_possible {
        bits |= TruthSet::TRUE_BIT;
    }
    if false_possible {
        bits |= TruthSet::FALSE_BIT;
    }
    TruthSet(bits)
}

/// A 3-bit set of SQL truth values possible for entries in one leaf.
///
/// Bit layout: bit 0 = `False` (`0b001`), bit 1 = `True` (`0b010`), bit 2 =
/// `Unknown` (`0b100`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TruthSet(u8);

impl TruthSet {
    const EMPTY: Self = Self(0);

    const FALSE: Self = Self(Self::FALSE_BIT);

    const TRUE: Self = Self(Self::TRUE_BIT);

    const UNKNOWN: Self = Self(Self::UNKNOWN_BIT);

    const TRUE_OR_FALSE: Self = Self(Self::TRUE_BIT | Self::FALSE_BIT);

    const ALL: Self = Self(Self::TRUE_BIT | Self::FALSE_BIT | Self::UNKNOWN_BIT);

    const FALSE_BIT: u8 = 1 << TruthValue::False as u8;

    const TRUE_BIT: u8 = 1 << TruthValue::True as u8;

    const UNKNOWN_BIT: u8 = 1 << TruthValue::Unknown as u8;

    const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    const fn contains(self, truth: TruthValue) -> bool {
        self.0 & (1 << truth as u8) != 0
    }

    /// Branchless 3-bit SQL `AND` over `{x AND y | x in self, y in right}`.
    const fn and(self, right: Self) -> Self {
        let a = self.0;
        let b = right.0;
        if a == 0 || b == 0 {
            return Self::EMPTY;
        }
        // FALSE dominates; TRUE requires both TRUE; UNKNOWN arises iff one side
        // has UNKNOWN and the other has TRUE or UNKNOWN (not only FALSE).
        let has_false = (a | b) & Self::FALSE_BIT;
        let has_true = (a & b) & Self::TRUE_BIT;
        let a_unknown = (a & Self::UNKNOWN_BIT) != 0;
        let b_unknown = (b & Self::UNKNOWN_BIT) != 0;
        let a_not_only_false = (a & (Self::TRUE_BIT | Self::UNKNOWN_BIT)) != 0;
        let b_not_only_false = (b & (Self::TRUE_BIT | Self::UNKNOWN_BIT)) != 0;
        let has_unknown = if (a_unknown && b_not_only_false) || (b_unknown && a_not_only_false) {
            Self::UNKNOWN_BIT
        } else {
            0
        };
        Self(has_false | has_true | has_unknown)
    }

    /// Branchless 3-bit SQL `OR` over `{x OR y | x in self, y in right}`.
    const fn or(self, right: Self) -> Self {
        let a = self.0;
        let b = right.0;
        if a == 0 || b == 0 {
            return Self::EMPTY;
        }
        // TRUE dominates; FALSE requires both FALSE; UNKNOWN arises iff one side
        // has UNKNOWN and the other has FALSE or UNKNOWN (not only TRUE).
        let has_true = (a | b) & Self::TRUE_BIT;
        let has_false = (a & b) & Self::FALSE_BIT;
        let a_unknown = (a & Self::UNKNOWN_BIT) != 0;
        let b_unknown = (b & Self::UNKNOWN_BIT) != 0;
        let a_not_only_true = (a & (Self::FALSE_BIT | Self::UNKNOWN_BIT)) != 0;
        let b_not_only_true = (b & (Self::FALSE_BIT | Self::UNKNOWN_BIT)) != 0;
        let has_unknown = if (a_unknown && b_not_only_true) || (b_unknown && a_not_only_true) {
            Self::UNKNOWN_BIT
        } else {
            0
        };
        Self(has_false | has_true | has_unknown)
    }
}

/// One exact SQL truth value used internally during expression evaluation.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TruthValue {
    False,
    True,
    Unknown,
}

#[cfg(test)]
impl TruthValue {
    const fn from_bool(value: bool) -> Self {
        if value { Self::True } else { Self::False }
    }
}

const fn apply_op(ordering: Ordering, op: CompareOp) -> bool {
    match op {
        CompareOp::Eq => matches!(ordering, Ordering::Equal),
        CompareOp::NotEq => !matches!(ordering, Ordering::Equal),
        CompareOp::Lt => matches!(ordering, Ordering::Less),
        CompareOp::LessOrEqual => !matches!(ordering, Ordering::Greater),
        CompareOp::Gt => matches!(ordering, Ordering::Greater),
        CompareOp::GreaterOrEqual => !matches!(ordering, Ordering::Less),
    }
}

const fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use bytes::Bytes;
    use proptest::prelude::*;

    use crate::api::{
        CompareOp, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
        Predicate, Result, SynopsisConfig, Value,
    };
    use crate::search::cache::{LeafColumns, LeafColumnsBuilder};
    use crate::storage::keys::TreeKey;
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, PartitionSynopsis, PersistentValue, ValueCodec,
    };

    use super::{
        CompiledExpression, CompiledFilter, CompiledPredicate, SynopsisClassification, TruthSet,
        TruthValue, TypedScalarRef, apply_op, canonical_f64, corrupt,
    };

    fn cmp(field: u16, op: CompareOp, value: Value) -> Predicate {
        Predicate::Compare {
            field: FieldId(field),
            op,
            value,
        }
    }

    fn in_list(field: u16, values: Vec<Value>) -> Predicate {
        Predicate::In {
            field: FieldId(field),
            values,
        }
    }

    fn not(predicate: Predicate) -> Predicate {
        Predicate::Not(Box::new(predicate))
    }

    fn stored_scalar_ref(stored: &Value) -> Result<TypedScalarRef<'_>> {
        match stored {
            Value::Bool(v) => Ok(TypedScalarRef::Bool(*v)),
            Value::I64(v) => Ok(TypedScalarRef::I64(*v)),
            Value::F64(v) if v.is_finite() => Ok(TypedScalarRef::F64(canonical_f64(*v))),
            Value::String(v) => Ok(TypedScalarRef::Str(v)),
            _ => Err(corrupt()),
        }
    }

    fn eval_nnf<F>(expr: &CompiledExpression, eval_atom: &F) -> Result<TruthValue>
    where
        F: Fn(&CompiledExpression) -> Result<TruthValue>,
    {
        match expr {
            CompiledExpression::And(children) => {
                let mut result = TruthValue::True;
                for child in children.iter() {
                    match eval_nnf(child, eval_atom)? {
                        TruthValue::False => return Ok(TruthValue::False),
                        TruthValue::Unknown => result = TruthValue::Unknown,
                        TruthValue::True => {}
                    }
                }
                Ok(result)
            }
            CompiledExpression::Or(children) => {
                let mut result = TruthValue::False;
                for child in children.iter() {
                    match eval_nnf(child, eval_atom)? {
                        TruthValue::True => return Ok(TruthValue::True),
                        TruthValue::Unknown => result = TruthValue::Unknown,
                        TruthValue::False => {}
                    }
                }
                Ok(result)
            }
            atom => eval_atom(atom),
        }
    }

    impl CompiledFilter {
        /// Evaluates whether exact stored fields satisfy this filter (test helper
        /// shared with `search::rerank` tests).
        pub(crate) fn matches(&self, fields: &[Value]) -> Result<bool> {
            match self {
                Self::Unsatisfiable => Ok(false),
                Self::MatchAll => Ok(true),
                Self::Expr(predicate) => predicate.matches(fields),
            }
        }

        fn evaluate_truth(&self, fields: &[Value]) -> Result<TruthValue> {
            match self {
                Self::Unsatisfiable => Ok(TruthValue::False),
                Self::MatchAll => Ok(TruthValue::True),
                Self::Expr(predicate) => predicate.evaluate_truth(fields),
            }
        }

        fn classify(
            &self,
            synopsis: &PartitionSynopsis,
            entry_count: u32,
        ) -> Result<SynopsisClassification> {
            match self {
                Self::Unsatisfiable => Ok(SynopsisClassification::NoMatch),
                Self::MatchAll if entry_count == 0 => Ok(SynopsisClassification::NoMatch),
                Self::MatchAll => Ok(SynopsisClassification::AllMatch),
                Self::Expr(predicate) => predicate.classify(synopsis, entry_count),
            }
        }

        fn matches_leaf_row(&self, columns: &LeafColumns, row: usize) -> Result<bool> {
            match self {
                Self::Unsatisfiable => Ok(false),
                Self::MatchAll => Ok(true),
                Self::Expr(predicate) => predicate.matches_leaf_row(columns, row),
            }
        }
    }

    impl CompiledPredicate {
        fn matches(&self, fields: &[Value]) -> Result<bool> {
            Ok(self.evaluate_truth(fields)? == TruthValue::True)
        }

        fn evaluate_truth(&self, fields: &[Value]) -> Result<TruthValue> {
            if fields.len() != self.field_count {
                return Err(corrupt());
            }
            let mut result = TruthValue::True;
            for expr in self.conjuncts() {
                match expr.evaluate_values(fields)? {
                    TruthValue::False => return Ok(TruthValue::False),
                    TruthValue::Unknown => result = TruthValue::Unknown,
                    TruthValue::True => {}
                }
            }
            Ok(result)
        }
    }

    impl CompiledExpression {
        fn evaluate_values(&self, fields: &[Value]) -> Result<TruthValue> {
            eval_nnf(self, &|atom| match atom {
                Self::Compare {
                    field, op, value, ..
                } => {
                    let stored = &fields[*field];
                    if matches!(stored, Value::Null) {
                        return Ok(TruthValue::Unknown);
                    }
                    let ord = stored_scalar_ref(stored)?
                        .cmp_same_domain(value.as_scalar_ref())
                        .ok_or_else(corrupt)?;
                    Ok(TruthValue::from_bool(apply_op(ord, *op)))
                }
                Self::In {
                    field,
                    values,
                    negated,
                    ..
                } => {
                    let stored = &fields[*field];
                    if matches!(stored, Value::Null) {
                        return Ok(TruthValue::Unknown);
                    }
                    let present = values.values.contains_scalar(stored_scalar_ref(stored)?)?;
                    Ok(TruthValue::from_bool(present ^ *negated))
                }
                Self::NullCheck { field, is_null, .. } => Ok(TruthValue::from_bool(
                    matches!(fields[*field], Value::Null) == *is_null,
                )),
                Self::And(_) | Self::Or(_) => Err(corrupt()),
            })
        }
    }

    impl TruthSet {
        const fn insert(&mut self, truth: TruthValue) {
            self.0 |= 1 << truth as u8;
        }
    }

    fn leaf_columns_from_rows(leaf_schemas: &[FieldSchema], rows: &[Vec<Value>]) -> LeafColumns {
        let mut builder = LeafColumnsBuilder::new(leaf_schemas, rows.len());
        for (row_idx, row) in rows.iter().enumerate() {
            for (col_idx, value) in row.iter().enumerate() {
                match value {
                    Value::Null => builder.push_null(col_idx, row_idx),
                    Value::Bool(v) => builder.push_bool(col_idx, *v).unwrap(),
                    Value::I64(v) => builder.push_i64(col_idx, *v).unwrap(),
                    Value::F64(v) => builder.push_f64(col_idx, canonical_f64(*v)).unwrap(),
                    Value::String(s) => builder.push_str_bytes(col_idx, s.as_bytes()).unwrap(),
                }
            }
        }
        builder.finish(rows.len())
    }

    fn leaf_columns_from_row(leaf_schemas: &[FieldSchema], row: &[Value]) -> LeafColumns {
        leaf_columns_from_rows(leaf_schemas, &[row.to_vec()])
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum OracleTruth {
        False,
        True,
        Unknown,
    }

    #[test]
    fn truth_set_3bit_ops_match_exhaustive_sql_3vl_definition() {
        const VALUES: [TruthValue; 3] = [TruthValue::False, TruthValue::True, TruthValue::Unknown];
        let sql_and = |l: TruthValue, r: TruthValue| match (l, r) {
            (TruthValue::False, _) | (_, TruthValue::False) => TruthValue::False,
            (TruthValue::Unknown, _) | (_, TruthValue::Unknown) => TruthValue::Unknown,
            (TruthValue::True, TruthValue::True) => TruthValue::True,
        };
        let sql_or = |l: TruthValue, r: TruthValue| match (l, r) {
            (TruthValue::True, _) | (_, TruthValue::True) => TruthValue::True,
            (TruthValue::Unknown, _) | (_, TruthValue::Unknown) => TruthValue::Unknown,
            (TruthValue::False, TruthValue::False) => TruthValue::False,
        };

        for a_bits in 0_u8..8 {
            let a = TruthSet(a_bits);
            for b_bits in 0_u8..8 {
                let b = TruthSet(b_bits);
                let mut expected_and = TruthSet::EMPTY;
                let mut expected_or = TruthSet::EMPTY;
                for l in VALUES {
                    if !a.contains(l) {
                        continue;
                    }
                    for r in VALUES {
                        if !b.contains(r) {
                            continue;
                        }
                        expected_and.insert(sql_and(l, r));
                        expected_or.insert(sql_or(l, r));
                    }
                }
                assert_eq!(a.and(b), expected_and, "and({a_bits:#05b}, {b_bits:#05b})");
                assert_eq!(a.or(b), expected_or, "or({a_bits:#05b}, {b_bits:#05b})");
            }
        }
    }

    #[test]
    fn empty_expressions_and_nulls_follow_sql_where_semantics() {
        let manifest = test_manifest(vec![
            FieldSchema::new("value", DataType::I64).unwrap().nullable(),
        ]);
        let in_1_2 = || in_list(0, vec![Value::I64(1), Value::I64(2)]);
        let cases = [
            (Predicate::And(vec![]), Value::Null, TruthValue::True),
            (Predicate::Or(vec![]), Value::Null, TruthValue::False),
            (in_list(0, vec![]), Value::Null, TruthValue::False),
            (not(in_list(0, vec![])), Value::Null, TruthValue::True),
            (not(in_1_2()), Value::Null, TruthValue::Unknown),
            (not(in_1_2()), Value::I64(1), TruthValue::False),
            (not(in_1_2()), Value::I64(3), TruthValue::True),
            (
                cmp(0, CompareOp::Eq, Value::I64(0)),
                Value::Null,
                TruthValue::Unknown,
            ),
            (
                not(cmp(0, CompareOp::Eq, Value::I64(0))),
                Value::Null,
                TruthValue::Unknown,
            ),
            // Domain extreme on a nullable field MUST stay UNKNOWN on NULL, not fold to False/True.
            (
                cmp(0, CompareOp::Lt, Value::I64(i64::MIN)),
                Value::Null,
                TruthValue::Unknown,
            ),
            (
                not(cmp(0, CompareOp::Lt, Value::I64(i64::MIN))),
                Value::Null,
                TruthValue::Unknown,
            ),
        ];
        for (predicate, value, expected) in cases {
            let compiled = CompiledFilter::compile(predicate, &manifest).unwrap();
            assert_eq!(compiled.evaluate_truth(&[value]).unwrap(), expected);
        }
    }

    #[test]
    fn single_pass_compile_validates_siblings_after_absorbing_constants() {
        let manifest = test_manifest(vec![FieldSchema::new("num", DataType::I64).unwrap()]);
        for invalid in [
            Predicate::And(vec![
                in_list(0, vec![]),
                cmp(99, CompareOp::Eq, Value::I64(1)),
            ]),
            Predicate::Or(vec![
                Predicate::And(vec![]),
                cmp(0, CompareOp::Eq, Value::Bool(true)),
            ]),
        ] {
            assert_eq!(
                CompiledFilter::compile(invalid, &manifest)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidArgument
            );
        }
    }

    #[test]
    fn constant_folding_collapses_static_tautologies_and_contradictions() {
        let manifest = test_manifest(vec![
            FieldSchema::new("flag", DataType::Bool).unwrap(),
            FieldSchema::new("num", DataType::I64).unwrap(),
            FieldSchema::new("opt", DataType::I64).unwrap().nullable(),
        ]);
        let all_bools = || in_list(0, vec![Value::Bool(true), Value::Bool(false)]);
        let cases = [
            (Predicate::And(vec![]), 1_u8),
            (Predicate::Or(vec![]), 0),
            (in_list(2, vec![]), 0),
            (not(in_list(2, vec![])), 1),
            (Predicate::IsNull(FieldId(1)), 0),
            (Predicate::IsNotNull(FieldId(1)), 1),
            (all_bools(), 1),
            (not(all_bools()), 0),
            (cmp(1, CompareOp::Lt, Value::I64(i64::MIN)), 0),
            (cmp(2, CompareOp::Lt, Value::I64(i64::MIN)), 2),
        ];
        for (predicate, expected) in cases {
            let actual = match CompiledFilter::compile(predicate, &manifest).unwrap() {
                CompiledFilter::Unsatisfiable => 0,
                CompiledFilter::MatchAll => 1,
                CompiledFilter::Expr(_) => 2,
            };
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn top_level_and_split_avoids_mixed_specialization_for_tree_and_leaf_conjuncts() {
        let fields = vec![
            FieldSchema::new("tenant", DataType::I64).unwrap(),
            FieldSchema::new("score", DataType::I64).unwrap().nullable(),
        ];
        let manifest = test_manifest_with_tree_keys(fields, vec![FieldId(0)]);
        let pred = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![Value::I64(1), Value::I64(2), Value::I64(3)],
            },
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Gt,
                value: Value::I64(10),
            },
        ]);
        let filter = CompiledFilter::compile(pred, &manifest).unwrap();
        assert!(filter.references_tree_key());
        assert!(!filter.has_mixed_tree_leaf());
        let shared = filter.into_shared_leaf_predicate().expect("leaf predicate");
        assert!(!shared.references_tree_key());
        assert!(shared.matches(&[Value::I64(999), Value::I64(11)]).unwrap());
        assert!(!shared.matches(&[Value::I64(1), Value::I64(10)]).unwrap());
    }

    #[test]
    fn per_tree_specialization_collapses_tree_key_terms_and_prunes_cross_field_mismatches() {
        let fields = vec![
            FieldSchema::new("tenant", DataType::I64).unwrap(),
            FieldSchema::new("region", DataType::String).unwrap(),
            FieldSchema::new("score", DataType::I64).unwrap().nullable(),
        ];
        let manifest = test_manifest_with_tree_keys(fields, vec![FieldId(0), FieldId(1)]);
        let types = [DataType::I64, DataType::String];
        let ordinals = manifest.tree_key_ordinals();

        let cross = Predicate::Or(vec![
            Predicate::And(vec![
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(1),
                },
                Predicate::Compare {
                    field: FieldId(1),
                    op: CompareOp::Eq,
                    value: Value::String("us".to_owned()),
                },
            ]),
            Predicate::And(vec![
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(2),
                },
                Predicate::Compare {
                    field: FieldId(1),
                    op: CompareOp::Eq,
                    value: Value::String("eu".to_owned()),
                },
            ]),
        ]);
        let filter = CompiledFilter::compile(cross, &manifest).unwrap();
        assert!(filter.references_tree_key());
        assert!(!filter.has_mixed_tree_leaf());

        let tk_1_us =
            TreeKey::encode(&types, &[Value::I64(1), Value::String("us".into())]).unwrap();
        let tk_1_eu =
            TreeKey::encode(&types, &[Value::I64(1), Value::String("eu".into())]).unwrap();
        let tk_2_us =
            TreeKey::encode(&types, &[Value::I64(2), Value::String("us".into())]).unwrap();
        let tk_2_eu =
            TreeKey::encode(&types, &[Value::I64(2), Value::String("eu".into())]).unwrap();

        assert!(matches!(
            filter
                .specialize_for_tree(&tk_1_us, &types, &ordinals)
                .unwrap(),
            CompiledFilter::MatchAll
        ));
        assert!(matches!(
            filter
                .specialize_for_tree(&tk_1_eu, &types, &ordinals)
                .unwrap(),
            CompiledFilter::Unsatisfiable
        ));
        assert!(matches!(
            filter
                .specialize_for_tree(&tk_2_us, &types, &ordinals)
                .unwrap(),
            CompiledFilter::Unsatisfiable
        ));
        assert!(matches!(
            filter
                .specialize_for_tree(&tk_2_eu, &types, &ordinals)
                .unwrap(),
            CompiledFilter::MatchAll
        ));

        let mixed = Predicate::Or(vec![
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(1),
            },
            Predicate::And(vec![
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(2),
                },
                Predicate::Compare {
                    field: FieldId(2),
                    op: CompareOp::Gt,
                    value: Value::I64(5),
                },
            ]),
        ]);
        let mixed_filter = CompiledFilter::compile(mixed, &manifest).unwrap();
        assert!(mixed_filter.has_mixed_tree_leaf());
        assert!(matches!(
            mixed_filter
                .specialize_for_tree(&tk_1_us, &types, &ordinals)
                .unwrap(),
            CompiledFilter::MatchAll
        ));
        let spec_2 = mixed_filter
            .specialize_for_tree(&tk_2_eu, &types, &ordinals)
            .unwrap();
        assert!(matches!(spec_2, CompiledFilter::Expr(_)));
        assert!(!spec_2.references_tree_key());
        assert!(
            spec_2
                .matches(&[Value::I64(2), Value::String("eu".into()), Value::I64(6)])
                .unwrap()
        );
        assert!(
            !spec_2
                .matches(&[Value::I64(2), Value::String("eu".into()), Value::I64(5)])
                .unwrap()
        );
        assert!(
            !spec_2
                .matches(&[Value::I64(2), Value::String("eu".into()), Value::Null])
                .unwrap()
        );
    }

    #[test]
    fn synopsis_config_none_stays_conservative_and_prunes_indexed_siblings() {
        let fields = vec![
            FieldSchema::new("indexed", DataType::I64).unwrap(),
            FieldSchema::new("unindexed_opt", DataType::String)
                .unwrap()
                .nullable()
                .with_synopsis(SynopsisConfig::None)
                .unwrap(),
        ];
        let manifest = test_manifest(fields);
        assert!(manifest.has_synopsis());
        assert_eq!(manifest.synopsis_field_indices(), &[0]);

        let mut synopsis = PartitionSynopsis::empty(&manifest);
        assert_eq!(synopsis.fields().len(), 1);
        synopsis
            .expand(&manifest, &[Value::I64(10), Value::Null])
            .unwrap();

        // Pure unindexed predicate stays conservative `MayMatch`.
        let unindexed_eq = CompiledFilter::compile(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::String("x".to_owned()),
            },
            &manifest,
        )
        .unwrap();
        assert_eq!(
            unindexed_eq.classify(&synopsis, 1).unwrap(),
            SynopsisClassification::MayMatch
        );

        // Conjunction with an indexed field that proves FALSE still prunes to `NoMatch`.
        let pruned = CompiledFilter::compile(
            Predicate::And(vec![
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Gt,
                    value: Value::I64(20),
                },
                Predicate::Compare {
                    field: FieldId(1),
                    op: CompareOp::Eq,
                    value: Value::String("x".to_owned()),
                },
            ]),
            &manifest,
        )
        .unwrap();
        assert_eq!(
            pruned.classify(&synopsis, 1).unwrap(),
            SynopsisClassification::NoMatch
        );

        // Disjunction with an indexed field that proves TRUE still proves `AllMatch`.
        let all_match = CompiledFilter::compile(
            Predicate::Or(vec![
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(10),
                },
                Predicate::Compare {
                    field: FieldId(1),
                    op: CompareOp::Eq,
                    value: Value::String("x".to_owned()),
                },
            ]),
            &manifest,
        )
        .unwrap();
        assert_eq!(
            all_match.classify(&synopsis, 1).unwrap(),
            SynopsisClassification::AllMatch
        );

        // Schema where EVERY non-Tree-Key field has `SynopsisConfig::None` persists no synopsis.
        let all_none = test_manifest(vec![
            FieldSchema::new("a", DataType::I64)
                .unwrap()
                .with_synopsis(SynopsisConfig::None)
                .unwrap(),
        ]);
        assert!(!all_none.has_synopsis());
        assert!(all_none.synopsis_field_indices().is_empty());
        assert_eq!(all_none.maximum_synopsis_encoded_len(), 0);
    }

    #[test]
    fn length_and_type_mismatches_in_stored_fields_fail_closed() {
        let manifest = test_manifest(vec![FieldSchema::new("score", DataType::I64).unwrap()]);
        let compiled = CompiledFilter::compile(
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(1),
            },
            &manifest,
        )
        .unwrap();
        for fields in [vec![], vec![Value::Bool(true)], vec![Value::F64(f64::NAN)]] {
            assert_eq!(
                compiled.matches(&fields).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }

        let in_compiled = CompiledFilter::compile(
            Predicate::In {
                field: FieldId(0),
                values: vec![Value::I64(1), Value::I64(2)],
            },
            &manifest,
        )
        .unwrap();
        assert_eq!(
            in_compiled
                .matches(&[Value::Bool(true)])
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );

        // Columnar `matches_leaf_row` also fails closed on column-count,
        // column-type, and unspecialized Tree Key mismatches.
        let wrong_count = LeafColumnsBuilder::new(&[], 1).finish(1);
        assert_eq!(
            compiled
                .matches_leaf_row(&wrong_count, 0)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let bool_schema = [FieldSchema::new("flag", DataType::Bool).unwrap()];
        let wrong_type = leaf_columns_from_row(&bool_schema, &[Value::Bool(true)]);
        assert_eq!(
            compiled
                .matches_leaf_row(&wrong_type, 0)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            in_compiled
                .matches_leaf_row(&wrong_type, 0)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let tk_manifest = test_manifest_with_tree_keys(
            vec![
                FieldSchema::new("tenant", DataType::I64).unwrap(),
                FieldSchema::new("score", DataType::I64).unwrap(),
            ],
            vec![FieldId(0)],
        );
        let unspecialized = CompiledFilter::compile(
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(1),
            },
            &tk_manifest,
        )
        .unwrap();
        let leaf_cols = leaf_columns_from_row(tk_manifest.leaf_field_schemas(), &[Value::I64(1)]);
        assert_eq!(
            unspecialized
                .matches_leaf_row(&leaf_cols, 0)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    proptest! {
        #[test]
        fn compiled_evaluation_matches_three_valued_oracle(
            predicate in predicate_strategy(),
            fields in stored_fields_strategy(),
        ) {
            let manifest = test_manifest(test_schema());
            let expected = oracle_evaluate(&predicate, &fields);
            let compiled = CompiledFilter::compile(predicate, &manifest).unwrap();
            let leaf_cols = leaf_columns_from_row(manifest.leaf_field_schemas(), &fields);

            prop_assert_eq!(compiled.evaluate_truth(&fields).unwrap(), to_compiled_truth(expected));
            prop_assert_eq!(compiled.matches(&fields).unwrap(), expected == OracleTruth::True);
            prop_assert_eq!(
                compiled.matches_leaf_row(&leaf_cols, 0).unwrap(),
                expected == OracleTruth::True
            );
            if let CompiledFilter::Expr(pred) = &compiled {
                pred.validate_leaf_columns(&leaf_cols).unwrap();
                prop_assert_eq!(
                    pred.eval_chunk_mask(&leaf_cols, 0, 1),
                    u64::from(expected == OracleTruth::True)
                );
            }
        }

        #[test]
        fn specialized_filter_matches_oracle_for_every_record_in_tree(
            predicate in predicate_strategy_with_tree_keys(),
            tk_i64 in i64_value(),
            tk_str in string_value(),
            non_tk_bool in nullable(bool_value()),
            non_tk_f64 in nullable(f64_value()),
        ) {
            let schema = vec![
                FieldSchema::new("tk_i64", DataType::I64).unwrap(),
                FieldSchema::new("tk_str", DataType::String).unwrap(),
                FieldSchema::new("flag", DataType::Bool).unwrap().nullable(),
                FieldSchema::new("score", DataType::F64).unwrap().nullable(),
            ];
            let manifest = test_manifest_with_tree_keys(schema, vec![FieldId(0), FieldId(1)]);
            let types = [DataType::I64, DataType::String];
            let ordinals = manifest.tree_key_ordinals();
            let leaf_row = vec![non_tk_bool.clone(), non_tk_f64.clone()];
            let row = vec![tk_i64.clone(), tk_str.clone(), non_tk_bool, non_tk_f64];
            let tree_key = TreeKey::encode(&types, &[tk_i64, tk_str]).unwrap();

            let expected = oracle_evaluate(&predicate, &row);
            let compiled = CompiledFilter::compile(predicate, &manifest).unwrap();
            let specialized = compiled.specialize_for_tree(&tree_key, &types, &ordinals).unwrap();
            let leaf_cols = leaf_columns_from_row(manifest.leaf_field_schemas(), &leaf_row);

            prop_assert_eq!(
                specialized.matches(&row).unwrap(),
                expected == OracleTruth::True
            );
            prop_assert_eq!(
                specialized.matches_leaf_row(&leaf_cols, 0).unwrap(),
                expected == OracleTruth::True
            );
            prop_assert_eq!(
                specialized.evaluate_truth(&row).unwrap(),
                to_compiled_truth(expected)
            );
        }

        #[test]
        fn historical_synopsis_classification_is_sound_across_encode_decode(
            predicate in predicate_strategy(),
            entries in prop::collection::vec(stored_fields_strategy(), 0..12),
            first_cut in 0_usize..12,
            second_cut in 0_usize..12,
        ) {
            let manifest = test_manifest(test_bloom_schema());
            let codec = ValueCodec::for_index(&manifest);
            let compiled = CompiledFilter::compile(predicate, &manifest).unwrap();
            let first = first_cut.min(second_cut).min(entries.len());
            let second = first_cut.max(second_cut).min(entries.len());
            let target_initial = &entries[..first];
            let moved = &entries[first..second];
            let retained = &entries[second..];

            let mut source = PartitionSynopsis::empty(&manifest);
            for fields in &entries[first..] {
                source.expand(&manifest, fields).unwrap();
            }
            let decoded_class = compiled.classify(&source, retained.len() as u32).unwrap();
            assert_classification_is_sound(decoded_class, &compiled, retained);

            let raw = codec
                .encode(&PersistentValue::PartitionSynopsis(source.clone()))
                .unwrap();
            let round_tripped =
                PartitionSynopsis::decode_raw(Bytes::from(raw), &manifest).unwrap();
            prop_assert_eq!(
                compiled.classify(&round_tripped, retained.len() as u32).unwrap(),
                decoded_class
            );

            let mut target = PartitionSynopsis::empty(&manifest);
            for fields in target_initial {
                target.expand(&manifest, fields).unwrap();
            }
            for fields in moved {
                target.expand(&manifest, fields).unwrap();
            }
            let mut rebuilt_target = PartitionSynopsis::empty(&manifest);
            for fields in entries[..second].iter().rev() {
                rebuilt_target.expand(&manifest, fields).unwrap();
            }
            prop_assert_eq!(&target, &rebuilt_target);
            let target_class = compiled.classify(&target, second as u32).unwrap();
            assert_classification_is_sound(target_class, &compiled, &entries[..second]);

            let raw = codec
                .encode(&PersistentValue::PartitionSynopsis(target))
                .unwrap();
            let round_tripped =
                PartitionSynopsis::decode_raw(Bytes::from(raw), &manifest).unwrap();
            prop_assert_eq!(
                compiled.classify(&round_tripped, second as u32).unwrap(),
                target_class
            );
        }
    }

    #[test]
    fn decode_raw_rejects_malformed_wire_framing_fail_closed() {
        let manifest = test_manifest(test_bloom_schema());
        let codec = ValueCodec::for_index(&manifest);
        let mut synopsis = PartitionSynopsis::empty(&manifest);
        synopsis
            .expand(
                &manifest,
                &[
                    Value::Bool(true),
                    Value::I64(42),
                    Value::F64(1.5),
                    Value::String("alpha".to_owned()),
                ],
            )
            .unwrap();
        let encoded = codec
            .encode(&PersistentValue::PartitionSynopsis(synopsis))
            .unwrap();
        let CompiledFilter::Expr(pred) = CompiledFilter::compile(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(42),
            },
            &manifest,
        )
        .unwrap() else {
            panic!("expected Expr");
        };

        let decoded =
            PartitionSynopsis::decode_raw(Bytes::from(encoded.clone()), &manifest).unwrap();
        assert_eq!(
            pred.classify(&decoded, 1).unwrap(),
            SynopsisClassification::AllMatch
        );

        // Wrong tag, truncated buffer, trailing byte, and bad flags all fail closed.
        let mut bad_tag = encoded.clone();
        bad_tag[0] = 0x07;
        assert_eq!(
            PartitionSynopsis::decode_raw(Bytes::from(bad_tag), &manifest)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            PartitionSynopsis::decode_raw(
                Bytes::copy_from_slice(&encoded[..encoded.len() - 1]),
                &manifest
            )
            .unwrap_err()
            .kind(),
            ErrorKind::Corruption
        );
        let mut trailing = encoded.clone();
        trailing.push(0x00);
        assert_eq!(
            PartitionSynopsis::decode_raw(Bytes::from(trailing), &manifest)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let mut bad_flags = encoded;
        bad_flags[3] = 0x80;
        assert_eq!(
            PartitionSynopsis::decode_raw(Bytes::from(bad_flags), &manifest)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
    }

    #[test]
    fn bloom_misses_prune_but_saturation_stays_conservative() {
        let expected_distinct = NonZeroU32::new(2).unwrap();
        let field = FieldSchema::new("value", DataType::I64)
            .unwrap()
            .with_synopsis(SynopsisConfig::MinMaxBloom {
                expected_distinct,
                false_positive_rate: 0.01,
            })
            .unwrap();
        let roomy_manifest = test_manifest(vec![field]);
        let mut synopsis = PartitionSynopsis::empty(&roomy_manifest);
        synopsis.expand(&roomy_manifest, &[Value::I64(0)]).unwrap();
        synopsis
            .expand(&roomy_manifest, &[Value::I64(1_000)])
            .unwrap();
        let absent = (1..1_000)
            .map(Value::I64)
            .find(|value| {
                !synopsis.fields()[0].bloom_might_contain(
                    value,
                    DataType::I64,
                    roomy_manifest.bloom_parameters()[0],
                )
            })
            .expect("large Bloom has a definite miss in the stored range");
        let predicate = Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: absent.clone(),
        };
        assert_eq!(
            CompiledFilter::compile(predicate.clone(), &roomy_manifest)
                .unwrap()
                .classify(&synopsis, 2)
                .unwrap(),
            SynopsisClassification::NoMatch
        );

        let second_absent = (1..1_000)
            .map(Value::I64)
            .find(|value| {
                *value != absent
                    && !synopsis.fields()[0].bloom_might_contain(
                        value,
                        DataType::I64,
                        roomy_manifest.bloom_parameters()[0],
                    )
            })
            .expect("large Bloom has a second definite miss");
        let in_absent = Predicate::In {
            field: FieldId(0),
            values: vec![absent.clone(), second_absent],
        };
        assert_eq!(
            CompiledFilter::compile(in_absent.clone(), &roomy_manifest)
                .unwrap()
                .classify(&synopsis, 2)
                .unwrap(),
            SynopsisClassification::NoMatch
        );
        assert_eq!(
            CompiledFilter::compile(Predicate::Not(Box::new(in_absent)), &roomy_manifest)
                .unwrap()
                .classify(&synopsis, 2)
                .unwrap(),
            SynopsisClassification::AllMatch
        );

        let saturated_schema = vec![
            FieldSchema::new("value", DataType::I64)
                .unwrap()
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(1).unwrap(),
                    false_positive_rate: 0.5,
                })
                .unwrap(),
        ];
        let saturated_manifest = test_manifest(saturated_schema);
        assert_eq!(
            saturated_manifest.bloom_parameters()[0]
                .unwrap()
                .bit_count(),
            2
        );
        let mut saturated = PartitionSynopsis::empty(&saturated_manifest);
        saturated
            .expand(&saturated_manifest, &[Value::I64(0)])
            .unwrap();
        saturated
            .expand(&saturated_manifest, &[Value::I64(1_000)])
            .unwrap();
        let mut entry_count = 2;
        for candidate in 1..1_000 {
            if saturated.fields()[0]
                .bloom()
                .is_some_and(|bytes| bytes[0] & 0b11 == 0b11)
            {
                break;
            }
            if Value::I64(candidate) != absent {
                saturated
                    .expand(&saturated_manifest, &[Value::I64(candidate)])
                    .unwrap();
                entry_count += 1;
            }
        }
        assert_eq!(saturated.fields()[0].bloom(), Some(&[0b11][..]));
        assert_eq!(
            CompiledFilter::compile(predicate, &saturated_manifest)
                .unwrap()
                .classify(&saturated, entry_count)
                .unwrap(),
            SynopsisClassification::MayMatch
        );
    }

    #[test]
    fn multi_probe_compiled_predicate_and_non_tree_key_synopsis_classification() {
        let fields = vec![
            FieldSchema::new("tenant", DataType::I64).unwrap(),
            FieldSchema::new("tag", DataType::I64)
                .unwrap()
                .with_synopsis(SynopsisConfig::MinMaxBloom {
                    expected_distinct: NonZeroU32::new(32).unwrap(),
                    false_positive_rate: 0.01,
                })
                .unwrap(),
        ];
        let manifest = test_manifest_with_tree_keys(fields, vec![FieldId(0)]);
        assert_eq!(manifest.synopsis_field_indices(), &[1]);
        let bloom_params = manifest.bloom_parameters()[1].unwrap();
        assert!(bloom_params.hash_count() > 1);

        let mut synopsis = PartitionSynopsis::empty(&manifest);
        assert_eq!(synopsis.fields().len(), 1);
        synopsis.expand(&manifest, &[Value::I64(10)]).unwrap();
        synopsis.expand(&manifest, &[Value::I64(1_000)]).unwrap();

        let absent = (11..1_000)
            .map(Value::I64)
            .find(|value| {
                !synopsis.fields()[0].bloom_might_contain(value, DataType::I64, Some(bloom_params))
            })
            .expect("multi-probe Bloom finds a definite miss");
        let eq_present = CompiledFilter::compile(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: Value::I64(10),
            },
            &manifest,
        )
        .unwrap();
        assert_eq!(
            eq_present.classify(&synopsis, 2).unwrap(),
            SynopsisClassification::MayMatch
        );

        let eq_absent = CompiledFilter::compile(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: absent,
            },
            &manifest,
        )
        .unwrap();
        assert_eq!(
            eq_absent.classify(&synopsis, 2).unwrap(),
            SynopsisClassification::NoMatch
        );

        let unspecialized_tk = CompiledFilter::compile(
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::I64(999),
            },
            &manifest,
        )
        .unwrap();
        assert_eq!(
            unspecialized_tk.classify(&synopsis, 2).unwrap(),
            SynopsisClassification::MayMatch
        );
    }

    #[test]
    fn null_truth_sets_and_not_produce_safe_classifications() {
        let schema = vec![FieldSchema::new("value", DataType::I64).unwrap().nullable()];
        let manifest = test_manifest(schema);
        let mut synopsis = PartitionSynopsis::empty(&manifest);
        synopsis.expand(&manifest, &[Value::Null]).unwrap();
        synopsis.expand(&manifest, &[Value::I64(5)]).unwrap();

        let equals_five = Predicate::Compare {
            field: FieldId(0),
            op: CompareOp::Eq,
            value: Value::I64(5),
        };
        assert_eq!(
            CompiledFilter::compile(equals_five.clone(), &manifest)
                .unwrap()
                .classify(&synopsis, 2)
                .unwrap(),
            SynopsisClassification::MayMatch
        );
        assert_eq!(
            CompiledFilter::compile(Predicate::Not(Box::new(equals_five.clone())), &manifest)
                .unwrap()
                .classify(&synopsis, 2)
                .unwrap(),
            SynopsisClassification::NoMatch
        );
        assert_eq!(
            CompiledFilter::compile(
                Predicate::Or(vec![Predicate::IsNull(FieldId(0)), equals_five]),
                &manifest,
            )
            .unwrap()
            .classify(&synopsis, 2)
            .unwrap(),
            SynopsisClassification::MayMatch
        );

        let mut only_five = PartitionSynopsis::empty(&manifest);
        only_five.expand(&manifest, &[Value::I64(5)]).unwrap();
        assert_eq!(
            CompiledFilter::compile(
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(5),
                },
                &manifest,
            )
            .unwrap()
            .classify(&only_five, 1)
            .unwrap(),
            SynopsisClassification::AllMatch
        );
        assert_eq!(
            CompiledFilter::compile(Predicate::IsNotNull(FieldId(0)), &manifest)
                .unwrap()
                .classify(&synopsis, 0)
                .unwrap(),
            SynopsisClassification::NoMatch
        );
    }

    #[test]
    fn eval_chunk_mask_matches_row_wise_and_oracle_across_chunk_boundaries() {
        let manifest = test_manifest(test_schema());
        let leaf_schemas = manifest.leaf_field_schemas();
        let all_rows: Vec<Vec<Value>> = (0..130_usize)
            .map(|i| {
                let b = [
                    Value::Null,
                    Value::Bool(false),
                    Value::Bool(false),
                    Value::Bool(true),
                    Value::Bool(true),
                ][i % 5]
                    .clone();
                let n = if i % 7 == 0 {
                    Value::Null
                } else {
                    Value::I64(((i % 7) as i64 - 3) * 10 + (i as i64 % 3))
                };
                let f = match i % 6 {
                    0 => Value::Null,
                    1 => Value::F64(-0.0),
                    2 => Value::F64(0.0),
                    r => Value::F64((r as f64 - 3.5) * 2.5),
                };
                let s = [
                    Value::Null,
                    Value::String(String::new()),
                    Value::String("a".into()),
                    Value::String("m".into()),
                    Value::String("é".into()),
                ][i % 5]
                    .clone();
                vec![b, n, f, s]
            })
            .collect();
        let predicates = [
            cmp(0, CompareOp::Eq, Value::Bool(true)),
            cmp(1, CompareOp::GreaterOrEqual, Value::I64(0)),
            cmp(2, CompareOp::LessOrEqual, Value::F64(0.0)),
            cmp(3, CompareOp::Gt, Value::String("a".into())),
            in_list(1, vec![Value::I64(-10), Value::I64(0), Value::I64(21)]),
            not(in_list(
                3,
                vec![Value::String(String::new()), Value::String("m".into())],
            )),
            in_list(0, vec![Value::Bool(false), Value::Bool(true)]),
            not(in_list(2, vec![Value::F64(-0.0), Value::F64(1.25)])),
            Predicate::IsNull(FieldId(1)),
            Predicate::IsNotNull(FieldId(3)),
            Predicate::And(vec![
                cmp(1, CompareOp::Gt, Value::I64(-5)),
                Predicate::Or(vec![
                    cmp(0, CompareOp::Eq, Value::Bool(true)),
                    not(cmp(3, CompareOp::LessOrEqual, Value::String("a".into()))),
                ]),
            ]),
            Predicate::And(vec![
                cmp(1, CompareOp::Eq, Value::I64(999)),
                cmp(3, CompareOp::Eq, Value::String("m".into())),
            ]),
            Predicate::Or(vec![
                Predicate::IsNull(FieldId(0)),
                Predicate::IsNotNull(FieldId(0)),
                cmp(2, CompareOp::Lt, Value::F64(1.0)),
            ]),
        ];

        for total in [0_usize, 1, 63, 64, 65, 130] {
            let rows = &all_rows[..total];
            let columns = leaf_columns_from_rows(leaf_schemas, rows);
            for predicate in &predicates {
                let CompiledFilter::Expr(pred) =
                    CompiledFilter::compile(predicate.clone(), &manifest).unwrap()
                else {
                    continue;
                };
                pred.validate_leaf_columns(&columns).unwrap();
                if total == 0 {
                    assert_eq!(pred.eval_chunk_mask(&columns, 0, 0), 0);
                    continue;
                }
                for start in (0..total).step_by(64) {
                    let len = (total - start).min(64);
                    let mask = pred.eval_chunk_mask(&columns, start, len);
                    assert!(len == 64 || mask >> len == 0);
                    for i in 0..len {
                        let bit = (mask >> i) & 1 != 0;
                        assert_eq!(
                            bit,
                            oracle_evaluate(predicate, &rows[start + i]) == OracleTruth::True
                        );
                        assert_eq!(bit, pred.matches_leaf_row(&columns, start + i).unwrap());
                    }
                }
            }
        }
    }

    #[test]
    fn validate_leaf_columns_fails_closed_even_when_short_circuited() {
        let manifest = test_manifest(vec![
            FieldSchema::new("a", DataType::I64).unwrap(),
            FieldSchema::new("b", DataType::I64).unwrap(),
        ]);
        let corrupt_cols = leaf_columns_from_row(
            &[
                FieldSchema::new("a", DataType::I64).unwrap(),
                FieldSchema::new("b", DataType::Bool).unwrap(),
            ],
            &[Value::I64(1), Value::Bool(true)],
        );
        for predicate in [
            Predicate::And(vec![
                cmp(0, CompareOp::Eq, Value::I64(999)),
                cmp(1, CompareOp::Eq, Value::I64(1)),
            ]),
            Predicate::Or(vec![
                cmp(0, CompareOp::Eq, Value::I64(1)),
                in_list(1, vec![Value::I64(1), Value::I64(2)]),
            ]),
        ] {
            let CompiledFilter::Expr(pred) = CompiledFilter::compile(predicate, &manifest).unwrap()
            else {
                panic!("expected Expr");
            };
            assert_eq!(
                pred.validate_leaf_columns(&corrupt_cols)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }

    #[test]
    fn uses_synopsis_short_circuit_and_borrowed_tree_key_decoding() {
        let manifest = test_manifest_with_tree_keys(
            vec![
                FieldSchema::new("tenant", DataType::String).unwrap(),
                FieldSchema::new("indexed", DataType::I64)
                    .unwrap()
                    .nullable(),
                FieldSchema::new("unindexed", DataType::I64)
                    .unwrap()
                    .nullable()
                    .with_synopsis(SynopsisConfig::None)
                    .unwrap(),
            ],
            vec![FieldId(0)],
        );
        let (types, ordinals) = ([DataType::String], manifest.tree_key_ordinals());

        assert!(!CompiledFilter::Unsatisfiable.uses_synopsis());
        assert!(!CompiledFilter::MatchAll.uses_synopsis());
        assert!(
            !CompiledFilter::compile(cmp(2, CompareOp::Eq, Value::I64(7)), &manifest)
                .unwrap()
                .uses_synopsis()
        );

        let mixed = CompiledFilter::compile(
            Predicate::Or(vec![
                Predicate::And(vec![
                    cmp(0, CompareOp::Eq, Value::String("a".into())),
                    cmp(1, CompareOp::Eq, Value::I64(10)),
                ]),
                Predicate::And(vec![
                    cmp(0, CompareOp::Eq, Value::String("b\0x".into())),
                    cmp(2, CompareOp::Eq, Value::I64(20)),
                ]),
            ]),
            &manifest,
        )
        .unwrap();
        assert!(mixed.uses_synopsis());

        for (key, matches_tk, expected_uses_syn, expected_unsat) in [
            ("a", true, true, false),
            ("b\0x", true, false, false),
            ("z", false, false, true),
        ] {
            let tk = TreeKey::encode(&types, &[Value::String(key.into())]).unwrap();
            assert_eq!(
                mixed.matches_tree_key(&tk, &types, &ordinals).unwrap(),
                matches_tk
            );
            let spec = mixed.specialize_for_tree(&tk, &types, &ordinals).unwrap();
            assert_eq!(spec.uses_synopsis(), expected_uses_syn);
            assert_eq!(
                matches!(spec, CompiledFilter::Unsatisfiable),
                expected_unsat
            );
        }

        // `TruthSet::ALL` is NOT absorbing in `And`/`Or`.
        let mut syn = PartitionSynopsis::empty(&manifest);
        syn.expand(&manifest, &[Value::I64(10), Value::Null])
            .unwrap();
        for (predicate, expected) in [
            (
                Predicate::And(vec![
                    cmp(2, CompareOp::Eq, Value::I64(7)),
                    cmp(1, CompareOp::Eq, Value::I64(99)),
                ]),
                SynopsisClassification::NoMatch,
            ),
            (
                Predicate::Or(vec![
                    cmp(2, CompareOp::Eq, Value::I64(7)),
                    cmp(1, CompareOp::Eq, Value::I64(10)),
                ]),
                SynopsisClassification::AllMatch,
            ),
        ] {
            assert_eq!(
                CompiledFilter::compile(predicate, &manifest)
                    .unwrap()
                    .classify(&syn, 1)
                    .unwrap(),
                expected
            );
        }

        for malformed in [&b"\xff\0\0"[..], b"a\0\0extra"] {
            assert_eq!(
                TreeKey::with_decoded_bytes(&types, malformed, |_| Ok(()))
                    .unwrap_err()
                    .kind(),
                ErrorKind::Corruption
            );
        }
    }

    fn test_schema() -> Vec<FieldSchema> {
        vec![
            FieldSchema::new("bool", DataType::Bool).unwrap().nullable(),
            FieldSchema::new("i64", DataType::I64).unwrap().nullable(),
            FieldSchema::new("f64", DataType::F64).unwrap().nullable(),
            FieldSchema::new("string", DataType::String)
                .unwrap()
                .nullable(),
        ]
    }

    fn test_bloom_schema() -> Vec<FieldSchema> {
        test_schema()
            .into_iter()
            .map(|field| {
                field
                    .with_synopsis(SynopsisConfig::MinMaxBloom {
                        expected_distinct: NonZeroU32::new(16).unwrap(),
                        false_positive_rate: 0.01,
                    })
                    .unwrap()
            })
            .collect()
    }

    fn test_manifest(fields: Vec<FieldSchema>) -> IndexManifest {
        test_manifest_with_tree_keys(fields, vec![])
    }

    fn test_manifest_with_tree_keys(
        fields: Vec<FieldSchema>,
        tree_key_fields: Vec<FieldId>,
    ) -> IndexManifest {
        let config = IndexConfig::new(1, Metric::L2)
            .unwrap()
            .with_fields(fields)
            .unwrap()
            .with_tree_key_fields(tree_key_fields)
            .unwrap();
        IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).unwrap(),
            config,
            [0; 32],
        )
        .unwrap()
    }

    fn assert_classification_is_sound(
        classification: SynopsisClassification,
        compiled: &CompiledFilter,
        entries: &[Vec<Value>],
    ) {
        let truths = entries
            .iter()
            .map(|fields| compiled.evaluate_truth(fields).unwrap())
            .collect::<Vec<_>>();
        match classification {
            SynopsisClassification::NoMatch => {
                assert!(!truths.contains(&TruthValue::True));
            }
            SynopsisClassification::AllMatch => {
                assert!(!truths.is_empty());
                assert!(truths.iter().all(|truth| *truth == TruthValue::True));
            }
            SynopsisClassification::MayMatch => {}
        }
    }

    fn stored_fields_strategy() -> impl Strategy<Value = Vec<Value>> {
        (
            nullable(bool_value()),
            nullable(i64_value()),
            nullable(f64_value()),
            nullable(string_value()),
        )
            .prop_map(|(bool_value, i64_value, f64_value, string_value)| {
                vec![bool_value, i64_value, f64_value, string_value]
            })
    }

    fn predicate_strategy() -> impl Strategy<Value = Predicate> {
        predicate_strategy_for(FieldId(0), FieldId(1), FieldId(2), FieldId(3))
    }

    fn predicate_strategy_with_tree_keys() -> impl Strategy<Value = Predicate> {
        predicate_strategy_for(FieldId(2), FieldId(0), FieldId(3), FieldId(1))
    }

    fn predicate_strategy_for(
        bool_field: FieldId,
        i64_field: FieldId,
        f64_field: FieldId,
        str_field: FieldId,
    ) -> impl Strategy<Value = Predicate> {
        let comparisons = prop_oneof![
            (compare_op(), bool_value()).prop_map(move |(op, value)| Predicate::Compare {
                field: bool_field,
                op,
                value,
            }),
            (compare_op(), i64_value()).prop_map(move |(op, value)| Predicate::Compare {
                field: i64_field,
                op,
                value,
            }),
            (compare_op(), f64_value()).prop_map(move |(op, value)| Predicate::Compare {
                field: f64_field,
                op,
                value,
            }),
            (compare_op(), string_value()).prop_map(move |(op, value)| Predicate::Compare {
                field: str_field,
                op,
                value,
            }),
        ];
        let membership = prop_oneof![
            prop::collection::vec(bool_value(), 0..=4).prop_map(move |values| Predicate::In {
                field: bool_field,
                values,
            }),
            prop::collection::vec(i64_value(), 0..=4).prop_map(move |values| Predicate::In {
                field: i64_field,
                values,
            }),
            prop::collection::vec(f64_value(), 0..=4).prop_map(move |values| Predicate::In {
                field: f64_field,
                values,
            }),
            prop::collection::vec(string_value(), 0..=4).prop_map(move |values| Predicate::In {
                field: str_field,
                values,
            }),
        ];
        let null_checks = (0_u16..4, any::<bool>()).prop_map(|(field, is_null)| {
            if is_null {
                Predicate::IsNull(FieldId(field))
            } else {
                Predicate::IsNotNull(FieldId(field))
            }
        });

        prop_oneof![comparisons, membership, null_checks].prop_recursive(4, 64, 4, |inner| {
            prop_oneof![
                inner
                    .clone()
                    .prop_map(|child| Predicate::Not(Box::new(child))),
                prop::collection::vec(inner.clone(), 0..=4).prop_map(Predicate::And),
                prop::collection::vec(inner, 0..=4).prop_map(Predicate::Or),
            ]
        })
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

    fn nullable(value: impl Strategy<Value = Value>) -> impl Strategy<Value = Value> {
        prop_oneof![Just(Value::Null), value]
    }

    fn bool_value() -> impl Strategy<Value = Value> {
        any::<bool>().prop_map(Value::Bool)
    }

    fn i64_value() -> impl Strategy<Value = Value> {
        prop::sample::select(vec![i64::MIN, -1, 0, 1, i64::MAX]).prop_map(Value::I64)
    }

    fn f64_value() -> impl Strategy<Value = Value> {
        prop::sample::select(vec![
            f64::MIN,
            -1.0,
            -f64::MIN_POSITIVE,
            0.0,
            f64::MIN_POSITIVE,
            1.0,
            f64::MAX,
        ])
        .prop_map(Value::F64)
    }

    fn string_value() -> impl Strategy<Value = Value> {
        prop::sample::select(vec![
            String::new(),
            "a".to_owned(),
            "aa".to_owned(),
            "z".to_owned(),
            "é".to_owned(),
            "x".repeat(1_024),
        ])
        .prop_map(Value::String)
    }

    fn oracle_evaluate(predicate: &Predicate, fields: &[Value]) -> OracleTruth {
        match predicate {
            Predicate::And(children) => children.iter().fold(OracleTruth::True, |left, child| {
                oracle_and(left, oracle_evaluate(child, fields))
            }),
            Predicate::Or(children) => children.iter().fold(OracleTruth::False, |left, child| {
                oracle_or(left, oracle_evaluate(child, fields))
            }),
            Predicate::Not(child) => oracle_not(oracle_evaluate(child, fields)),
            Predicate::Compare { field, op, value } => {
                oracle_compare(&fields[usize::from(field.0)], value, *op)
            }
            Predicate::In { values, .. } if values.is_empty() => OracleTruth::False,
            Predicate::In { field, values } => {
                let stored = &fields[usize::from(field.0)];
                if matches!(stored, Value::Null) {
                    OracleTruth::Unknown
                } else if values
                    .iter()
                    .any(|value| oracle_compare(stored, value, CompareOp::Eq) == OracleTruth::True)
                {
                    OracleTruth::True
                } else {
                    OracleTruth::False
                }
            }
            Predicate::IsNull(field) => {
                OracleTruth::from_bool(matches!(fields[usize::from(field.0)], Value::Null))
            }
            Predicate::IsNotNull(field) => {
                OracleTruth::from_bool(!matches!(fields[usize::from(field.0)], Value::Null))
            }
        }
    }

    fn oracle_compare(left: &Value, right: &Value, op: CompareOp) -> OracleTruth {
        if matches!(left, Value::Null) {
            return OracleTruth::Unknown;
        }
        let ordering = match (left, right) {
            (Value::Bool(left), Value::Bool(right)) => left.cmp(right),
            (Value::I64(left), Value::I64(right)) => left.cmp(right),
            (Value::F64(left), Value::F64(right)) => left.partial_cmp(right).unwrap(),
            (Value::String(left), Value::String(right)) => left.as_bytes().cmp(right.as_bytes()),
            _ => panic!("oracle received values from different domains"),
        };
        OracleTruth::from_bool(match op {
            CompareOp::Eq => ordering == std::cmp::Ordering::Equal,
            CompareOp::NotEq => ordering != std::cmp::Ordering::Equal,
            CompareOp::Lt => ordering == std::cmp::Ordering::Less,
            CompareOp::LessOrEqual => ordering != std::cmp::Ordering::Greater,
            CompareOp::Gt => ordering == std::cmp::Ordering::Greater,
            CompareOp::GreaterOrEqual => ordering != std::cmp::Ordering::Less,
        })
    }

    const fn oracle_and(left: OracleTruth, right: OracleTruth) -> OracleTruth {
        match (left, right) {
            (OracleTruth::False, _) | (_, OracleTruth::False) => OracleTruth::False,
            (OracleTruth::True, OracleTruth::True) => OracleTruth::True,
            _ => OracleTruth::Unknown,
        }
    }

    const fn oracle_or(left: OracleTruth, right: OracleTruth) -> OracleTruth {
        match (left, right) {
            (OracleTruth::True, _) | (_, OracleTruth::True) => OracleTruth::True,
            (OracleTruth::False, OracleTruth::False) => OracleTruth::False,
            _ => OracleTruth::Unknown,
        }
    }

    const fn oracle_not(value: OracleTruth) -> OracleTruth {
        match value {
            OracleTruth::False => OracleTruth::True,
            OracleTruth::True => OracleTruth::False,
            OracleTruth::Unknown => OracleTruth::Unknown,
        }
    }

    const fn to_compiled_truth(value: OracleTruth) -> TruthValue {
        match value {
            OracleTruth::False => TruthValue::False,
            OracleTruth::True => TruthValue::True,
            OracleTruth::Unknown => TruthValue::Unknown,
        }
    }

    impl OracleTruth {
        const fn from_bool(value: bool) -> Self {
            if value { Self::True } else { Self::False }
        }
    }
}
