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
use crate::storage::values::{
    BloomParameters, FieldSynopsis, IndexManifest, PartitionSynopsis, append_bloom_probes,
};

/// One precomputed Bloom probe coordinate `(byte_idx, bit_mask)`.
pub(crate) type BloomProbe = (u16, u8);

/// One borrowed canonical non-NULL extrema value parsed zero-copy from raw
/// persisted `PartitionSynopsis` bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RawValue<'a> {
    Bool(bool),
    I64(i64),
    F64(f64),
    String(&'a str),
}

/// One borrowed field synopsis parsed zero-copy from raw persisted bytes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RawFieldSynopsis<'a> {
    pub(crate) has_null: bool,
    pub(crate) minimum: Option<RawValue<'a>>,
    pub(crate) maximum: Option<RawValue<'a>>,
    pub(crate) bloom: Option<&'a [u8]>,
}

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
    /// Validates and converts an untrusted caller `Value` against a non-NULL
    /// field `data_type`, canonicalizing `-0.0` to `+0.0`.
    fn from_caller(value: Value, data_type: DataType) -> Result<Self> {
        match (data_type, value) {
            (DataType::Bool, Value::Bool(v)) => Ok(Self::Bool(v)),
            (DataType::I64, Value::I64(v)) => Ok(Self::I64(v)),
            (DataType::F64, Value::F64(v)) if v.is_finite() => {
                Ok(Self::F64(if v == 0.0 { 0.0 } else { v }))
            }
            (DataType::String, Value::String(v)) if v.len() <= MAX_STRING_BYTES => {
                Ok(Self::String(Arc::from(v)))
            }
            _ => Err(Error::invalid_argument()),
        }
    }

    /// Borrows this canonical literal as a zero-copy [`RawValue`].
    fn as_raw(&self) -> RawValue<'_> {
        match self {
            Self::Bool(v) => RawValue::Bool(*v),
            Self::I64(v) => RawValue::I64(*v),
            Self::F64(v) => RawValue::F64(*v),
            Self::String(v) => RawValue::String(v.as_ref()),
        }
    }

    /// Converts this canonical literal into a public [`Value`] for Tree Key encoding.
    pub(crate) fn to_value(&self) -> Value {
        match self {
            Self::Bool(v) => Value::Bool(*v),
            Self::I64(v) => Value::I64(*v),
            Self::F64(v) => Value::F64(*v),
            Self::String(v) => Value::String(v.as_ref().to_owned()),
        }
    }

    /// Orders two canonical literals from the same scalar domain.
    pub(crate) fn cmp_same_domain(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Bool(l), Self::Bool(r)) => Some(l.cmp(r)),
            (Self::I64(l), Self::I64(r)) => Some(l.cmp(r)),
            (Self::F64(l), Self::F64(r)) => l.partial_cmp(r),
            (Self::String(l), Self::String(r)) => Some(l.as_bytes().cmp(r.as_bytes())),
            _ => None,
        }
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

    /// Compares a stored non-NULL [`Value`] against this compiled literal.
    fn cmp_stored(&self, stored: &Value) -> Result<Ordering> {
        match (stored, self) {
            (Value::Bool(l), Self::Bool(r)) => Ok(l.cmp(r)),
            (Value::I64(l), Self::I64(r)) => Ok(l.cmp(r)),
            (Value::F64(l), Self::F64(r)) if l.is_finite() => l.partial_cmp(r).ok_or_else(corrupt),
            (Value::String(l), Self::String(r)) => Ok(l.as_bytes().cmp(r.as_bytes())),
            _ => Err(corrupt()),
        }
    }

    /// Evaluates `column[row] <op> self` directly against one typed leaf column.
    fn eval_column(&self, column: &LeafColumn, row: usize, op: CompareOp) -> Result<TruthValue> {
        match (column, self) {
            (LeafColumn::Bool { values, nulls }, Self::Bool(r)) => {
                if nulls.is_null(row) {
                    Ok(TruthValue::Unknown)
                } else {
                    Ok(TruthValue::from_bool(apply_op(values[row].cmp(r), op)))
                }
            }
            (LeafColumn::I64 { values, nulls }, Self::I64(r)) => {
                if nulls.is_null(row) {
                    Ok(TruthValue::Unknown)
                } else {
                    Ok(TruthValue::from_bool(apply_op(values[row].cmp(r), op)))
                }
            }
            (LeafColumn::F64 { values, nulls }, Self::F64(r)) => {
                if nulls.is_null(row) {
                    Ok(TruthValue::Unknown)
                } else {
                    // Both column values and compiled literals are canonical finite f64 (+0.0).
                    Ok(TruthValue::from_bool(apply_op(
                        values[row].total_cmp(r),
                        op,
                    )))
                }
            }
            (
                LeafColumn::String {
                    bytes,
                    offsets,
                    nulls,
                },
                Self::String(r),
            ) => {
                if nulls.is_null(row) {
                    Ok(TruthValue::Unknown)
                } else {
                    let s = &bytes[offsets[row] as usize..offsets[row + 1] as usize];
                    Ok(TruthValue::from_bool(apply_op(s.cmp(r.as_bytes()), op)))
                }
            }
            _ => Err(corrupt()),
        }
    }

    /// Compares a borrowed canonical [`RawValue`] against this compiled literal.
    fn cmp_raw(&self, raw: RawValue<'_>) -> Result<Ordering> {
        match (raw, self) {
            (RawValue::Bool(l), Self::Bool(r)) => Ok(l.cmp(r)),
            (RawValue::I64(l), Self::I64(r)) => Ok(l.cmp(r)),
            (RawValue::F64(l), Self::F64(r)) => l.partial_cmp(r).ok_or_else(corrupt),
            (RawValue::String(l), Self::String(r)) => Ok(l.as_bytes().cmp(r.as_bytes())),
            _ => Err(corrupt()),
        }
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

    /// Returns the smallest canonical literal in this non-empty set.
    pub(crate) fn first(&self) -> TypedLiteral {
        match self {
            Self::Bool(v) => TypedLiteral::Bool(v[0]),
            Self::I64(v) => TypedLiteral::I64(v[0]),
            Self::F64(v) => TypedLiteral::F64(v[0]),
            Self::String(v) => TypedLiteral::String(Arc::clone(&v[0])),
        }
    }

    /// Returns the largest canonical literal in this non-empty set.
    pub(crate) fn last(&self) -> TypedLiteral {
        match self {
            Self::Bool(v) => TypedLiteral::Bool(v[v.len() - 1]),
            Self::I64(v) => TypedLiteral::I64(v[v.len() - 1]),
            Self::F64(v) => TypedLiteral::F64(v[v.len() - 1]),
            Self::String(v) => TypedLiteral::String(Arc::clone(&v[v.len() - 1])),
        }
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

    /// Tests whether `column[row]` belongs to this sorted set under SQL 3VL.
    fn eval_column(&self, column: &LeafColumn, row: usize, negated: bool) -> Result<TruthValue> {
        let present = match (self, column) {
            (Self::Bool(set), LeafColumn::Bool { values, nulls }) => {
                if nulls.is_null(row) {
                    return Ok(TruthValue::Unknown);
                }
                set.contains(&values[row])
            }
            (Self::I64(set), LeafColumn::I64 { values, nulls }) => {
                if nulls.is_null(row) {
                    return Ok(TruthValue::Unknown);
                }
                set.binary_search(&values[row]).is_ok()
            }
            (Self::F64(set), LeafColumn::F64 { values, nulls }) => {
                if nulls.is_null(row) {
                    return Ok(TruthValue::Unknown);
                }
                let val = values[row];
                set.binary_search_by(|cand| cand.total_cmp(&val)).is_ok()
            }
            (
                Self::String(set),
                LeafColumn::String {
                    bytes,
                    offsets,
                    nulls,
                },
            ) => {
                if nulls.is_null(row) {
                    return Ok(TruthValue::Unknown);
                }
                let s = &bytes[offsets[row] as usize..offsets[row + 1] as usize];
                set.binary_search_by(|cand| cand.as_bytes().cmp(s)).is_ok()
            }
            _ => return Err(corrupt()),
        };
        Ok(TruthValue::from_bool(if negated {
            !present
        } else {
            present
        }))
    }

    /// Tests whether a stored non-NULL [`Value`] belongs to this sorted set.
    fn contains_stored(&self, target: &Value) -> Result<bool> {
        match (self, target) {
            (Self::Bool(set), Value::Bool(v)) => Ok(set.contains(v)),
            (Self::I64(set), Value::I64(v)) => Ok(set.binary_search(v).is_ok()),
            (Self::F64(set), Value::F64(v)) if v.is_finite() => {
                let canonical = if *v == 0.0 { 0.0 } else { *v };
                Ok(set
                    .binary_search_by(|cand| cand.total_cmp(&canonical))
                    .is_ok())
            }
            (Self::String(set), Value::String(v)) => Ok(set
                .binary_search_by(|cand| cand.as_bytes().cmp(v.as_bytes()))
                .is_ok()),
            _ => Err(corrupt()),
        }
    }

    /// Tests whether a compiled [`TypedLiteral`] belongs to this sorted set.
    fn contains_literal(&self, target: &TypedLiteral) -> Result<bool> {
        match (self, target) {
            (Self::Bool(set), TypedLiteral::Bool(v)) => Ok(set.contains(v)),
            (Self::I64(set), TypedLiteral::I64(v)) => Ok(set.binary_search(v).is_ok()),
            (Self::F64(set), TypedLiteral::F64(v)) => {
                Ok(set.binary_search_by(|cand| cand.total_cmp(v)).is_ok())
            }
            (Self::String(set), TypedLiteral::String(v)) => Ok(set
                .binary_search_by(|cand| cand.as_bytes().cmp(v.as_bytes()))
                .is_ok()),
            _ => Err(corrupt()),
        }
    }

    /// Computes `(start, end, is_singleton_certain)` of set elements falling
    /// within `[minimum, maximum]` for a decoded `FieldSynopsis`.
    fn range_for_values(&self, minimum: &Value, maximum: &Value) -> Result<(usize, usize, bool)> {
        match (self, minimum, maximum) {
            (Self::Bool(set), Value::Bool(min), Value::Bool(max)) => {
                Ok(slice_bounds_range(set, min, max, Ord::cmp))
            }
            (Self::I64(set), Value::I64(min), Value::I64(max)) => {
                Ok(slice_bounds_range(set, min, max, Ord::cmp))
            }
            (Self::F64(set), Value::F64(min), Value::F64(max))
                if min.is_finite() && max.is_finite() =>
            {
                let min_c = if *min == 0.0 { 0.0 } else { *min };
                let max_c = if *max == 0.0 { 0.0 } else { *max };
                Ok(slice_bounds_range(set, &min_c, &max_c, f64::total_cmp))
            }
            (Self::String(set), Value::String(min), Value::String(max)) => {
                Ok(str_slice_bounds_range(set, min.as_bytes(), max.as_bytes()))
            }
            _ => Err(corrupt()),
        }
    }

    /// Computes `(start, end, is_singleton_certain)` of set elements falling
    /// within `[minimum, maximum]` for a zero-copy `RawFieldSynopsis`.
    fn range_for_raw(
        &self,
        minimum: RawValue<'_>,
        maximum: RawValue<'_>,
    ) -> Result<(usize, usize, bool)> {
        match (self, minimum, maximum) {
            (Self::Bool(set), RawValue::Bool(min), RawValue::Bool(max)) => {
                Ok(slice_bounds_range(set, &min, &max, Ord::cmp))
            }
            (Self::I64(set), RawValue::I64(min), RawValue::I64(max)) => {
                Ok(slice_bounds_range(set, &min, &max, Ord::cmp))
            }
            (Self::F64(set), RawValue::F64(min), RawValue::F64(max)) => {
                Ok(slice_bounds_range(set, &min, &max, f64::total_cmp))
            }
            (Self::String(set), RawValue::String(min), RawValue::String(max)) => {
                Ok(str_slice_bounds_range(set, min.as_bytes(), max.as_bytes()))
            }
            _ => Err(corrupt()),
        }
    }
}

fn slice_bounds_range<T>(
    set: &[T],
    min: &T,
    max: &T,
    cmp: impl Fn(&T, &T) -> Ordering,
) -> (usize, usize, bool) {
    if cmp(max, &set[0]) == Ordering::Less || cmp(min, &set[set.len() - 1]) == Ordering::Greater {
        return (0, 0, false);
    }
    let start = set.partition_point(|cand| cmp(cand, min) == Ordering::Less);
    let end = start + set[start..].partition_point(|cand| cmp(cand, max) != Ordering::Greater);
    let certain =
        start < end && cmp(min, max) == Ordering::Equal && cmp(&set[start], min) == Ordering::Equal;
    (start, end, certain)
}

fn str_slice_bounds_range(set: &[Arc<str>], min: &[u8], max: &[u8]) -> (usize, usize, bool) {
    if max < set[0].as_bytes() || min > set[set.len() - 1].as_bytes() {
        return (0, 0, false);
    }
    let start = set.partition_point(|cand| cand.as_bytes() < min);
    let end = start + set[start..].partition_point(|cand| cand.as_bytes() <= max);
    let certain = start < end && min == max && set[start].as_bytes() == min;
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

impl CompiledFilter {
    /// Validates, NNF-normalizes, constant-folds, splits top-level `And`
    /// conjuncts, and precomputes Bloom probes in a single pass against `manifest`.
    pub(crate) fn compile(predicate: Predicate, manifest: &IndexManifest) -> Result<Self> {
        let fields = manifest.config().fields();
        let bloom_params = manifest.bloom_parameters();
        let synopsis_ordinals = manifest.synopsis_ordinals();
        let leaf_ordinals = manifest.leaf_field_ordinals();
        let ctx = CompileCtx {
            fields,
            bloom_params,
            synopsis_ordinals,
            leaf_ordinals,
        };
        let mut nodes = 0_usize;
        match compile_nnf(predicate, false, 1, &mut nodes, &ctx)? {
            NnfNode::Const(false) => Ok(Self::Unsatisfiable),
            NnfNode::Const(true) => Ok(Self::MatchAll),
            NnfNode::Expr(expression) => {
                let mut tree_key_mask = 0_u16;
                for field_id in manifest.config().tree_key_fields() {
                    let bit = usize::from(field_id.0);
                    if bit < MAX_FIELDS {
                        tree_key_mask |= 1_u16 << bit;
                    }
                }
                let split = split_top_level_and(expression, tree_key_mask);
                Ok(Self::Expr(CompiledPredicate {
                    tree_only: split.tree_only,
                    mixed: split.mixed,
                    leaf_only: split.leaf_only,
                    #[cfg(test)]
                    field_count: fields.len(),
                    leaf_field_count: manifest.leaf_field_schemas().len(),
                    synopsis_field_count: manifest.synopsis_field_indices().len(),
                }))
            }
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

    /// Extracts the shared pure-leaf predicate when no mixed conjuncts exist,
    /// without cloning any AST nodes.
    pub(crate) fn into_shared_leaf_predicate(self) -> Option<CompiledPredicate> {
        match self {
            Self::Unsatisfiable | Self::MatchAll => None,
            Self::Expr(predicate) => {
                debug_assert!(predicate.mixed.is_none());
                predicate.leaf_only.map(|leaf| CompiledPredicate {
                    tree_only: None,
                    mixed: None,
                    leaf_only: Some(leaf),
                    #[cfg(test)]
                    field_count: predicate.field_count,
                    leaf_field_count: predicate.leaf_field_count,
                    synopsis_field_count: predicate.synopsis_field_count,
                })
            }
        }
    }

    /// Returns whether some record in a tree with canonical `tree_values` could
    /// evaluate this filter to SQL `TRUE`, without allocating a specialized AST.
    pub(crate) fn can_match_tree_literals(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[TypedLiteral],
    ) -> Result<bool> {
        match self {
            Self::Unsatisfiable => Ok(false),
            Self::MatchAll => Ok(true),
            Self::Expr(predicate) => {
                if let Some(tree) = &predicate.tree_only
                    && !tree.can_match_tree_literals(ordinals, tree_values)?
                {
                    return Ok(false);
                }
                if let Some(mixed) = &predicate.mixed
                    && !mixed.can_match_tree_literals(ordinals, tree_values)?
                {
                    return Ok(false);
                }
                Ok(true)
            }
        }
    }

    /// Returns whether a decoded `TreeKey` satisfies the pure Tree Key
    /// conjuncts (for non-mixed filters during range enumeration, avoiding AST
    /// cloning completely).
    pub(crate) fn matches_tree_key(
        &self,
        tree_key: &TreeKey,
        tree_key_types: &[DataType],
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
    ) -> Result<bool> {
        match self {
            Self::Unsatisfiable => Ok(false),
            Self::MatchAll => Ok(true),
            Self::Expr(predicate) => {
                if !predicate.references_tree_key() {
                    return Ok(true);
                }
                let tree_values = tree_key.values(tree_key_types)?;
                if let Some(tree) = &predicate.tree_only
                    && !tree.can_match_tree_values(ordinals, &tree_values)?
                {
                    return Ok(false);
                }
                if let Some(mixed) = &predicate.mixed
                    && !mixed.can_match_tree_values(ordinals, &tree_values)?
                {
                    return Ok(false);
                }
                Ok(true)
            }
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
            Self::Expr(predicate) => {
                if !predicate.references_tree_key() {
                    return Ok(Self::Expr(predicate.clone()));
                }
                let tree_values = tree_key.values(tree_key_types)?;
                if let Some(tree) = &predicate.tree_only
                    && !tree.can_match_tree_values(ordinals, &tree_values)?
                {
                    return Ok(Self::Unsatisfiable);
                }
                let specialized_mixed = match &predicate.mixed {
                    None => None,
                    Some(mixed) => match mixed.specialize_tree_values(ordinals, &tree_values)? {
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
                        push_and_child(&mut combined, expr);
                        push_and_child(&mut combined, (**leaf).clone());
                        Some(Arc::new(CompiledExpression::And(Arc::from(combined))))
                    }
                };
                Ok(Self::Expr(CompiledPredicate {
                    tree_only: None,
                    mixed: None,
                    leaf_only,
                    #[cfg(test)]
                    field_count: predicate.field_count,
                    leaf_field_count: predicate.leaf_field_count,
                    synopsis_field_count: predicate.synopsis_field_count,
                }))
            }
        }
    }

    /// Evaluates whether exact stored fields satisfy this filter.
    #[cfg(test)]
    pub(crate) fn matches(&self, fields: &[Value]) -> Result<bool> {
        match self {
            Self::Unsatisfiable => Ok(false),
            Self::MatchAll => Ok(true),
            Self::Expr(predicate) => predicate.matches(fields),
        }
    }

    /// Evaluates the exact SQL three-valued truth of this filter.
    #[cfg(test)]
    #[cfg(test)]
    fn evaluate_truth(&self, fields: &[Value]) -> Result<TruthValue> {
        match self {
            Self::Unsatisfiable => Ok(TruthValue::False),
            Self::MatchAll => Ok(TruthValue::True),
            Self::Expr(predicate) => predicate.evaluate_truth(fields),
        }
    }

    /// Classifies a leaf using its exact count and conservative synopsis.
    #[cfg(test)]
    pub(crate) fn classify(
        &self,
        synopsis: &PartitionSynopsis,
        entry_count: u32,
    ) -> Result<SynopsisClassification> {
        match self {
            Self::Unsatisfiable => Ok(SynopsisClassification::NoMatch),
            Self::MatchAll => {
                if entry_count == 0 {
                    Ok(SynopsisClassification::NoMatch)
                } else {
                    Ok(SynopsisClassification::AllMatch)
                }
            }
            Self::Expr(predicate) => predicate.classify(synopsis, entry_count),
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
}

impl CompiledPredicate {
    /// Returns whether this predicate still references any Tree Key field.
    #[must_use]
    pub(crate) const fn references_tree_key(&self) -> bool {
        self.tree_only.is_some() || self.mixed.is_some()
    }

    /// Returns the pure-Tree-Key and mixed subtrees relevant to Tree Key planning.
    #[must_use]
    pub(crate) fn tree_plan_expressions(
        &self,
    ) -> (Option<&CompiledExpression>, Option<&CompiledExpression>) {
        (self.tree_only.as_deref(), self.mixed.as_deref())
    }

    /// Evaluates whether row `row` of compact columnar non-Tree-Key fields
    /// satisfies this specialized residual leaf predicate.
    ///
    /// SQL `FALSE` and `UNKNOWN` both reject a record. A column count mismatch,
    /// column type mismatch, or unspecialized Tree Key reference fails closed
    /// as `Corruption`.
    #[inline]
    pub(crate) fn matches_leaf_row(&self, columns: &LeafColumns, row: usize) -> Result<bool> {
        if columns.len() != self.leaf_field_count
            || self.tree_only.is_some()
            || self.mixed.is_some()
        {
            return Err(corrupt());
        }
        let Some(leaf) = &self.leaf_only else {
            return Ok(true);
        };
        Ok(leaf.evaluate_columnar(columns, row)? == TruthValue::True)
    }

    /// Returns whether exact stored fields satisfy this residual predicate.
    ///
    /// SQL `FALSE` and `UNKNOWN` both reject a record. A wrong projection
    /// length or domain mismatch fails closed as `Corruption`.
    #[cfg(test)]
    pub(crate) fn matches(&self, fields: &[Value]) -> Result<bool> {
        Ok(self.evaluate_truth(fields)? == TruthValue::True)
    }

    /// Classifies a leaf using its exact count and decoded conservative synopsis.
    pub(crate) fn classify(
        &self,
        synopsis: &PartitionSynopsis,
        entry_count: u32,
    ) -> Result<SynopsisClassification> {
        self.classify_views(synopsis.fields(), entry_count)
    }

    /// Classifies a leaf directly over zero-copy borrowed [`RawFieldSynopsis`]
    /// views parsed from raw persisted wire bytes.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "called by PartitionSynopsis::classify_raw in Wave 2"
        )
    )]
    pub(crate) fn classify_raw_fields(
        &self,
        fields: &[RawFieldSynopsis<'_>],
        entry_count: u32,
    ) -> Result<SynopsisClassification> {
        self.classify_views(fields, entry_count)
    }

    fn classify_views<F: SynopsisFieldView>(
        &self,
        fields: &[F],
        entry_count: u32,
    ) -> Result<SynopsisClassification> {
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

        let mut possible = TruthSet::TRUE;
        for expr in [
            self.tree_only.as_deref(),
            self.mixed.as_deref(),
            self.leaf_only.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            possible = possible.and(expr.possible_truths(fields)?);
        }
        if !possible.contains(TruthValue::True) {
            Ok(SynopsisClassification::NoMatch)
        } else if possible == TruthSet::TRUE {
            Ok(SynopsisClassification::AllMatch)
        } else {
            Ok(SynopsisClassification::MayMatch)
        }
    }

    #[cfg(test)]
    fn evaluate_truth(&self, fields: &[Value]) -> Result<TruthValue> {
        if fields.len() != self.field_count {
            return Err(corrupt());
        }
        // Fast path for specialized production predicates (`tree_only` and `mixed` are None).
        if self.tree_only.is_none()
            && self.mixed.is_none()
            && let Some(leaf) = &self.leaf_only
        {
            return leaf.evaluate(fields);
        }
        let mut result = TruthValue::True;
        for expr in [
            self.tree_only.as_deref(),
            self.mixed.as_deref(),
            self.leaf_only.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            match expr.evaluate(fields)? {
                TruthValue::False => return Ok(TruthValue::False),
                TruthValue::Unknown => result = TruthValue::Unknown,
                TruthValue::True => {}
            }
        }
        Ok(result)
    }
}

fn compute_bloom_probes(
    value: RawValue<'_>,
    parameters: Option<BloomParameters>,
) -> Option<Arc<[BloomProbe]>> {
    parameters.map(|parameters| {
        let mut probes = Vec::with_capacity(usize::from(parameters.hash_count()));
        append_bloom_probes(value, parameters, &mut probes);
        Arc::from(probes)
    })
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
    /// Non-empty membership test (`field IN (values)`).
    In {
        field: usize,
        leaf_col: Option<NonZeroU8>,
        slot: SynopsisSlot,
        values: Arc<CompiledIn>,
    },
    /// Non-empty negated membership test (`field NOT IN (values)`).
    NotIn {
        field: usize,
        leaf_col: Option<NonZeroU8>,
        slot: SynopsisSlot,
        values: Arc<CompiledIn>,
    },
    /// `field IS NULL` (only emitted for nullable non-Tree-Key fields).
    IsNull {
        field: usize,
        leaf_col: Option<NonZeroU8>,
        slot: SynopsisSlot,
    },
    /// `field IS NOT NULL` (only emitted for nullable non-Tree-Key fields).
    IsNotNull {
        field: usize,
        leaf_col: Option<NonZeroU8>,
        slot: SynopsisSlot,
    },
}

/// Intermediate result during NNF compilation and Tree Key specialization.
enum NnfNode {
    Const(bool),
    Expr(CompiledExpression),
}

struct CompileCtx<'a> {
    fields: &'a [FieldSchema],
    bloom_params: &'a [Option<BloomParameters>],
    synopsis_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    leaf_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
}

impl<'a> CompileCtx<'a> {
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

fn check_limits(depth: usize, nodes: &mut usize) -> Result<()> {
    *nodes = nodes.checked_add(1).ok_or_else(Error::invalid_argument)?;
    if depth > Predicate::MAX_DEPTH || *nodes > Predicate::MAX_NODES {
        return Err(Error::invalid_argument());
    }
    Ok(())
}

/// Validates a dead sibling subtree after an `And`/`Or` short-circuited to an
/// absorbing constant so invalid caller expressions still fail closed.
fn validate_only(
    predicate: &Predicate,
    depth: usize,
    nodes: &mut usize,
    fields: &[FieldSchema],
) -> Result<()> {
    check_limits(depth, nodes)?;
    match predicate {
        Predicate::And(children) | Predicate::Or(children) => {
            for child in children {
                validate_only(child, depth + 1, nodes, fields)?;
            }
            Ok(())
        }
        Predicate::Not(child) => validate_only(child, depth + 1, nodes, fields),
        Predicate::Compare { field, value, .. } => {
            let schema = fields
                .get(usize::from(field.0))
                .ok_or_else(Error::invalid_argument)?;
            validate_caller_non_null(value, schema.data_type())
        }
        Predicate::In { field, values } => {
            let schema = fields
                .get(usize::from(field.0))
                .ok_or_else(Error::invalid_argument)?;
            if values.len() > Predicate::MAX_IN_VALUES {
                return Err(Error::invalid_argument());
            }
            for value in values {
                validate_caller_non_null(value, schema.data_type())?;
            }
            Ok(())
        }
        Predicate::IsNull(field) | Predicate::IsNotNull(field) => fields
            .get(usize::from(field.0))
            .map(|_| ())
            .ok_or_else(Error::invalid_argument),
    }
}

fn validate_caller_non_null(value: &Value, data_type: DataType) -> Result<()> {
    match (data_type, value) {
        (DataType::Bool, Value::Bool(_)) | (DataType::I64, Value::I64(_)) => Ok(()),
        (DataType::F64, Value::F64(v)) if v.is_finite() => Ok(()),
        (DataType::String, Value::String(v)) if v.len() <= MAX_STRING_BYTES => Ok(()),
        _ => Err(Error::invalid_argument()),
    }
}

/// Validates and compiles a public [`Predicate`] into constant-folded SQL-3VL
/// NNF in a single traversal.
fn compile_nnf(
    predicate: Predicate,
    negated: bool,
    depth: usize,
    nodes: &mut usize,
    ctx: &CompileCtx<'_>,
) -> Result<NnfNode> {
    check_limits(depth, nodes)?;
    match predicate {
        Predicate::Not(child) => compile_nnf(*child, !negated, depth + 1, nodes, ctx),
        Predicate::And(children) => {
            if negated {
                compile_or(children, true, depth + 1, nodes, ctx)
            } else {
                compile_and(children, false, depth + 1, nodes, ctx)
            }
        }
        Predicate::Or(children) => {
            if negated {
                compile_and(children, true, depth + 1, nodes, ctx)
            } else {
                compile_or(children, false, depth + 1, nodes, ctx)
            }
        }
        Predicate::IsNull(field) => compile_null_check(usize::from(field.0), !negated, ctx),
        Predicate::IsNotNull(field) => compile_null_check(usize::from(field.0), negated, ctx),
        Predicate::Compare { field, op, value } => {
            let idx = usize::from(field.0);
            let schema = ctx.fields.get(idx).ok_or_else(Error::invalid_argument)?;
            let literal = TypedLiteral::from_caller(value, schema.data_type())?;
            let op = if negated { invert_op(op) } else { op };
            if !schema.is_nullable()
                && let Some(constant) = fold_non_null_compare(op, &literal)
            {
                return Ok(NnfNode::Const(constant));
            }
            let bloom_probes = if matches!(op, CompareOp::Eq | CompareOp::NotEq) {
                compute_bloom_probes(literal.as_raw(), ctx.bloom_params[idx])
            } else {
                None
            };
            Ok(NnfNode::Expr(CompiledExpression::Compare {
                field: idx,
                leaf_col: ctx.leaf_col(idx),
                slot: ctx.synopsis_slot(idx, schema.is_nullable()),
                op,
                value: literal,
                bloom_probes,
            }))
        }
        Predicate::In { field, values } => {
            let idx = usize::from(field.0);
            let schema = ctx.fields.get(idx).ok_or_else(Error::invalid_argument)?;
            if values.len() > Predicate::MAX_IN_VALUES {
                return Err(Error::invalid_argument());
            }
            if values.is_empty() {
                // SQL: `x IN ()` is FALSE even when `x` is NULL, so `NOT(x IN ())` is TRUE.
                return Ok(NnfNode::Const(negated));
            }
            compile_in(idx, schema, values, negated, ctx)
        }
    }
}

fn compile_in(
    idx: usize,
    schema: &FieldSchema,
    values: Vec<Value>,
    negated: bool,
    ctx: &CompileCtx<'_>,
) -> Result<NnfNode> {
    let data_type = schema.data_type();
    let leaf_col = ctx.leaf_col(idx);
    let slot = ctx.synopsis_slot(idx, schema.is_nullable());
    let bloom_params = ctx.bloom_params[idx];

    match data_type {
        DataType::Bool => {
            let mut has_false = false;
            let mut has_true = false;
            for value in values {
                match value {
                    Value::Bool(false) => has_false = true,
                    Value::Bool(true) => has_true = true,
                    _ => return Err(Error::invalid_argument()),
                }
            }
            if has_false && has_true {
                if !schema.is_nullable() {
                    return Ok(NnfNode::Const(!negated));
                }
                let bloom = build_in_bloom(bloom_params, 2, |params, out| {
                    append_bloom_probes(RawValue::Bool(false), params, out);
                    append_bloom_probes(RawValue::Bool(true), params, out);
                });
                let compiled =
                    CompiledIn::from_parts(TypedSet::Bool(Box::from([false, true])), bloom);
                return Ok(NnfNode::Expr(make_in_expr(
                    idx, leaf_col, slot, compiled, negated,
                )));
            }
            let single = has_true;
            let op = if negated {
                CompareOp::NotEq
            } else {
                CompareOp::Eq
            };
            let bloom_probes = compute_bloom_probes(RawValue::Bool(single), bloom_params);
            Ok(NnfNode::Expr(CompiledExpression::Compare {
                field: idx,
                leaf_col,
                slot,
                op,
                value: TypedLiteral::Bool(single),
                bloom_probes,
            }))
        }
        DataType::I64 => {
            let mut sorted = Vec::with_capacity(values.len());
            for value in values {
                let Value::I64(v) = value else {
                    return Err(Error::invalid_argument());
                };
                sorted.push(v);
            }
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.len() == 1 {
                let single = sorted[0];
                let op = if negated {
                    CompareOp::NotEq
                } else {
                    CompareOp::Eq
                };
                let bloom_probes = compute_bloom_probes(RawValue::I64(single), bloom_params);
                return Ok(NnfNode::Expr(CompiledExpression::Compare {
                    field: idx,
                    leaf_col,
                    slot,
                    op,
                    value: TypedLiteral::I64(single),
                    bloom_probes,
                }));
            }
            let bloom = build_in_bloom(bloom_params, sorted.len(), |params, out| {
                for &v in &sorted {
                    append_bloom_probes(RawValue::I64(v), params, out);
                }
            });
            let compiled = CompiledIn::from_parts(TypedSet::I64(sorted.into_boxed_slice()), bloom);
            Ok(NnfNode::Expr(make_in_expr(
                idx, leaf_col, slot, compiled, negated,
            )))
        }
        DataType::F64 => {
            let mut sorted = Vec::with_capacity(values.len());
            for value in values {
                let Value::F64(v) = value else {
                    return Err(Error::invalid_argument());
                };
                if !v.is_finite() {
                    return Err(Error::invalid_argument());
                }
                sorted.push(if v == 0.0 { 0.0 } else { v });
            }
            sorted.sort_unstable_by(f64::total_cmp);
            sorted.dedup_by(|a, b| a.total_cmp(b) == Ordering::Equal);
            if sorted.len() == 1 {
                let single = sorted[0];
                let op = if negated {
                    CompareOp::NotEq
                } else {
                    CompareOp::Eq
                };
                let bloom_probes = compute_bloom_probes(RawValue::F64(single), bloom_params);
                return Ok(NnfNode::Expr(CompiledExpression::Compare {
                    field: idx,
                    leaf_col,
                    slot,
                    op,
                    value: TypedLiteral::F64(single),
                    bloom_probes,
                }));
            }
            let bloom = build_in_bloom(bloom_params, sorted.len(), |params, out| {
                for &v in &sorted {
                    append_bloom_probes(RawValue::F64(v), params, out);
                }
            });
            let compiled = CompiledIn::from_parts(TypedSet::F64(sorted.into_boxed_slice()), bloom);
            Ok(NnfNode::Expr(make_in_expr(
                idx, leaf_col, slot, compiled, negated,
            )))
        }
        DataType::String => {
            let mut sorted = Vec::with_capacity(values.len());
            for value in values {
                let Value::String(v) = value else {
                    return Err(Error::invalid_argument());
                };
                if v.len() > MAX_STRING_BYTES {
                    return Err(Error::invalid_argument());
                }
                sorted.push(v);
            }
            sorted.sort_unstable_by(|l, r| l.as_bytes().cmp(r.as_bytes()));
            sorted.dedup();
            if sorted.len() == 1 {
                let single = sorted.pop().ok_or_else(Error::invalid_argument)?;
                let op = if negated {
                    CompareOp::NotEq
                } else {
                    CompareOp::Eq
                };
                let bloom_probes = compute_bloom_probes(RawValue::String(&single), bloom_params);
                return Ok(NnfNode::Expr(CompiledExpression::Compare {
                    field: idx,
                    leaf_col,
                    slot,
                    op,
                    value: TypedLiteral::String(Arc::from(single)),
                    bloom_probes,
                }));
            }
            let bloom = build_in_bloom(bloom_params, sorted.len(), |params, out| {
                for v in &sorted {
                    append_bloom_probes(RawValue::String(v), params, out);
                }
            });
            let boxed: Box<[Arc<str>]> = sorted.into_iter().map(Arc::<str>::from).collect();
            let compiled = CompiledIn::from_parts(TypedSet::String(boxed), bloom);
            Ok(NnfNode::Expr(make_in_expr(
                idx, leaf_col, slot, compiled, negated,
            )))
        }
    }
}

fn make_in_expr(
    field: usize,
    leaf_col: Option<NonZeroU8>,
    slot: SynopsisSlot,
    values: CompiledIn,
    negated: bool,
) -> CompiledExpression {
    let values = Arc::new(values);
    if negated {
        CompiledExpression::NotIn {
            field,
            leaf_col,
            slot,
            values,
        }
    } else {
        CompiledExpression::In {
            field,
            leaf_col,
            slot,
            values,
        }
    }
}

fn build_in_bloom(
    parameters: Option<BloomParameters>,
    count: usize,
    fill: impl FnOnce(BloomParameters, &mut Vec<BloomProbe>),
) -> Option<(Box<[BloomProbe]>, u8)> {
    parameters.map(|params| {
        let hash_count = params.hash_count();
        let mut probes = Vec::with_capacity(count * usize::from(hash_count));
        fill(params, &mut probes);
        (probes.into_boxed_slice(), hash_count)
    })
}

fn compile_and(
    children: Vec<Predicate>,
    negated: bool,
    depth: usize,
    nodes: &mut usize,
    ctx: &CompileCtx<'_>,
) -> Result<NnfNode> {
    let mut flattened = Vec::with_capacity(children.len());
    let mut iter = children.into_iter();
    while let Some(child) = iter.next() {
        match compile_nnf(child, negated, depth, nodes, ctx)? {
            NnfNode::Const(false) => {
                for rest in iter {
                    validate_only(&rest, depth, nodes, ctx.fields)?;
                }
                return Ok(NnfNode::Const(false));
            }
            NnfNode::Const(true) => {}
            NnfNode::Expr(expr) => push_and_child(&mut flattened, expr),
        }
    }
    Ok(finalize_and(flattened))
}

fn compile_or(
    children: Vec<Predicate>,
    negated: bool,
    depth: usize,
    nodes: &mut usize,
    ctx: &CompileCtx<'_>,
) -> Result<NnfNode> {
    let mut flattened = Vec::with_capacity(children.len());
    let mut iter = children.into_iter();
    while let Some(child) = iter.next() {
        match compile_nnf(child, negated, depth, nodes, ctx)? {
            NnfNode::Const(true) => {
                for rest in iter {
                    validate_only(&rest, depth, nodes, ctx.fields)?;
                }
                return Ok(NnfNode::Const(true));
            }
            NnfNode::Const(false) => {}
            NnfNode::Expr(expr) => push_or_child(&mut flattened, expr),
        }
    }
    Ok(finalize_or(flattened))
}

fn push_and_child(out: &mut Vec<CompiledExpression>, expr: CompiledExpression) {
    match expr {
        CompiledExpression::And(nested) => out.extend(nested.iter().cloned()),
        other => out.push(other),
    }
}

fn push_or_child(out: &mut Vec<CompiledExpression>, expr: CompiledExpression) {
    match expr {
        CompiledExpression::Or(nested) => out.extend(nested.iter().cloned()),
        other => out.push(other),
    }
}

fn finalize_and(mut children: Vec<CompiledExpression>) -> NnfNode {
    match children.len() {
        0 => NnfNode::Const(true),
        1 => match children.pop() {
            Some(single) => NnfNode::Expr(single),
            None => NnfNode::Const(true),
        },
        _ => NnfNode::Expr(CompiledExpression::And(Arc::from(children))),
    }
}

fn finalize_or(mut children: Vec<CompiledExpression>) -> NnfNode {
    match children.len() {
        0 => NnfNode::Const(false),
        1 => match children.pop() {
            Some(single) => NnfNode::Expr(single),
            None => NnfNode::Const(false),
        },
        _ => NnfNode::Expr(CompiledExpression::Or(Arc::from(children))),
    }
}

fn compile_null_check(field: usize, is_null: bool, ctx: &CompileCtx<'_>) -> Result<NnfNode> {
    let schema = ctx.fields.get(field).ok_or_else(Error::invalid_argument)?;
    if !schema.is_nullable() {
        return Ok(NnfNode::Const(!is_null));
    }
    let leaf_col = ctx.leaf_col(field);
    let slot = ctx.synopsis_slot(field, true);
    Ok(NnfNode::Expr(if is_null {
        CompiledExpression::IsNull {
            field,
            leaf_col,
            slot,
        }
    } else {
        CompiledExpression::IsNotNull {
            field,
            leaf_col,
            slot,
        }
    }))
}

/// Top-level `And` conjuncts partitioned by field ownership.
struct SplitConjuncts {
    tree_only: Option<Arc<CompiledExpression>>,
    mixed: Option<Arc<CompiledExpression>>,
    leaf_only: Option<Arc<CompiledExpression>>,
}

/// Partitions a compiled NNF root expression at top-level `And` into pure
/// Tree Key, mixed Tree Key + leaf, and pure leaf conjuncts.
fn split_top_level_and(expression: CompiledExpression, tree_key_mask: u16) -> SplitConjuncts {
    if tree_key_mask == 0 {
        return SplitConjuncts {
            tree_only: None,
            mixed: None,
            leaf_only: Some(Arc::new(expression)),
        };
    }
    let mut tree_only = Vec::new();
    let mut mixed = Vec::new();
    let mut leaf_only = Vec::new();
    let classify_conjunct = |conjunct: CompiledExpression,
                             tree_only: &mut Vec<CompiledExpression>,
                             mixed: &mut Vec<CompiledExpression>,
                             leaf_only: &mut Vec<CompiledExpression>| {
        let mask = conjunct.field_mask();
        let has_tk = (mask & tree_key_mask) != 0;
        let has_leaf = (mask & !tree_key_mask) != 0;
        match (has_tk, has_leaf) {
            (true, false) => tree_only.push(conjunct),
            (true, true) => mixed.push(conjunct),
            (false, _) => leaf_only.push(conjunct),
        }
    };
    match expression {
        CompiledExpression::And(children) => {
            for child in children.iter().cloned() {
                classify_conjunct(child, &mut tree_only, &mut mixed, &mut leaf_only);
            }
        }
        single => classify_conjunct(single, &mut tree_only, &mut mixed, &mut leaf_only),
    }
    let wrap = |mut items: Vec<CompiledExpression>| match items.len() {
        0 => None,
        1 => items.pop().map(Arc::new),
        _ => Some(Arc::new(CompiledExpression::And(Arc::from(items)))),
    };
    SplitConjuncts {
        tree_only: wrap(tree_only),
        mixed: wrap(mixed),
        leaf_only: wrap(leaf_only),
    }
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

impl CompiledExpression {
    /// Returns the bitmask of schema field positions referenced by this subtree.
    fn field_mask(&self) -> u16 {
        match self {
            Self::And(children) | Self::Or(children) => children
                .iter()
                .fold(0_u16, |mask, child| mask | child.field_mask()),
            Self::Compare { field, .. }
            | Self::In { field, .. }
            | Self::NotIn { field, .. }
            | Self::IsNull { field, .. }
            | Self::IsNotNull { field, .. } => 1_u16 << (*field as u32),
        }
    }

    fn can_match_tree_literals(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[TypedLiteral],
    ) -> Result<bool> {
        match self {
            Self::And(children) => {
                for child in children.iter() {
                    if !child.can_match_tree_literals(ordinals, tree_values)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Or(children) => {
                for child in children.iter() {
                    if child.can_match_tree_literals(ordinals, tree_values)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Self::Compare {
                field, op, value, ..
            } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    let ordering = stored.cmp_same_domain(value).ok_or_else(corrupt)?;
                    Ok(apply_op(ordering, *op))
                }
                None => Ok(true),
            },
            Self::In { field, values, .. } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    values.contains_literal(stored)
                }
                None => Ok(true),
            },
            Self::NotIn { field, values, .. } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(!values.contains_literal(stored)?)
                }
                None => Ok(true),
            },
            // Tree Key fields are non-nullable; `compile_null_check` already folded them away.
            Self::IsNull { .. } | Self::IsNotNull { .. } => Ok(true),
        }
    }

    fn can_match_tree_values(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[Value],
    ) -> Result<bool> {
        match self {
            Self::And(children) => {
                for child in children.iter() {
                    if !child.can_match_tree_values(ordinals, tree_values)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Or(children) => {
                for child in children.iter() {
                    if child.can_match_tree_values(ordinals, tree_values)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Self::Compare {
                field, op, value, ..
            } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(apply_op(value.cmp_stored(stored)?, *op))
                }
                None => Ok(true),
            },
            Self::In { field, values, .. } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    values.contains_stored(stored)
                }
                None => Ok(true),
            },
            Self::NotIn { field, values, .. } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(!values.contains_stored(stored)?)
                }
                None => Ok(true),
            },
            // Tree Key fields are non-nullable; `compile_null_check` already folded them away.
            Self::IsNull { .. } | Self::IsNotNull { .. } => Ok(true),
        }
    }

    fn specialize_tree_values(
        &self,
        ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
        tree_values: &[Value],
    ) -> Result<NnfNode> {
        match self {
            Self::And(children) => {
                let mut residual = Vec::with_capacity(children.len());
                for child in children.iter() {
                    match child.specialize_tree_values(ordinals, tree_values)? {
                        NnfNode::Const(false) => return Ok(NnfNode::Const(false)),
                        NnfNode::Const(true) => {}
                        NnfNode::Expr(expr) => push_and_child(&mut residual, expr),
                    }
                }
                Ok(finalize_and(residual))
            }
            Self::Or(children) => {
                let mut residual = Vec::with_capacity(children.len());
                for child in children.iter() {
                    match child.specialize_tree_values(ordinals, tree_values)? {
                        NnfNode::Const(true) => return Ok(NnfNode::Const(true)),
                        NnfNode::Const(false) => {}
                        NnfNode::Expr(expr) => push_or_child(&mut residual, expr),
                    }
                }
                Ok(finalize_or(residual))
            }
            Self::Compare {
                field, op, value, ..
            } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(NnfNode::Const(apply_op(value.cmp_stored(stored)?, *op)))
                }
                None => Ok(NnfNode::Expr(self.clone())),
            },
            Self::In { field, values, .. } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(NnfNode::Const(values.contains_stored(stored)?))
                }
                None => Ok(NnfNode::Expr(self.clone())),
            },
            Self::NotIn { field, values, .. } => match tree_ordinal(ordinals, *field) {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(NnfNode::Const(!values.contains_stored(stored)?))
                }
                None => Ok(NnfNode::Expr(self.clone())),
            },
            // Tree Key fields are non-nullable; `compile_null_check` already folded them away.
            Self::IsNull { .. } | Self::IsNotNull { .. } => Ok(NnfNode::Expr(self.clone())),
        }
    }

    /// Evaluates one NNF node directly against compact columnar non-Tree-Key
    /// fields under SQL three-valued truth tables.
    fn evaluate_columnar(&self, columns: &LeafColumns, row: usize) -> Result<TruthValue> {
        match self {
            Self::And(children) => {
                let mut result = TruthValue::True;
                for child in children.iter() {
                    match child.evaluate_columnar(columns, row)? {
                        TruthValue::False => return Ok(TruthValue::False),
                        TruthValue::Unknown => result = TruthValue::Unknown,
                        TruthValue::True => {}
                    }
                }
                Ok(result)
            }
            Self::Or(children) => {
                let mut result = TruthValue::False;
                for child in children.iter() {
                    match child.evaluate_columnar(columns, row)? {
                        TruthValue::True => return Ok(TruthValue::True),
                        TruthValue::Unknown => result = TruthValue::Unknown,
                        TruthValue::False => {}
                    }
                }
                Ok(result)
            }
            Self::Compare {
                leaf_col,
                op,
                value,
                ..
            } => {
                let col_idx = usize::from(leaf_col.ok_or_else(corrupt)?.get() - 1);
                value.eval_column(columns.column(col_idx), row, *op)
            }
            Self::In {
                leaf_col, values, ..
            } => {
                let col_idx = usize::from(leaf_col.ok_or_else(corrupt)?.get() - 1);
                values
                    .values
                    .eval_column(columns.column(col_idx), row, false)
            }
            Self::NotIn {
                leaf_col, values, ..
            } => {
                let col_idx = usize::from(leaf_col.ok_or_else(corrupt)?.get() - 1);
                values
                    .values
                    .eval_column(columns.column(col_idx), row, true)
            }
            Self::IsNull { leaf_col, .. } => {
                let col_idx = usize::from(leaf_col.ok_or_else(corrupt)?.get() - 1);
                Ok(TruthValue::from_bool(columns.column(col_idx).is_null(row)))
            }
            Self::IsNotNull { leaf_col, .. } => {
                let col_idx = usize::from(leaf_col.ok_or_else(corrupt)?.get() - 1);
                Ok(TruthValue::from_bool(!columns.column(col_idx).is_null(row)))
            }
        }
    }

    /// Evaluates one NNF node with SQL three-valued truth tables.
    ///
    /// Field indexes were bounded against the schema at compile time and the
    /// caller checked the projection length, so indexing stays in bounds.
    #[cfg(test)]
    fn evaluate(&self, fields: &[Value]) -> Result<TruthValue> {
        match self {
            Self::And(children) => {
                let mut result = TruthValue::True;
                for child in children.iter() {
                    match child.evaluate(fields)? {
                        TruthValue::False => return Ok(TruthValue::False),
                        TruthValue::Unknown => result = TruthValue::Unknown,
                        TruthValue::True => {}
                    }
                }
                Ok(result)
            }
            Self::Or(children) => {
                let mut result = TruthValue::False;
                for child in children.iter() {
                    match child.evaluate(fields)? {
                        TruthValue::True => return Ok(TruthValue::True),
                        TruthValue::Unknown => result = TruthValue::Unknown,
                        TruthValue::False => {}
                    }
                }
                Ok(result)
            }
            Self::Compare {
                field, op, value, ..
            } => {
                let stored = &fields[*field];
                if matches!(stored, Value::Null) {
                    return Ok(TruthValue::Unknown);
                }
                Ok(TruthValue::from_bool(apply_op(
                    value.cmp_stored(stored)?,
                    *op,
                )))
            }
            Self::In { field, values, .. } => values.evaluate(&fields[*field], false),
            Self::NotIn { field, values, .. } => values.evaluate(&fields[*field], true),
            Self::IsNull { field, .. } => {
                Ok(TruthValue::from_bool(matches!(fields[*field], Value::Null)))
            }
            Self::IsNotNull { field, .. } => Ok(TruthValue::from_bool(!matches!(
                fields[*field],
                Value::Null
            ))),
        }
    }

    /// Evaluates this NNF expression over every truth value allowed by `fields`.
    fn possible_truths<F: SynopsisFieldView>(&self, fields: &[F]) -> Result<TruthSet> {
        match self {
            Self::And(children) => children.iter().try_fold(TruthSet::TRUE, |left, child| {
                Ok(left.and(child.possible_truths(fields)?))
            }),
            Self::Or(children) => children.iter().try_fold(TruthSet::FALSE, |left, child| {
                Ok(left.or(child.possible_truths(fields)?))
            }),
            Self::Compare {
                slot,
                op,
                value,
                bloom_probes,
                ..
            } => match *slot {
                SynopsisSlot::Slot(index) => {
                    let field_synopsis = fields.get(usize::from(index)).ok_or_else(corrupt)?;
                    compare_truths(field_synopsis, *op, value, bloom_probes.as_deref())
                }
                SynopsisSlot::Unindexed { nullable } => Ok(unindexed_compare_truths(nullable)),
            },
            Self::In { slot, values, .. } => match *slot {
                SynopsisSlot::Slot(index) => {
                    let field_synopsis = fields.get(usize::from(index)).ok_or_else(corrupt)?;
                    in_truths(field_synopsis, values, false)
                }
                SynopsisSlot::Unindexed { nullable } => Ok(unindexed_compare_truths(nullable)),
            },
            Self::NotIn { slot, values, .. } => match *slot {
                SynopsisSlot::Slot(index) => {
                    let field_synopsis = fields.get(usize::from(index)).ok_or_else(corrupt)?;
                    in_truths(field_synopsis, values, true)
                }
                SynopsisSlot::Unindexed { nullable } => Ok(unindexed_compare_truths(nullable)),
            },
            Self::IsNull { slot, .. } => match *slot {
                SynopsisSlot::Slot(index) => {
                    let field_synopsis = fields.get(usize::from(index)).ok_or_else(corrupt)?;
                    Ok(presence_truths(
                        field_synopsis.has_null(),
                        field_synopsis.has_non_null(),
                    ))
                }
                SynopsisSlot::Unindexed { .. } => Ok(TruthSet::TRUE_OR_FALSE),
            },
            Self::IsNotNull { slot, .. } => match *slot {
                SynopsisSlot::Slot(index) => {
                    let field_synopsis = fields.get(usize::from(index)).ok_or_else(corrupt)?;
                    Ok(presence_truths(
                        field_synopsis.has_non_null(),
                        field_synopsis.has_null(),
                    ))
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

    /// Evaluates `stored IN self` (or `NOT IN` when `negated`) against one
    /// schema-validated stored field.
    #[cfg(test)]
    fn evaluate(&self, stored: &Value, negated: bool) -> Result<TruthValue> {
        if matches!(stored, Value::Null) {
            return Ok(TruthValue::Unknown);
        }
        let present = self.contains_stored(stored)?;
        Ok(TruthValue::from_bool(if negated {
            !present
        } else {
            present
        }))
    }

    fn contains_stored(&self, target: &Value) -> Result<bool> {
        self.values.contains_stored(target)
    }

    fn contains_literal(&self, target: &TypedLiteral) -> Result<bool> {
        self.values.contains_literal(target)
    }
}

/// Abstracts decoded [`FieldSynopsis`] and zero-copy [`RawFieldSynopsis`] so
/// SQL 3VL synopsis classification is implemented once without allocation.
trait SynopsisFieldView {
    fn has_null(&self) -> bool;

    fn has_non_null(&self) -> bool;

    fn bloom_bytes(&self) -> Option<&[u8]>;

    fn compare_min_max(&self, value: &TypedLiteral) -> Result<Option<(Ordering, Ordering)>>;

    fn in_bounds_range(&self, set: &TypedSet) -> Result<Option<(usize, usize, bool)>>;
}

impl SynopsisFieldView for FieldSynopsis {
    fn has_null(&self) -> bool {
        self.has_null()
    }

    fn has_non_null(&self) -> bool {
        self.minimum().is_some()
    }

    fn bloom_bytes(&self) -> Option<&[u8]> {
        self.bloom()
    }

    fn compare_min_max(&self, value: &TypedLiteral) -> Result<Option<(Ordering, Ordering)>> {
        match (self.minimum(), self.maximum()) {
            (Some(minimum), Some(maximum)) => Ok(Some((
                value.cmp_stored(minimum)?,
                value.cmp_stored(maximum)?,
            ))),
            _ => Ok(None),
        }
    }

    fn in_bounds_range(&self, set: &TypedSet) -> Result<Option<(usize, usize, bool)>> {
        match (self.minimum(), self.maximum()) {
            (Some(minimum), Some(maximum)) => Ok(Some(set.range_for_values(minimum, maximum)?)),
            _ => Ok(None),
        }
    }
}

impl SynopsisFieldView for RawFieldSynopsis<'_> {
    fn has_null(&self) -> bool {
        self.has_null
    }

    fn has_non_null(&self) -> bool {
        self.minimum.is_some()
    }

    fn bloom_bytes(&self) -> Option<&[u8]> {
        self.bloom
    }

    fn compare_min_max(&self, value: &TypedLiteral) -> Result<Option<(Ordering, Ordering)>> {
        match (self.minimum, self.maximum) {
            (Some(minimum), Some(maximum)) => {
                Ok(Some((value.cmp_raw(minimum)?, value.cmp_raw(maximum)?)))
            }
            _ => Ok(None),
        }
    }

    fn in_bounds_range(&self, set: &TypedSet) -> Result<Option<(usize, usize, bool)>> {
        match (self.minimum, self.maximum) {
            (Some(minimum), Some(maximum)) => Ok(Some(set.range_for_raw(minimum, maximum)?)),
            _ => Ok(None),
        }
    }
}

/// Computes every comparison truth value still possible under `synopsis`.
/// Precomputed multi-probe Bloom lookups can rule equality out without re-hashing literals.
fn compare_truths<F: SynopsisFieldView>(
    synopsis: &F,
    op: CompareOp,
    value: &TypedLiteral,
    bloom_probes: Option<&[BloomProbe]>,
) -> Result<TruthSet> {
    let mut truths = TruthSet::EMPTY;
    if synopsis.has_null() {
        truths.insert(TruthValue::Unknown);
    }
    let Some((minimum_order, maximum_order)) = synopsis.compare_min_max(value)? else {
        return Ok(truths);
    };

    let (true_possible, false_possible) = match op {
        CompareOp::Eq | CompareOp::NotEq => {
            let in_bounds = minimum_order != Ordering::Greater && maximum_order != Ordering::Less;
            let equality_possible = in_bounds
                && match bloom_probes {
                    Some(probes) => might_contain_probes(probes, synopsis.bloom_bytes())?,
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
    if true_possible {
        truths.insert(TruthValue::True);
    }
    if false_possible {
        truths.insert(TruthValue::False);
    }
    Ok(truths)
}

/// Bounds non-empty `IN` / `NOT IN` results using null presence, `O(1)`
/// disjoint range rejection, `partition_point` binary search, and precomputed
/// Bloom probes without losing SQL `UNKNOWN`.
fn in_truths<F: SynopsisFieldView>(
    synopsis: &F,
    compiled: &CompiledIn,
    negated: bool,
) -> Result<TruthSet> {
    let mut truths = TruthSet::EMPTY;
    if synopsis.has_null() {
        truths.insert(TruthValue::Unknown);
    }
    let Some((start, end, in_certain)) = synopsis.in_bounds_range(&compiled.values)? else {
        return Ok(truths);
    };

    let in_possible = if start >= end {
        false
    } else if let Some(probes) = compiled.bloom_probes.as_deref() {
        let stride = usize::from(compiled.bloom_hash_count);
        let bloom_bytes = synopsis.bloom_bytes();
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
    if true_possible {
        truths.insert(TruthValue::True);
    }
    if false_possible {
        truths.insert(TruthValue::False);
    }
    Ok(truths)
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

    const FALSE: Self = Self(1 << TruthValue::False as u8);

    const TRUE: Self = Self(1 << TruthValue::True as u8);

    const TRUE_OR_FALSE: Self = Self(Self::TRUE_BIT | Self::FALSE_BIT);

    const ALL: Self = Self(Self::TRUE_BIT | Self::FALSE_BIT | Self::UNKNOWN_BIT);

    const FALSE_BIT: u8 = 1 << TruthValue::False as u8;

    const TRUE_BIT: u8 = 1 << TruthValue::True as u8;

    const UNKNOWN_BIT: u8 = 1 << TruthValue::Unknown as u8;

    const fn insert(&mut self, truth: TruthValue) {
        self.0 |= 1 << truth as u8;
    }

    const fn contains(self, truth: TruthValue) -> bool {
        self.0 & (1 << truth as u8) != 0
    }

    /// Branchless 3-bit SQL `NOT` over all possible truth values.
    #[cfg(test)]
    const fn not(self) -> Self {
        let swapped_true = (self.0 & Self::FALSE_BIT) << 1;
        let swapped_false = (self.0 & Self::TRUE_BIT) >> 1;
        let kept_unknown = self.0 & Self::UNKNOWN_BIT;
        Self(swapped_true | swapped_false | kept_unknown)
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

    use proptest::prelude::*;

    use crate::api::{
        CompareOp, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
        Predicate, SynopsisConfig, Value,
    };
    use crate::storage::keys::TreeKey;
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, PartitionSynopsis, PersistentValue, ValueCodec,
    };

    use super::{CompiledFilter, SynopsisClassification, TruthSet, TruthValue};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum OracleTruth {
        False,
        True,
        Unknown,
    }

    #[test]
    fn truth_set_3bit_ops_match_exhaustive_sql_3vl_definition() {
        const VALUES: [TruthValue; 3] = [TruthValue::False, TruthValue::True, TruthValue::Unknown];
        let sql_not = |v: TruthValue| match v {
            TruthValue::False => TruthValue::True,
            TruthValue::True => TruthValue::False,
            TruthValue::Unknown => TruthValue::Unknown,
        };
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
            let mut expected_not = TruthSet::EMPTY;
            for v in VALUES {
                if a.contains(v) {
                    expected_not.insert(sql_not(v));
                }
            }
            assert_eq!(a.not(), expected_not, "not({a_bits:#05b})");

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
        let schema = vec![FieldSchema::new("value", DataType::I64).unwrap().nullable()];
        let manifest = test_manifest(schema);
        let cases = [
            (Predicate::And(vec![]), Value::Null, TruthValue::True),
            (Predicate::Or(vec![]), Value::Null, TruthValue::False),
            (
                Predicate::In {
                    field: FieldId(0),
                    values: vec![],
                },
                Value::Null,
                TruthValue::False,
            ),
            (
                Predicate::Not(Box::new(Predicate::In {
                    field: FieldId(0),
                    values: vec![],
                })),
                Value::Null,
                TruthValue::True,
            ),
            (
                Predicate::Not(Box::new(Predicate::In {
                    field: FieldId(0),
                    values: vec![Value::I64(1), Value::I64(2)],
                })),
                Value::Null,
                TruthValue::Unknown,
            ),
            (
                Predicate::Not(Box::new(Predicate::In {
                    field: FieldId(0),
                    values: vec![Value::I64(1), Value::I64(2)],
                })),
                Value::I64(1),
                TruthValue::False,
            ),
            (
                Predicate::Not(Box::new(Predicate::In {
                    field: FieldId(0),
                    values: vec![Value::I64(1), Value::I64(2)],
                })),
                Value::I64(3),
                TruthValue::True,
            ),
            (
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(0),
                },
                Value::Null,
                TruthValue::Unknown,
            ),
            (
                Predicate::Not(Box::new(Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Eq,
                    value: Value::I64(0),
                })),
                Value::Null,
                TruthValue::Unknown,
            ),
            // Domain extreme on a nullable field MUST stay UNKNOWN on NULL, not fold to False/True.
            (
                Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Lt,
                    value: Value::I64(i64::MIN),
                },
                Value::Null,
                TruthValue::Unknown,
            ),
            (
                Predicate::Not(Box::new(Predicate::Compare {
                    field: FieldId(0),
                    op: CompareOp::Lt,
                    value: Value::I64(i64::MIN),
                })),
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
        let invalid_after_and_false = Predicate::And(vec![
            Predicate::In {
                field: FieldId(0),
                values: vec![],
            },
            Predicate::Compare {
                field: FieldId(99),
                op: CompareOp::Eq,
                value: Value::I64(1),
            },
        ]);
        assert_eq!(
            CompiledFilter::compile(invalid_after_and_false, &manifest)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );

        let invalid_after_or_true = Predicate::Or(vec![
            Predicate::And(vec![]),
            Predicate::Compare {
                field: FieldId(0),
                op: CompareOp::Eq,
                value: Value::Bool(true),
            },
        ]);
        assert_eq!(
            CompiledFilter::compile(invalid_after_or_true, &manifest)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
    }

    #[test]
    fn constant_folding_collapses_static_tautologies_and_contradictions() {
        let manifest = test_manifest(vec![
            FieldSchema::new("flag", DataType::Bool).unwrap(),
            FieldSchema::new("num", DataType::I64).unwrap(),
            FieldSchema::new("opt", DataType::I64).unwrap().nullable(),
        ]);

        assert!(matches!(
            CompiledFilter::compile(Predicate::And(vec![]), &manifest).unwrap(),
            CompiledFilter::MatchAll
        ));
        assert!(matches!(
            CompiledFilter::compile(Predicate::Or(vec![]), &manifest).unwrap(),
            CompiledFilter::Unsatisfiable
        ));
        assert!(matches!(
            CompiledFilter::compile(
                Predicate::In {
                    field: FieldId(2),
                    values: vec![],
                },
                &manifest
            )
            .unwrap(),
            CompiledFilter::Unsatisfiable
        ));
        assert!(matches!(
            CompiledFilter::compile(
                Predicate::Not(Box::new(Predicate::In {
                    field: FieldId(2),
                    values: vec![],
                })),
                &manifest
            )
            .unwrap(),
            CompiledFilter::MatchAll
        ));
        assert!(matches!(
            CompiledFilter::compile(Predicate::IsNull(FieldId(1)), &manifest).unwrap(),
            CompiledFilter::Unsatisfiable
        ));
        assert!(matches!(
            CompiledFilter::compile(Predicate::IsNotNull(FieldId(1)), &manifest).unwrap(),
            CompiledFilter::MatchAll
        ));
        assert!(matches!(
            CompiledFilter::compile(
                Predicate::In {
                    field: FieldId(0),
                    values: vec![Value::Bool(true), Value::Bool(false)],
                },
                &manifest
            )
            .unwrap(),
            CompiledFilter::MatchAll
        ));
        assert!(matches!(
            CompiledFilter::compile(
                Predicate::Not(Box::new(Predicate::In {
                    field: FieldId(0),
                    values: vec![Value::Bool(true), Value::Bool(false)],
                })),
                &manifest
            )
            .unwrap(),
            CompiledFilter::Unsatisfiable
        ));
        assert!(matches!(
            CompiledFilter::compile(
                Predicate::Compare {
                    field: FieldId(1),
                    op: CompareOp::Lt,
                    value: Value::I64(i64::MIN),
                },
                &manifest
            )
            .unwrap(),
            CompiledFilter::Unsatisfiable
        ));
        assert!(matches!(
            CompiledFilter::compile(
                Predicate::Compare {
                    field: FieldId(2),
                    op: CompareOp::Lt,
                    value: Value::I64(i64::MIN),
                },
                &manifest
            )
            .unwrap(),
            CompiledFilter::Expr(_)
        ));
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

            prop_assert_eq!(compiled.evaluate_truth(&fields).unwrap(), to_compiled_truth(expected));
            prop_assert_eq!(compiled.matches(&fields).unwrap(), expected == OracleTruth::True);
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
            let row = vec![tk_i64.clone(), tk_str.clone(), non_tk_bool, non_tk_f64];
            let tree_key = TreeKey::encode(&types, &[tk_i64, tk_str]).unwrap();

            let expected = oracle_evaluate(&predicate, &row);
            let compiled = CompiledFilter::compile(predicate, &manifest).unwrap();
            let specialized = compiled.specialize_for_tree(&tree_key, &types, &ordinals).unwrap();

            prop_assert_eq!(
                specialized.matches(&row).unwrap(),
                expected == OracleTruth::True
            );
            prop_assert_eq!(
                specialized.evaluate_truth(&row).unwrap(),
                to_compiled_truth(expected)
            );
        }

        #[test]
        fn historical_synopsis_and_raw_classifier_are_sound_and_agree_exactly(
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

            if let CompiledFilter::Expr(expr) = &compiled {
                let raw = codec
                    .encode(&PersistentValue::PartitionSynopsis(source.clone()))
                    .unwrap();
                let raw_class =
                    PartitionSynopsis::classify_raw(&raw, &manifest, expr, retained.len() as u32)
                        .unwrap();
                prop_assert_eq!(raw_class, decoded_class);
            }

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

            if let CompiledFilter::Expr(expr) = &compiled {
                let raw = codec
                    .encode(&PersistentValue::PartitionSynopsis(target))
                    .unwrap();
                let raw_class =
                    PartitionSynopsis::classify_raw(&raw, &manifest, expr, second as u32).unwrap();
                prop_assert_eq!(raw_class, target_class);
            }
        }
    }

    #[test]
    fn classify_raw_rejects_malformed_wire_framing_fail_closed() {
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

        assert_eq!(
            PartitionSynopsis::classify_raw(&encoded, &manifest, &pred, 1).unwrap(),
            SynopsisClassification::AllMatch
        );

        // Wrong tag, truncated buffer, trailing byte, and bad flags all fail closed.
        let mut bad_tag = encoded.clone();
        bad_tag[0] = 0x07;
        assert_eq!(
            PartitionSynopsis::classify_raw(&bad_tag, &manifest, &pred, 1)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        assert_eq!(
            PartitionSynopsis::classify_raw(&encoded[..encoded.len() - 1], &manifest, &pred, 1)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let mut trailing = encoded.clone();
        trailing.push(0x00);
        assert_eq!(
            PartitionSynopsis::classify_raw(&trailing, &manifest, &pred, 1)
                .unwrap_err()
                .kind(),
            ErrorKind::Corruption
        );
        let mut bad_flags = encoded;
        bad_flags[3] = 0x80;
        assert_eq!(
            PartitionSynopsis::classify_raw(&bad_flags, &manifest, &pred, 1)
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
        let comparisons = prop_oneof![
            (compare_op(), bool_value()).prop_map(|(op, value)| Predicate::Compare {
                field: FieldId(0),
                op,
                value,
            }),
            (compare_op(), i64_value()).prop_map(|(op, value)| Predicate::Compare {
                field: FieldId(1),
                op,
                value,
            }),
            (compare_op(), f64_value()).prop_map(|(op, value)| Predicate::Compare {
                field: FieldId(2),
                op,
                value,
            }),
            (compare_op(), string_value()).prop_map(|(op, value)| Predicate::Compare {
                field: FieldId(3),
                op,
                value,
            }),
        ];
        let membership = prop_oneof![
            prop::collection::vec(bool_value(), 0..=4).prop_map(|values| Predicate::In {
                field: FieldId(0),
                values,
            }),
            prop::collection::vec(i64_value(), 0..=4).prop_map(|values| Predicate::In {
                field: FieldId(1),
                values,
            }),
            prop::collection::vec(f64_value(), 0..=4).prop_map(|values| Predicate::In {
                field: FieldId(2),
                values,
            }),
            prop::collection::vec(string_value(), 0..=4).prop_map(|values| Predicate::In {
                field: FieldId(3),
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

    fn predicate_strategy_with_tree_keys() -> impl Strategy<Value = Predicate> {
        let comparisons = prop_oneof![
            (compare_op(), i64_value()).prop_map(|(op, value)| Predicate::Compare {
                field: FieldId(0),
                op,
                value,
            }),
            (compare_op(), string_value()).prop_map(|(op, value)| Predicate::Compare {
                field: FieldId(1),
                op,
                value,
            }),
            (compare_op(), bool_value()).prop_map(|(op, value)| Predicate::Compare {
                field: FieldId(2),
                op,
                value,
            }),
            (compare_op(), f64_value()).prop_map(|(op, value)| Predicate::Compare {
                field: FieldId(3),
                op,
                value,
            }),
        ];
        let membership = prop_oneof![
            prop::collection::vec(i64_value(), 0..=4).prop_map(|values| Predicate::In {
                field: FieldId(0),
                values,
            }),
            prop::collection::vec(string_value(), 0..=4).prop_map(|values| Predicate::In {
                field: FieldId(1),
                values,
            }),
            prop::collection::vec(bool_value(), 0..=4).prop_map(|values| Predicate::In {
                field: FieldId(2),
                values,
            }),
            prop::collection::vec(f64_value(), 0..=4).prop_map(|values| Predicate::In {
                field: FieldId(3),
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
