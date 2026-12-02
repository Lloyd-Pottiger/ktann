//! Schema-compiled exact Filter Predicate evaluation in Negation Normal Form.
//!
//! Public [`Predicate`] trees are validated once against an [`IndexManifest`],
//! normalized into SQL three-valued Negation Normal Form (NNF), constant-folded
//! into [`CompiledFilter`], and equipped with precomputed Format v2 multi-probe
//! Bloom coordinates.
//!
//! Because `Predicate::validate` rejects `Value::Null` inside comparisons and
//! `IN` lists, pushing `Not` down via De Morgan's laws, operator inversion, and
//! `NOT(IN(nonempty)) = NotIn` / `NOT(IN([])) = TRUE` preserves exact SQL
//! three-valued truth tables (`TRUE`, `FALSE`, `UNKNOWN`) for every record.
//!
//! Enumerated trees further specialize a [`CompiledFilter`] by substituting
//! their constant non-NULL Tree Key field values, collapsing pure Tree Key
//! predicates to `MatchAll` (zero leaf `Synopsis` reads) and rejecting
//! cross-field unsatisfiable Tree Keys exactly.

use std::cmp::Ordering;
use std::fmt;
use std::num::NonZeroU8;

use crate::api::{
    CompareOp, DataType, Error, ErrorKind, FieldSchema, MAX_FIELDS, MAX_STRING_BYTES, Predicate,
    Result, Value, typed_order,
};
use crate::storage::keys::TreeKey;
use crate::storage::values::{
    BloomParameters, FieldSynopsis, IndexManifest, PartitionSynopsis, append_bloom_probes,
};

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

/// A schema-validated, NNF-normalized, constant-folded Filter Predicate.
#[derive(Clone)]
pub(crate) enum CompiledFilter {
    /// No valid record can satisfy the predicate (allows 0 KV reads).
    Unsatisfiable,
    /// Every valid record satisfies the predicate (requires no synopsis or entry checks).
    MatchAll,
    /// A residual NNF predicate requiring synopsis pruning and/or exact evaluation.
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
    /// Validates, NNF-normalizes, constant-folds, and precomputes Bloom probes
    /// for one owned public predicate against `manifest`.
    pub(crate) fn compile(mut predicate: Predicate, manifest: &IndexManifest) -> Result<Self> {
        let fields = manifest.config().fields();
        predicate.validate(fields)?;
        let bloom_params = manifest.bloom_parameters();
        match compile_nnf(predicate, false, fields, bloom_params) {
            NnfNode::Const(false) => Ok(Self::Unsatisfiable),
            NnfNode::Const(true) => Ok(Self::MatchAll),
            NnfNode::Expr(expression) => {
                let mut is_tree_key = vec![false; fields.len()];
                for field_id in manifest.config().tree_key_fields() {
                    if let Some(slot) = is_tree_key.get_mut(usize::from(field_id.0)) {
                        *slot = true;
                    }
                }
                let references_tree_key = expression.references_any(&is_tree_key);
                Ok(Self::Expr(CompiledPredicate {
                    expression,
                    field_count: fields.len(),
                    synopsis_field_count: manifest.synopsis_field_indices().len(),
                    synopsis_ordinals: manifest.synopsis_ordinals(),
                    references_tree_key,
                }))
            }
        }
    }

    /// Returns whether this filter references any Tree Key field.
    #[must_use]
    pub(crate) const fn references_tree_key(&self) -> bool {
        match self {
            Self::Unsatisfiable | Self::MatchAll => false,
            Self::Expr(predicate) => predicate.references_tree_key,
        }
    }

    /// Returns whether some record in a tree with `tree_values` could evaluate
    /// this filter to SQL `TRUE`, without allocating a specialized AST.
    ///
    /// `ordinal_by_field` maps each schema field index to its Tree Key ordinal
    /// (or `None` for non-Tree-Key fields).
    pub(crate) fn can_match_tree_values(
        &self,
        ordinal_by_field: &[Option<usize>],
        tree_values: &[Value],
    ) -> Result<bool> {
        match self {
            Self::Unsatisfiable => Ok(false),
            Self::MatchAll => Ok(true),
            Self::Expr(predicate) => {
                if !predicate.references_tree_key {
                    return Ok(true);
                }
                predicate
                    .expression
                    .can_match_tree_values(ordinal_by_field, tree_values)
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
        ordinal_by_field: &[Option<usize>],
    ) -> Result<Self> {
        match self {
            Self::Unsatisfiable => Ok(Self::Unsatisfiable),
            Self::MatchAll => Ok(Self::MatchAll),
            Self::Expr(predicate) => {
                if !predicate.references_tree_key {
                    return Ok(Self::Expr(predicate.clone()));
                }
                let tree_values = tree_key.values(tree_key_types)?;
                match predicate
                    .expression
                    .specialize_tree_values(ordinal_by_field, &tree_values)?
                {
                    NnfNode::Const(false) => Ok(Self::Unsatisfiable),
                    NnfNode::Const(true) => Ok(Self::MatchAll),
                    NnfNode::Expr(expression) => Ok(Self::Expr(CompiledPredicate {
                        expression,
                        field_count: predicate.field_count,
                        synopsis_field_count: predicate.synopsis_field_count,
                        synopsis_ordinals: predicate.synopsis_ordinals,
                        references_tree_key: false,
                    })),
                }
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
        manifest: &IndexManifest,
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
            Self::Expr(predicate) => predicate.classify(manifest, synopsis, entry_count),
        }
    }
}

/// A schema-bound residual NNF Filter Predicate ready for synopsis pruning and
/// exact Leaf Entry evaluation.
///
/// Schema compatibility and Bloom probe coordinates are bound once at compile
/// time against the handle's immutable [`IndexManifest`]; canonical persistent
/// decoders own field-type, finiteness, nullability, and synopsis-shape
/// validation on untrusted storage bytes.
#[derive(Clone)]
pub(crate) struct CompiledPredicate {
    expression: CompiledExpression,
    field_count: usize,
    synopsis_field_count: usize,
    synopsis_ordinals: [Option<NonZeroU8>; MAX_FIELDS],
    references_tree_key: bool,
}

impl CompiledPredicate {
    /// Returns the compiled NNF expression tree for Tree Key planning.
    #[must_use]
    pub(crate) const fn expression(&self) -> &CompiledExpression {
        &self.expression
    }

    /// Returns whether exact stored fields satisfy this residual predicate.
    ///
    /// SQL `FALSE` and `UNKNOWN` both reject a record. A wrong projection
    /// length or domain mismatch fails closed as `Corruption`.
    pub(crate) fn matches(&self, fields: &[Value]) -> Result<bool> {
        Ok(self.evaluate_truth(fields)? == TruthValue::True)
    }

    /// Classifies a leaf using its exact count and conservative synopsis.
    ///
    /// Schema compatibility and multi-probe Bloom coordinates were bound at
    /// compile time; decoded synopses are already shape-validated by
    /// `decode_partition_synopsis` over non-Tree-Key fields only.
    pub(crate) fn classify(
        &self,
        _manifest: &IndexManifest,
        synopsis: &PartitionSynopsis,
        entry_count: u32,
    ) -> Result<SynopsisClassification> {
        if synopsis.fields().len() != self.synopsis_field_count {
            return Err(corrupt());
        }
        if entry_count == 0 {
            return Ok(SynopsisClassification::NoMatch);
        }
        if synopsis
            .fields()
            .iter()
            .any(|field| !field.has_null() && field.minimum().is_none())
        {
            return Err(corrupt());
        }

        let possible = self
            .expression
            .possible_truths(synopsis, &self.synopsis_ordinals)?;
        if !possible.contains(TruthValue::True) {
            Ok(SynopsisClassification::NoMatch)
        } else if possible == TruthSet::TRUE {
            Ok(SynopsisClassification::AllMatch)
        } else {
            Ok(SynopsisClassification::MayMatch)
        }
    }

    fn evaluate_truth(&self, fields: &[Value]) -> Result<TruthValue> {
        if fields.len() != self.field_count {
            return Err(corrupt());
        }
        self.expression.evaluate(fields)
    }
}

/// One precomputed Bloom bit lookup `(byte_idx, mask)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BloomBit {
    byte_idx: u16,
    mask: u8,
}

/// Precomputed Format v2 multi-probe Bloom lookups for one scalar literal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct BloomProbes {
    bits: Box<[BloomBit]>,
}

impl BloomProbes {
    fn compute(
        value: &Value,
        data_type: DataType,
        parameters: Option<BloomParameters>,
    ) -> Option<Self> {
        parameters.map(|parameters| {
            let mut raw = Vec::with_capacity(usize::from(parameters.hash_count()));
            append_bloom_probes(value, data_type, parameters, &mut raw);
            let bits = raw
                .into_iter()
                .map(|(byte_idx, mask)| BloomBit { byte_idx, mask })
                .collect::<Vec<_>>()
                .into_boxed_slice();
            Self { bits }
        })
    }

    /// Tests all precomputed probes against a decoded field synopsis.
    ///
    /// Fails closed as `Corruption` if a Bloom probe was compiled from the
    /// manifest yet the synopsis lacks matching Bloom bytes.
    fn might_contain(&self, synopsis: &FieldSynopsis) -> Result<bool> {
        might_contain_bits(&self.bits, synopsis)
    }
}

fn might_contain_bits(bits: &[BloomBit], synopsis: &FieldSynopsis) -> Result<bool> {
    let bytes = synopsis.bloom().ok_or_else(corrupt)?;
    for &bit in bits {
        let byte = bytes.get(usize::from(bit.byte_idx)).ok_or_else(corrupt)?;
        if *byte & bit.mask == 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The bounded NNF expression AST after schema validation, De Morgan push-down,
/// constant folding, and Bloom probe precomputation.
///
/// There is intentionally no `Not` variant: negation has been pushed completely
/// into atomic predicates under exact SQL three-valued logic.
#[derive(Clone)]
pub(crate) enum CompiledExpression {
    /// Non-empty conjunction (at least two children after flattening).
    And(Box<[Self]>),
    /// Non-empty disjunction (at least two children after flattening).
    Or(Box<[Self]>),
    /// Atomic comparison against a non-NULL canonical literal.
    Compare {
        field: usize,
        op: CompareOp,
        value: Value,
        bloom_probes: Option<BloomProbes>,
    },
    /// Non-empty membership test (`field IN (values)`).
    In { field: usize, values: CompiledIn },
    /// Non-empty negated membership test (`field NOT IN (values)`).
    NotIn { field: usize, values: CompiledIn },
    /// `field IS NULL` (only emitted for nullable fields).
    IsNull(usize),
    /// `field IS NOT NULL` (only emitted for nullable fields).
    IsNotNull(usize),
}

/// Intermediate result during NNF compilation and Tree Key specialization.
enum NnfNode {
    Const(bool),
    Expr(CompiledExpression),
}

/// Compiles a validated public [`Predicate`] into constant-folded SQL-3VL NNF.
fn compile_nnf(
    predicate: Predicate,
    negated: bool,
    fields: &[FieldSchema],
    bloom_params: &[Option<BloomParameters>],
) -> NnfNode {
    match predicate {
        Predicate::Not(child) => compile_nnf(*child, !negated, fields, bloom_params),
        Predicate::And(children) => {
            if negated {
                compile_or(children, true, fields, bloom_params)
            } else {
                compile_and(children, false, fields, bloom_params)
            }
        }
        Predicate::Or(children) => {
            if negated {
                compile_and(children, true, fields, bloom_params)
            } else {
                compile_or(children, false, fields, bloom_params)
            }
        }
        Predicate::IsNull(field) => compile_null_check(usize::from(field.0), !negated, fields),
        Predicate::IsNotNull(field) => compile_null_check(usize::from(field.0), negated, fields),
        Predicate::Compare { field, op, value } => {
            let idx = usize::from(field.0);
            let op = if negated { invert_op(op) } else { op };
            let schema = &fields[idx];
            if !schema.is_nullable()
                && let Some(constant) = fold_non_null_compare(op, &value)
            {
                return NnfNode::Const(constant);
            }
            let bloom_probes = if matches!(op, CompareOp::Eq | CompareOp::NotEq) {
                BloomProbes::compute(&value, schema.data_type(), bloom_params[idx])
            } else {
                None
            };
            NnfNode::Expr(CompiledExpression::Compare {
                field: idx,
                op,
                value,
                bloom_probes,
            })
        }
        Predicate::In { field, values } => {
            if values.is_empty() {
                // SQL: `x IN ()` is FALSE even when `x` is NULL, so `NOT(x IN ())` is TRUE.
                return NnfNode::Const(negated);
            }
            let idx = usize::from(field.0);
            let schema = &fields[idx];
            let mut sorted = values;
            sorted.sort_unstable_by(|left, right| {
                typed_order(left, right).unwrap_or(Ordering::Equal)
            });
            sorted.dedup_by(|left, right| typed_order(left, right) == Some(Ordering::Equal));
            // For a non-nullable Bool field, `[false, true]` covers the entire domain.
            if !schema.is_nullable() && schema.data_type() == DataType::Bool && sorted.len() == 2 {
                return NnfNode::Const(!negated);
            }
            if sorted.len() == 1 {
                if let Some(value) = sorted.pop() {
                    let op = if negated {
                        CompareOp::NotEq
                    } else {
                        CompareOp::Eq
                    };
                    let bloom_probes =
                        BloomProbes::compute(&value, schema.data_type(), bloom_params[idx]);
                    return NnfNode::Expr(CompiledExpression::Compare {
                        field: idx,
                        op,
                        value,
                        bloom_probes,
                    });
                }
                return NnfNode::Const(negated);
            }
            let compiled = CompiledIn::from_sorted(sorted, schema.data_type(), bloom_params[idx]);
            NnfNode::Expr(if negated {
                CompiledExpression::NotIn {
                    field: idx,
                    values: compiled,
                }
            } else {
                CompiledExpression::In {
                    field: idx,
                    values: compiled,
                }
            })
        }
    }
}

fn compile_and(
    children: Vec<Predicate>,
    negated: bool,
    fields: &[FieldSchema],
    bloom_params: &[Option<BloomParameters>],
) -> NnfNode {
    let mut flattened = Vec::with_capacity(children.len());
    for child in children {
        match compile_nnf(child, negated, fields, bloom_params) {
            NnfNode::Const(false) => return NnfNode::Const(false),
            NnfNode::Const(true) => {}
            NnfNode::Expr(CompiledExpression::And(nested)) => {
                flattened.extend(nested.into_vec());
            }
            NnfNode::Expr(expr) => flattened.push(expr),
        }
    }
    finalize_and(flattened)
}

fn compile_or(
    children: Vec<Predicate>,
    negated: bool,
    fields: &[FieldSchema],
    bloom_params: &[Option<BloomParameters>],
) -> NnfNode {
    let mut flattened = Vec::with_capacity(children.len());
    for child in children {
        match compile_nnf(child, negated, fields, bloom_params) {
            NnfNode::Const(true) => return NnfNode::Const(true),
            NnfNode::Const(false) => {}
            NnfNode::Expr(CompiledExpression::Or(nested)) => {
                flattened.extend(nested.into_vec());
            }
            NnfNode::Expr(expr) => flattened.push(expr),
        }
    }
    finalize_or(flattened)
}

fn finalize_and(mut children: Vec<CompiledExpression>) -> NnfNode {
    match children.len() {
        0 => NnfNode::Const(true),
        1 => match children.pop() {
            Some(single) => NnfNode::Expr(single),
            None => NnfNode::Const(true),
        },
        _ => NnfNode::Expr(CompiledExpression::And(children.into_boxed_slice())),
    }
}

fn finalize_or(mut children: Vec<CompiledExpression>) -> NnfNode {
    match children.len() {
        0 => NnfNode::Const(false),
        1 => match children.pop() {
            Some(single) => NnfNode::Expr(single),
            None => NnfNode::Const(false),
        },
        _ => NnfNode::Expr(CompiledExpression::Or(children.into_boxed_slice())),
    }
}

fn compile_null_check(field: usize, is_null: bool, fields: &[FieldSchema]) -> NnfNode {
    if !fields[field].is_nullable() {
        return NnfNode::Const(!is_null);
    }
    NnfNode::Expr(if is_null {
        CompiledExpression::IsNull(field)
    } else {
        CompiledExpression::IsNotNull(field)
    })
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
fn fold_non_null_compare(op: CompareOp, value: &Value) -> Option<bool> {
    if is_domain_min(value) {
        match op {
            CompareOp::Lt => return Some(false),
            CompareOp::GreaterOrEqual => return Some(true),
            _ => {}
        }
    }
    if is_domain_max(value) {
        match op {
            CompareOp::Gt => return Some(false),
            CompareOp::LessOrEqual => return Some(true),
            _ => {}
        }
    }
    None
}

/// Returns whether `value` is the minimum canonical scalar of its domain.
pub(crate) fn is_domain_min(value: &Value) -> bool {
    match value {
        Value::Bool(false) | Value::I64(i64::MIN) => true,
        Value::F64(value) => *value == f64::MIN,
        Value::String(value) => value.is_empty(),
        _ => false,
    }
}

/// Returns whether `value` is the maximum canonical scalar of its domain.
pub(crate) fn is_domain_max(value: &Value) -> bool {
    match value {
        Value::Bool(true) | Value::I64(i64::MAX) => true,
        Value::F64(value) => *value == f64::MAX,
        Value::String(value) => {
            value.len() == MAX_STRING_BYTES && value.chars().all(|ch| ch == '\u{10FFFF}')
        }
        _ => false,
    }
}

impl CompiledExpression {
    fn references_any(&self, mask: &[bool]) -> bool {
        match self {
            Self::And(children) | Self::Or(children) => {
                children.iter().any(|child| child.references_any(mask))
            }
            Self::Compare { field, .. }
            | Self::In { field, .. }
            | Self::NotIn { field, .. }
            | Self::IsNull(field)
            | Self::IsNotNull(field) => mask.get(*field).copied().unwrap_or(false),
        }
    }

    fn can_match_tree_values(
        &self,
        ordinal_by_field: &[Option<usize>],
        tree_values: &[Value],
    ) -> Result<bool> {
        match self {
            Self::And(children) => {
                for child in children {
                    if !child.can_match_tree_values(ordinal_by_field, tree_values)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Or(children) => {
                for child in children {
                    if child.can_match_tree_values(ordinal_by_field, tree_values)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Self::Compare {
                field, op, value, ..
            } => match ordinal_by_field.get(*field).copied().flatten() {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    compare(stored, value, *op)
                }
                None => Ok(true),
            },
            Self::In { field, values } => match ordinal_by_field.get(*field).copied().flatten() {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    values.contains(stored)
                }
                None => Ok(true),
            },
            Self::NotIn { field, values } => {
                match ordinal_by_field.get(*field).copied().flatten() {
                    Some(ordinal) => {
                        let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                        Ok(!values.contains(stored)?)
                    }
                    None => Ok(true),
                }
            }
            Self::IsNull(field) => Ok(ordinal_by_field.get(*field).copied().flatten().is_none()),
            Self::IsNotNull(_) => Ok(true),
        }
    }

    fn specialize_tree_values(
        &self,
        ordinal_by_field: &[Option<usize>],
        tree_values: &[Value],
    ) -> Result<NnfNode> {
        match self {
            Self::And(children) => {
                let mut residual = Vec::with_capacity(children.len());
                for child in children {
                    match child.specialize_tree_values(ordinal_by_field, tree_values)? {
                        NnfNode::Const(false) => return Ok(NnfNode::Const(false)),
                        NnfNode::Const(true) => {}
                        NnfNode::Expr(Self::And(nested)) => residual.extend(nested.into_vec()),
                        NnfNode::Expr(expr) => residual.push(expr),
                    }
                }
                Ok(finalize_and(residual))
            }
            Self::Or(children) => {
                let mut residual = Vec::with_capacity(children.len());
                for child in children {
                    match child.specialize_tree_values(ordinal_by_field, tree_values)? {
                        NnfNode::Const(true) => return Ok(NnfNode::Const(true)),
                        NnfNode::Const(false) => {}
                        NnfNode::Expr(Self::Or(nested)) => residual.extend(nested.into_vec()),
                        NnfNode::Expr(expr) => residual.push(expr),
                    }
                }
                Ok(finalize_or(residual))
            }
            Self::Compare {
                field, op, value, ..
            } => match ordinal_by_field.get(*field).copied().flatten() {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(NnfNode::Const(compare(stored, value, *op)?))
                }
                None => Ok(NnfNode::Expr(self.clone())),
            },
            Self::In { field, values } => match ordinal_by_field.get(*field).copied().flatten() {
                Some(ordinal) => {
                    let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                    Ok(NnfNode::Const(values.contains(stored)?))
                }
                None => Ok(NnfNode::Expr(self.clone())),
            },
            Self::NotIn { field, values } => {
                match ordinal_by_field.get(*field).copied().flatten() {
                    Some(ordinal) => {
                        let stored = tree_values.get(ordinal).ok_or_else(corrupt)?;
                        Ok(NnfNode::Const(!values.contains(stored)?))
                    }
                    None => Ok(NnfNode::Expr(self.clone())),
                }
            }
            Self::IsNull(field) => match ordinal_by_field.get(*field).copied().flatten() {
                Some(_) => Ok(NnfNode::Const(false)),
                None => Ok(NnfNode::Expr(self.clone())),
            },
            Self::IsNotNull(field) => match ordinal_by_field.get(*field).copied().flatten() {
                Some(_) => Ok(NnfNode::Const(true)),
                None => Ok(NnfNode::Expr(self.clone())),
            },
        }
    }

    /// Evaluates one NNF node with SQL three-valued truth tables.
    ///
    /// Field indexes were bounded against the schema at compile time and the
    /// caller checked the projection length, so indexing stays in bounds.
    fn evaluate(&self, fields: &[Value]) -> Result<TruthValue> {
        match self {
            Self::And(children) => {
                let mut result = TruthValue::True;
                for child in children {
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
                for child in children {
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
                Ok(TruthValue::from_bool(compare(stored, value, *op)?))
            }
            Self::In { field, values } => values.evaluate(&fields[*field], false),
            Self::NotIn { field, values } => values.evaluate(&fields[*field], true),
            Self::IsNull(field) => Ok(TruthValue::from_bool(matches!(fields[*field], Value::Null))),
            Self::IsNotNull(field) => Ok(TruthValue::from_bool(!matches!(
                fields[*field],
                Value::Null
            ))),
        }
    }

    /// Evaluates this NNF expression over every truth value allowed by `synopsis`.
    ///
    /// Tree Key fields are omitted from `PartitionSynopsis` (`synopsis_ordinals[field] == None`)
    /// and folded out before traversal by [`CompiledFilter::specialize_for_tree`]; if an
    /// unspecialized predicate references a non-nullable Tree Key field directly in tests,
    /// classification stays conservative (`{True, False}` for comparisons/membership).
    fn possible_truths(
        &self,
        synopsis: &PartitionSynopsis,
        synopsis_ordinals: &[Option<NonZeroU8>; MAX_FIELDS],
    ) -> Result<TruthSet> {
        let slot_for = |field: usize| {
            synopsis_ordinals
                .get(field)
                .copied()
                .flatten()
                .map(|ordinal| usize::from(ordinal.get() - 1))
        };
        match self {
            Self::And(children) => children.iter().try_fold(TruthSet::TRUE, |left, child| {
                Ok(left.and(child.possible_truths(synopsis, synopsis_ordinals)?))
            }),
            Self::Or(children) => children.iter().try_fold(TruthSet::FALSE, |left, child| {
                Ok(left.or(child.possible_truths(synopsis, synopsis_ordinals)?))
            }),
            Self::Compare {
                field,
                op,
                value,
                bloom_probes,
            } => match slot_for(*field) {
                Some(slot) => {
                    let field_synopsis = synopsis_field(synopsis, slot)?;
                    compare_truths(field_synopsis, *op, value, bloom_probes.as_ref())
                }
                None => Ok(TruthSet::TRUE_OR_FALSE),
            },
            Self::In { field, values } => match slot_for(*field) {
                Some(slot) => {
                    let field_synopsis = synopsis_field(synopsis, slot)?;
                    in_truths(field_synopsis, values, false)
                }
                None => Ok(TruthSet::TRUE_OR_FALSE),
            },
            Self::NotIn { field, values } => match slot_for(*field) {
                Some(slot) => {
                    let field_synopsis = synopsis_field(synopsis, slot)?;
                    in_truths(field_synopsis, values, true)
                }
                None => Ok(TruthSet::TRUE_OR_FALSE),
            },
            Self::IsNull(field) => match slot_for(*field) {
                Some(slot) => {
                    let field_synopsis = synopsis_field(synopsis, slot)?;
                    presence_truths(
                        field_synopsis.has_null(),
                        field_synopsis.minimum().is_some(),
                    )
                }
                None => Ok(TruthSet::FALSE),
            },
            Self::IsNotNull(field) => match slot_for(*field) {
                Some(slot) => {
                    let field_synopsis = synopsis_field(synopsis, slot)?;
                    presence_truths(
                        field_synopsis.minimum().is_some(),
                        field_synopsis.has_null(),
                    )
                }
                None => Ok(TruthSet::TRUE),
            },
        }
    }
}

/// A non-empty, typed, sorted, deduplicated membership set with optional
/// flat precomputed multi-probe Bloom coordinates (`values.len() * bloom_hash_count`).
#[derive(Clone)]
pub(crate) struct CompiledIn {
    values: Box<[Value]>,
    bloom_probes: Option<Box<[BloomBit]>>,
    bloom_hash_count: u8,
}

impl CompiledIn {
    /// Builds a compiled membership set from non-empty sorted deduplicated values.
    fn from_sorted(
        values: Vec<Value>,
        data_type: DataType,
        parameters: Option<BloomParameters>,
    ) -> Self {
        let (bloom_probes, bloom_hash_count) = match parameters {
            Some(parameters) => {
                let hash_count = parameters.hash_count();
                let mut raw = Vec::with_capacity(values.len() * usize::from(hash_count));
                for value in &values {
                    append_bloom_probes(value, data_type, parameters, &mut raw);
                }
                let bits = raw
                    .into_iter()
                    .map(|(byte_idx, mask)| BloomBit { byte_idx, mask })
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                (Some(bits), hash_count)
            }
            None => (None, 0),
        };
        Self {
            values: values.into_boxed_slice(),
            bloom_probes,
            bloom_hash_count,
        }
    }

    /// Returns the sorted, deduplicated non-NULL values.
    #[must_use]
    pub(crate) fn values(&self) -> &[Value] {
        &self.values
    }

    /// Evaluates `stored IN self` (or `NOT IN` when `negated`) against one
    /// schema-validated stored field.
    fn evaluate(&self, stored: &Value, negated: bool) -> Result<TruthValue> {
        if matches!(stored, Value::Null) {
            return Ok(TruthValue::Unknown);
        }
        let present = self.contains(stored)?;
        Ok(TruthValue::from_bool(if negated {
            !present
        } else {
            present
        }))
    }

    /// Fail-closed binary search over the sorted scalar domain.
    fn contains(&self, target: &Value) -> Result<bool> {
        let mut lo = 0_usize;
        let mut hi = self.values.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match stored_order(&self.values[mid], target)? {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Ok(true),
            }
        }
        Ok(false)
    }
}

fn synopsis_field(synopsis: &PartitionSynopsis, index: usize) -> Result<&FieldSynopsis> {
    let field_synopsis = synopsis.fields().get(index).ok_or_else(corrupt)?;
    if !field_synopsis.has_null() && field_synopsis.minimum().is_none() {
        return Err(corrupt());
    }
    Ok(field_synopsis)
}

/// Seeds the possible truths with UNKNOWN from NULL presence and returns the
/// MinMax bounds, which a synopsis holds exactly when a non-NULL value exists.
fn null_seeded_bounds(synopsis: &FieldSynopsis) -> (TruthSet, Option<(&Value, &Value)>) {
    let mut truths = TruthSet::EMPTY;
    if synopsis.has_null() {
        truths.insert(TruthValue::Unknown);
    }
    let bounds = match (synopsis.minimum(), synopsis.maximum()) {
        (Some(minimum), Some(maximum)) => Some((minimum, maximum)),
        _ => None,
    };
    (truths, bounds)
}

/// Computes every comparison truth value still possible under `synopsis`.
/// Precomputed multi-probe Bloom lookups can rule equality out without re-hashing literals.
fn compare_truths(
    synopsis: &FieldSynopsis,
    op: CompareOp,
    value: &Value,
    bloom_probes: Option<&BloomProbes>,
) -> Result<TruthSet> {
    let (mut truths, bounds) = null_seeded_bounds(synopsis);
    let Some((minimum, maximum)) = bounds else {
        return Ok(truths);
    };
    let minimum_order = typed_order(minimum, value).ok_or_else(corrupt)?;
    let maximum_order = typed_order(maximum, value).ok_or_else(corrupt)?;

    let (true_possible, false_possible) = match op {
        CompareOp::Eq | CompareOp::NotEq => {
            let in_bounds = minimum_order != Ordering::Greater && maximum_order != Ordering::Less;
            let equality_possible = in_bounds
                && match bloom_probes {
                    Some(probes) => probes.might_contain(synopsis)?,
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
fn in_truths(synopsis: &FieldSynopsis, compiled: &CompiledIn, negated: bool) -> Result<TruthSet> {
    let (mut truths, bounds) = null_seeded_bounds(synopsis);
    let Some((minimum, maximum)) = bounds else {
        return Ok(truths);
    };
    let values = &compiled.values;
    let first = values.first().ok_or_else(corrupt)?;
    let last = values.last().ok_or_else(corrupt)?;
    let max_vs_first = typed_order(maximum, first).ok_or_else(corrupt)?;
    let min_vs_last = typed_order(minimum, last).ok_or_else(corrupt)?;

    let (in_possible, in_certain) = if max_vs_first == Ordering::Less
        || min_vs_last == Ordering::Greater
    {
        (false, false)
    } else {
        // `typed_order` against `first` and `last` already proved `minimum`
        // and `maximum` share the compiled values' scalar domain.
        let start = values
            .partition_point(|candidate| typed_order(candidate, minimum) == Some(Ordering::Less));
        let end = start
            + values[start..].partition_point(|candidate| {
                typed_order(candidate, maximum) != Some(Ordering::Greater)
            });
        let in_possible = if start >= end {
            false
        } else if let Some(probes) = compiled.bloom_probes.as_deref() {
            let stride = usize::from(compiled.bloom_hash_count);
            let mut hit = false;
            for index in start..end {
                let literal_probes = &probes[index * stride..(index + 1) * stride];
                if might_contain_bits(literal_probes, synopsis)? {
                    hit = true;
                    break;
                }
            }
            hit
        } else {
            true
        };
        let in_certain = start < end
            && typed_order(minimum, maximum) == Some(Ordering::Equal)
            && typed_order(&values[start], minimum) == Some(Ordering::Equal);
        (in_possible, in_certain)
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

fn presence_truths(true_possible: bool, false_possible: bool) -> Result<TruthSet> {
    let mut truths = TruthSet::EMPTY;
    if true_possible {
        truths.insert(TruthValue::True);
    }
    if false_possible {
        truths.insert(TruthValue::False);
    }
    if truths == TruthSet::EMPTY {
        return Err(corrupt());
    }
    Ok(truths)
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

/// Applies one typed comparison after NULL handling.
fn compare(left: &Value, right: &Value, op: CompareOp) -> Result<bool> {
    let ordering = stored_order(left, right)?;
    Ok(match op {
        CompareOp::Eq => ordering == Ordering::Equal,
        CompareOp::NotEq => ordering != Ordering::Equal,
        CompareOp::Lt => ordering == Ordering::Less,
        CompareOp::LessOrEqual => ordering != Ordering::Greater,
        CompareOp::Gt => ordering == Ordering::Greater,
        CompareOp::GreaterOrEqual => ordering != Ordering::Less,
    })
}

/// Orders two same-domain non-NULL values using the persistent scalar contract.
fn stored_order(left: &Value, right: &Value) -> Result<Ordering> {
    typed_order(left, right).ok_or_else(corrupt)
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
    use crate::storage::values::{IndexLifecycle, IndexManifest, PartitionSynopsis};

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
        // Nullable field `opt` must NOT collapse `opt < i64::MIN` to Unsatisfiable via Const(False)
        // because `evaluate_truth(Null)` is UNKNOWN, whereas non-nullable `num` does collapse.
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
    fn per_tree_specialization_collapses_tree_key_terms_and_prunes_cross_field_mismatches() {
        let fields = vec![
            FieldSchema::new("tenant", DataType::I64).unwrap(),
            FieldSchema::new("region", DataType::String).unwrap(),
            FieldSchema::new("score", DataType::I64).unwrap().nullable(),
        ];
        let manifest = test_manifest_with_tree_keys(fields, vec![FieldId(0), FieldId(1)]);
        let types = [DataType::I64, DataType::String];
        let ordinals = [Some(0), Some(1), None];

        // Pure Tree Key filter: `(tenant = 1 AND region = 'us') OR (tenant = 2 AND region = 'eu')`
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

        // Mixed predicate: `(tenant = 1) OR (tenant = 2 AND score > 5)`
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
            let ordinals = [Some(0), Some(1), None, None];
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
        fn historical_synopsis_classification_is_sound_after_deletes_and_moves(
            predicate in predicate_strategy(),
            entries in prop::collection::vec(stored_fields_strategy(), 0..12),
            first_cut in 0_usize..12,
            second_cut in 0_usize..12,
        ) {
            let manifest = test_manifest(test_bloom_schema());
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
            assert_classification_is_sound(
                compiled.classify(&manifest, &source, retained.len() as u32).unwrap(),
                &compiled,
                retained,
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
            assert_classification_is_sound(
                compiled.classify(&manifest, &target, second as u32).unwrap(),
                &compiled,
                &entries[..second],
            );
        }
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
                .classify(&roomy_manifest, &synopsis, 2)
                .unwrap(),
            SynopsisClassification::NoMatch
        );

        // Multi-value IN with all values absent from Bloom also prunes via precomputed probes.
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
                .classify(&roomy_manifest, &synopsis, 2)
                .unwrap(),
            SynopsisClassification::NoMatch
        );
        assert_eq!(
            CompiledFilter::compile(Predicate::Not(Box::new(in_absent)), &roomy_manifest)
                .unwrap()
                .classify(&roomy_manifest, &synopsis, 2)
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
                .classify(&saturated_manifest, &saturated, entry_count)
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
        synopsis
            .expand(&manifest, &[Value::I64(7), Value::I64(10)])
            .unwrap();
        synopsis
            .expand(&manifest, &[Value::I64(7), Value::I64(1_000)])
            .unwrap();

        // Precomputed multi-probe equality and IN on non-Tree-Key field `tag` (FieldId(1)).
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
            eq_present.classify(&manifest, &synopsis, 2).unwrap(),
            SynopsisClassification::MayMatch
        );

        let eq_absent = CompiledFilter::compile(
            Predicate::Compare {
                field: FieldId(1),
                op: CompareOp::Eq,
                value: absent.clone(),
            },
            &manifest,
        )
        .unwrap();
        assert_eq!(
            eq_absent.classify(&manifest, &synopsis, 2).unwrap(),
            SynopsisClassification::NoMatch
        );

        // Unspecialized Tree Key predicate stays conservative without touching a nonexistent slot.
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
            unspecialized_tk.classify(&manifest, &synopsis, 2).unwrap(),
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
                .classify(&manifest, &synopsis, 2)
                .unwrap(),
            SynopsisClassification::MayMatch
        );
        assert_eq!(
            CompiledFilter::compile(Predicate::Not(Box::new(equals_five.clone())), &manifest)
                .unwrap()
                .classify(&manifest, &synopsis, 2)
                .unwrap(),
            SynopsisClassification::NoMatch
        );
        assert_eq!(
            CompiledFilter::compile(
                Predicate::Or(vec![Predicate::IsNull(FieldId(0)), equals_five]),
                &manifest,
            )
            .unwrap()
            .classify(&manifest, &synopsis, 2)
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
            .classify(&manifest, &only_five, 1)
            .unwrap(),
            SynopsisClassification::AllMatch
        );
        assert_eq!(
            CompiledFilter::compile(Predicate::IsNotNull(FieldId(0)), &manifest)
                .unwrap()
                .classify(&manifest, &synopsis, 0)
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
