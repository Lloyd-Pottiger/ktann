//! Vector Record schema and Filter Predicate values.

use std::cmp::Ordering;
use std::fmt;

use super::{Error, FieldId, Result};

pub(crate) const MAX_FIELDS: usize = 16;
pub(crate) const MAX_STRING_BYTES: usize = 1_024;
const MAX_FIELD_NAME_BYTES: usize = 255;
pub(crate) const MAX_PREDICATE_NODES: usize = 1_024;
pub(crate) const MAX_PREDICATE_DEPTH: usize = 64;
pub(crate) const MAX_IN_VALUES: usize = 1_024;
/// Exact worst-case encoded `PartitionSynopsis` length (`1` tag + `2` field
/// count + `MAX_FIELDS * (1 flags + 2 * max String value)` = `32_947` bytes).
pub(crate) const MAX_ENCODED_SYNOPSIS_BYTES: usize =
    1 + 2 + MAX_FIELDS * (1 + 2 * maximum_typed_value_len(DataType::String));

/// Returns the exact maximum encoded length of one non-NULL typed value in the
/// persistent value codec.
pub(crate) const fn maximum_typed_value_len(data_type: DataType) -> usize {
    match data_type {
        DataType::Bool => 2,
        DataType::I64 | DataType::F64 => 9,
        DataType::String => 1 + 4 + MAX_STRING_BYTES,
    }
}

/// The exact distance metric used by one Logical Index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Metric {
    /// Euclidean distance, ranked by its squared value.
    L2,
    /// Cosine distance.
    Cosine,
    /// Negative inner product, where a smaller value ranks first.
    InnerProduct,
}

/// A typed field's value domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum DataType {
    /// Boolean values.
    Bool,
    /// Signed 64-bit integer values.
    I64,
    /// Finite 64-bit floating-point values.
    F64,
    /// UTF-8 strings of at most 1 KiB.
    String,
}

/// The conservative Partition Synopsis maintained for a field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum SynopsisConfig {
    /// No Partition Synopsis maintained for this field.
    None,
    /// Exact NULL-presence flags and non-NULL minimum/maximum values.
    MinMax,
}

/// A typed Vector Record field value.
#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub enum Value {
    /// SQL `NULL`.
    Null,
    /// A Boolean value.
    Bool(bool),
    /// A signed 64-bit integer value.
    I64(i64),
    /// A finite 64-bit floating-point value.
    F64(f64),
    /// An unnormalized UTF-8 string.
    String(String),
}

impl fmt::Debug for Value {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Null => "Null",
            Self::Bool(_) => "Bool([REDACTED])",
            Self::I64(_) => "I64([REDACTED])",
            Self::F64(_) => "F64([REDACTED])",
            Self::String(_) => "String([REDACTED])",
        })
    }
}

impl Value {
    /// Constructs a finite floating-point value and canonicalizes negative zero.
    pub fn f64(value: f64) -> Result<Self> {
        if !value.is_finite() {
            return Err(Error::invalid_argument());
        }
        Ok(Self::F64(if value == 0.0 { 0.0 } else { value }))
    }

    /// Constructs a string value within the v1 size limit.
    pub fn string(value: impl Into<String>) -> Result<Self> {
        let value = value.into();
        if value.len() > MAX_STRING_BYTES {
            return Err(Error::invalid_argument());
        }
        Ok(Self::String(value))
    }

    pub(crate) fn validate_for(&mut self, data_type: DataType, nullable: bool) -> Result<()> {
        match self {
            Self::Null if nullable => Ok(()),
            Self::Null => Err(Error::invalid_argument()),
            Self::Bool(_) if data_type == DataType::Bool => Ok(()),
            Self::I64(_) if data_type == DataType::I64 => Ok(()),
            Self::F64(value) if data_type == DataType::F64 && value.is_finite() => {
                if *value == 0.0 {
                    *value = 0.0;
                }
                Ok(())
            }
            Self::String(value)
                if data_type == DataType::String && value.len() <= MAX_STRING_BYTES =>
            {
                Ok(())
            }
            _ => Err(Error::invalid_argument()),
        }
    }
}

/// Orders canonical, non-NULL values from the same scalar domain.
pub(crate) fn typed_order(left: &Value, right: &Value) -> Option<Ordering> {
    match (left, right) {
        (Value::Bool(left), Value::Bool(right)) => Some(left.cmp(right)),
        (Value::I64(left), Value::I64(right)) => Some(left.cmp(right)),
        (Value::F64(left), Value::F64(right)) if left.is_finite() && right.is_finite() => {
            left.partial_cmp(right)
        }
        (Value::String(left), Value::String(right)) => Some(left.as_bytes().cmp(right.as_bytes())),
        _ => None,
    }
}

/// The schema of one positional Vector Record field.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub struct FieldSchema {
    name: String,
    data_type: DataType,
    nullable: bool,
    synopsis: SynopsisConfig,
}

impl FieldSchema {
    /// Creates a non-null field with a `MinMax` Partition Synopsis.
    pub fn new(name: impl Into<String>, data_type: DataType) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || name.len() > MAX_FIELD_NAME_BYTES {
            return Err(Error::invalid_argument());
        }
        Ok(Self {
            name,
            data_type,
            nullable: false,
            synopsis: SynopsisConfig::MinMax,
        })
    }

    /// Allows this field to contain `NULL`.
    #[must_use]
    pub const fn nullable(mut self) -> Self {
        self.nullable = true;
        self
    }

    /// Configures the Partition Synopsis for this field.
    #[must_use]
    pub const fn with_synopsis(mut self, synopsis: SynopsisConfig) -> Self {
        self.synopsis = synopsis;
        self
    }

    /// Returns the original, unnormalized field name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the field's value domain.
    #[must_use]
    pub const fn data_type(&self) -> DataType {
        self.data_type
    }

    /// Returns whether the field accepts `NULL`.
    #[must_use]
    pub const fn is_nullable(&self) -> bool {
        self.nullable
    }

    /// Returns the field's Partition Synopsis configuration.
    #[must_use]
    pub const fn synopsis(&self) -> &SynopsisConfig {
        &self.synopsis
    }
}

/// A typed comparison operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum CompareOp {
    /// Equal.
    Eq,
    /// Not equal.
    NotEq,
    /// Less than.
    Lt,
    /// Less than or equal.
    LessOrEqual,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    GreaterOrEqual,
}

/// An exact typed Filter Predicate.
#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub enum Predicate {
    /// Logical conjunction. An empty conjunction is true.
    And(Vec<Predicate>),
    /// Logical disjunction. An empty disjunction is false.
    Or(Vec<Predicate>),
    /// Logical negation using SQL three-valued logic.
    Not(Box<Predicate>),
    /// Compares one field with a non-NULL typed value.
    Compare {
        /// Field position.
        field: FieldId,
        /// Comparison operator.
        op: CompareOp,
        /// Non-NULL comparison value.
        value: Value,
    },
    /// Tests membership in a list of non-NULL typed values.
    In {
        /// Field position.
        field: FieldId,
        /// Non-NULL values. An empty list is false.
        values: Vec<Value>,
    },
    /// Tests whether a field is `NULL`.
    IsNull(FieldId),
    /// Tests whether a field is not `NULL`.
    IsNotNull(FieldId),
}

impl fmt::Debug for Predicate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Predicate([REDACTED])")
    }
}

impl Predicate {
    pub(crate) const MAX_NODES: usize = MAX_PREDICATE_NODES;
    pub(crate) const MAX_DEPTH: usize = MAX_PREDICATE_DEPTH;
    pub(crate) const MAX_IN_VALUES: usize = MAX_IN_VALUES;

    /// Validates structure, field references, and typed values against a schema.
    pub fn validate(&self, fields: &[FieldSchema]) -> Result<()> {
        crate::search::predicate::validate_predicate(self, fields)
    }
}
