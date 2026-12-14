//! Backend-neutral identifiers.

use std::fmt;
use std::num::NonZeroU64;

use super::{Error, Result};

/// A validated caller-chosen Index Name.
///
/// Names contain `1..=255` UTF-8 bytes and retain their original bytes without
/// normalization. `Debug` is redacted; use [`IndexName::as_str`] when the raw
/// value is intentionally required.
#[derive(Clone, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct IndexName(String);

impl IndexName {
    /// Validates and owns an Index Name.
    pub fn new(name: impl Into<String>) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || name.len() > 255 {
            return Err(Error::invalid_argument());
        }
        Ok(Self(name))
    }

    /// Returns the original, unnormalized Index Name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for IndexName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("IndexName([REDACTED])")
    }
}

/// The never-reused identity of a Logical Index within a Backend Namespace.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LogicalIndexId(NonZeroU64);

impl LogicalIndexId {
    /// Creates a nonzero Logical Index ID.
    pub fn new(value: u64) -> Result<Self> {
        NonZeroU64::new(value)
            .map(Self)
            .ok_or_else(Error::invalid_argument)
    }

    /// Returns the integer identity.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// The stable identity of a partition within one tree.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PartitionKey(NonZeroU64);

impl PartitionKey {
    /// The initial root Partition Key (`PartitionKey(1)`) installed when a tree
    /// is created or bulk-built.
    ///
    /// A tree's active root is always authoritative in its `TreeManifest` and
    /// changes whenever the root splits; never assume `partition == INITIAL_ROOT`
    /// identifies the current root.
    pub(crate) const INITIAL_ROOT: Self = Self(NonZeroU64::MIN);

    /// Creates a nonzero Partition Key from a validated [`NonZeroU64`].
    #[must_use]
    pub(crate) const fn from_non_zero(value: NonZeroU64) -> Self {
        Self(value)
    }

    /// Creates a nonzero Partition Key.
    pub fn new(value: u64) -> Result<Self> {
        NonZeroU64::new(value)
            .map(Self)
            .ok_or_else(Error::invalid_argument)
    }

    /// Returns the integer identity.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// The immutable, never-reused internal storage identity of one tree within a
/// Logical Index.
///
/// Assigned on tree creation (or deterministically during Bulk Build) and
/// bound 1-to-1 to a canonical `TreeKey` through `TreeManifest` and
/// `TreeReverse`. Partition, counter, maintenance-hint, and `RecordLocation`
/// records address trees by fixed 8-byte `TreeId` instead of repeating
/// variable-length `TreeKey` bytes.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TreeId(NonZeroU64);

impl TreeId {
    /// The deterministic Tree ID (`TreeId(1)`) used by the sole tree of a
    /// zero-Tree-Key Logical Index.
    pub(crate) const INITIAL: Self = Self(NonZeroU64::MIN);

    /// Creates a nonzero Tree ID from a validated [`NonZeroU64`].
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub(crate) const fn from_non_zero(value: NonZeroU64) -> Self {
        Self(value)
    }

    /// Creates a nonzero Tree ID.
    pub fn new(value: u64) -> Result<Self> {
        NonZeroU64::new(value)
            .map(Self)
            .ok_or_else(Error::invalid_argument)
    }

    /// Returns the integer identity.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// The zero-based position of a field in a Vector Record schema.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FieldId(pub u16);
