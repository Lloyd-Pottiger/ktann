//! The one homomorphic 128-bit multiset digest shared by internal-partition
//! `child_digest`, Bulk Build conservation, and offline verification.
//!
//! A multiset digest is the wrapping `u128` sum of one domain-separated
//! `xxh3_128` hash per element. Addition is commutative and associative, so
//! disjoint writers (Build Units, maintenance transitions, streaming verify
//! scans) prove multiset equality without materializing or sorting elements,
//! and subtraction removes an element exactly. Digests detect bugs and
//! corruption, not adversarial tampering.
//!
//! Every element hash starts with its [`Domain`] byte under one seed, and every
//! variable-length part is prefixed with its big-endian `u64` length, so
//! elements of different domains or with different part boundaries never
//! collide by construction.

use std::iter::Sum;
use std::ops::{Add, AddAssign, Sub, SubAssign};

use xxhash_rust::xxh3::Xxh3;

/// Seed shared by every element hash (`"KTANN_MS"`).
const SEED: u64 = 0x4b54_414e_4e5f_4d53;

/// The element kind hashed into a [`MultisetDigest`]; its byte leads every
/// element hash.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Domain {
    /// `(child Partition Key, centroid code, dispersion)` of one `ChildEntry`,
    /// summed per internal partition into the persistent `child_digest`.
    ChildEntry = 1,
    /// `(Tree ID, child Partition Key, centroid code, dispersion)` parent-child
    /// edge in Bulk Build tree-closure conservation.
    BulkEdge = 2,
    /// `(Tree ID, leaf Partition Key, Record ID, canonical fields)` Bulk Build
    /// leaf membership.
    BulkMembership = 3,
    /// `(Tree ID, leaf Partition Key, Record ID)` verify membership.
    VerifyMembership = 4,
    /// `(Tree ID, leaf Partition Key, Record ID, fields fingerprint, Tree Key
    /// hash)` verify field projection and record-to-tree binding.
    VerifyProjection = 5,
    /// `(Tree ID, 32-byte Tree Key hash)` verify `TreeManifest` (`0x03`) <->
    /// `TreeReverse` (`0x04`) bijection.
    VerifyTreeBinding = 6,
    /// `(Tree ID, root Partition Key)` verify `TreeManifest.root` <->
    /// root `PartitionHeader` (`is_root() == true`) conservation.
    VerifyTreeRoot = 7,
    /// `(Tree ID, Partition Key, level)` verify non-root `PartitionHeader` <->
    /// incoming `ChildEntry` edge conservation.
    VerifyEdge = 8,
    /// `(Tree ID, source Partition Key, target Partition Key, level)` verify
    /// `DrainingSplit` <-> `ReceivingSplit` pairing conservation.
    VerifySplitPair = 9,
    /// `(Tree ID, root Partition Key)` binding between `TreeManifest` (`+`) and
    /// emitted root `Header` (`-`) in Bulk Build `TreeBatchEmitter` conservation.
    BulkRoot = 10,
}

/// A commutative 128-bit multiset digest under wrapping `u128` addition.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MultisetDigest(u128);

impl MultisetDigest {
    /// Digest of the empty multiset.
    pub const ZERO: Self = Self(0);

    /// Hashes one element of `domain` whose parts `parts` writes in order.
    #[must_use]
    pub fn element(domain: Domain, parts: impl FnOnce(&mut Element)) -> Self {
        let mut element = Element(Xxh3::with_seed(SEED));
        element.0.update(&[domain as u8]);
        parts(&mut element);
        Self(element.0.digest128())
    }

    /// Returns the persistent 16-byte big-endian form.
    #[must_use]
    pub const fn to_be_bytes(self) -> [u8; 16] {
        self.0.to_be_bytes()
    }

    /// Rebuilds a digest from [`Self::to_be_bytes`].
    #[must_use]
    pub const fn from_be_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_be_bytes(bytes))
    }
}

impl Add for MultisetDigest {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self(self.0.wrapping_add(other.0))
    }
}

impl AddAssign for MultisetDigest {
    fn add_assign(&mut self, other: Self) {
        *self = *self + other;
    }
}

impl Sub for MultisetDigest {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self(self.0.wrapping_sub(other.0))
    }
}

impl SubAssign for MultisetDigest {
    fn sub_assign(&mut self, other: Self) {
        *self = *self - other;
    }
}

impl Sum for MultisetDigest {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, Add::add)
    }
}

/// Writes the canonical parts of one element hash.
pub struct Element(Xxh3);

impl Element {
    /// Writes a big-endian `u64` (identifiers and counts).
    pub fn u64(&mut self, value: u64) -> &mut Self {
        self.0.update(&value.to_be_bytes());
        self
    }

    /// Writes a variable-length byte string prefixed with its big-endian
    /// `u64` length.
    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.u64(bytes.len() as u64);
        self.0.update(bytes);
        self
    }

    /// Writes bytes whose length is fixed by the element's schema (a 16-byte
    /// fingerprint, or a centroid code whose width the index dimension fixes),
    /// without a length prefix.
    pub fn fixed(&mut self, bytes: &[u8]) -> &mut Self {
        self.0.update(bytes);
        self
    }

    /// Writes canonical big-endian `f64` bits, folding `-0.0` into `0.0`.
    pub fn f64(&mut self, value: f64) -> &mut Self {
        let bits = if value == 0.0 { 0 } else { value.to_bits() };
        self.u64(bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(domain: Domain, parts: &[&[u8]]) -> MultisetDigest {
        MultisetDigest::element(domain, |e| {
            for part in parts {
                e.bytes(part);
            }
        })
    }

    #[test]
    fn digest_is_a_commutative_group_with_domain_and_boundary_separation() {
        let a = digest(Domain::BulkMembership, &[b"a"]);
        let b = digest(Domain::BulkMembership, &[b"b"]);
        assert_eq!(a + b, b + a);
        assert_eq!(a + b - a, b);
        assert_eq!([a, b, a].into_iter().sum::<MultisetDigest>(), a + a + b);
        assert_ne!(a, digest(Domain::VerifyMembership, &[b"a"]));
        assert_ne!(
            digest(Domain::BulkMembership, &[b"ab", b""]),
            digest(Domain::BulkMembership, &[b"a", b"b"])
        );
        assert_eq!(MultisetDigest::from_be_bytes(a.to_be_bytes()), a);
        let zero = |v: f64| {
            MultisetDigest::element(Domain::ChildEntry, |e| {
                e.f64(v);
            })
        };
        assert_eq!(zero(0.0), zero(-0.0));
        assert_ne!(zero(0.0), zero(0.5));
    }
}
