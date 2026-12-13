//! Homomorphic 128-bit multiset digests for order-independent Bulk Build verification.
//!
//! Each item is mapped to one domain-separated `xxh3_128` hash and combined with
//! wrapping `u128` addition — matching `PartitionHeader::child_digest`. Addition is
//! commutative and associative, allowing disjoint Build Units to prove exact set
//! equality without materializing or sorting a global artifact. These digests detect
//! builder bugs, not adversarial tampering.

use xxhash_rust::xxh3::Xxh3;

use crate::api::{PartitionKey, TreeId};
use crate::search::rabitq::CodeRef;

const DOMAIN_MEMBERSHIP: u8 = 0x03;
const DOMAIN_EDGE: u8 = 0x04;
const DIGEST_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// A 128-bit commutative multiset digest under wrapping `u128` addition.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct ConservationDigest(u128);

impl ConservationDigest {
    /// Identity digest of an empty multiset.
    pub(crate) const ZERO: Self = Self(0);

    /// Hashes one `(Record ID, Tree Key, Tree ID, Leaf Partition Key, canonical fields)`
    /// membership binding.
    #[must_use]
    pub(crate) fn from_membership(
        tree_key: &[u8],
        tree_id: TreeId,
        partition: PartitionKey,
        id: &[u8],
        fields_bytes: &[u8],
    ) -> Self {
        let mut hasher = Xxh3::with_seed(DIGEST_SEED);
        hasher.update(&[DOMAIN_MEMBERSHIP]);
        hash_part(&mut hasher, tree_key);
        hasher.update(&tree_id.get().to_be_bytes());
        hasher.update(&partition.get().to_be_bytes());
        hash_part(&mut hasher, id);
        hash_part(&mut hasher, fields_bytes);
        Self(hasher.digest128())
    }

    /// Hashes one `(Tree ID, child Partition Key, centroid code, dispersion)` parent-child binding.
    #[must_use]
    pub(crate) fn from_edge(
        tree_id: TreeId,
        child: PartitionKey,
        code: CodeRef<'_>,
        dispersion: f64,
    ) -> Self {
        let mut hasher = Xxh3::with_seed(DIGEST_SEED);
        hasher.update(&[DOMAIN_EDGE]);
        hasher.update(&tree_id.get().to_be_bytes());
        hasher.update(&child.get().to_be_bytes());
        code.for_each_wire_chunk(|chunk| hasher.update(chunk));
        let disp_bits = if dispersion == 0.0 {
            0_u64
        } else {
            dispersion.to_bits()
        };
        hasher.update(&disp_bits.to_be_bytes());
        Self(hasher.digest128())
    }

    /// Returns the raw 128-bit digest value.
    #[must_use]
    pub(crate) const fn raw(self) -> u128 {
        self.0
    }

    /// Rebuilds a digest from [`Self::raw`].
    #[must_use]
    pub(crate) const fn from_raw(raw: u128) -> Self {
        Self(raw)
    }

    /// Combines another multiset digest in-place.
    pub(crate) fn add_assign(&mut self, other: Self) {
        self.0 = self.0.wrapping_add(other.0);
    }
}

fn hash_part(hasher: &mut Xxh3, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::rabitq::CentroidCode;

    #[test]
    fn digests_are_commutative_domain_separated_and_sensitive_to_edits() {
        let sum = |items: &[ConservationDigest]| {
            items.iter().fold(ConservationDigest::ZERO, |mut acc, &it| {
                acc.add_assign(it);
                acc
            })
        };
        let (t1, t2) = (TreeId::new(1).unwrap(), TreeId::new(2).unwrap());
        let (pk1, pk2) = (PartitionKey::new(1).unwrap(), PartitionKey::new(2).unwrap());
        let m1 = ConservationDigest::from_membership(b"tk", t1, pk1, b"id1", b"fields-a");
        let m2 = ConservationDigest::from_membership(b"tk", t1, pk2, b"id2", b"fields-b");
        assert_eq!(sum(&[m1, m2]), sum(&[m2, m1]));
        assert_ne!(
            m1,
            ConservationDigest::from_membership(b"tk2", t1, pk1, b"id1", b"fields-a")
        );
        assert_ne!(
            m1,
            ConservationDigest::from_membership(b"tk", t2, pk1, b"id1", b"fields-a")
        );
        assert_ne!(
            m1,
            ConservationDigest::from_membership(b"tk", t1, pk2, b"id1", b"fields-a")
        );
        assert_ne!(
            m1,
            ConservationDigest::from_membership(b"tk", t1, pk1, b"id2", b"fields-a")
        );
        assert_ne!(
            m1,
            ConservationDigest::from_membership(b"tk", t1, pk1, b"id1", b"fields-x")
        );

        let c1 = CentroidCode::quantize(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let c2 = CentroidCode::quantize(&[1.0, 2.0, 3.0, 5.0]).unwrap();
        let e1 = ConservationDigest::from_edge(t1, pk1, c1.code_ref(), 0.25);
        assert_ne!(
            e1,
            ConservationDigest::from_edge(t2, pk1, c1.code_ref(), 0.25)
        );
        assert_ne!(
            e1,
            ConservationDigest::from_edge(t1, pk1, c2.code_ref(), 0.25)
        );
        assert_ne!(
            e1,
            ConservationDigest::from_edge(t1, pk1, c1.code_ref(), 0.5)
        );
        assert_eq!(
            ConservationDigest::from_edge(t1, pk1, c1.code_ref(), 0.0),
            ConservationDigest::from_edge(t1, pk1, c1.code_ref(), -0.0)
        );
        assert_ne!(
            ConservationDigest::from_membership(b"tk", t1, pk1, b"", b""),
            ConservationDigest::from_edge(t1, pk1, c1.code_ref(), 0.0)
        );
    }
}
