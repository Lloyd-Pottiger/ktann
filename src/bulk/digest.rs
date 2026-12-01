//! Homomorphic multiset digests for order-independent Bulk Build verification.
//!
//! Each item is mapped into eight 64-bit lanes (`512` bits total) and combined
//! with wrapping lane-wise addition (`LtHash` over `(Z / 2^64 Z)^8`). Addition
//! is commutative and associative, allowing disjoint shards and parallel
//! validation slices to prove exact set equality without materializing or
//! sorting a global key/value artifact.
//!
//! [`LtHash::from_kv`] uses domain-separated SHA-512 for fail-closed backend
//! validation (`STAGE_VALIDATE`). Internal stage-to-stage conservation digests
//! ([`LtHash::from_membership`] and [`LtHash::from_edge`]) use four seeded
//! `xxh3_128` evaluations over a canonical domain-separated encoding.

use sha2::{Digest, Sha512};
use xxhash_rust::xxh3::xxh3_128_with_seed;

use crate::api::PartitionKey;

const DOMAIN_KV: u8 = 0x01;
const DOMAIN_MEMBERSHIP: u8 = 0x03;
const DOMAIN_EDGE: u8 = 0x04;

/// Four independent 64-bit seeds expanding one canonical internal record into
/// eight 64-bit `LtHash` lanes via `xxh3_128_with_seed`.
const FAST_SEEDS: [u64; 4] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
    0x2545_f491_4f6c_dd1d,
];

/// Stack buffer size avoiding heap allocation on typical internal conservation hashes.
const FAST_STACK_BYTES: usize = 512;

/// Canonical serialized byte width of an [`LtHash`].
pub const LTHASH_BYTES: usize = 64;

/// A 512-bit commutative multiset digest over eight `u64` lanes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LtHash([u64; 8]);

impl LtHash {
    /// Identity digest of an empty multiset.
    pub const ZERO: Self = Self([0; 8]);

    /// Hashes one encoded logical key/value pair using cryptographic SHA-512.
    #[must_use]
    pub fn from_kv(key: &[u8], value: &[u8]) -> Self {
        Self::hash_sha512(DOMAIN_KV, |h| {
            h.update((key.len() as u32).to_be_bytes());
            h.update(key);
            h.update((value.len() as u32).to_be_bytes());
            h.update(value);
        })
    }

    /// Hashes one `(Record ID, Tree Key, Leaf Partition Key, canonical fields)` membership binding.
    #[must_use]
    pub fn from_membership(
        tree_key: &[u8],
        partition: PartitionKey,
        id: &[u8],
        fields_bytes: &[u8],
    ) -> Self {
        let pk_bytes = partition.get().to_be_bytes();
        Self::hash_fast(DOMAIN_MEMBERSHIP, &[tree_key, &pk_bytes, id, fields_bytes])
    }

    /// Hashes one `(Tree Key, child Partition Key, encoded centroid)` parent-child binding.
    #[must_use]
    pub fn from_edge(tree_key: &[u8], child: PartitionKey, centroid_bytes: &[u8]) -> Self {
        let pk_bytes = child.get().to_be_bytes();
        Self::hash_fast(DOMAIN_EDGE, &[tree_key, &pk_bytes, centroid_bytes])
    }

    /// Combines another multiset digest in-place.
    pub fn add_assign(&mut self, other: Self) {
        for (dst, src) in self.0.iter_mut().zip(other.0) {
            *dst = dst.wrapping_add(src);
        }
    }

    /// Encodes lanes in canonical big-endian order.
    #[must_use]
    pub fn encode(&self) -> [u8; LTHASH_BYTES] {
        let mut out = [0_u8; LTHASH_BYTES];
        for (i, lane) in self.0.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&lane.to_be_bytes());
        }
        out
    }

    /// Decodes lanes from canonical big-endian bytes.
    #[must_use]
    pub fn decode(bytes: &[u8; LTHASH_BYTES]) -> Self {
        let mut lanes = [0_u64; 8];
        for (i, lane) in lanes.iter_mut().enumerate() {
            let chunk: [u8; 8] = bytes[i * 8..(i + 1) * 8].try_into().expect("fixed lane");
            *lane = u64::from_be_bytes(chunk);
        }
        Self(lanes)
    }

    fn hash_sha512(domain: u8, feed: impl FnOnce(&mut Sha512)) -> Self {
        let mut h = Sha512::new();
        h.update(b"KTANN-LTHASH-V1");
        h.update([domain]);
        feed(&mut h);
        let digest: [u8; 64] = h.finalize().into();
        let mut lanes = [0_u64; 8];
        for (i, lane) in lanes.iter_mut().enumerate() {
            *lane = u64::from_le_bytes(digest[i * 8..(i + 1) * 8].try_into().expect("lane"));
        }
        Self(lanes)
    }

    fn hash_fast(domain: u8, parts: &[&[u8]]) -> Self {
        let total_len = 1 + parts.iter().map(|p| 4 + p.len()).sum::<usize>();
        if total_len <= FAST_STACK_BYTES {
            let mut stack = [0_u8; FAST_STACK_BYTES];
            Self::encode_fast_input(&mut stack[..total_len], domain, parts);
            Self::lanes_from_fast(&stack[..total_len])
        } else {
            let mut heap = vec![0_u8; total_len];
            Self::encode_fast_input(&mut heap, domain, parts);
            Self::lanes_from_fast(&heap)
        }
    }

    fn encode_fast_input(dst: &mut [u8], domain: u8, parts: &[&[u8]]) {
        dst[0] = domain;
        let mut pos = 1;
        for part in parts {
            let len_bytes = (part.len() as u32).to_be_bytes();
            dst[pos..pos + 4].copy_from_slice(&len_bytes);
            pos += 4;
            dst[pos..pos + part.len()].copy_from_slice(part);
            pos += part.len();
        }
        debug_assert_eq!(pos, dst.len());
    }

    fn lanes_from_fast(input: &[u8]) -> Self {
        let mut lanes = [0_u64; 8];
        for (i, &seed) in FAST_SEEDS.iter().enumerate() {
            let h = xxh3_128_with_seed(input, seed);
            lanes[i * 2] = h as u64;
            lanes[i * 2 + 1] = (h >> 64) as u64;
        }
        Self(lanes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiset_addition_is_order_independent_and_sensitive_to_edits() {
        let sum = |items: &[LtHash]| {
            let mut acc = LtHash::ZERO;
            for &it in items {
                acc.add_assign(it);
            }
            acc
        };
        let a = LtHash::from_kv(b"k1", b"v1");
        let b = LtHash::from_kv(b"k2", b"v2");
        let c = LtHash::from_kv(b"k3", b"v3");
        assert_eq!(sum(&[a, b, c]), sum(&[c, a, b]));
        assert_ne!(sum(&[a, b]), sum(&[a, LtHash::from_kv(b"k2", b"v2-mut")]));
        let ab = sum(&[a, b]);
        assert_eq!(LtHash::decode(&ab.encode()), ab);
    }

    #[test]
    fn fast_internal_digests_are_commutative_domain_separated_and_handle_large_inputs() {
        let pk1 = PartitionKey::new(1).unwrap();
        let pk2 = PartitionKey::new(2).unwrap();

        let m1 = LtHash::from_membership(b"tk", pk1, b"id1", b"fields-a");
        let m2 = LtHash::from_membership(b"tk", pk2, b"id2", b"fields-b");
        let mut s1 = LtHash::ZERO;
        s1.add_assign(m1);
        s1.add_assign(m2);
        let mut s2 = LtHash::ZERO;
        s2.add_assign(m2);
        s2.add_assign(m1);
        assert_eq!(s1, s2);
        assert_eq!(LtHash::decode(&s1.encode()), s1);

        // Sensitive to every component (tree key, partition key, id, fields).
        assert_ne!(
            m1,
            LtHash::from_membership(b"tk2", pk1, b"id1", b"fields-a")
        );
        assert_ne!(m1, LtHash::from_membership(b"tk", pk2, b"id1", b"fields-a"));
        assert_ne!(m1, LtHash::from_membership(b"tk", pk1, b"id2", b"fields-a"));
        assert_ne!(m1, LtHash::from_membership(b"tk", pk1, b"id1", b"fields-x"));

        // Edge digests cover both stack (small) and heap (> FAST_STACK_BYTES) paths.
        let small_edge = LtHash::from_edge(b"tk", pk1, b"centroid");
        let large_centroid = vec![0x42_u8; FAST_STACK_BYTES + 256];
        let mut large_centroid_mut = large_centroid.clone();
        large_centroid_mut[FAST_STACK_BYTES + 100] ^= 1;
        let large_edge = LtHash::from_edge(b"tk", pk1, &large_centroid);
        let large_edge_mut = LtHash::from_edge(b"tk", pk1, &large_centroid_mut);
        assert_ne!(large_edge, large_edge_mut);
        assert_ne!(small_edge, LtHash::from_edge(b"tk", pk2, b"centroid"));
        assert_ne!(
            LtHash::from_membership(b"tk", pk1, b"", b""),
            LtHash::from_edge(b"tk", pk1, b"")
        );
    }
}
