//! Bulk Build conservation elements over the shared [`MultisetDigest`].
//!
//! Disjoint Build Units sum these elements so publication proves exact leaf
//! membership (`RecordLocation` vs. `LeafEntry`) and tree closure (partition
//! definitions vs. Child Entries) without materializing a global artifact.

use crate::api::{PartitionKey, TreeId};
use crate::search::rabitq::CodeRef;
use crate::storage::digest::{Domain, MultisetDigest};

/// Hashes one `(Tree ID, Leaf Partition Key, Record ID, canonical fields, vector
/// fingerprint)` membership binding. `vector_fp` is the 64-bit fingerprint of the record's
/// canonical vector bits, so a vector that differs between the pass coding its Leaf Entry
/// and the pass writing its `VectorRecord` breaks conservation. Each record's Tree Key is
/// bound to its Tree ID separately, by the per-tree Tree Key digests carried in
/// `ShardLocations`.
#[must_use]
pub(crate) fn membership_digest(
    tree_id: TreeId,
    partition: PartitionKey,
    id: &[u8],
    fields_bytes: &[u8],
    vector_fp: u64,
) -> MultisetDigest {
    MultisetDigest::element(Domain::BulkMembership, |e| {
        e.u64(tree_id.get())
            .u64(partition.get())
            .bytes(id)
            .bytes(fields_bytes)
            .u64(vector_fp);
    })
}

/// Hashes one `(Tree ID, child Partition Key, centroid code, dispersion)` parent-child binding.
#[must_use]
pub(crate) fn edge_digest(
    tree_id: TreeId,
    child: PartitionKey,
    code: CodeRef<'_>,
    dispersion: f64,
) -> MultisetDigest {
    MultisetDigest::element(Domain::BulkEdge, |e| {
        e.u64(tree_id.get()).u64(child.get());
        code.for_each_wire_chunk(|chunk| {
            e.fixed(chunk);
        });
        e.f64(dispersion);
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::rabitq::CentroidCode;

    /// Pins the element hashes of the Bulk Build conservation domains.
    #[test]
    fn bulk_digest_golden_values() {
        let code = CentroidCode::quantize(&[1.0, 2.0]).unwrap();
        let (t, pk) = (TreeId::new(3).unwrap(), PartitionKey::new(4).unwrap());
        let got = [
            membership_digest(t, pk, b"id", b"f", 5).to_be_bytes(),
            edge_digest(t, pk, code.code_ref(), 0.25).to_be_bytes(),
        ];
        assert_eq!(
            got,
            [
                [
                    0xe8, 0xed, 0x35, 0x8f, 0x6e, 0xd7, 0xdd, 0x9f, 0x13, 0x62, 0x00, 0xb4, 0x0a,
                    0xc4, 0x55, 0x04
                ],
                [
                    0xb1, 0xc8, 0x26, 0xf0, 0x0b, 0x2a, 0xe2, 0x07, 0x89, 0xba, 0x82, 0x85, 0xf0,
                    0xa8, 0xbe, 0xa7
                ]
            ]
        );
    }

    #[test]
    fn digests_are_commutative_domain_separated_and_sensitive_to_edits() {
        let sum = |items: &[MultisetDigest]| items.iter().copied().sum::<MultisetDigest>();
        let (t1, t2) = (TreeId::new(1).unwrap(), TreeId::new(2).unwrap());
        let (pk1, pk2) = (PartitionKey::new(1).unwrap(), PartitionKey::new(2).unwrap());
        let m1 = membership_digest(t1, pk1, b"id1", b"fields-a", 7);
        let m2 = membership_digest(t1, pk2, b"id2", b"fields-b", 7);
        assert_eq!(sum(&[m1, m2]), sum(&[m2, m1]));
        assert_ne!(m1, membership_digest(t2, pk1, b"id1", b"fields-a", 7));
        assert_ne!(m1, membership_digest(t1, pk2, b"id1", b"fields-a", 7));
        assert_ne!(m1, membership_digest(t1, pk1, b"id2", b"fields-a", 7));
        assert_ne!(m1, membership_digest(t1, pk1, b"id1", b"fields-x", 7));
        assert_ne!(m1, membership_digest(t1, pk1, b"id1", b"fields-a", 8));

        let c1 = CentroidCode::quantize(&[1.0, 2.0, 3.0, 4.0]).unwrap();
        let c2 = CentroidCode::quantize(&[1.0, 2.0, 3.0, 5.0]).unwrap();
        let e1 = edge_digest(t1, pk1, c1.code_ref(), 0.25);
        assert_ne!(e1, edge_digest(t2, pk1, c1.code_ref(), 0.25));
        assert_ne!(e1, edge_digest(t1, pk1, c2.code_ref(), 0.25));
        assert_ne!(e1, edge_digest(t1, pk1, c1.code_ref(), 0.5));
        assert_eq!(
            edge_digest(t1, pk1, c1.code_ref(), 0.0),
            edge_digest(t1, pk1, c1.code_ref(), -0.0)
        );
        assert_ne!(
            membership_digest(t1, pk1, b"", b"", 0),
            edge_digest(t1, pk1, c1.code_ref(), 0.0)
        );
    }
}
