//! Bulk Build conservation elements over the shared [`MultisetDigest`].
//!
//! Disjoint Build Units sum these elements so publication proves exact leaf
//! membership (`VectorRecord` and `RecordLocation` vs. `LeafEntry`) and tree closure
//! (partition definitions vs. Child Entries) without materializing a global artifact.

use crate::api::{PartitionKey, TreeId};
use crate::search::rabitq::CodeRef;
use crate::storage::digest::{Domain, MultisetDigest};

/// Hashes one `(Tree Key, Record ID, canonical non-Tree-Key fields)` membership element.
///
/// `IngestBucket` sums it over the `VectorRecord`s it writes and `EmitShard` over the
/// `LeafEntry`s it writes; equal sums prove every record landed in exactly one leaf of its
/// own tree with its own fields.
#[must_use]
pub(crate) fn membership_digest(tree_key: &[u8], id: &[u8], fields_bytes: &[u8]) -> MultisetDigest {
    MultisetDigest::element(Domain::BulkMembership, |e| {
        e.bytes(tree_key).bytes(id).bytes(fields_bytes);
    })
}

/// Hashes one `(Tree ID, leaf Partition Key, Record ID)` location element.
///
/// `EmitLocations` sums it over the `RecordLocation`s it writes and `EmitShard` over the
/// `LeafEntry`s it writes; equal sums prove every location points at its record's leaf.
#[must_use]
pub(crate) fn location_digest(tree_id: TreeId, leaf: PartitionKey, id: &[u8]) -> MultisetDigest {
    MultisetDigest::element(Domain::BulkLocation, |e| {
        e.u64(tree_id.get()).u64(leaf.get()).bytes(id);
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
            membership_digest(b"tk", b"id", b"f").to_be_bytes(),
            location_digest(t, pk, b"id").to_be_bytes(),
            edge_digest(t, pk, code.code_ref(), 0.25).to_be_bytes(),
        ];
        assert_eq!(
            got,
            [
                [
                    0xbf, 0x26, 0xde, 0x0f, 0x72, 0x1e, 0x05, 0x36, 0x84, 0xf3, 0x93, 0xba, 0xef,
                    0xba, 0xaf, 0x67
                ],
                [
                    0x7e, 0x98, 0xd0, 0x57, 0x82, 0xc8, 0xf7, 0x7c, 0x0e, 0x60, 0x95, 0x77, 0x36,
                    0xdf, 0x69, 0x04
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
        let pk1 = PartitionKey::new(1).unwrap();
        let m1 = membership_digest(b"tk", b"id1", b"fields-a");
        let m2 = membership_digest(b"tk", b"id2", b"fields-b");
        assert_eq!(sum(&[m1, m2]), sum(&[m2, m1]));
        assert_ne!(m1, membership_digest(b"tk2", b"id1", b"fields-a"));
        assert_ne!(m1, membership_digest(b"tk", b"id2", b"fields-a"));
        assert_ne!(m1, membership_digest(b"tk", b"id1", b"fields-x"));
        assert_ne!(m1, membership_digest(b"tkid1", b"", b"fields-a"));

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
            membership_digest(b"", b"", b""),
            edge_digest(t1, pk1, c1.code_ref(), 0.0)
        );
    }
}
