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
