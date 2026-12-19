# Share one persistent format version across index storage and bulk artifacts

The Persistent Format defines Logical Keys, stored values, adapter physical
keys, byte-determining algorithms, and framed boundary tokens (Bulk Build
`KTANNBF` tokens and distributed verification `KTANNVF` frames). One format
version (`storage::FORMAT_VERSION`) is encoded at every format boundary
because index storage and boundary artifacts share encodings and evolve
together.

Loading an Index Manifest or boundary token validates its format version and
returns `UnsupportedFormat` on mismatch; malformed or noncanonical bytes return
`Corruption`. The current version, frame headers, and complete token inventory
live in [Storage](../design/storage.md#61-manifests-and-serving-values) and
[Bulk artifact formats](../design/storage.md#63-build-metadata-and-bulk-artifact-formats).
