# Keep exact filter projections and strong leaf synopses

Each Leaf Entry projects the record's non-Tree-Key filter fields alongside its
Record ID and RaBitQ code so exact filtering evaluates inside leaf scans
without loading Vector Records. Tree Key fields are omitted from Leaf Entries
and Partition Synopses because Tree Key values are already encoded in the
enclosing key and folded away per tree before leaf traversal.

Each leaf maintains an optional conservative Partition Synopsis over
synopsis-tracked non-Tree-Key fields (`MinMax`, `MinMaxBloom`, or opt-out
`None`) and propagates SQL three-valued truth sets (`TRUE`, `FALSE`, `UNKNOWN`)
to prove `NoMatch` or `AllMatch` without breaking arbitrary `Not` over NULLs.
Synopses only grow outside topology transitions, so a writer protects a
`Synopsis` only when it expands it; split draining and foreground writes share
one `Synopsis` per leaf and conflict only when both expand it.

See [Filtering](../design/filtering.md) for predicate compilation and synopsis
classification, and [Storage](../design/storage.md#62-deterministic-persistent-algorithms)
for Bloom sizing and wire codecs.
