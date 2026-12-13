# Filter Predicates and Tree Key Planning

This module owns Filter Predicate semantics, exact columnar evaluation, and
conservative Tree Key range planning. It describes the implemented contract,
not a proposed extension.

[Public API](api.md#3-schema-and-predicates) owns caller-visible types and
validation limits. [Search](search.md) owns snapshot acquisition, budgeted tree
enumeration, traversal, candidate selection, and exact reranking.
[Storage](storage.md) owns field encodings;
[Maintenance](maintenance.md) owns atomic membership changes.

## 1. Goals and invariants

Filtering must preserve exact eligibility while allowing approximate neighbor
selection. Its invariants are:

1. Every returned hit makes the complete Filter Predicate TRUE. FALSE and
   UNKNOWN never qualify.
2. Tree Key planning is conservative: it may never exclude a record that could
   make the predicate TRUE within the admitted search work.
3. Leaf Entry filter fields agree with the authoritative Vector Record. A
   mutation changes both projections atomically.
4. Predicate compilation, Tree Key planning, and columnar evaluation use the
   same typed comparison and NULL semantics, including arbitrary nesting of
   `Not`.
5. One search evaluates routing and leaf entries from the same backend snapshot.
   Malformed persisted values fail closed as `Corruption`.
6. Predicate compilation, range expansion, and tree enumeration are bounded.

Filtering does not guarantee global filtered top-k, a minimum hit count, or a
recall/latency SLA. The Rust API accepts a typed expression tree, not SQL text.
SQL parsing, field-to-field comparisons, LIKE, regex, full-text, array operators,
and predicates over Opaque Payload bytes are outside this contract.

## 2. Schema binding and validation

Fields belong to the immutable Index Configuration. `FieldId` is a zero-based
position in its ordered schema; Record field values use the same positions.
Every record supplies one value for every declared field. Fields are non-nullable
unless declared nullable; Tree Key fields must be non-nullable.

Predicates support `Compare`, `In`, `And`, `Or`, `Not`, `IsNull`, and `IsNotNull`.
Comparisons use `Eq`, `NotEq`, `Lt`, `LessOrEqual`, `Gt`, or `GreaterOrEqual`.
Omitting the predicate imposes no filter. Literal types must match the declared
field type without implicit coercion. Booleans order `false < true`; integers
and finite floats use numeric order; strings use raw UTF-8 byte order without
normalization or case-folding. Negative floating-point zero canonicalizes to
positive zero. Comparison literals cannot be NULL, and `In` lists cannot contain
NULL.

`SearchRequest::with_predicate` attaches an expression. Schema-dependent
validation occurs once during explicit `SearchRequest::validate` or search
submission. `CompiledFilter::compile` validates the expression, binds fields
against the handle's immutable `IndexManifest`, normalizes it into exact SQL
three-valued Negation Normal Form (NNF: pushing `Not` down via De Morgan's laws,
operator inversion, `NOT(In(nonempty)) = NotIn`, `NOT(In([])) = TRUE`, and
`NOT(IsNull) = IsNotNull`), constant-folds into `Unsatisfiable`, `MatchAll`, or
a residual `Expr(CompiledPredicate)`, decomposes top-level `And` into
pure-Tree-Key, mixed, and pure-leaf conjuncts, and compiles atomic terms into monomorphic typed
predicates bound to dense non-Tree-Key `LeafColumns` ordinals with sorted
deduplicated membership sets.

An `Unsatisfiable` filter returns an empty `SearchOutcome` with zero storage
reads. Invalid caller expressions return `InvalidArgument`; stored field/type
mismatches return `Corruption`.

## 3. Three-valued evaluation

Evaluation follows SQL TRUE/FALSE/UNKNOWN semantics. Only TRUE qualifies.

| Expression | Non-NULL field | NULL field |
| --- | --- | --- |
| Comparison against a non-NULL literal | TRUE or FALSE | UNKNOWN |
| Nonempty `In` | TRUE or FALSE | UNKNOWN |
| `IsNull` | FALSE | TRUE |
| `IsNotNull` | TRUE | FALSE |

FALSE dominates `And`; TRUE dominates `Or`; otherwise UNKNOWN propagates.
`Not(TRUE)` is FALSE, `Not(FALSE)` is TRUE, and `Not(UNKNOWN)` is UNKNOWN.
`And([])` is TRUE; `Or([])` and empty `In` are FALSE. Empty `In` is FALSE even
for a NULL field, so its negation is TRUE. Compare-to-NULL is invalid; NULL
checks must use `IsNull` or `IsNotNull`.

## 4. Conservative Tree Key planning

Any declared field may participate in a predicate. Tree Key fields additionally
form the ordered memcomparable tuple that selects one tree for each record.
An empty Tree Key schema yields one tree and still supports filtering.

Planning extracts a bounded DNF of per-field single-interval conjunctions
directly from the compiled NNF `CompiledFilter`, capped at
`MAX_TREE_KEY_SCAN_RANGES = 1_024` branches. Correlated multi-field disjunctions
such as `(a = 1 AND b = 'us') OR (a = 2 AND b = 'eu')` stay as exact complete
tuples without Cartesian blowup. `NotEq` and `NotIn` stay unbounded in range
derivation (avoiding `O(N)` range fragmentation) and remain enforced exactly
during key acceptance and specialization.

When every DNF branch resolves to a complete exact Tree Key, planning emits
`TreeKeyPlan::ExactKeys` and enumeration uses point `get` or bounded `batch_get`
(with a `SPARSE_EXACT_MIN_BATCH = 16` minimum chunk to avoid 1-key serial RPC
loops when leading keys are absent). Otherwise planning emits ordered disjoint
directory ranges derived from leading prefix equality and representable range
bounds, and enumeration uses `scan_raw_validated` or bounded
`batch_scan_raw_validated` waves (`DIRECTORY_BATCH_SCAN = 32`). When disjoint
expansion exceeds `MAX_TREE_KEY_SCAN_RANGES`, planning widens conservatively via
a bounding-box hull instead of dropping alternatives.

Because `CompiledFilter` decomposes top-level `And` into pure-Tree-Key, mixed,
and pure-leaf conjuncts, non-mixed queries evaluate pure-Tree-Key conjuncts
during directory acceptance and assign every surviving tree one shared
`TreePredicates::Shared` residual (or `TreePredicates::None` when no leaf term
remains) with zero per-tree AST cloning. Only genuinely mixed expressions
specialize per tree via `CompiledFilter::specialize_for_tree` (sharing
immutable `Arc` subtrees and membership sets), producing
`TreePredicates::PerTree`: trees folding to `Unsatisfiable` are skipped, trees
folding to `MatchAll` skip per-entry evaluation, and residual `Expr` trees
evaluate only non-Tree-Key terms.

Tree enumeration finishes before partition traversal under the shared Tree Key
budget, preserving deterministic budget accounting and bounded materialization.

## 5. Search integration and resource behavior

Search evaluates each non-`MatchAll` tree's residual `CompiledPredicate` against
decoded columnar `LeafColumns` (`Bool`, `I64`, `F64`, `String` with lazy null
bitmaps) in 64-entry bitmask chunks via monomorphic typed predicates with zero
per-entry `Value` allocation. Per-leaf synopses are intentionally omitted
([ADR 0005](../adr/0005-strong-leaf-prefilter.md)); filtering cannot hide
malformed data in a loaded leaf body, so decoding and validation remain required
even for entries rejected by the predicate.

There is no separate Leaf Entry scan budget; admitted partition sizes determine
scan work. Selective predicates accumulate concave effective-leaf credit and
may visit additional partitions within the Search Budget
([Search](search.md#61-snapshot-and-traversal-order)); exact reranking still
loads original vectors as defined in
[Search](search.md#63-candidate-selection).

## 6. Implementation and validation

| Contract | Implementation and evidence |
| --- | --- |
| Typed values, schema binding, and input limits | [`Predicate::validate` and `Value`](../../src/api/schema.rs), request validation in [`SearchRequest`](../../src/api/search.rs) |
| Exact three-valued evaluation, NNF folding, and per-tree specialization | [`CompiledFilter` and `CompiledPredicate`](../../src/search/predicate.rs), with independent truth-oracle properties |
| Conservative Tree Key ranges and bounded fallback | [`search::plan`](../../src/search/plan.rs) and its planning tests |
| End-to-end filtering and tree selection | [`filtering.kddt`](../../tests/datadriven/filtering.kddt), [`search.kddt`](../../tests/datadriven/search.kddt), and [`fanout.kddt`](../../tests/datadriven/fanout.kddt), executed by [`tests/e2e/main.rs`](../../tests/e2e/main.rs) |

Validation covers empty expressions, NULLs, type boundaries, nested negation,
range widening, and malformed stored fields. The rationale is recorded in
[ADR 0004](../adr/0004-sharded-kmeans-forest.md) and
[ADR 0005](../adr/0005-strong-leaf-prefilter.md).
