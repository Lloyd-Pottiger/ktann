//! Exact Vector Record reranking for globally selected Leaf Entries.
//!
//! Only SQL TRUE entries qualify. Following ADR 0019, reranking trusts
//! atomically maintained projections: for candidates originating from a `Ready`
//! Leaf Partition, it first batch-probes [`PartitionCache`] for validated
//! canonical raw little-endian `f32` vector bytes keyed by `(index, tree_key,
//! partition, record_id, ready_epoch)` (zero KV reads on warm hits). Cache
//! misses and candidates from transitional leaf states batch-read only
//! `LogicalKey::Record` from one snapshot and validate each `VectorRecord`'s
//! frame, embedded Record ID (zero-copy), trailing filter fields, and exact
//! exhaustion before fusing canonical little-endian `f32` validation with exact
//! eight-chain `f64` distance ranking directly over the raw vector bytes — and
//! only after full fail-closed validation succeeds are `Ready`-leaf vector
//! bytes published to [`PartitionCache`]. Ties use unsigned lexicographic
//! Record ID order, and L2 square roots run only on the final `<= k` winners.

use std::sync::Arc;

use bytes::Bytes;

use crate::api::{Error, ErrorKind, Result, SearchHit};
use crate::storage::ReadLogicalTxn;
use crate::storage::backend::ReadOps;
use crate::storage::keys::TreeKey;
use crate::storage::values::ValueCodec;

use super::CoopBudget;
use super::cache::{CachedRecordInstall, PartitionCache};
use super::candidates::LeafCandidate;
#[cfg(test)]
use super::numeric::MetricKernel;
use super::numeric::{ExactQuery, compare_finite};

/// Target raw-record payload budget per backend rerank batch (4 MiB).
const TARGET_RECORD_BATCH_BYTES: usize = 4 * 1024 * 1024;
/// Upper bound matching backend point-read batch ceilings (`1,024`).
const MAX_RECORD_LOAD_BATCH: usize = 1_024;
/// Minimum batch size even at `MAX_DIMENSION`.
const MIN_RECORD_LOAD_BATCH: usize = 32;

/// Dimension-aware rerank batch size: up to 1,024 records for compact vectors
/// (avoiding extra FDB RTTs at large `k`) while keeping raw in-flight record
/// bytes near 4 MiB at extreme dimensions.
pub(crate) const fn record_load_batch(dimension: usize) -> usize {
    let per_record = dimension.saturating_mul(4).saturating_add(64);
    let by_bytes = TARGET_RECORD_BATCH_BYTES / per_record;
    if by_bytes < MIN_RECORD_LOAD_BATCH {
        MIN_RECORD_LOAD_BATCH
    } else if by_bytes > MAX_RECORD_LOAD_BATCH {
        MAX_RECORD_LOAD_BATCH
    } else {
        by_bytes
    }
}

/// Exact hits and the number of authoritative Vector Records read.
///
/// Global candidate admission owns the rerank budget; this stage reports the
/// actual reads through `SearchBudgetUsage::exact_rerank_candidates`.
pub(crate) struct ExactRerankOutcome {
    hits: Vec<SearchHit>,
    exact_rerank_candidates: u32,
}

impl ExactRerankOutcome {
    /// Returns the hits ordered by exact distance and Record ID bytes.
    #[cfg(test)]
    pub(crate) fn hits(&self) -> &[SearchHit] {
        &self.hits
    }

    /// Consumes the outcome and returns its hits.
    pub(crate) fn into_hits(self) -> Vec<SearchHit> {
        self.hits
    }

    /// Returns how many Vector Records were read and exactly reranked.
    pub(crate) const fn exact_rerank_candidates(&self) -> u32 {
        self.exact_rerank_candidates
    }
}

/// Loads original Vector Records and exactly reranks the selected candidates
/// using an [`ExactQuery`] already validated and normalized during search
/// preparation.
///
/// `candidates` are the filtered, globally selected candidates in deterministic
/// rough order (rough distance, then Record ID); `exact_query` borrows the
/// original unrotated caller vector. Every load reads only `LogicalKey::Record`
/// from `txn`'s one consistent snapshot in bounded batches.
///
/// Global candidate admission has already bounded this work by the rerank
/// budget. Every supplied candidate is loaded exactly once.
///
/// The stage fails closed. A missing `VectorRecord`, a Record ID embedded in
/// the record value that disagrees with the requested candidate, or any
/// malformed or noncanonical `VectorRecord` bytes (including trailing filter
/// fields) are `Corruption`. Candidate selection has already validated that
/// surviving candidate Record IDs are unique.
///
/// Final ordering selects the top `k` by exact ranking value and then unsigned
/// lexicographic Record ID bytes, sorts those `<= k` winners, and builds Search
/// Hits carrying the caller-visible exact f64 distance. The result is
/// deterministic for identical inputs.
#[expect(
    clippy::too_many_arguments,
    reason = "rerank stage borrows snapshot transaction, shared cache, tree keys, prepared query, candidates, and cooperative check without wrapping allocations"
)]
pub(crate) async fn exact_rerank_validated<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    trees: &[TreeKey],
    exact_query: ExactQuery<'_>,
    mut candidates: Vec<LeafCandidate>,
    k: usize,
    coop: &mut CoopBudget,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<ExactRerankOutcome> {
    if k == 0 {
        return Err(Error::invalid_argument());
    }

    let load_count = candidates.len();
    let mut scored: Vec<(Bytes, f64)> = Vec::with_capacity(load_count);
    if load_count != 0 {
        let manifest = txn.require_manifest()?;
        let index = manifest.logical_index_id();
        let dimension = manifest.config().dimension();
        let codec = ValueCodec::for_index(manifest);
        let batch_size = record_load_batch(dimension);
        let record_work = 64 + dimension.saturating_mul(2);
        let cache_enabled = cache.capacity_bytes() > 0;
        let mut ready_slots = Vec::new();
        let mut cached_slots: Vec<Option<Arc<[u8]>>> = Vec::new();
        let mut miss_indices = Vec::new();
        for (batch_index, batch) in candidates.chunks_mut(batch_size).enumerate() {
            check()?;
            if batch_index > 0 {
                coop.yield_now(check).await?;
            }
            cached_slots.clear();
            cached_slots.resize(batch.len(), None);
            miss_indices.clear();

            if cache_enabled {
                ready_slots.clear();
                let mut lookup_reqs = Vec::new();
                for (slot, candidate) in batch.iter().enumerate() {
                    if let Some(ready) = candidate.ready_leaf()
                        && let Some(tree_key) = trees.get(ready.tree as usize)
                    {
                        ready_slots.push(slot);
                        lookup_reqs.push((
                            tree_key,
                            ready.partition,
                            candidate.record_id().as_ref(),
                            ready.epoch,
                        ));
                    }
                }
                if !lookup_reqs.is_empty() {
                    let hits = cache.lookup_record_batch(index, &lookup_reqs);
                    for (&slot, hit) in ready_slots.iter().zip(hits) {
                        cached_slots[slot] = hit;
                    }
                }
            }

            for (slot, cached) in cached_slots.iter().enumerate() {
                if cached.is_none() {
                    miss_indices.push(slot);
                }
            }

            let mut raw_misses = if miss_indices.is_empty() {
                Vec::new().into_iter()
            } else {
                let fetched = txn
                    .batch_get_raw_records(miss_indices.iter().map(|&i| batch[i].record_id()))
                    .await?;
                if fetched.len() != miss_indices.len() {
                    return Err(Error::new(ErrorKind::Backend));
                }
                fetched.into_iter()
            };

            let mut to_install: Vec<CachedRecordInstall> = Vec::new();
            let mut uncharged = 0_usize;
            for (candidate, cached) in batch.iter_mut().zip(cached_slots.iter_mut()) {
                if uncharged >= 32 {
                    coop.consume(uncharged * record_work, check).await?;
                    uncharged = 0;
                }
                if let Some(vec_bytes) = cached.take() {
                    let ranking = exact_query.distance_le_bytes(&vec_bytes)?;
                    scored.push((candidate.take_record_id(), ranking));
                } else {
                    let raw = raw_misses
                        .next()
                        .flatten()
                        .ok_or_else(|| Error::new(ErrorKind::Corruption))?;
                    let ready_to_cache = if cache_enabled {
                        candidate.ready_leaf().and_then(|ready| {
                            trees
                                .get(ready.tree as usize)
                                .map(|tree_key| (tree_key, ready))
                        })
                    } else {
                        None
                    };
                    // Validate frame, embedded Record ID, trailing filter fields,
                    // exact exhaustion, and canonical LE f32 vector bits before
                    // copying vector bytes for cache publication (ADR 0019).
                    let (ranking, cached_vec) = codec.decode_vector_record_with(
                        candidate.record_id(),
                        raw,
                        |vec_bytes| {
                            let ranking = exact_query.distance_le_bytes(vec_bytes)?;
                            let cached_vec = ready_to_cache.map(|_| Arc::<[u8]>::from(vec_bytes));
                            Ok((ranking, cached_vec))
                        },
                    )?;
                    let id = candidate.take_record_id();
                    if let Some(((tree_key, ready), vector_le_bytes)) =
                        ready_to_cache.zip(cached_vec)
                    {
                        to_install.push(CachedRecordInstall {
                            index,
                            tree_key: tree_key.clone(),
                            partition: ready.partition,
                            record_id: id.clone(),
                            epoch: ready.epoch,
                            vector_le_bytes,
                        });
                    }
                    scored.push((id, ranking));
                }
                uncharged += 1;
            }
            if uncharged > 0 {
                coop.consume(uncharged * record_work, check).await?;
            }
            if !to_install.is_empty() {
                cache.install_record_batch(to_install);
            }
        }
    }

    let cmp_scored = |left: &(Bytes, f64), right: &(Bytes, f64)| {
        compare_finite(left.1, right.1).then_with(|| left.0.cmp(&right.0))
    };
    if scored.len() > k {
        scored.select_nth_unstable_by(k - 1, cmp_scored);
        scored.truncate(k);
    }
    scored.sort_unstable_by(cmp_scored);

    let mut hits = Vec::with_capacity(scored.len());
    for (id, ranking) in scored {
        // Persistent record decoding validated the Record ID and the kernel
        // guarantees a finite distance, so construction can only fail on
        // corrupted persistent state.
        hits.push(
            SearchHit::from_validated(id, exact_query.public_distance(ranking))
                .map_err(|_| Error::new(ErrorKind::Corruption))?,
        );
    }

    Ok(ExactRerankOutcome {
        hits,
        exact_rerank_candidates: u32::try_from(load_count)
            .map_err(|_| Error::new(ErrorKind::LimitExceeded))?,
    })
}

/// Validates `query` and runs exact reranking over `candidates`.
#[cfg(test)]
pub(crate) async fn exact_rerank<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    kernel: MetricKernel,
    query: &[f32],
    candidates: Vec<LeafCandidate>,
    k: usize,
    coop: &mut CoopBudget,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<ExactRerankOutcome> {
    let disabled = PartitionCache::new(0);
    exact_rerank_with_cache(
        txn,
        &disabled,
        &[],
        kernel,
        query,
        candidates,
        k,
        coop,
        check,
    )
    .await
}

/// Validates `query` and runs exact reranking over `candidates` against `cache`.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "test helper mirrors exact_rerank_validated with cache and trees"
)]
pub(crate) async fn exact_rerank_with_cache<T: ReadOps>(
    txn: &mut ReadLogicalTxn<'_, T>,
    cache: &PartitionCache,
    trees: &[TreeKey],
    kernel: MetricKernel,
    query: &[f32],
    candidates: Vec<LeafCandidate>,
    k: usize,
    coop: &mut CoopBudget,
    check: &(impl Fn() -> Result<()> + Sync),
) -> Result<ExactRerankOutcome> {
    if k == 0 {
        return Err(Error::invalid_argument());
    }
    let exact_query = kernel.prepare_exact_query(query)?;
    exact_rerank_validated(txn, cache, trees, exact_query, candidates, k, coop, check).await
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use bytes::Bytes;

    use crate::api::{
        CompareOp, DataType, ErrorKind, FieldId, FieldSchema, IndexConfig, LogicalIndexId, Metric,
        PartitionKey, Predicate, Result, Value,
    };
    use crate::storage::ReadLogicalTxn;
    use crate::storage::keys::{self, TreeKey};
    use crate::storage::test_support::MockReadTxn;
    use crate::storage::values::{
        IndexLifecycle, IndexManifest, PersistentValue, RecordLocation, ValueCodec, VectorRecord,
    };

    use super::super::CoopBudget;
    use super::super::cache::PartitionCache;
    use super::super::candidates::ReadyLeafRef;
    use super::super::numeric::MetricKernel;
    use super::super::predicate::CompiledFilter;
    use super::{ExactRerankOutcome, LeafCandidate, exact_rerank, exact_rerank_with_cache};

    const DIMENSION: usize = 3;
    const SEED: [u8; 32] = [7; 32];
    const QUERY: [f32; DIMENSION] = [3.5, -2.0, 7.25];

    #[derive(Clone)]
    struct TestRecord {
        id: String,
        vector: [f32; DIMENSION],
        bucket: i64,
        tag: Option<&'static str>,
        score: Option<f64>,
    }

    impl TestRecord {
        fn fields(&self) -> Vec<Value> {
            vec![
                Value::I64(self.bucket),
                self.tag
                    .map_or(Value::Null, |tag| Value::String(tag.to_owned())),
                self.score.map_or(Value::Null, Value::F64),
            ]
        }
    }

    fn manifest(metric: Metric) -> IndexManifest {
        let fields = vec![
            FieldSchema::new("bucket", DataType::I64).expect("valid field"),
            FieldSchema::new("tag", DataType::String)
                .expect("valid field")
                .nullable(),
            FieldSchema::new("score", DataType::F64)
                .expect("valid field")
                .nullable(),
        ];
        let config = IndexConfig::new(DIMENSION, metric)
            .expect("valid config")
            .with_fields(fields)
            .expect("valid fields")
            .with_tree_key_fields(vec![FieldId(0)])
            .expect("valid tree key fields");
        IndexManifest::new(
            IndexLifecycle::Active,
            LogicalIndexId::new(1).expect("valid id"),
            config,
            SEED,
        )
        .expect("valid manifest")
    }

    /// A deterministic, replayable record set with NULLs and boundary values.
    fn fixture_records(count: i32) -> Vec<TestRecord> {
        let mut state = 0x2545_f491_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // [-10, 10) at 24-bit granularity; the +1 keeps every vector nonzero.
            (state >> 8) as f32 / 16_777_216.0 * 20.0 - 10.0
        };
        (0..count)
            .map(|index| TestRecord {
                id: format!("r{index:02}"),
                vector: [next() + 1.0, next(), next()],
                bucket: i64::from(index % 4),
                tag: match index % 3 {
                    0 => None,
                    1 => Some("red"),
                    _ => Some("blue"),
                },
                score: match index % 4 {
                    0 => None,
                    1 => Some(0.0),
                    2 => Some(1.5),
                    _ => Some(-2.5),
                },
            })
            .collect()
    }

    fn tree_key(bucket: i64) -> TreeKey {
        TreeKey::encode(&[DataType::I64], &[Value::I64(bucket)]).expect("canonical tree key")
    }

    fn leaf(value: u64) -> PartitionKey {
        PartitionKey::new(value).expect("valid partition key")
    }

    fn candidate(record: &TestRecord, rough: f64) -> LeafCandidate {
        LeafCandidate::from_test(Bytes::copy_from_slice(record.id.as_bytes()), rough)
    }

    fn record_item(manifest: &IndexManifest, record: &TestRecord) -> (Vec<u8>, Vec<u8>) {
        let id = Bytes::copy_from_slice(record.id.as_bytes());
        let key = keys::record_key(manifest.logical_index_id(), &id).expect("record key");
        let value = ValueCodec::for_index(manifest)
            .encode(&PersistentValue::VectorRecord(VectorRecord::new(
                id,
                record.vector.to_vec(),
                record.fields(),
            )))
            .expect("encode record");
        (key, value)
    }

    fn location_item(
        manifest: &IndexManifest,
        record: &TestRecord,
        leaf: u64,
    ) -> (Vec<u8>, Vec<u8>) {
        let id = Bytes::copy_from_slice(record.id.as_bytes());
        let key = keys::location_key(manifest.logical_index_id(), &id).expect("location key");
        let value = ValueCodec::for_index(manifest)
            .encode(&PersistentValue::RecordLocation(RecordLocation::new(
                tree_key(record.bucket),
                self::leaf(leaf),
            )))
            .expect("encode location");
        (key, value)
    }

    fn record_data(manifest: &IndexManifest, records: &[TestRecord]) -> Vec<(Vec<u8>, Vec<u8>)> {
        records
            .iter()
            .map(|record| record_item(manifest, record))
            .collect()
    }

    /// A rerank fixture mock: the rerank stage only point-reads Vector Records;
    /// it never scans.
    fn mock_txn(items: Vec<(Vec<u8>, Vec<u8>)>) -> MockReadTxn {
        MockReadTxn::new(items).with_failing_scans()
    }

    async fn rerank(
        manifest: &IndexManifest,
        txn: MockReadTxn,
        candidates: Vec<LeafCandidate>,
        k: usize,
    ) -> Result<ExactRerankOutcome> {
        let mut txn = ReadLogicalTxn::for_index(txn, manifest);
        let kernel =
            MetricKernel::new(DIMENSION, manifest.config().metric()).expect("valid kernel");
        let mut coop = CoopBudget::new();
        exact_rerank(&mut txn, kernel, &QUERY, candidates, k, &mut coop, &|| {
            Ok(())
        })
        .await
    }

    fn compare(left: f64, right: f64) -> Ordering {
        if left < right {
            Ordering::Less
        } else if left > right {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    }

    fn oracle_topk(metric: Metric, records: &[&TestRecord], k: usize) -> Vec<(Bytes, f64)> {
        let mut scored: Vec<(Bytes, f64)> = records
            .iter()
            .map(|record| {
                (
                    Bytes::copy_from_slice(record.id.as_bytes()),
                    crate::search::test_support::exact_distance(metric, &QUERY, &record.vector),
                )
            })
            .collect();
        scored.sort_by(|left, right| compare(left.1, right.1).then_with(|| left.0.cmp(&right.0)));
        scored.truncate(k);
        scored
    }

    fn assert_hits(outcome: &ExactRerankOutcome, expected: &[(Bytes, f64)]) {
        assert_eq!(outcome.hits().len(), expected.len());
        for (hit, (id, distance)) in outcome.hits().iter().zip(expected) {
            assert_eq!(hit.id(), id);
            assert_eq!(hit.distance(), *distance);
        }
    }

    fn candidates(records: &[TestRecord]) -> Vec<LeafCandidate> {
        records
            .iter()
            .enumerate()
            .map(|(index, record)| candidate(record, index as f64))
            .collect()
    }

    #[tokio::test]
    async fn rerank_matches_the_brute_force_oracle_for_every_metric() {
        let records = fixture_records(24);
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let manifest = manifest(metric);
            let data = record_data(&manifest, &records);
            let expected_reads = records.len() as u32;
            let outcome = rerank(&manifest, mock_txn(data), candidates(&records), 5)
                .await
                .expect("rerank succeeds");
            let expected = oracle_topk(metric, &records.iter().collect::<Vec<_>>(), 5);
            assert_hits(&outcome, &expected);
            assert_eq!(outcome.exact_rerank_candidates(), expected_reads);
        }
    }

    #[tokio::test]
    async fn filtered_rerank_matches_the_filtered_oracle_for_every_metric() {
        let records = fixture_records(24);
        let predicates = [
            // Numeric boundary: scores are exactly 0.0, 1.5, or -2.5.
            (
                Predicate::Compare {
                    field: FieldId(2),
                    op: CompareOp::GreaterOrEqual,
                    value: Value::F64(1.5),
                },
                Box::new(|record: &TestRecord| record.score.is_some_and(|s| s >= 1.5))
                    as Box<dyn Fn(&TestRecord) -> bool>,
            ),
            // Nested boolean: (tag = 'red' OR score < 0) AND score IS NOT NULL.
            (
                Predicate::And(vec![
                    Predicate::Or(vec![
                        Predicate::Compare {
                            field: FieldId(1),
                            op: CompareOp::Eq,
                            value: Value::String("red".to_owned()),
                        },
                        Predicate::Compare {
                            field: FieldId(2),
                            op: CompareOp::Lt,
                            value: Value::F64(0.0),
                        },
                    ]),
                    Predicate::IsNotNull(FieldId(2)),
                ]),
                Box::new(|record: &TestRecord| {
                    (record.tag == Some("red") || record.score.is_some_and(|s| s < 0.0))
                        && record.score.is_some()
                }),
            ),
        ];

        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let manifest = manifest(metric);
            for (predicate, oracle) in &predicates {
                let compiled =
                    CompiledFilter::compile(predicate.clone(), &manifest).expect("compile");
                let filtered: Vec<_> = records
                    .iter()
                    .enumerate()
                    .filter(|(_, record)| compiled.matches(&record.fields()).expect("filter"))
                    .map(|(index, record)| candidate(record, index as f64))
                    .collect();
                let expected_reads = filtered.len() as u32;
                let data = record_data(&manifest, &records);
                let outcome = rerank(&manifest, mock_txn(data), filtered, 4)
                    .await
                    .expect("rerank succeeds");
                let qualifying: Vec<&TestRecord> = records.iter().filter(|r| oracle(r)).collect();
                let expected = oracle_topk(metric, &qualifying, 4);
                assert_hits(&outcome, &expected);
                assert_eq!(outcome.exact_rerank_candidates(), expected_reads);
            }
        }
    }

    #[test]
    fn predicate_boundaries_match_a_three_valued_oracle() {
        let manifest = manifest(Metric::L2);
        let records = [
            TestRecord {
                id: "nulls".to_owned(),
                vector: [1.0, 0.0, 0.0],
                bucket: 0,
                tag: None,
                score: None,
            },
            TestRecord {
                id: "empty".to_owned(),
                vector: [0.0, 1.0, 0.0],
                bucket: 1,
                tag: Some(""),
                score: Some(0.0),
            },
            TestRecord {
                id: "red".to_owned(),
                vector: [0.0, 0.0, 1.0],
                bucket: 2,
                tag: Some("red"),
                score: Some(1.5),
            },
            TestRecord {
                id: "blue".to_owned(),
                vector: [1.0, 1.0, 0.0],
                bucket: 3,
                tag: Some("blue"),
                score: Some(-1.5),
            },
            TestRecord {
                id: "red-neg".to_owned(),
                vector: [1.0, 0.0, 1.0],
                bucket: 4,
                tag: Some("red"),
                score: Some(-1.5),
            },
        ];
        let compare = |field: u16, op: CompareOp, value: Value| Predicate::Compare {
            field: FieldId(field),
            op,
            value,
        };
        let cases: Vec<(Predicate, Vec<&str>)> = vec![
            // Boundary equality and inequality include the exact boundary.
            (
                compare(2, CompareOp::LessOrEqual, Value::F64(0.0)),
                vec!["empty", "blue", "red-neg"],
            ),
            (
                compare(1, CompareOp::Eq, Value::String(String::new())),
                vec!["empty"],
            ),
            (
                compare(1, CompareOp::NotEq, Value::String(String::new())),
                vec!["red", "blue", "red-neg"],
            ),
            // NOT over a NULL-comparing expression is still UNKNOWN.
            (
                Predicate::Not(Box::new(compare(
                    1,
                    CompareOp::Eq,
                    Value::String("red".to_owned()),
                ))),
                vec!["empty", "blue"],
            ),
            (Predicate::IsNull(FieldId(2)), vec!["nulls"]),
            (
                Predicate::IsNotNull(FieldId(1)),
                vec!["empty", "red", "blue", "red-neg"],
            ),
            // Nested boolean over both fields.
            (
                Predicate::And(vec![
                    Predicate::Or(vec![
                        compare(1, CompareOp::Eq, Value::String("red".to_owned())),
                        compare(2, CompareOp::Lt, Value::F64(0.0)),
                    ]),
                    Predicate::IsNotNull(FieldId(2)),
                ]),
                vec!["red", "blue", "red-neg"],
            ),
        ];

        for (predicate, expected) in cases {
            let compiled = CompiledFilter::compile(predicate, &manifest).expect("compile");
            let admitted: Vec<&[u8]> = records
                .iter()
                .filter(|record| compiled.matches(&record.fields()).expect("filter"))
                .map(|record| record.id.as_bytes())
                .collect();
            assert_eq!(
                admitted,
                expected.iter().map(|id| id.as_bytes()).collect::<Vec<_>>()
            );
        }
    }

    #[tokio::test]
    async fn a_missing_record_is_corruption() {
        let manifest = manifest(Metric::L2);
        let records = fixture_records(24);
        let outcome = rerank(
            &manifest,
            mock_txn(vec![]),
            vec![candidate(&records[0], 0.0)],
            1,
        )
        .await;
        assert_eq!(
            outcome.err().map(|error| error.kind()),
            Some(ErrorKind::Corruption)
        );
    }

    #[tokio::test]
    async fn rerank_reads_only_record_keys_per_adr_0019() {
        let manifest = manifest(Metric::L2);
        let records = fixture_records(6);

        // No RecordLocation rows exist at all (or they point elsewhere): rerank
        // reads only LogicalKey::Record, issuing exactly N point reads.
        let mut data = record_data(&manifest, &records);
        data.push(location_item(&manifest, &records[0], 99));
        let mut txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
        let kernel =
            MetricKernel::new(DIMENSION, manifest.config().metric()).expect("valid kernel");
        let mut coop = CoopBudget::new();
        let outcome = exact_rerank(
            &mut txn,
            kernel,
            &QUERY,
            candidates(&records),
            3,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("rerank reads only VectorRecord keys");
        let expected = oracle_topk(Metric::L2, &records.iter().collect::<Vec<_>>(), 3);
        assert_hits(&outcome, &expected);
        assert_eq!(txn.into_raw().batch_sizes, vec![records.len()]);
    }

    #[tokio::test]
    async fn a_record_id_mismatch_is_corruption() {
        let manifest = manifest(Metric::L2);
        let records = fixture_records(24);

        // The stored record value encodes another Record ID under this key.
        let id = Bytes::copy_from_slice(records[0].id.as_bytes());
        let key = keys::record_key(manifest.logical_index_id(), &id).expect("record key");
        let value = ValueCodec::for_index(&manifest)
            .encode(&PersistentValue::VectorRecord(VectorRecord::new(
                Bytes::from_static(b"other"),
                records[0].vector.to_vec(),
                records[0].fields(),
            )))
            .expect("encode record");
        let outcome = rerank(
            &manifest,
            mock_txn(vec![(key, value)]),
            vec![candidate(&records[0], 0.0)],
            1,
        )
        .await;
        assert_eq!(
            outcome.err().map(|error| error.kind()),
            Some(ErrorKind::Corruption)
        );
    }

    #[tokio::test]
    async fn malformed_vector_record_bytes_fail_closed_as_corruption() {
        let manifest = manifest(Metric::L2);
        let record = TestRecord {
            id: "r00".to_owned(),
            vector: [1.0, 2.0, 3.0],
            bucket: 1,
            tag: Some("ok"),
            score: Some(1.5),
        };
        let (key, valid) = record_item(&manifest, &record);
        // VectorRecord has no u32 dimension prefix; LE f32 vector components start at tag(1) + id_len(2) + id(3) = 6.
        let vec_offset = 1 + 2 + record.id.len();
        // Offset of fields: vec_offset + DIMENSION * 4 = 18.
        let fields_offset = vec_offset + DIMENSION * 4;

        let mut wrong_tag = valid.clone();
        wrong_tag[0] = 0x05;

        let mut wrong_dim = valid.clone();
        wrong_dim.splice(vec_offset..vec_offset, 0.0_f32.to_le_bytes());

        let mut nan_vec = valid.clone();
        nan_vec[vec_offset..vec_offset + 4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());

        let mut neg_zero_vec = valid.clone();
        neg_zero_vec[vec_offset..vec_offset + 4]
            .copy_from_slice(&(-0.0_f32).to_bits().to_le_bytes());

        let mut bad_field_count = valid.clone();
        bad_field_count[fields_offset..fields_offset + 2].copy_from_slice(&2_u16.to_be_bytes());

        let mut null_non_nullable = valid.clone();
        null_non_nullable[fields_offset + 2] = 0;

        let mut bad_utf8 = valid.clone();
        // Field 0 (I64): tag(1) + 8 = 9 bytes; Field 1 (String "ok"): tag(1) + len(4) + 2 bytes.
        let str_bytes_offset = fields_offset + 2 + 9 + 1 + 4;
        bad_utf8[str_bytes_offset] = 0xff;

        let mut neg_zero_f64 = valid.clone();
        let f64_bytes_offset = str_bytes_offset + 2 + 1;
        neg_zero_f64[f64_bytes_offset..f64_bytes_offset + 8]
            .copy_from_slice(&(-0.0_f64).to_bits().to_be_bytes());

        let mut trailing_byte = valid.clone();
        trailing_byte.push(0);

        let mut truncated = valid.clone();
        truncated.pop();

        for bad in [
            Vec::new(),
            wrong_tag,
            wrong_dim,
            nan_vec,
            neg_zero_vec,
            bad_field_count,
            null_non_nullable,
            bad_utf8,
            neg_zero_f64,
            trailing_byte,
            truncated,
        ] {
            let outcome = rerank(
                &manifest,
                mock_txn(vec![(key.clone(), bad)]),
                vec![candidate(&record, 0.0)],
                1,
            )
            .await;
            assert_eq!(
                outcome.err().map(|error| error.kind()),
                Some(ErrorKind::Corruption)
            );
        }
    }

    #[tokio::test]
    async fn empty_candidates_do_not_load_records() {
        let manifest = manifest(Metric::L2);
        let outcome = rerank(&manifest, mock_txn(vec![]), vec![], 1)
            .await
            .expect("rerank succeeds");
        assert!(outcome.hits().is_empty());
        assert_eq!(outcome.exact_rerank_candidates(), 0);
    }

    #[tokio::test]
    async fn record_loads_respect_bounded_backend_batches() {
        let manifest = manifest(Metric::L2);
        let batch_size = super::record_load_batch(DIMENSION);
        // Force a full batch and a partial batch. Each candidate reads one
        // Record key, so max_batch_size == batch_size admits both
        // batches while rejecting any unbounded or 2x-key read.
        let records = fixture_records(batch_size as i32 + 6);
        let data = record_data(&manifest, &records);
        let mut txn = mock_txn(data);
        txn.max_batch_size = batch_size;
        let outcome = rerank(&manifest, txn, candidates(&records), 5)
            .await
            .expect("batched rerank succeeds");
        let expected = oracle_topk(Metric::L2, &records.iter().collect::<Vec<_>>(), 5);
        assert_hits(&outcome, &expected);
        assert_eq!(outcome.exact_rerank_candidates(), records.len() as u32);
    }

    #[test]
    fn record_load_batch_scales_with_dimension_within_bounds() {
        assert_eq!(super::record_load_batch(3), 1_024);
        assert_eq!(super::record_load_batch(128), 1_024);
        assert_eq!(super::record_load_batch(768), 1_024);
        assert_eq!(super::record_load_batch(1_536), 675);
        assert_eq!(super::record_load_batch(crate::api::MAX_DIMENSION), 63);
        assert_eq!(super::record_load_batch(usize::MAX), 32);
    }

    #[tokio::test]
    async fn identical_distances_order_by_record_id_bytes_deterministically() {
        let manifest = manifest(Metric::L2);
        let records: Vec<TestRecord> = ["b", "aa", "a", "ab"]
            .into_iter()
            .enumerate()
            .map(|(index, id)| TestRecord {
                id: id.to_owned(),
                vector: [1.0, 2.0, 3.0],
                bucket: index as i64,
                tag: None,
                score: None,
            })
            .collect();
        let data = record_data(&manifest, &records);

        for (k, expected_ids) in [
            (2, vec![b"a".as_slice(), b"aa"]),
            (4, vec![b"a".as_slice(), b"aa", b"ab", b"b"]),
        ] {
            let mut previous = None;
            for _ in 0..2 {
                let outcome = rerank(&manifest, mock_txn(data.clone()), candidates(&records), k)
                    .await
                    .expect("rerank succeeds");
                let ids: Vec<&[u8]> = outcome.hits().iter().map(|hit| hit.id().as_ref()).collect();
                assert_eq!(ids, expected_ids);
                let distances: Vec<f64> = outcome.hits().iter().map(|hit| hit.distance()).collect();
                assert!(distances.windows(2).all(|pair| pair[0] == pair[1]));
                if let Some(previous) = previous {
                    assert_eq!(distances, previous, "identical inputs rerank identically");
                }
                previous = Some(distances);
            }
        }
    }

    #[tokio::test]
    async fn rerank_rejects_a_zero_result_limit() {
        let manifest = manifest(Metric::L2);
        let outcome = rerank(&manifest, mock_txn(vec![]), vec![], 0).await;
        assert_eq!(
            outcome.err().map(|error| error.kind()),
            Some(ErrorKind::InvalidArgument)
        );
    }

    fn ready_candidates(records: &[TestRecord], partition: u64, epoch: u64) -> Vec<LeafCandidate> {
        records
            .iter()
            .enumerate()
            .map(|(index, record)| {
                LeafCandidate::from_test_ready(
                    Bytes::copy_from_slice(record.id.as_bytes()),
                    index as f64,
                    ReadyLeafRef {
                        tree: 0,
                        partition: leaf(partition),
                        epoch,
                    },
                )
            })
            .collect()
    }

    #[tokio::test]
    async fn warm_ready_leaf_rerank_skips_kv_reads_and_is_bit_identical_across_metrics() {
        let records = fixture_records(24);
        let trees = [tree_key(0)];
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            let manifest = manifest(metric);
            let data = record_data(&manifest, &records);
            let cache = PartitionCache::new(1 << 20);
            let kernel = MetricKernel::new(DIMENSION, metric).expect("valid kernel");
            let mut coop = CoopBudget::new();

            // Cold pass loads every candidate from KV and populates the record cache.
            let mut cold_txn = ReadLogicalTxn::for_index(mock_txn(data), &manifest);
            let cold = exact_rerank_with_cache(
                &mut cold_txn,
                &cache,
                &trees,
                kernel,
                &QUERY,
                ready_candidates(&records, 1, 7),
                5,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .expect("cold rerank");
            assert_eq!(cold_txn.into_raw().batch_sizes, vec![records.len()]);
            assert_eq!(cold.exact_rerank_candidates(), records.len() as u32);

            // Warm pass runs against an EMPTY mock KV store: zero KV reads, bit-identical hits.
            let mut warm_txn = ReadLogicalTxn::for_index(mock_txn(vec![]), &manifest);
            let warm = exact_rerank_with_cache(
                &mut warm_txn,
                &cache,
                &trees,
                kernel,
                &QUERY,
                ready_candidates(&records, 1, 7),
                5,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .expect("warm rerank");
            assert!(
                warm_txn.into_raw().batch_sizes.is_empty(),
                "warm rerank must issue zero KV LogicalKey::Record reads"
            );
            assert_eq!(
                warm.exact_rerank_candidates(),
                cold.exact_rerank_candidates()
            );
            assert_eq!(warm.hits().len(), cold.hits().len());
            for (w, c) in warm.hits().iter().zip(cold.hits()) {
                assert_eq!(w.id(), c.id());
                assert_eq!(w.distance().to_bits(), c.distance().to_bits());
            }
        }
    }

    #[tokio::test]
    async fn partial_warmth_epoch_invalidation_and_historical_snapshots_stay_consistent() {
        let mut records_v1 = fixture_records(12);
        let manifest = manifest(Metric::L2);
        let trees = [tree_key(0)];
        let cache = PartitionCache::new(1 << 20);
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let mut coop = CoopBudget::new();

        // Warm only the first 6 records at epoch 10.
        let mut txn1 =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records_v1)), &manifest);
        exact_rerank_with_cache(
            &mut txn1,
            &cache,
            &trees,
            kernel,
            &QUERY,
            ready_candidates(&records_v1[..6], 1, 10),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("warm first half");
        assert_eq!(txn1.into_raw().batch_sizes, vec![6]);

        // Reranking all 12 at epoch 10 reads ONLY the 6 uncached misses.
        let mut txn2 =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records_v1)), &manifest);
        let partial = exact_rerank_with_cache(
            &mut txn2,
            &cache,
            &trees,
            kernel,
            &QUERY,
            ready_candidates(&records_v1, 1, 10),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("partial warm rerank");
        assert_eq!(txn2.into_raw().batch_sizes, vec![6]);
        assert_hits(
            &partial,
            &oracle_topk(Metric::L2, &records_v1.iter().collect::<Vec<_>>(), 4),
        );

        // Mutate r00's vector directly to QUERY (distance 0.0) and bump leaf epoch 10 -> 11.
        let mut records_v2 = records_v1.clone();
        records_v2[0].vector = QUERY;
        let mut txn_v2 =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records_v2)), &manifest);
        let updated = exact_rerank_with_cache(
            &mut txn_v2,
            &cache,
            &trees,
            kernel,
            &QUERY,
            ready_candidates(&records_v2, 1, 11),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("epoch 11 rerank");
        assert_eq!(txn_v2.into_raw().batch_sizes, vec![12]);
        assert_eq!(updated.hits()[0].id().as_ref(), b"r00");
        assert_eq!(updated.hits()[0].distance(), 0.0);

        // Historical snapshot reading epoch 10 misses cache (epoch 11 > 10),
        // returns exact epoch-10 distances, and does NOT downgrade epoch 11.
        records_v1[0].vector = [100.0, 100.0, 100.0];
        let mut txn_old =
            ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records_v1)), &manifest);
        let historical = exact_rerank_with_cache(
            &mut txn_old,
            &cache,
            &trees,
            kernel,
            &QUERY,
            ready_candidates(&records_v1, 1, 10),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("historical epoch 10 rerank");
        assert_eq!(txn_old.into_raw().batch_sizes, vec![12]);
        assert_hits(
            &historical,
            &oracle_topk(Metric::L2, &records_v1.iter().collect::<Vec<_>>(), 4),
        );

        // Epoch 11 remains warm in cache (zero KV reads against empty store).
        let mut txn_v2_warm = ReadLogicalTxn::for_index(mock_txn(vec![]), &manifest);
        let warm_v2 = exact_rerank_with_cache(
            &mut txn_v2_warm,
            &cache,
            &trees,
            kernel,
            &QUERY,
            ready_candidates(&records_v2, 1, 11),
            4,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .expect("epoch 11 still warm");
        assert!(txn_v2_warm.into_raw().batch_sizes.is_empty());
        assert_eq!(warm_v2.hits()[0].id().as_ref(), b"r00");
        assert_eq!(warm_v2.hits()[0].distance(), 0.0);
    }

    #[tokio::test]
    async fn non_ready_corrupt_and_zero_capacity_never_cache_records() {
        let records = fixture_records(4);
        let manifest = manifest(Metric::L2);
        let trees = [tree_key(0)];
        let kernel = MetricKernel::new(DIMENSION, Metric::L2).expect("valid kernel");
        let mut coop = CoopBudget::new();

        // 1. Non-Ready candidates (`ready_leaf == None`) always read from KV and never install.
        let cache = PartitionCache::new(1 << 20);
        for _ in 0..2 {
            let mut txn =
                ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records)), &manifest);
            let outcome = exact_rerank_with_cache(
                &mut txn,
                &cache,
                &trees,
                kernel,
                &QUERY,
                candidates(&records),
                2,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .expect("non-ready rerank");
            assert_eq!(txn.into_raw().batch_sizes, vec![records.len()]);
            assert_eq!(outcome.exact_rerank_candidates(), records.len() as u32);
        }
        assert_eq!(
            cache.lookup_record_batch(
                manifest.logical_index_id(),
                &[(&trees[0], leaf(1), b"r00", 1)],
            ),
            vec![None]
        );

        // 2. Corrupt VectorRecord fails closed and installs NOTHING from that batch.
        let mut corrupt_data = record_data(&manifest, &records);
        corrupt_data[1].1.push(0xff); // trailing garbage on second record
        let mut bad_txn = ReadLogicalTxn::for_index(mock_txn(corrupt_data), &manifest);
        let err = exact_rerank_with_cache(
            &mut bad_txn,
            &cache,
            &trees,
            kernel,
            &QUERY,
            ready_candidates(&records, 1, 5),
            2,
            &mut coop,
            &|| Ok(()),
        )
        .await
        .err()
        .expect("corrupt record fails closed");
        assert_eq!(err.kind(), ErrorKind::Corruption);
        assert!(
            cache
                .lookup_record_batch(
                    manifest.logical_index_id(),
                    &[
                        (&trees[0], leaf(1), b"r00", 5),
                        (&trees[0], leaf(1), b"r01", 5),
                    ],
                )
                .into_iter()
                .all(|entry| entry.is_none()),
            "corrupt batch must never populate record cache"
        );

        // 3. Zero capacity disables record caching completely.
        let disabled = PartitionCache::new(0);
        for _ in 0..2 {
            let mut txn =
                ReadLogicalTxn::for_index(mock_txn(record_data(&manifest, &records)), &manifest);
            exact_rerank_with_cache(
                &mut txn,
                &disabled,
                &trees,
                kernel,
                &QUERY,
                ready_candidates(&records, 1, 5),
                2,
                &mut coop,
                &|| Ok(()),
            )
            .await
            .expect("zero-capacity rerank");
            assert_eq!(txn.into_raw().batch_sizes, vec![records.len()]);
        }
    }
}
