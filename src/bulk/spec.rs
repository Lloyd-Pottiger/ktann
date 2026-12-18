//! Backend-free Bulk Build descriptor (`BuildSpec`) and synchronous pure stage primitives.
//!
//! A driver exports [`BuildSpec`] from its [`BulkBuildJob`](crate::api::BulkBuildJob) and
//! ships its bytes (`to_bytes` / `from_bytes`) to stateless workers (Spark, Ray, Kubernetes
//! jobs) that run single-driver [`plan_from_sample`](BuildSpec::plan_from_sample) or
//! distributed two-stage [`plan_coarse`](BuildSpec::plan_coarse) /
//! [`route_plan_sample`](BuildSpec::route_plan_sample) /
//! [`train_plan_bucket`](BuildSpec::train_plan_bucket) /
//! [`finish_plan`](BuildSpec::finish_plan), plus
//! [`scatter_records`](BuildSpec::scatter_records),
//! [`merge_summaries`](BuildSpec::merge_summaries), and
//! [`shard_map`](BuildSpec::shard_map) synchronously with zero `Runtime` or storage-adapter
//! dependency.

use std::fmt;

use bytes::Bytes;

use crate::api::{
    BulkBuildOptions, BulkWorkerOptions, Error, ErrorKind, IndexConfig, LogicalIndexId, Record,
    Result,
};
use crate::storage::backend::HardLimits;
use crate::storage::values::wire::Decoder;
use crate::storage::values::{
    IndexLifecycle, IndexManifest, decode_index_manifest, encode_index_manifest,
};

use super::artifact::{KIND_BUILD_SPEC, build_frame, decode_frame_kind};
use super::plan::ShardPlan;
use super::plan_two_stage::{
    CoarsePlan, PlanBucket, build_coarse_plan, finish_coarse_plan, route_plan_sample_stream,
    train_plan_bucket_stream,
};
use super::sharded::scatter_records_stream;
use super::stage::{
    BuildPlan, MAX_SCATTER_UNITS, ScatterSummary, ScatterSummaryData, ShardMap, ShardMapData,
};

/// Self-contained, backend-free descriptor of one `Building` Logical Index.
///
/// Carries the immutable `Building` Index Manifest and the target backend's stable
/// [`HardLimits`] so stateless workers can execute every pure Bulk Build stage
/// synchronously without instantiating a `Runtime` or linking a storage adapter.
#[derive(Clone, PartialEq)]
pub struct BuildSpec {
    manifest: IndexManifest,
    hard_limits: HardLimits,
}

impl BuildSpec {
    pub(crate) fn new(manifest: IndexManifest, hard_limits: HardLimits) -> Self {
        Self {
            manifest,
            hard_limits,
        }
    }

    /// The never-reused Logical Index ID of this Bulk Build.
    #[must_use]
    pub const fn logical_index_id(&self) -> LogicalIndexId {
        self.manifest.logical_index_id()
    }

    /// The validated immutable Index Configuration bound to this build.
    #[must_use]
    pub const fn config(&self) -> &IndexConfig {
        self.manifest.config()
    }

    /// Stable physical key and value byte limits of the target backend.
    #[must_use]
    pub const fn hard_limits(&self) -> HardLimits {
        self.hard_limits
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn manifest(&self) -> &IndexManifest {
        &self.manifest
    }

    /// Canonical versioned, checksummed encoding for shipping to stateless workers.
    ///
    /// # Errors
    /// Returns [`ErrorKind::InvalidArgument`] if the manifest or hard limits are invalid.
    pub fn to_bytes(&self) -> Result<Bytes> {
        if self.manifest.lifecycle() != IndexLifecycle::Building
            || self.hard_limits.max_key_bytes == 0
            || self.hard_limits.max_value_bytes == 0
        {
            return Err(Error::invalid_argument());
        }
        build_frame(KIND_BUILD_SPEC, |w| {
            encode_index_manifest(w, &self.manifest)?;
            w.u64(self.hard_limits.max_key_bytes as u64);
            w.u64(self.hard_limits.max_value_bytes as u64);
            Ok(())
        })
    }

    /// Decodes a [`BuildSpec`] produced by [`Self::to_bytes`].
    ///
    /// # Errors
    /// `UnsupportedFormat` for another format version; `Corruption` for a bad checksum,
    /// wrong frame kind, non-`Building` lifecycle, zero limits, or malformed payload.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let body = decode_frame_kind(bytes, KIND_BUILD_SPEC)?;
        let mut r = Decoder::unbounded(body);
        let manifest = decode_index_manifest(&mut r)?;
        if manifest.lifecycle() != IndexLifecycle::Building {
            return Err(corrupt());
        }
        let max_key_bytes = usize::try_from(r.u64()?).map_err(|_| corrupt())?;
        let max_value_bytes = usize::try_from(r.u64()?).map_err(|_| corrupt())?;
        r.finish()?;
        if max_key_bytes == 0 || max_value_bytes == 0 {
            return Err(corrupt());
        }
        Ok(Self {
            manifest,
            hard_limits: HardLimits {
                max_key_bytes,
                max_value_bytes,
            },
        })
    }

    /// Builds the deterministic [`BuildPlan`] from a caller-provided sample of source
    /// records, pinning `scatter_units`, `build_options`, and `worker_options.memory_bytes`.
    /// Pure: performs no backend I/O.
    ///
    /// Supply `estimated_items = Some(n)` when passing a bounded sample of a larger dataset
    /// so Coarse Shard and Record-ID bucket counts scale to `n.max(seen)`; pass `None` when
    /// streaming the full dataset. `scatter_units` must be `0` when the sample is empty and
    /// `1..=1_000_000` otherwise.
    ///
    /// # Errors
    /// `InvalidArgument` for invalid options, invalid `scatter_units`, or invalid sample
    /// records; `LimitExceeded` if `worker_options.memory_bytes` cannot hold the minimum
    /// planning working set.
    pub fn plan_from_sample<I>(
        &self,
        sample: I,
        estimated_items: Option<u64>,
        scatter_units: u32,
        build_options: BulkBuildOptions,
        worker_options: &BulkWorkerOptions,
    ) -> Result<BuildPlan>
    where
        I: IntoIterator<Item = Result<Record>>,
    {
        build_options.validate()?;
        worker_options.validate()?;
        if scatter_units > MAX_SCATTER_UNITS {
            return Err(Error::invalid_argument());
        }
        let (shard, _) = ShardPlan::build_from_sample(
            sample,
            estimated_items,
            &self.manifest,
            build_options.sample_items,
            worker_options.memory_bytes,
            worker_options.parallelism.max(1),
            &|| Ok(()),
        )?;
        BuildPlan::new(
            &self.manifest,
            build_options,
            worker_options.memory_bytes as u64,
            scatter_units,
            shard,
        )
    }

    /// Runs Stage 0a of distributed two-stage planning on the driver from a bounded sample
    /// (retaining at most `65,536` rows / `256 MiB`), returning a compact [`CoarsePlan`].
    /// Pure: performs no backend I/O.
    ///
    /// Small heavy trees that already have `>= 128` sample rows per shard are finalized
    /// directly in Stage 0a; large heavy trees train up to `256` quantized `i8` L1
    /// super-centers and density-proportional per-bucket shard budgets for parallel Stage 0b
    /// training via [`Self::route_plan_sample`], [`Self::train_plan_bucket`], and
    /// [`Self::finish_plan`]. When `coarse.plan_buckets() == 0`, Stage 0b requires no work
    /// and `finish_plan(&coarse, &[])` produces the final [`BuildPlan`] directly.
    ///
    /// `worker_options.memory_bytes` sizes the resulting index's Coarse Shards and Record-ID
    /// buckets while the Stage 0a driver sample stays bounded by `min(256 MiB, memory_bytes / 2)`.
    ///
    /// # Errors
    /// `InvalidArgument` for invalid options, invalid `scatter_units`, or invalid sample
    /// records; `LimitExceeded` if `worker_options.memory_bytes` cannot hold the minimum
    /// planning working set.
    pub fn plan_coarse<I>(
        &self,
        sample: I,
        estimated_items: Option<u64>,
        scatter_units: u32,
        build_options: BulkBuildOptions,
        worker_options: &BulkWorkerOptions,
    ) -> Result<CoarsePlan>
    where
        I: IntoIterator<Item = Result<Record>>,
    {
        build_options.validate()?;
        worker_options.validate()?;
        build_coarse_plan(
            sample,
            estimated_items,
            scatter_units,
            &self.manifest,
            build_options,
            worker_options,
            &|| Ok(()),
        )
    }

    /// Runs Stage 0b map on a stateless worker, routing a distributed sample split against
    /// `coarse`'s L1 `i8` super-centers into self-delimiting plain `(record_id, rotated_vector)`
    /// row bytes delivered to `emit_row(bucket, row_bytes)` in O(1) scratch memory.
    ///
    /// Records belonging to light trees or heavy trees already finalized in Stage 0a are
    /// validated and skipped. Returns the number of routed sample rows emitted.
    ///
    /// # Errors
    /// `InvalidArgument` for a foreign [`CoarsePlan`] or invalid record; `Corruption` for a
    /// malformed [`CoarsePlan`]; or any error returned by `sample` or `emit_row`.
    pub fn route_plan_sample<I, F>(
        &self,
        coarse: &CoarsePlan,
        sample: I,
        emit_row: F,
    ) -> Result<u64>
    where
        I: IntoIterator<Item = Result<Record>>,
        F: FnMut(u32, &[u8]) -> Result<()>,
    {
        route_plan_sample_stream(&self.manifest, coarse, sample, emit_row)
    }

    /// Runs Stage 0b reduce on a stateless worker for one global L1 `bucket`
    /// (`0..coarse.plan_buckets()`), training its density-proportional `i8` coarse centers
    /// (with post-quantization collapse/overload salting) from plain concatenable row chunks
    /// emitted by [`Self::route_plan_sample`].
    ///
    /// Input chunks may be concatenated and delivered in any order; bounded reservoir
    /// sampling pinned by `coarse`'s `memory_bytes` and in-place ascending Record-ID sorting
    /// keep memory bounded and outputs byte-deterministic across heterogeneous workers.
    ///
    /// # Errors
    /// `InvalidArgument` for a foreign [`CoarsePlan`], out-of-range `bucket`, or invalid
    /// `worker_options`; `LimitExceeded` if `worker_options.memory_bytes` cannot hold the
    /// pinned bucket working set; `Corruption` for malformed plan or sample row bytes.
    pub fn train_plan_bucket<I>(
        &self,
        coarse: &CoarsePlan,
        bucket: u32,
        rows: I,
        worker_options: &BulkWorkerOptions,
    ) -> Result<PlanBucket>
    where
        I: IntoIterator<Item = Result<Bytes>>,
    {
        worker_options.validate()?;
        train_plan_bucket_stream(
            &self.manifest,
            coarse,
            bucket,
            rows,
            worker_options.memory_bytes,
            worker_options.parallelism.max(1),
        )
    }

    /// Runs Stage 0c on the driver, validating a complete set of [`PlanBucket`] outputs
    /// (collapsing byte-identical speculative duplicates and rejecting conflicts) and
    /// assembling the final [`BuildPlan`] consumed by [`Self::scatter_records`] and
    /// [`Self::shard_map`].
    ///
    /// # Errors
    /// `InvalidArgument` for a foreign [`CoarsePlan`] or [`PlanBucket`], missing buckets, or
    /// unexpected buckets when `coarse.plan_buckets() == 0`; `Corruption` for conflicting or
    /// malformed bucket payloads.
    pub fn finish_plan(&self, coarse: &CoarsePlan, buckets: &[PlanBucket]) -> Result<BuildPlan> {
        finish_coarse_plan(&self.manifest, coarse, buckets)
    }

    /// Streams one split (`scatter_unit`) of source records into self-delimiting plain row
    /// bytes delivered to `emit_row(source_shard, row_bytes)`, returning the split's
    /// [`ScatterSummary`]. Pure: performs no backend I/O and holds O(1) scratch memory.
    ///
    /// Bytes emitted for any `source_shard` are self-delimiting and concatenable in any
    /// order; route them to Wave 0 `EmitShard` units via [`ShardMap::shard_unit`] (or
    /// [`ShardMap::remap_shard`]).
    ///
    /// `records` must carry their payloads: each routed row fingerprints its record's
    /// payload presence and bytes, and
    /// [`BulkBuildJob::emit_records`](crate::api::BulkBuildJob::emit_records) must later
    /// receive identical records.
    ///
    /// # Errors
    /// `InvalidArgument` for a foreign plan, out-of-range `scatter_unit`, or invalid record;
    /// `LimitExceeded` if a record exceeds [`Self::hard_limits`]; or any error returned by
    /// `records` or `emit_row`.
    pub fn scatter_records<I, F>(
        &self,
        plan: &BuildPlan,
        scatter_unit: u32,
        records: I,
        emit_row: F,
    ) -> Result<ScatterSummary>
    where
        I: IntoIterator<Item = Result<Record>>,
        F: FnMut(u32, &[u8]) -> Result<()>,
    {
        if scatter_unit >= plan.scatter_units() {
            return Err(Error::invalid_argument());
        }
        let shard = plan.bind(&self.manifest)?;
        let kernel = self.manifest.vector_kernel()?;
        let (shard_counts, bucket_counts) = scatter_records_stream(
            records,
            &self.manifest,
            kernel,
            &shard,
            self.hard_limits,
            &|| Ok(()),
            emit_row,
        )?;
        ScatterSummaryData::new(plan, &shard, scatter_unit, shard_counts, bucket_counts)?
            .into_summary(plan)
    }

    /// Associatively merges [`ScatterSummary`] values so engines can tree-reduce them;
    /// byte-identical speculative duplicates collapse, and a scatter unit counted twice
    /// otherwise fails with `InvalidArgument`.
    ///
    /// # Errors
    /// `InvalidArgument` for a foreign plan or summary, an empty `summaries` slice, or a
    /// scatter unit counted twice; `Corruption` for malformed summary payloads.
    pub fn merge_summaries(
        &self,
        plan: &BuildPlan,
        summaries: &[ScatterSummary],
    ) -> Result<ScatterSummary> {
        plan.bind(&self.manifest)?;
        ScatterSummaryData::merge_all(plan, summaries)?.into_summary(plan)
    }

    /// Derives the deterministic [`ShardMap`] (and two-wave Build Unit schedule) from
    /// summaries covering every scatter unit of `plan` exactly once.
    ///
    /// If `plan.scatter_units() == 0`, `summaries` must be empty and the returned map has
    /// zero units and `total_rows() == 0`. If every scatter unit yielded zero rows (for
    /// example after an engine filter), the returned map is likewise normalized to an empty
    /// map (`units().is_empty()`, `total_rows() == 0`).
    ///
    /// # Errors
    /// `InvalidArgument` for a foreign plan or summary, missing or double-counted scatter
    /// units, or mismatched row/ID totals; `Corruption` for malformed payloads.
    pub fn shard_map(&self, plan: &BuildPlan, summaries: &[ScatterSummary]) -> Result<ShardMap> {
        let shard = plan.bind(&self.manifest)?;
        let kernel = self.manifest.vector_kernel()?;
        if plan.scatter_units() == 0 {
            if !summaries.is_empty() {
                return Err(Error::invalid_argument());
            }
            return ShardMapData::build(plan, &shard, &self.manifest, kernel, &[], Vec::new());
        }
        let summary = ScatterSummaryData::merge_all(plan, summaries)?;
        summary.check_complete(plan)?;
        ShardMapData::build(
            plan,
            &shard,
            &self.manifest,
            kernel,
            &summary.shard_rows,
            summary.bucket_ids,
        )
    }
}

impl fmt::Debug for BuildSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuildSpec")
            .field("logical_index_id", &self.manifest.logical_index_id())
            .field("hard_limits", &self.hard_limits)
            .finish_non_exhaustive()
    }
}

fn corrupt() -> Error {
    Error::new(ErrorKind::Corruption)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{DataType, FieldId, FieldSchema, Metric, Value};
    use crate::storage::test_support::test_manifest;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn build_spec_round_trips_and_rejects_corrupt_active_and_zero_limits() {
        assert_send_sync::<BuildSpec>();
        let config = IndexConfig::new(4, Metric::Cosine)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap();
        let active = test_manifest(7, config, [0x42; 32]);
        let building = active.with_lifecycle(IndexLifecycle::Building);
        let limits = HardLimits {
            max_key_bytes: 10_000,
            max_value_bytes: 100_000,
        };
        let spec = BuildSpec::new(building.clone(), limits);
        assert_eq!(spec.logical_index_id().get(), 7);
        assert_eq!(spec.hard_limits(), limits);

        let bytes = spec.to_bytes().unwrap();
        let decoded = BuildSpec::from_bytes(&bytes).unwrap();
        assert_eq!(decoded, spec);

        // Tamper, wrong version, and trailing byte fail closed.
        let mut tampered = bytes.to_vec();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 1;
        assert_eq!(
            BuildSpec::from_bytes(&tampered).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        let mut bad_ver = bytes.to_vec();
        bad_ver[8] ^= 0x10;
        assert_eq!(
            BuildSpec::from_bytes(&bad_ver).unwrap_err().kind(),
            ErrorKind::UnsupportedFormat
        );
        let mut trailing = bytes.to_vec();
        trailing.push(0);
        assert_eq!(
            BuildSpec::from_bytes(&trailing).unwrap_err().kind(),
            ErrorKind::Corruption
        );

        // Active manifest and zero limits are rejected on encode and decode.
        assert_eq!(
            BuildSpec::new(active.clone(), limits)
                .to_bytes()
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidArgument
        );
        let forged_active = build_frame(KIND_BUILD_SPEC, |w| {
            encode_index_manifest(w, &active)?;
            w.u64(10_000);
            w.u64(100_000);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            BuildSpec::from_bytes(&forged_active).unwrap_err().kind(),
            ErrorKind::Corruption
        );
        for (k, v) in [(0_u64, 100_u64), (100, 0)] {
            let forged_zero = build_frame(KIND_BUILD_SPEC, |w| {
                encode_index_manifest(w, &building)?;
                w.u64(k);
                w.u64(v);
                Ok(())
            })
            .unwrap();
            assert_eq!(
                BuildSpec::from_bytes(&forged_zero).unwrap_err().kind(),
                ErrorKind::Corruption
            );
        }
    }

    #[test]
    fn build_spec_runs_all_pure_stages_without_backend_including_filtered_empty_map() {
        let config = IndexConfig::new(2, Metric::L2)
            .unwrap()
            .with_fields(vec![FieldSchema::new("tenant", DataType::String).unwrap()])
            .unwrap()
            .with_tree_key_fields(vec![FieldId(0)])
            .unwrap();
        let manifest = test_manifest(1, config, [3; 32]).with_lifecycle(IndexLifecycle::Building);
        let spec = BuildSpec::from_bytes(
            &BuildSpec::new(
                manifest,
                HardLimits {
                    max_key_bytes: 10_000,
                    max_value_bytes: 100_000,
                },
            )
            .to_bytes()
            .unwrap(),
        )
        .unwrap();
        let recs: Vec<Record> = (0..20_u32)
            .map(|i| {
                Record::new(
                    Bytes::copy_from_slice(&i.to_be_bytes()),
                    vec![i as f32, 1.0],
                    vec![Value::string("t1").unwrap()],
                )
                .unwrap()
            })
            .collect();
        let opts = BulkBuildOptions::new().with_sample_items(4).unwrap();
        let worker = BulkWorkerOptions::new();

        // Full non-empty pure pipeline without any Runtime or Backend.
        let plan = BuildPlan::from_bytes(
            spec.plan_from_sample(recs.iter().cloned().map(Ok), None, 2, opts, &worker)
                .unwrap()
                .to_bytes(),
        )
        .unwrap();
        let mut emitted_rows = 0usize;
        let s0 = ScatterSummary::from_bytes(
            spec.scatter_records(&plan, 0, recs[..10].iter().cloned().map(Ok), |_, row| {
                assert!(!row.is_empty());
                emitted_rows += 1;
                Ok(())
            })
            .unwrap()
            .to_bytes(),
        )
        .unwrap();
        let s1 = spec
            .scatter_records(&plan, 1, recs[10..].iter().cloned().map(Ok), |_, _| {
                emitted_rows += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(emitted_rows, 20);
        let merged = spec.merge_summaries(&plan, &[s0, s1]).unwrap();
        let map =
            ShardMap::from_bytes(spec.shard_map(&plan, &[merged]).unwrap().to_bytes()).unwrap();
        assert_eq!(map.total_rows(), 20);
        assert!(map.units().len() >= 2);

        // Non-empty plan whose splits all yield zero rows (filtered ETL) normalizes to empty map.
        let e0 = spec
            .scatter_records(&plan, 0, std::iter::empty(), |_, _| Ok(()))
            .unwrap();
        let e1 = spec
            .scatter_records(&plan, 1, std::iter::empty(), |_, _| Ok(()))
            .unwrap();
        let empty_map = spec.shard_map(&plan, &[e0, e1]).unwrap();
        assert_eq!(empty_map.total_rows(), 0);
        assert!(empty_map.units().is_empty());
    }
}
