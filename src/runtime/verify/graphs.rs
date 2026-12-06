//! Graph-body integrity joins over the audit's ordered snapshot stream.
//!
//! Only one graph is retained. Per-tree fingerprints join Child Entries to the
//! separately stored centroids; topology ownership remains in TopologyLedger.
use std::collections::{BTreeMap, btree_map::Entry};

use bytes::Bytes;
use xxhash_rust::xxh3::Xxh3;

use super::Context;
use crate::api::{Error, ErrorKind, PartitionKey, Result, VerifyIssueKind};
use crate::runtime::{OperationContext, check_control, compute::controlled_compute};
use crate::search::cache::InternalBody;
use crate::search::local_hnsw::persistence::{
    GraphSource, hash_canonical_f32_slice, validate_encoded,
};
use crate::search::numeric::MetricKernel;
use crate::storage::backend::Backend;
use crate::storage::keys::{LogicalKey, TreeKey};
use crate::storage::values::{
    GraphChunk, GraphDescriptor, PartitionHeader, PersistentValue, requires_persisted_graph,
};

/// Domain seed for per-tree centroid projection consistency fingerprints.
const CENTROID_FINGERPRINT_SEED: u64 = 0x4b54_414e_4e01_6704;

/// Centroid facts retained until the tree boundary, independent of key order.
#[derive(Default)]
struct Projection {
    header: bool,
    actual: Option<[u8; 16]>,
    expected: Option<([u8; 16], PartitionKey)>,
}

#[derive(Default)]
struct Body {
    header: Option<PartitionHeader>,
    keys: Vec<PartitionKey>,
    centroids: Vec<f32>,
    invalid_children: bool,
    descriptor: Option<GraphDescriptor>,
    chunks: Vec<(u32, GraphChunk)>,
    charged: u64,
}

/// Streaming audit state, never backed by the runtime cache.
#[derive(Default)]
pub(super) struct GraphLedger {
    tree: Option<TreeKey>,
    partition: Option<PartitionKey>,
    body: Body,
    projections: BTreeMap<PartitionKey, Projection>,
    tree_bytes: u64,
}

impl GraphLedger {
    pub(super) async fn observe<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        key: &LogicalKey,
        value: &PersistentValue,
        context: &OperationContext<B>,
    ) -> Result<()> {
        // MaintenanceHint keys sort under KIND_MAINTENANCE_HINT (0x07) after
        // all partition bodies; skip them so streaming per-tree graph checks
        // never reopen a closed tree.
        if matches!(key, LogicalKey::MaintenanceHint { .. }) {
            return Ok(());
        }
        let (Some(tree), Some(partition)) = (key.tree_key(), super::partition_key(key)) else {
            return Ok(());
        };
        if cx.manifest.config().local_graph().is_none() {
            if matches!(
                value,
                PersistentValue::GraphDescriptor(_) | PersistentValue::GraphChunk(_)
            ) {
                cx.issue(
                    VerifyIssueKind::Membership,
                    Some(tree),
                    Some(partition),
                    None,
                );
            }
            return Ok(());
        }
        if self.tree.as_ref() != Some(tree) || self.partition != Some(partition) {
            self.close_body(cx, context).await?;
            if self.tree.as_ref() != Some(tree) {
                self.close_tree(cx);
                cx.charge_memory(tree.as_bytes().len() as u64);
                if cx.truncated() {
                    return Ok(());
                }
                self.tree_bytes = tree.as_bytes().len() as u64;
                self.tree = Some(tree.clone());
            }
            self.partition = Some(partition);
        }
        if cx.truncated() {
            return Ok(());
        }
        match value {
            PersistentValue::PartitionHeader(header) => {
                self.body.header = Some(*header);
                if let Some(projection) = self.projection(cx, partition) {
                    projection.header = true;
                }
            }
            PersistentValue::PartitionCentroid(centroid) => {
                if let Some(projection) = self.projection(cx, partition) {
                    projection.actual = Some(fingerprint(centroid));
                }
            }
            PersistentValue::ChildEntry(child) => {
                if let Some(projection) = self.projection(cx, child.child()) {
                    projection.expected = Some((fingerprint(child.model()), partition));
                }
                let dim = cx.manifest.config().dimension();
                if child.centroid().len() != dim
                    || self
                        .body
                        .keys
                        .last()
                        .is_some_and(|&prev| prev >= child.child())
                {
                    self.body.invalid_children = true;
                } else if reserve_child_soa(
                    cx,
                    &mut self.body.keys,
                    &mut self.body.centroids,
                    &mut self.body.charged,
                    dim,
                ) {
                    self.body.keys.push(child.child());
                    self.body.centroids.extend_from_slice(child.centroid());
                }
            }
            PersistentValue::GraphDescriptor(descriptor) => {
                self.body.descriptor = Some(descriptor.clone());
            }
            PersistentValue::GraphChunk(chunk) => {
                let LogicalKey::GraphChunk { chunk: ordinal, .. } = key else {
                    return Err(Error::new(ErrorKind::Corruption));
                };
                if reserve_entry(
                    cx,
                    &mut self.body.chunks,
                    &mut self.body.charged,
                    chunk.bytes().len(),
                ) {
                    self.body
                        .chunks
                        .push((*ordinal, GraphChunk(Bytes::copy_from_slice(chunk.bytes()))));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn projection(
        &mut self,
        cx: &mut Context<'_>,
        partition: PartitionKey,
    ) -> Option<&mut Projection> {
        match self.projections.entry(partition) {
            Entry::Occupied(entry) => Some(entry.into_mut()),
            Entry::Vacant(entry) => {
                // Include B-tree nodes and allocation overhead, not just payloads.
                let bytes = (3 * size_of::<(PartitionKey, Projection)>() + 64) as u64;
                cx.charge_memory(bytes);
                if cx.truncated() {
                    return None;
                }
                self.tree_bytes += bytes;
                Some(entry.insert(Projection::default()))
            }
        }
    }

    /// Validate the persisted graph stream in pure Rust without allocating a
    /// CSR graph instance, checking source binding, digest, ordinal coverage,
    /// compact layout, adjacency, and reachability. Admission uses only the
    /// audit's remaining memory, with retained input still charged.
    async fn close_body<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        context: &OperationContext<B>,
    ) -> Result<()> {
        let body = std::mem::take(&mut self.body);
        let Some(partition) = self.partition.take() else {
            return Ok(());
        };
        if cx.truncated() {
            return Ok(());
        }
        context.checkpoint()?;
        let Some(tree) = self.tree.as_ref() else {
            return Err(Error::new(ErrorKind::Corruption));
        };
        match body.header {
            Some(header)
                if header.level() > 1
                    && !requires_persisted_graph(header.level(), header.entry_count()) =>
            {
                if body.descriptor.is_some()
                    || !body.chunks.is_empty()
                    || body.invalid_children
                    || body.keys.len() != header.entry_count() as usize
                {
                    cx.issue(
                        VerifyIssueKind::Membership,
                        Some(tree),
                        Some(partition),
                        None,
                    );
                }
            }
            Some(header) if requires_persisted_graph(header.level(), header.entry_count()) => {
                if let Some(descriptor) = body.descriptor {
                    if body.invalid_children {
                        cx.issue(
                            VerifyIssueKind::InvalidEncoding,
                            Some(tree),
                            Some(partition),
                            None,
                        );
                    } else {
                        let dimension = cx.manifest.config().dimension();
                        let tree_bytes = tree.as_bytes().len() as u64;
                        cx.charge_memory(tree_bytes);
                        if !cx.truncated() {
                            let index = cx.index();
                            let tree_owned = tree.clone();
                            let metric = cx.manifest.config().metric();
                            let Some(local_graph) = cx.manifest.config().local_graph() else {
                                return Err(Error::new(ErrorKind::Corruption));
                            };
                            let parameters = local_graph.parameters();
                            let working_bytes = cx.limits.remaining_memory() as usize;
                            let result = controlled_compute(
                                context.options.clone(),
                                context.cpu_admission(),
                                move |options| {
                                    let check = || check_control(options);
                                    let kernel = MetricKernel::new(dimension, metric)?;
                                    let internal = InternalBody::from_parts(
                                        dimension,
                                        body.keys,
                                        body.centroids,
                                        Vec::new(),
                                    );
                                    validate_encoded(
                                        &internal,
                                        kernel,
                                        GraphSource {
                                            index,
                                            tree: &tree_owned,
                                            parent: partition,
                                            header,
                                            parameters,
                                        },
                                        &descriptor,
                                        body.chunks,
                                        working_bytes,
                                        &check,
                                    )
                                    .map(|_| ())
                                },
                            )
                            .await;
                            match result {
                                Ok(_) => {}
                                Err(error) if error.kind() == ErrorKind::Corruption => {
                                    cx.issue(
                                        VerifyIssueKind::InvalidEncoding,
                                        Some(tree),
                                        Some(partition),
                                        None,
                                    );
                                }
                                Err(error) if error.kind() == ErrorKind::LimitExceeded => {
                                    cx.truncated = true
                                }
                                Err(error) => return Err(error),
                            }
                            cx.release_memory(tree_bytes);
                        }
                    }
                } else {
                    cx.issue(
                        VerifyIssueKind::Reachability,
                        Some(tree),
                        Some(partition),
                        None,
                    );
                }
            }
            _ if body.descriptor.is_some() || !body.chunks.is_empty() => {
                cx.issue(
                    VerifyIssueKind::Membership,
                    Some(tree),
                    Some(partition),
                    None,
                );
            }
            _ => {}
        }
        cx.release_memory(body.charged);
        Ok(())
    }

    fn close_tree(&mut self, cx: &mut Context<'_>) {
        for (partition, projection) in std::mem::take(&mut self.projections) {
            if cx.truncated() {
                break;
            }
            // The root has no incoming projection and need not store a centroid.
            if projection.header
                && partition != crate::storage::topology::root_partition()
                && projection.actual.is_none()
            {
                cx.issue(
                    VerifyIssueKind::Reachability,
                    self.tree.as_ref(),
                    Some(partition),
                    None,
                );
            }
            if let Some((expected, parent)) = projection.expected
                && projection.actual != Some(expected)
            {
                cx.issue(
                    VerifyIssueKind::Membership,
                    self.tree.as_ref(),
                    Some(parent),
                    None,
                );
            }
        }
        cx.release_memory(self.tree_bytes);
        self.tree_bytes = 0;
        self.tree = None;
    }

    pub(super) async fn finish<B: Backend>(
        &mut self,
        cx: &mut Context<'_>,
        context: &OperationContext<B>,
    ) -> Result<()> {
        self.close_body(cx, context).await?;
        self.close_tree(cx);
        Ok(())
    }
}

/// Canonical `f32` coordinates (normalizing `-0.0` to `+0.0`) paired with the
/// exact dispersion bits for per-tree centroid projection verification.
fn fingerprint(model: &crate::storage::values::PartitionCentroid) -> [u8; 16] {
    let mut hash = Xxh3::with_seed(CENTROID_FINGERPRINT_SEED);
    hash.update(&model.dispersion().to_bits().to_le_bytes());
    hash_canonical_f32_slice(&mut hash, model.components());
    hash.digest128().to_le_bytes()
}

/// Admit geometric Vec growth for SoA `keys` and `centroids` before allocation.
fn reserve_child_soa(
    cx: &mut Context<'_>,
    keys: &mut Vec<PartitionKey>,
    centroids: &mut Vec<f32>,
    charged: &mut u64,
    dim: usize,
) -> bool {
    let key_growth = if keys.len() == keys.capacity() {
        keys.capacity().max(4)
    } else {
        0
    };
    let Some(min_float_growth) = dim.checked_mul(4) else {
        cx.truncated = true;
        return false;
    };
    let needed_floats = centroids.len().saturating_add(dim);
    let float_growth = if needed_floats > centroids.capacity() {
        centroids.capacity().max(min_float_growth).max(dim)
    } else {
        0
    };
    let Some(bytes) = key_growth
        .checked_mul(2)
        .and_then(|n| n.checked_mul(size_of::<PartitionKey>()))
        .and_then(|key_bytes| {
            float_growth
                .checked_mul(2)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .and_then(|float_bytes| key_bytes.checked_add(float_bytes))
        })
        .and_then(|total| u64::try_from(total).ok())
    else {
        cx.truncated = true;
        return false;
    };
    if bytes != 0 {
        cx.charge_memory(bytes);
        if cx.truncated() {
            return false;
        }
        if (key_growth != 0 && keys.try_reserve_exact(key_growth).is_err())
            || (float_growth != 0 && centroids.try_reserve_exact(float_growth).is_err())
        {
            cx.truncated = true;
            return false;
        }
        *charged = charged.saturating_add(bytes);
    }
    true
}

/// Admit geometric Vec growth before allocation, including transient relocation
/// and conversion to a boxed slice. Payloads are detached from scan pages.
fn reserve_entry<T>(
    cx: &mut Context<'_>,
    entries: &mut Vec<T>,
    charged: &mut u64,
    payload: usize,
) -> bool {
    let growth = if entries.len() == entries.capacity() {
        entries.capacity().max(4)
    } else {
        0
    };
    let Some(bytes) = growth
        .checked_mul(2)
        .and_then(|n| n.checked_mul(size_of::<T>()))
        .and_then(|vec_bytes| vec_bytes.checked_add(payload))
        .and_then(|total| u64::try_from(total).ok())
    else {
        cx.truncated = true;
        return false;
    };
    cx.charge_memory(bytes);
    if cx.truncated() {
        return false;
    }
    if growth != 0 && entries.try_reserve_exact(growth).is_err() {
        cx.truncated = true;
        return false;
    }
    *charged = charged.saturating_add(bytes);
    true
}
