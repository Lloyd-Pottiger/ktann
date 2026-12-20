//! Fixed public and replayable synthetic benchmark datasets.

use std::mem::{size_of, size_of_val};
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use xxhash_rust::xxh3::Xxh3;

use crate::report::DatasetMetadata;

mod large;

pub use large::{StreamingParquetBase, load_large};
pub(crate) use large::{load_large_for_scenario, streaming_dataset_checksum};

#[path = "../../tests/support/dataset.rs"]
#[expect(
    dead_code,
    reason = "the shared corpus generator also exposes helpers used only by integration tests"
)]
mod corpus_dataset;
#[path = "../../tests/support/fixtures.rs"]
mod fixtures;
#[path = "../../tests/support/rng.rs"]
mod rng;
use rng::Rng;

/// IDs, indexed vectors, and held-out queries before metadata is attached.
type DatasetParts = (Vec<Bytes>, Vec<Arc<[f32]>>, Vec<Arc<[f32]>>);

/// One benchmark dataset with held-out queries.
#[derive(Clone, Debug)]
pub struct BenchmarkDataset {
    /// Stable Record IDs aligned with `base` for resident datasets.
    pub ids: Vec<Bytes>,
    /// Resident indexed vectors; empty when `base_source` streams from disk.
    pub base: Vec<Arc<[f32]>>,
    /// Streaming base corpus for multi-million-vector datasets that stay out of RAM.
    pub base_source: Option<Arc<StreamingParquetBase>>,
    /// Held-out query vectors.
    pub queries: Vec<Arc<[f32]>>,
    /// Supplied ordered exact-neighbor IDs for each query, when available.
    pub ground_truth: Option<Vec<Vec<Bytes>>>,
    /// Reproducible identity and dimensions.
    pub metadata: DatasetMetadata,
}

impl BenchmarkDataset {
    /// Returns the number of logical base vectors whether resident or streamed.
    #[must_use]
    pub fn base_len(&self) -> usize {
        self.base_source
            .as_ref()
            .map_or_else(|| self.base.len(), |source| source.len())
    }

    /// Returns a deterministic identity covering the base vectors only.
    #[must_use]
    pub(crate) fn base_identity(&self) -> String {
        self.base_source.as_ref().map_or_else(
            || checksum(&self.ids, &self.base, &[]),
            |source| source.identity().to_owned(),
        )
    }
}

/// Restricts a loaded dataset while selecting a query window.
/// Supplied ground truth belongs to the original corpus. Once the base set is
/// truncated, it is discarded so the runner computes exact truth against the
/// actual indexed vectors instead of reporting neighbors that were never
/// loaded. Query-only windows retain the matching supplied ground-truth rows.
pub fn limit_with_query_offset(
    mut dataset: BenchmarkDataset,
    base_count: usize,
    query_offset: usize,
    query_count: usize,
) -> Result<BenchmarkDataset, String> {
    let available_base = dataset.base_len();
    if base_count == 0
        || base_count > available_base
        || query_count == 0
        || query_offset > dataset.queries.len()
        || query_count > dataset.queries.len() - query_offset
    {
        return Err(format!(
            "dataset limits must be within loaded data (base <= {}, queries <= {})",
            available_base,
            dataset.queries.len()
        ));
    }
    let full_base = base_count == available_base;
    if let Some(source) = dataset.base_source.as_ref() {
        if !full_base {
            dataset.base_source = Some(Arc::new(source.with_limit(base_count)?));
        }
    } else {
        dataset.ids.truncate(base_count);
        dataset.base.truncate(base_count);
    }
    dataset.queries = dataset
        .queries
        .into_iter()
        .skip(query_offset)
        .take(query_count)
        .collect();
    dataset.ground_truth = if full_base {
        dataset.ground_truth.map(|rows| {
            rows.into_iter()
                .skip(query_offset)
                .take(query_count)
                .collect()
        })
    } else {
        None
    };
    dataset.metadata.base_vectors = base_count;
    dataset.metadata.query_vectors = query_count;
    dataset.metadata.checksum_xxh3_128 = if let Some(source) = dataset.base_source.as_ref() {
        streaming_dataset_checksum(source.identity(), &dataset.queries)
    } else {
        checksum(&dataset.ids, &dataset.base, &dataset.queries)
    };
    Ok(dataset)
}

/// Loads a checked-in public dataset or generates a synthetic distribution.
///
/// # Errors
///
/// Returns an error for unknown datasets, zero/overflowing sizes, requests
/// beyond a public fixture, or vectors whose dimension differs from `dimension`.
pub fn load(
    name: &str,
    base_count: usize,
    query_count: usize,
    dimension: usize,
    seed: u64,
) -> Result<BenchmarkDataset, String> {
    if base_count == 0 || query_count == 0 || dimension == 0 {
        return Err("dataset counts and dimension must be positive".to_owned());
    }
    let (ids, base, queries) = match name {
        "siftsmall" => load_public(
            "siftsmall_base.fvecs",
            "siftsmall_query.fvecs",
            base_count,
            query_count,
            dimension,
        )?,
        "fashion-mnist" => load_public(
            "fashion_mnist_base.idx3-ubyte",
            "fashion_mnist_query.idx3-ubyte",
            base_count,
            query_count,
            dimension,
        )?,
        "clustered" | "skewed" | "duplicates" => {
            load_synthetic(name, base_count, query_count, dimension, seed)?
        }
        _ => return Err(format!("unknown dataset `{name}`")),
    };
    let checksum_xxh3_128 = checksum(&ids, &base, &queries);
    let metadata = DatasetMetadata {
        name: name.to_owned(),
        base_vectors: base.len(),
        query_vectors: queries.len(),
        dimension,
        checksum_xxh3_128,
        source: None,
    };
    Ok(BenchmarkDataset {
        ids,
        base,
        base_source: None,
        queries,
        ground_truth: None,
        metadata,
    })
}

/// Resolves the checked-in integration fixtures independently of process cwd.
fn fixture_dir() -> std::path::PathBuf {
    // The benchmark crate is a workspace sibling of the canonical fixtures;
    // resolving from CARGO_MANIFEST_DIR keeps commands independent of cwd.
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/datadriven/data")
}

/// Loads bounded prefixes from one public base/query fixture pair.
fn load_public(
    base_name: &str,
    query_name: &str,
    base_count: usize,
    query_count: usize,
    dimension: usize,
) -> Result<DatasetParts, String> {
    // Public inputs are checked-in immutable byte streams. Prefix truncation
    // defines the smoke profile without producing a second fixture identity.
    let directory = fixture_dir();
    let mut base = fixtures::read_vectors(&directory, base_name);
    let mut queries = fixtures::read_vectors(&directory, query_name);
    if base_count > base.len() || query_count > queries.len() {
        return Err(format!(
            "requested {base_count}/{query_count} vectors beyond fixture sizes {}/{}",
            base.len(),
            queries.len()
        ));
    }
    base.truncate(base_count);
    queries.truncate(query_count);
    validate_dimension(&base, dimension)?;
    validate_dimension(&queries, dimension)?;
    let ids = ordinal_ids(base.len());
    Ok((ids, base, queries))
}

/// Generates one replayable distribution using the shared integration corpus.
fn load_synthetic(
    name: &str,
    base_count: usize,
    query_count: usize,
    dimension: usize,
    seed: u64,
) -> Result<DatasetParts, String> {
    // Generate base and queries in one deterministic stream, then keep the
    // tail held out so no query is also an indexed record.
    let total = base_count
        .checked_add(query_count)
        .ok_or_else(|| "synthetic dataset size overflow".to_owned())?;
    let spec = match name {
        "clustered" => format!("clustered:{total}:8:2"),
        "skewed" => format!("skewed:{total}"),
        "duplicates" => format!("dups:{total}:32"),
        _ => return Err(format!("unknown synthetic dataset `{name}`")),
    };
    let mut generated = corpus_dataset::generate(&spec, dimension, seed);
    let queries = generated.vectors.split_off(base_count);
    generated.ids.truncate(base_count);
    Ok((generated.ids, generated.vectors, queries))
}

/// Creates stable Record IDs for public fixtures that carry vectors only.
fn ordinal_ids(count: usize) -> Vec<Bytes> {
    (0..count)
        .map(|ordinal| Bytes::from(format!("r{ordinal:06}")))
        .collect()
}

/// Enforces the Logical Index's single fixed vector dimension at input load.
fn validate_dimension(vectors: &[Arc<[f32]>], expected: usize) -> Result<(), String> {
    if vectors.iter().any(|vector| vector.len() != expected) {
        return Err(format!("fixture dimension does not equal {expected}"));
    }
    Ok(())
}

/// Hashes the complete logical dataset into a cross-process stable identity.
pub(crate) fn checksum(ids: &[Bytes], base: &[Arc<[f32]>], queries: &[Arc<[f32]>]) -> String {
    // Hash lengths and IEEE-754 bits explicitly; native byte layout and path
    // metadata therefore cannot change a dataset's identity.
    let mut hasher = Xxh3::new();
    hasher.update(&(ids.len() as u64).to_le_bytes());
    for (id, vector) in ids.iter().zip(base) {
        hasher.update(&(id.len() as u64).to_le_bytes());
        hasher.update(id);
        update_vector(&mut hasher, vector);
    }
    hasher.update(&(queries.len() as u64).to_le_bytes());
    for vector in queries {
        update_vector(&mut hasher, vector);
    }
    format!("{:032x}", hasher.digest128())
}

/// Adds a length-delimited vector using canonical IEEE-754 component bits.
pub(crate) fn update_vector(hasher: &mut Xxh3, vector: &[f32]) {
    hasher.update(&(vector.len() as u64).to_le_bytes());
    let mut encoded = [0_u8; 4_096];
    for components in vector.chunks(encoded.len() / size_of::<f32>()) {
        for (bytes, component) in encoded.as_chunks_mut::<4>().0.iter_mut().zip(components) {
            bytes.copy_from_slice(&component.to_bits().to_le_bytes());
        }
        hasher.update(&encoded[..size_of_val(components)]);
    }
}

#[cfg(test)]
mod tests {
    use super::load;

    #[test]
    fn synthetic_dataset_is_replayable() {
        let first = load("clustered", 32, 4, 8, 7).expect("dataset");
        let second = load("clustered", 32, 4, 8, 7).expect("dataset");
        assert_eq!(
            first.metadata.checksum_xxh3_128,
            "bb104b3c58a4651bfd498235ee286902"
        );
        assert_eq!(
            first.metadata.checksum_xxh3_128,
            second.metadata.checksum_xxh3_128
        );
        assert_eq!(first.ids, second.ids);
    }
}

#[cfg(test)]
mod window_tests {
    use super::*;

    #[test]
    fn query_windows_preserve_truth_only_when_the_base_is_unchanged() {
        let mut dataset = load("clustered", 16, 4, 4, 7).unwrap();
        let rows: Vec<Vec<Bytes>> = (0..4)
            .map(|query| vec![dataset.ids[query].clone()])
            .collect();
        dataset.ground_truth = Some(rows.clone());
        let base_identity = checksum(&dataset.ids, &dataset.base, &[]);
        let window = limit_with_query_offset(dataset.clone(), 16, 1, 2).unwrap();
        assert_eq!(window.ground_truth, Some(rows[1..3].to_vec()));
        assert_eq!(checksum(&window.ids, &window.base, &[]), base_identity);
        assert_ne!(
            window.metadata.checksum_xxh3_128,
            dataset.metadata.checksum_xxh3_128
        );
        assert!(
            limit_with_query_offset(dataset, 8, 1, 2)
                .unwrap()
                .ground_truth
                .is_none()
        );
    }
}
