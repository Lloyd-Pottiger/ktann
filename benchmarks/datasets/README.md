# Large ANN dataset cache

The `large` profile reads public datasets from a local cache. The manifests pin
the source revision or S3 object version, exact byte length, checksum, metric,
shape, query count, and supplied exact-neighbor ground truth.

By default the runner reads `/tmp/vectordb_bench/dataset`, matching
VectorDBBench. Set `KTANN_BENCH_DATASET_CACHE` to use a persistent cache. The
Cohere paths match VectorDBBench, so an existing cache can be reused.

## Cohere 1M cosine

KTANN pins the dataset contract from KTANN's VectorDBBench fork
(`Lloyd-Pottiger/VectorDBBench@08fabb2df7436bbaffb549f6d1144d66f14b9fb2`,
which hosts the Python adapter):
one million 768-dimensional base vectors, 1,000 held-out queries, and supplied
exact neighbors. KTANN verifies file lengths and pinned S3 ETag checksums before
decoding Parquet.

```sh
cache=${KTANN_BENCH_DATASET_CACHE:-/tmp/vectordb_bench/dataset}
mkdir -p "$cache/cohere/cohere_medium_1m"
curl --fail --location --continue-at - \
  --output "$cache/cohere/cohere_medium_1m/shuffle_train.parquet" \
  'https://assets.zilliz.com/benchmark/cohere_medium_1m/shuffle_train.parquet?versionId=9XIbR3Rr33QqVLWG97mWh73NjH01VZQ8'
curl --fail --location --continue-at - \
  --output "$cache/cohere/cohere_medium_1m/test.parquet" \
  'https://assets.zilliz.com/benchmark/cohere_medium_1m/test.parquet?versionId=a8Wf7zPE9YCKhiPw0nTF4jEhrGs7h.CC'
curl --fail --location --continue-at - \
  --output "$cache/cohere/cohere_medium_1m/neighbors.parquet" \
  'https://assets.zilliz.com/benchmark/cohere_medium_1m/neighbors.parquet?versionId=UCL_GDV5HL078p3o48ek7CZLMvCxHT1x'
```

## Cohere 10M cosine

KTANN pins the ten-million-vector Cohere dataset (`cohere-10m`, profile
`xlarge`, manifest [cohere-10m.json](cohere-10m.json)): ten shuffled 1M-row
`float64` base Parquet shards (~44 GiB total on disk), 1,000 held-out `float32`
queries, and supplied exact neighbors. `ktann-bench` validates pinned lengths and
S3 ETags, then streams base shards lazily into Bulk Build without loading all
10M vectors into RAM.

Download every pinned file in `cohere-10m.json` into `KTANN_BENCH_DATASET_CACHE`
(requires `jq` and `curl`):

```sh
cache=${KTANN_BENCH_DATASET_CACHE:-/tmp/vectordb_bench/dataset}
jq -r '.files[] | [.path, .url] | @tsv' benchmarks/datasets/cohere-10m.json |
while IFS=$'\t' read -r path url; do
  target="$cache/$path"
  mkdir -p "$(dirname "$target")"
  curl --fail --location --continue-at - --output "$target" "$url"
done
```

## SIFT1M L2

The L2 curve uses the original TexMex SIFT1M corpus, including exact-neighbor
ground truth, mirrored at the fixed
`qbo-odp/sift1m@bd8ccad6c2a0a0a3a7519f6d37c0e5a2d59fe55b` revision. The
mirror preserves the original `fvecs`/`ivecs` files and publishes their SHA-256
LFS object IDs.

```sh
cache=${KTANN_BENCH_DATASET_CACHE:-/tmp/vectordb_bench/dataset}
mkdir -p "$cache/sift1m"
root='https://huggingface.co/datasets/qbo-odp/sift1m/resolve/bd8ccad6c2a0a0a3a7519f6d37c0e5a2d59fe55b'
curl --fail --location --continue-at - --output "$cache/sift1m/sift_base.fvecs" "$root/sift_base.fvecs"
curl --fail --location --continue-at - --output "$cache/sift1m/sift_query.fvecs" "$root/sift_query.fvecs"
curl --fail --location --continue-at - --output "$cache/sift1m/sift_groundtruth.ivecs" "$root/sift_groundtruth.ivecs"
```

The benchmark refuses missing, truncated, checksum-mismatched, malformed, or
shape-inconsistent files before creating a Backend. This validation is setup
work and is excluded from measured search intervals.
