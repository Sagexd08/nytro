# RGBA8 unkeyed photo benchmark

This CLI measures two scopes with the same FPNGE bridge, RGBA8 input, and compression level 4:

- `shared` keeps one compact reader for both arms. It compares Pillow keying with Nytro fused keying to isolate the transform.
- `stock` uses Pillow's normal `Image.open` and `load` path with Pillow keying for the baseline. Nytro uses the compact reader and fused keying. This compares full paths.

Both arms use the same persistent FPNGE encoder object. Before timing, every photo must pass equal key counts, byte-identical encoded PNG output, and decoded pixel equality. Paired calls are shuffled once per repetition. Results report the sum of per-photo medians and a deterministic paired-photo bootstrap 95% interval. Raw samples are emitted only when `--jsonl-prefix` is explicitly supplied. Keep exported logs outside the repository.

## Reproduction environment

Build the exact PR checkout that contains the code under test. From its root, run:

```bash
cargo build --workspace --release
export PATH="$PWD/target/release:$PATH"
git rev-parse HEAD
```

Record the reported source revision with the run. The checkout must include the byteops changes under test. Do not substitute a historical compiler-only checkout. The recorded environment used Python 3.14.4, Pillow 13.0.0, Linux x86-64 under WSL, and the AVX2 C backend. Set the runtime before starting Python. Use a fresh cache directory for each independent process:

```bash
export NYTRO_PYTHON="$(command -v python)"
export NYTRO_PORTABLE=1 NYTRO_BYTE_SIMD=avx2
export NYTRO_CACHE_DIR="/tmp/nytro-rgba8-5301"
export LIBDEFLATE="/path/to/libdeflate.so.0"
export PYTHONPATH="$PWD/python:$PWD/examples"
```

The input set is the 24 unkeyed Kodak PhotoCD PCD0992 PNG photos. Each photo has 393,216 pixels and may be landscape (768×512) or portrait (512×768). The photos are not bundled. Supply the same local input directory for every run. Its PNG file stems must be `01` through `24`. `results/unkeyed.csv` records output hashes and byte counts for exact replay validation.

The FPNGE source is pinned to `731e17d30e48f6cf0661e481dd5e519a775d5ab1`, as referenced by [`docs/byteops.md`](../../docs/byteops.md). Build a trusted local bridge using that documented command. The recorded GCC bridge SHA-256 was `048282e15b157fed4c4e1f39d2f5ee0ea344d813cd1d365cbc67fef4b9c92709`. The recorded libdeflate SHA-256 was `0e33bbae9bd7f62fd4172ac04d9088736defa499491aacae723732ce4e905f94`. The CLI does not download native libraries.

First smoke both modes on one local photo:

```bash
taskset -c 4 python benchmarks/rgba8/run_rgba8_benchmark.py run \
  --images /path/to/local/png-photos --fpnge /path/to/bridge.so \
  --comparison both --limit 1 --repetitions 3 --bootstrap 1000 --seed 5301
```

Pinning with `taskset -c 4` is recommended when `taskset` is available. For a full fresh run, use stock seeds `5301`, `5302`, `5303` and shared seeds `5401`, `5402`, `5403`. Assign a new `NYTRO_CACHE_DIR` to each process:

```bash
for seed in 5301 5302 5303; do
  export NYTRO_CACHE_DIR="/tmp/nytro-rgba8-stock-$seed"
  taskset -c 4 python benchmarks/rgba8/run_rgba8_benchmark.py run \
    --images /path/to/local/png-photos --fpnge /path/to/bridge.so \
    --comparison stock --limit 24 --repetitions 9 --bootstrap 10000 \
    --seed "$seed" --jsonl-prefix "/tmp/rgba8-stock-$seed"
done
for seed in 5401 5402 5403; do
  export NYTRO_CACHE_DIR="/tmp/nytro-rgba8-shared-$seed"
  taskset -c 4 python benchmarks/rgba8/run_rgba8_benchmark.py run \
    --images /path/to/local/png-photos --fpnge /path/to/bridge.so \
    --comparison shared --limit 24 --repetitions 9 --bootstrap 10000 \
    --seed "$seed" --jsonl-prefix "/tmp/rgba8-shared-$seed"
done
```

Each process prints one JSON summary. The prefix writes raw samples to the caller-selected location. For example, the first stock process writes `/tmp/rgba8-stock-5301-stock.jsonl`. Do not compare results from different CPUs, source revisions, input sets, compiler builds, bridge builds, or compression levels as if they were paired.

## Scoring

Fresh JSONL sets require three distinct process seeds, exactly 24 unique photo records per process, nine positive finite samples per arm, consistent metadata and encoded hashes across processes. They do not need to match archived timing medians:

```bash
python benchmarks/rgba8/run_rgba8_benchmark.py score \
  --comparison stock \
  --runs /tmp/rgba8-stock-5301-stock.jsonl /tmp/rgba8-stock-5302-stock.jsonl /tmp/rgba8-stock-5303-stock.jsonl
```

The historical archive can be replayed with exact output hashes, sizes, and per-photo median checks. `results/unkeyed.csv` contains the corresponding archived values:

```bash
python benchmarks/rgba8/run_rgba8_benchmark.py score \
  --comparison stock \
  --runs benchmarks/rgba8/results/stock-compact-5301.jsonl \
        benchmarks/rgba8/results/stock-compact-5302.jsonl \
        benchmarks/rgba8/results/stock-compact-5303.jsonl \
  --archive-csv benchmarks/rgba8/results/unkeyed.csv

python benchmarks/rgba8/run_rgba8_benchmark.py score \
  --comparison shared \
  --runs benchmarks/rgba8/results/same-compact-5401.jsonl \
        benchmarks/rgba8/results/same-compact-5402.jsonl \
        benchmarks/rgba8/results/same-compact-5403.jsonl \
  --archive-csv benchmarks/rgba8/results/unkeyed.csv
```

`results/earlier-experiments.csv` and `results/earlier-by-file.csv` describe a broader historical sweep across non-PNG fixtures and codecs. They provide context only. They are not replicated per-kernel guarantees and do not contribute to these two photo scores.

Reader conformance is checked separately from timing:

```bash
python benchmarks/rgba8/check_reader.py
```

Use only trusted local FPNGE and libdeflate libraries. The strict reader targets the local generated PNG fixtures used by this benchmark.
