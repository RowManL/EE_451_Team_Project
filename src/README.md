# Communication-Aware Sharding for IVF-PQ Vector Search

## Current progress

| Stage | Status | Notes |
| --- | --- | --- |
| T01–T02: setup and SIFT1M preparation | Implemented | Reproducible profiling / validation / evaluation query splits. |
| T03: global IVF-PQ indexing | Implemented and exercised | Unified index builder supports `.fvecs` and `.u8bin`; SIFT1M, BigANN-10M and BigANN-100M indexes built for pilot runs. |
| T04–T05: serial scanner and benchmark | Tested locally | Faiss scanner equivalence; raw top-100 output and independent recall evaluation. |
| T06–T08: ownership and physical shards | Tested locally | Size-balanced ownership; two-shard SIFT1M reload/search equivalence; generalized 3/4-shard generation used for BigANN. |
| T09: MPI search | Tested locally | SIFT1M (2 ranks), BigANN-10M (3 ranks), BigANN-100M (4 ranks). |
| T10: hybrid MPI + OpenMP | Tested locally | BigANN-10M (3 ranks × 2 threads) and BigANN-100M (4 ranks × 2/4 threads). |
| T11–T14: communication-aware placement | **Next** | Profiling traces, cost model, greedy list moves, frozen ownership maps. |
| T15–T18: final evaluation and report | Pending | Repeated runs, independent recall checks, CARC multi-node benchmarks, analysis and reproducibility package. |

**Status qualification:** Reported PASS results and timings come from local pilot runs. The final multi-node USC CARC experiments, repeated timing analysis, and communication-aware placement comparisons are not yet complete.

## Datasets

| Dataset | Database size | Source format | Planned shards | Pilot nprobe |
| --- | --- | --- | --- | --- |
| SIFT1M | 1M × 128 | `.fvecs` | 2 | 8, 32, 64 |
| BigANN-10M | 10M × 128 | `.u8bin` | 3 | 32, 64, 128 |
| BigANN-100M | 100M × 128 | `.u8bin` | 4 | 64, 128, 256 |

All searches use squared-L2 distance and return top-100 candidates. `evaluate.py` computes Recall@10, @20, @50 and @100. BigANN ground truth uses an 8-byte header followed by separate `uint32` ID and `float32` distance arrays. The corresponding ground truth must match the indexed database subset.

## Source files and responsibilities

The paths below reflect the working project layout used by the run commands. Keep filenames consistent if reorganizing the repository.

| File | Role |
| --- | --- |
| `scripts/setup.sh` | macOS Homebrew dependencies and Python virtual environment. |
| `scripts/prepare_data.py` | Download/validate SIFT1M, create query splits and `preparation.json`. |
| `scripts/prepare_bigANN.py` | Prepare BigANN 10M/100M byte-vector data, validate subset ground truth, create query splits. |
| `src/build_index.cpp` | Shared global IVF-PQ trainer and batch ingester for `.fvecs`/`.u8bin`; saves index and list metadata. |
| `src/serial_benchmark.cpp` | Serial coarse routing and selected-list PQ scanning; writes per-query raw results/timings. |
| `src/sharded/create_ownership.cpp` | Deterministic storage-balanced IVF-list ownership for configurable N workers. |
| `src/sharded/create_shards.cpp` | Export N independently loadable Faiss shards without retraining or re-encoding. |
| `src/sharded/distributed_search.cpp` | Generalized N-rank MPI and hybrid MPI + OpenMP search. `--threads 1` runs MPI-only; `--threads 2` or `4` enables thread-local parallel scanning within each rank. |
| `scripts/evaluate.py` | Shared offline recall and performance summaries from raw CSV and matching ground truth. |

**Earlier development/verification programs:** `low_level_scanner.cpp`, `shard_simulation.cpp`, `openmp_scanner.cpp`, and `verify_shards.cpp` were used for API feasibility, two-worker simulation, OpenMP correctness, and reloaded-shard equivalence. These are development checks, not separate production search runtimes; include them only if retained in the repository.

## Workflow

1. Set up dependencies and prepare the chosen dataset.
2. Build and persist **one** global IVF-PQ index for that dataset.
3. Create a size-balanced ownership CSV and export the corresponding physical shards.
4. Run serial search; verify distributed search against the global index on a small validation workload.
5. Run MPI-only (`--threads 1`) and hybrid (`--threads 2` or `4`) with identical queries, `nprobe`, and `k`.
6. Evaluate raw records separately; compare matching configurations.
7. Next: profile IVF-list co-access, optimize placement, freeze on validation data, and evaluate on held-out queries.

The dataset splits are **profiling** (placement training), **validation** (configuration/policy selection), and **evaluation** (final held-out results). Do not tune placement on evaluation queries.

## Hybrid MPI + OpenMP search (T10)

Hybrid search uses the **same** `src/sharded/distributed_search.cpp` executable as MPI-only search. MPI assigns disjoint IVF lists to ranks, and OpenMP scans each rank's selected lists in parallel with thread-local Faiss scanners and candidate heaps. Rank 0 coordinates queries, scans its own shard, and merges the worker top-100 results.

| Mode | MPI ranks | Threads per rank | Example dataset |
| --- | --- | --- | --- |
| MPI-only | 3 | 1 | BigANN-10M |
| Hybrid | 3 | 2 or 4 | BigANN-10M |
| MPI-only | 4 | 1 | BigANN-100M |
| Hybrid | 4 | 2 or 4 | BigANN-100M |

**Example: BigANN-100M, four MPI ranks and four OpenMP threads per rank** (after generating `ownership_4.csv` and `shards_4`):

```bash
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
"$(brew --prefix open-mpi)/bin/mpirun" --bind-to none -np 4 \
  ./src/sharded/distributed_search \
  --index artifacts/bigann100m/global_ivfpq.faiss \
  --shards artifacts/bigann100m/shards_4 \
  --ownership artifacts/bigann100m/ownership_4.csv \
  --queries data/bigann100m/query.public.10K.u8bin \
  --query-format u8bin \
  --manifest data/bigann100m/preparation.json \
  --split validation --count 2000 --nprobe 128 --k 100 \
  --threads 4 --verify 0 \
  --run-id bigann100m_hybrid_t4_np128 \
  --output results/bigann100m/hybrid_t4_np128.csv
```

Before performance measurements, run a small correctness test using `--count 100 --verify 1` and a separate output file. The raw CSV is evaluated by `scripts/evaluate.py`; the search runtime does not calculate recall. For compilation instructions, BigANN-10M examples, and the full experiment workflow, see [**BUILD_AND_RUN.md — Hybrid MPI + OpenMP**](BUILD_AND_RUN.md#7-hybrid-mpi--openmp).

## Reproducible commands

See [**BUILD_AND_RUN.md**](BUILD_AND_RUN.md) for dataset setup, compilation, index construction, ownership/shard creation, serial, MPI, hybrid, and evaluation commands.

## Local-only files

Do not commit downloaded datasets, generated indexes, shard artifacts, Python environments, or large raw benchmark outputs. Add these paths to the root `.gitignore`:

```gitignore
/data/
/artifacts/
/results/
/.venv/
/build/
__pycache__/
*.pyc
```

Commit the source, documentation, and versioned experiment configuration. Record software versions, training seeds, index parameters, query manifests, ownership maps (or their checksums), and run IDs for reproducibility.

## Experimental cautions

- A larger `nprobe` usually increases scan work and recall but also increases worker participation.
- `remote_wait_seconds` includes remote computation and must not be labeled pure network latency.
- The preliminary local runs do not establish performance across physically separate CARC nodes.
- Serial vs. MPI/hybrid comparisons must use identical index, query IDs/order, `nprobe`, top-k and comparable timed regions. CPU allocations and repetitions must be recorded.
- For communication-aware placement, compare against **the same index and worker count** under size-balanced ownership; distinguish remote fan-out from scan imbalance.