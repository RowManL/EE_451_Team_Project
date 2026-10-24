# Build and Run Guide

Commands assume the project root is the current directory and source files use the paths documented in [README.md](README.md). They target **macOS / Apple Silicon**, Homebrew Faiss **1.15.1**, C++20, OpenMPI, OpenMP and OpenBLAS. CARC requires a separate native Linux build using its compiler/MPI environment.

## 1. Prepare dependencies and datasets

```bash
bash scripts/setup.sh
.venv/bin/python scripts/prepare_data.py --data-dir data/sift1m
.venv/bin/python scripts/prepare_bigANN.py --millions 10 --output-root data --download-base
.venv/bin/python scripts/prepare_bigANN.py --millions 100 --output-root data --download-base
```

BigANN-100M is large; run its preparation only when needed. Each dataset directory contains `preparation.json` with fixed query splits. Dataset files are not tracked in Git.

## 2. Compile C++ programs

```bash
FAISS="$(brew --prefix faiss)"
OMP="$(brew --prefix libomp)"
BLAS="$(brew --prefix openblas)"
MPI="$(brew --prefix open-mpi)"

CXX_FLAGS=(
  -std=c++20 -O3 -Xpreprocessor -fopenmp
  -I"$FAISS/include" -I"$OMP/include"
  -L"$FAISS/lib" -L"$OMP/lib" -L"$BLAS/lib"
  -Wl,-rpath,"$FAISS/lib"
  -Wl,-rpath,"$OMP/lib"
  -Wl,-rpath,"$BLAS/lib"
)
LIBS=(-lfaiss -lomp -lopenblas)

clang++ src/build_index.cpp "${CXX_FLAGS[@]}" "${LIBS[@]}" -o src/build_index
clang++ src/serial_benchmark.cpp "${CXX_FLAGS[@]}" "${LIBS[@]}" -o src/serial_benchmark
clang++ src/sharded/create_ownership.cpp "${CXX_FLAGS[@]}" "${LIBS[@]}" -o src/sharded/create_ownership
clang++ src/sharded/create_shards.cpp "${CXX_FLAGS[@]}" "${LIBS[@]}" -o src/sharded/create_shards
"$MPI/bin/mpicxx" src/sharded/distributed_search.cpp "${CXX_FLAGS[@]}" "${LIBS[@]}" -o src/sharded/distributed_search
```

The shared distributed runtime is also the hybrid runtime; `--threads 1` is MPI-only. The commands above are for the current local source layout and should be adjusted if your files are in different directories.

## 3. Build a global IVF-PQ index

**SIFT1M** (optional if its index already exists):

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 ./src/build_index \
  --database data/sift1m/sift_base.fvecs \
  --train data/sift1m/sift_learn.fvecs \
  --output artifacts/sift1m --count 1000000 --train-count 100000 \
  --nlist 1024 --pq-m 16 --pq-bits 8 \
  --batch-size 10000 --threads 4 --seed 451
```

**BigANN-10M:**

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 ./src/build_index \
  --database data/bigann10m/base.10M.u8bin \
  --output artifacts/bigann10m --count 10000000 --train-count 200000 \
  --nlist 4096 --pq-m 16 --pq-bits 8 \
  --batch-size 50000 --threads 4 --seed 451
```

**BigANN-100M:**

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 ./src/build_index \
  --database data/bigann100m/base.100M.u8bin \
  --output artifacts/bigann100m --count 100000000 --train-count 1000000 \
  --nlist 16384 --pq-m 16 --pq-bits 8 \
  --batch-size 50000 --threads 4 --seed 451
```

The 100M example uses 1M training vectors to satisfy Faiss's recommended minimum for 16,384 coarse centroids. **Do not rebuild an index over an existing experimental artifact** without preserving the original: changed training changes the index and invalidates direct comparisons. Outputs include `global_ivfpq.faiss`, `list_metadata.csv`, and `index_manifest.txt`.

## 4. Create ownership and physical shards

Choose one dataset and number of workers:

```bash
DATASET=bigann10m
WORKERS=3
# Alternative: DATASET=bigann100m; WORKERS=4

./src/sharded/create_ownership \
  --index "artifacts/$DATASET/global_ivfpq.faiss" \
  --workers "$WORKERS" \
  --output "artifacts/$DATASET/ownership_${WORKERS}.csv"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ./src/sharded/create_shards \
  --index "artifacts/$DATASET/global_ivfpq.faiss" \
  --ownership "artifacts/$DATASET/ownership_${WORKERS}.csv" \
  --workers "$WORKERS" \
  --output "artifacts/$DATASET/shards_${WORKERS}"
```

The worker count must match the MPI rank count. For SIFT1M use `DATASET=sift1m`, `WORKERS=2` if rebuilding the generalized shard artifacts.

## 5. Serial baseline

```bash
DATASET=bigann10m
NP=64
mkdir -p "results/$DATASET"

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE \
./src/serial_benchmark \
  --index "artifacts/$DATASET/global_ivfpq.faiss" \
  --queries "data/$DATASET/query.public.10K.u8bin" \
  --manifest "data/$DATASET/preparation.json" \
  --split validation --count 2000 --nprobe "$NP" --k 100 \
  --run-id "${DATASET}_serial_np${NP}" \
  --output "results/$DATASET/serial_np${NP}.csv"
```

For BigANN-100M set `DATASET=bigann100m` and use `NP=64`, `128`, or `256`. For SIFT1M, change `--queries` to `data/sift1m/sift_query.fvecs` and use its index and manifest. The serial benchmark writes raw per-query records; it does not compute recall.

## 6. MPI correctness check and performance run

```bash
DATASET=bigann10m
WORKERS=3
NP=64
T=1
mkdir -p "results/$DATASET"

OMP_NUM_THREADS="$T" OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 \
"$(brew --prefix open-mpi)/bin/mpirun" --bind-to none -np "$WORKERS" \
  ./src/sharded/distributed_search \
  --index "artifacts/$DATASET/global_ivfpq.faiss" \
  --shards "artifacts/$DATASET/shards_${WORKERS}" \
  --ownership "artifacts/$DATASET/ownership_${WORKERS}.csv" \
  --queries "data/$DATASET/query.public.10K.u8bin" \
  --query-format u8bin \
  --manifest "data/$DATASET/preparation.json" \
  --split validation --count 100 --nprobe "$NP" --k 100 \
  --threads "$T" --verify 1 \
  --run-id "${DATASET}_mpi_check" \
  --output "results/$DATASET/mpi_check.csv"
```

Once PASS is confirmed, repeat with `--count 2000`, `--verify 0`, a unique `--run-id`, and a new output path. For BigANN-100M use `DATASET=bigann100m`, `WORKERS=4`, and `NP=64/128/256`. For SIFT1M use `WORKERS=2`, `.fvecs` queries, and `--query-format fvecs`.

## 7. Hybrid MPI + OpenMP

Use the **same** distributed executable. Increase both `T` and `--threads`:

```bash
DATASET=bigann100m
WORKERS=4
NP=128
T=2  # use 4 for four threads per rank

OMP_NUM_THREADS="$T" OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
"$(brew --prefix open-mpi)/bin/mpirun" --bind-to none -np "$WORKERS" \
  ./src/sharded/distributed_search \
  --index "artifacts/$DATASET/global_ivfpq.faiss" \
  --shards "artifacts/$DATASET/shards_${WORKERS}" \
  --ownership "artifacts/$DATASET/ownership_${WORKERS}.csv" \
  --queries "data/$DATASET/query.public.10K.u8bin" --query-format u8bin \
  --manifest "data/$DATASET/preparation.json" \
  --split validation --count 2000 --nprobe "$NP" --k 100 \
  --threads "$T" --verify 0 \
  --run-id "${DATASET}_hybrid_t${T}_np${NP}" \
  --output "results/$DATASET/hybrid_t${T}_np${NP}.csv"
```

Run a smaller `--verify 1` check before timing each new dataset/worker/thread configuration. On local machines, avoid oversubscribing physical cores.

## 8. Evaluate raw results

```bash
.venv/bin/python scripts/evaluate.py \
  --input \
    results/bigann10m/serial_np64.csv \
    results/bigann10m/mpi_np64.csv \
    results/bigann10m/hybrid_np64.csv \
  --manifest data/bigann10m/preparation.json \
  --groundtruth data/bigann10m/groundtruth.public.10K.ibin \
  --output results/bigann10m/evaluation_summary.csv
```

Only include files that actually exist, and use the correct manifest and ground truth for that dataset. The evaluator calculates Recall@10/20/50/100 and available throughput/speedup metrics. For SIFT1M, use `sift_groundtruth.ivecs` instead.

## 9. Experiment hygiene

- Use the **same validation query IDs** for pilot comparisons. Keep the evaluation split untouched until policies are frozen.
- Record the exact index artifact, shard map, software versions, `nprobe`, `k`, worker count, threads/rank, CPU allocation and query order.
- Do not mix runs from different indexes or datasets in a speedup calculation.
- Repeat performance configurations and save each run under a unique filename and run ID.
- A local `mpirun -np 4` uses four ranks, **not necessarily four physical nodes**. Compile and benchmark separately on CARC for final multi-node results.
- The current measured query time excludes index loading and CSV output. Verify consistent timing regions before reporting final comparisons.