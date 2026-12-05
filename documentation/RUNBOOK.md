# Communication-Aware Sharding for IVF-PQ Vector Search: Runbook

EE451, Fall 2026. Noman Vadsariya, Roman Lozano, James Delgado.

> **AI Acknowledgment.** Parts of this documentation, and some scripts were drafted with the help of Claude Opus 5.5, an AI assistant by Anthropic. Every script was reviewed, run, debugged and validated by the team on our own machines and on USC CARC. All results reported here come from our own runs (job IDs are listed in Section 9). The design of the system, the experiments and the interpretation of the results are our own.

This document explains how to build and run the project, how to test it, what each program and
script does, and how to replicate the ablation study and the other experiments. Every command
runs from the repository root unless noted.

---

## Contents

1. [Overview](#1-overview)
2. [Repository layout](#2-repository-layout)
3. [Requirements](#3-requirements)
4. [Building (no Makefile)](#4-building-no-makefile)
5. [Data preparation](#5-data-preparation)
6. [Offline preparation: index, placements and shards](#6-offline-preparation-index-placements-and-shards)
7. [Running a distributed search](#7-running-a-distributed-search)
8. [Testing](#8-testing)
9. [Replicating the ablation study](#9-replicating-the-ablation-study)
10. [Replicating the other experiments](#10-replicating-the-other-experiments)
11. [Program and script reference](#11-program-and-script-reference)
12. [Output file formats](#12-output-file-formats)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Overview

The system performs approximate nearest-neighbor search with a Faiss IVF-PQ index distributed over
MPI workers, one worker per compute node.

```
                 query
                   │
            ┌──────▼──────┐  1. coarse quantizer → nprobe IVF lists
            │   rank 0    │  2. ownership map → which worker owns each list
            │ coordinator │  3. send a request to each worker that owns probed lists
            │  + worker   │  4. scan its own lists (OpenMP threads, LPT order)
            └──┬───┬───┬──┘  5. merge all candidate top-k lists → global top-k
               │   │   │
          rank 1  rank 2  rank 3   each: scan owned lists with OpenMP + LPT, return local top-k
```

- **Index.** One global IVF-PQ index is trained once (16,384 lists and 16-byte PQ codes for
  BigANN-100M). It is split into one *shard* per worker: each shard holds complete IVF lists.
- **Placement.** An *ownership map* (CSV) assigns each list to a worker. There are three
  strategies:
  - *Size-balanced (SB)*: largest list first, assigned to the least-loaded worker.
  - *Random-balanced*: lists shuffled with seed 451, then assigned round-robin.
  - *Communication-aware (CA)*: starts from SB and optimizes the placement on profiling queries,
    minimizing `α · remote/remote_SB + (1 − α) · critical/critical_SB` with a 5% storage
    tolerance.
- **Intra-node parallelism.** Each worker scans its lists with OpenMP threads. Lists are handed out
  largest first and dynamically (*LPT*, longest processing time first). Static and dynamic
  scheduling are also available, for comparison.
- **Correctness.** Results are exact with respect to the global index: every configuration returns
  the same top-k, because the merge breaks distance ties by vector ID.

---

## 2. Repository layout

```
src/
  build_index.cpp                       train + populate the global IVF-PQ index
  serial_benchmark.cpp                  single-core search on the global index (reference)
  profile_queries.cpp                   record which IVF lists each query probes (traces)
  hybrid/search.cpp                     early MPI + OpenMP search prototype
  sharded/create_ownership.cpp          size-balanced ownership map
  sharded/create_shards.cpp             one Faiss shard file per worker from a map
  sharded/distributed_search.cpp        distributed search (base version)
  sharded/distributed_search_timing.cpp distributed search + per-phase timing
  sharded/distributed_search_balanced.cpp  timing version + --schedule static|dynamic|lpt
                                        (the program used for all final experiments)
scripts/
  prepare_bigANN_data.py                download BigANN subsets, write query splits
  optimize_placement.py                 communication-aware placement optimizer
  placement_cost.py                     predicted cost of a map on a query trace
  ownership_tools.py                    random-balanced map + storage statistics of maps
  alpha_sweep.py                        α sweep: optimize on profiling, score on validation
  evaluate.py                           recall/QPS of serial runs
  evaluate_distributed.py               recall/QPS/time breakdown of distributed runs
  aggregate_reps.py                     mean ± std over repetitions
  ablation_summary.py                   one row per (config, nprobe) for the ablation
  ablation_report.py                    markdown tables + ablation_all.csv
  data/sift1m/                          SIFT1M queries, ground truth, splits (local tests)
slurm/
  prep_index_scale.slurm                CARC: index, 3 placements, traces, shards
  ablation.slurm                        CARC: the ablation (one worker per node)
  submit_ablation.sh                    CARC: submits ablation.slurm on safe nodes
documentation/
  RUNBOOK.md                            this file
```

Generated folders (not committed): `build/` (binaries), `data/` (datasets), `artifacts/`
(indexes, maps, shards, traces), `results/` (raw runs), `logs/` (Slurm logs).

---

## 3. Requirements

| Component | Version used | Notes |
|---|---|---|
| C++ compiler | GCC 13.3 (CARC), Apple clang (macOS) | C++20 |
| MPI | OpenMPI 5.0.5 | `mpicxx`, `mpirun` |
| OpenMP | GCC's libgomp / Homebrew `libomp` | |
| BLAS | OpenBLAS 0.3.28 | Needed by Faiss |
| Faiss | 1.12 (C++ library, CPU) | Built from source on CARC, Homebrew on macOS |
| Python | 3.13 (≥ 3.12 required) | `numpy` |
| Cluster | USC CARC Discovery, partition `main` | AMD EPYC 7513 nodes for all final runs |

### 3.1 macOS (local development)

```bash
brew install faiss libomp openblas open-mpi python@3.13
python3 -m venv .venv && source .venv/bin/activate
pip install numpy
```

### 3.2 USC CARC

```bash
module purge
module load gcc/13.3.0 openmpi/5.0.5 openblas/0.3.28 python/3.13.2
python3 --version            # must print 3.13.x

cd $PROJECT                  # the repository folder on CARC
python3 -m venv .venv        # create the venv AFTER loading the python module
source .venv/bin/activate
pip install --upgrade pip numpy

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # login node only (see Troubleshooting)
```

The system `python3` on CARC is 3.6, which cannot run the scripts (`:=`, nested f-string quotes).
Always load `python/3.13.2` before creating or activating the virtual environment.

**Faiss on CARC (once).** Build the C++ library from source in a batch job:

```bash
cd ~
module load gcc/13.3.0 openmpi/5.0.5 openblas/0.3.28 cmake
git clone --depth 1 --branch v1.12.0 https://github.com/facebookresearch/faiss.git
cd faiss
cmake -B build -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -DBLA_VENDOR=OpenBLAS \
  -DCMAKE_INSTALL_PREFIX=$HOME/faiss-install
sbatch --nodes=1 --cpus-per-task=16 --mem=32G --time=01:30:00 --output=$HOME/faiss_build_%j.out \
  --wrap="module load gcc/13.3.0 openblas/0.3.28 cmake && cmake --build $HOME/faiss/build -j16 --target faiss && cmake --install $HOME/faiss/build"
ls ~/faiss-install/include/faiss/IndexIVFPQ.h ~/faiss-install/lib*/libfaiss.so   # check
```

---

## 4. Building (no Makefile)

All programs are single-file C++ sources. Programs that use MPI are compiled with `mpicxx`; the
others use the plain C++ compiler. Every binary goes into `build/`, which is where the scripts
look for them (override with `BIN=...`).

### 4.1 Linux / CARC

```bash
module load gcc/13.3.0 openmpi/5.0.5 openblas/0.3.28
export FAISS_HOME=$HOME/faiss-install
mkdir -p build

FLAGS="-std=c++20 -O3 -fopenmp -I$FAISS_HOME/include"
LIBS="-L$FAISS_HOME/lib -L$FAISS_HOME/lib64 -Wl,-rpath,$FAISS_HOME/lib -Wl,-rpath,$FAISS_HOME/lib64 -lfaiss -lopenblas"

# programs without MPI
for s in src/build_index.cpp src/serial_benchmark.cpp src/profile_queries.cpp \
         src/sharded/create_ownership.cpp src/sharded/create_shards.cpp; do
  g++ "$s" $FLAGS $LIBS -o "build/$(basename "${s%.cpp}")" || echo "FAILED: $s"
done

# programs with MPI
for s in src/hybrid/search.cpp src/sharded/distributed_search.cpp \
         src/sharded/distributed_search_timing.cpp src/sharded/distributed_search_balanced.cpp; do
  mpicxx "$s" $FLAGS $LIBS -o "build/$(basename "${s%.cpp}")" || echo "FAILED: $s"
done

ls build/
ldd build/distributed_search_balanced | grep -i "faiss\|not found"   # libfaiss resolved, no "not found"
```

### 4.2 macOS (Homebrew)

```bash
FAISS=$(brew --prefix faiss); OMP=$(brew --prefix libomp); BLAS=$(brew --prefix openblas)
MPICXX=$(brew --prefix open-mpi)/bin/mpicxx
mkdir -p build

FLAGS="-std=c++20 -O3 -Xpreprocessor -fopenmp -I$FAISS/include -I$OMP/include"
LIBS="-L$FAISS/lib -L$OMP/lib -L$BLAS/lib -Wl,-rpath,$FAISS/lib -Wl,-rpath,$OMP/lib -Wl,-rpath,$BLAS/lib -lfaiss -lomp -lopenblas"

for s in src/build_index.cpp src/serial_benchmark.cpp src/profile_queries.cpp \
         src/sharded/create_ownership.cpp src/sharded/create_shards.cpp; do
  clang++ "$s" $FLAGS $LIBS -o "build/$(basename "${s%.cpp}")" || echo "FAILED: $s"
done
for s in src/hybrid/search.cpp src/sharded/distributed_search.cpp \
         src/sharded/distributed_search_timing.cpp src/sharded/distributed_search_balanced.cpp; do
  OMPI_CXX=clang++ $MPICXX "$s" $FLAGS $LIBS -o "build/$(basename "${s%.cpp}")" || echo "FAILED: $s"
done
```

The only program needed for the final experiments is `build/distributed_search_balanced`, together
with `build_index`, `serial_benchmark`, `profile_queries`, `create_ownership` and `create_shards`.

---

## 5. Data preparation

### 5.1 SIFT1M (local development and tests)

The local tests use SIFT1M in `scripts/data/sift1m/`:

| File | Content |
|---|---|
| `sift_base.fvecs` | 1M base vectors (128-d float) |
| `sift_query.fvecs` | 10K query vectors |
| `sift_groundtruth.ivecs` | exact top-100 neighbors |
| `preparation.json` | query splits (profiling / validation / evaluation, seed 451) |

`sift_base.fvecs`, `sift_query.fvecs` and `sift_groundtruth.ivecs` come from the TEXMEX corpus
(`sift.tar.gz`). Build the local index into `artifacts/sift1m/`:

```bash
mkdir -p artifacts/sift1m
build/build_index --database scripts/data/sift1m/sift_base.fvecs --output artifacts/sift1m \
  --count 1000000 --train-count 100000 --nlist 1024 --pq-m 16 --pq-bits 8 --seed 451
ls artifacts/sift1m/        # global_ivfpq.faiss, list_metadata.csv
```

### 5.2 BigANN-100M (CARC)

Run the download on the **login node**, which has internet access. Use `nohup` so it survives a
dropped SSH session (`tmux` is not available on CARC):

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p logs
nohup python3 -u scripts/prepare_bigANN_data.py --millions 100 --download-base > logs/download_100m.log 2>&1 &
ls -lh data/bigann100m/       # watch progress
```

| File (in `data/bigann100m/`) | Content |
|---|---|
| `base.100M.u8bin` | 12,800,000,008 bytes (8-byte header + 100M × 128 bytes) |
| `query.public.10K.u8bin` | 10,000 query vectors |
| `groundtruth.public.10K.ibin` | official exact top-100 neighbors |
| `preparation.json` | query splits: profiling / validation / evaluation (seed 451) |

**Query splits.** Profiling queries are used only by the placement optimizer. Validation queries
are used only for tuning (α, scheduling, nprobe range). Evaluation queries are used once, for the
final measurements.

---

## 6. Offline preparation: index, placements and shards

### 6.1 On CARC (one job)

```bash
sbatch --time=12:00:00 --mem=96G --export=ALL,SCALE=100,W=4,ALPHA=0.3 slurm/prep_index_scale.slurm
```

Every step is skipped if its output already exists, so the job can be re-run safely. For example,
after changing α, only the CA map and its shards are rebuilt.

| Step | Program | Output in `artifacts/bigann100m/` |
|---|---|---|
| 1. Global index | `build_index` | `global_ivfpq.faiss`, `list_metadata.csv` (16,384 lists, PQ m=16, 1M training vectors, seed 451) |
| 2. Size-balanced map | `create_ownership` | `ownership_4.csv` |
| 3. Random-balanced map | `ownership_tools.py random` | `ownership_random4.csv` |
| 4. Query traces | `profile_queries` | `traces_profiling_np256.csv`, `traces_validation_np256.csv` |
| 5. α-sweep bundle | `tar` | `alpha_inputs_W4.tar.gz` (small inputs to run the α sweep elsewhere) |
| 6. CA map | `optimize_placement.py` (profiling traces) | `ownership_ca4_a0p3.csv`, `ownership_ca4_a0p3.json` |
| 7. Predicted costs | `placement_cost.py` (validation traces) | `cost_{sb,random,ca}4_validation.json`, `ownership_stats_W4.txt` |
| 8. Shards | `create_shards` | `shards_4/`, `shards_random4/`, `shards_ca4_a0p3/` |

The whole job took about 50 minutes on 16 cores. Expected optimizer output:

```
PASS: objective 1.000000 -> 0.943347; remote 3.000 -> 3.000; critical 453711.1 -> 416990.9
```

### 6.2 Manually (any machine, here SIFT1M with 2 workers)

```bash
D=artifacts/sift1m; Q=scripts/data/sift1m; W=2
build/create_ownership --index $D/global_ivfpq.faiss --workers $W --output $D/ownership_$W.csv
python3 scripts/ownership_tools.py random --from $D/ownership_$W.csv --workers $W --seed 451 \
  --output $D/ownership_random$W.csv
build/profile_queries --index $D/global_ivfpq.faiss --queries $Q/sift_query.fvecs --query-format fvecs \
  --manifest $Q/preparation.json --split profiling --nprobe 32 --output $D/traces_profiling_np32.csv
python3 scripts/optimize_placement.py --traces $D/traces_profiling_np32.csv --metadata $D/list_metadata.csv \
  --ownership $D/ownership_$W.csv --manifest $Q/preparation.json --workers $W --alpha 0.3 \
  --output $D/ownership_ca${W}_a0p3.csv
for m in ownership_$W:shards_$W ownership_random$W:shards_random$W ownership_ca${W}_a0p3:shards_ca${W}_a0p3; do
  OMP_NUM_THREADS=1 build/create_shards --index $D/global_ivfpq.faiss --ownership $D/${m%%:*}.csv \
    --workers $W --output $D/${m##*:}
done
python3 scripts/ownership_tools.py stats $D/ownership_$W.csv $D/ownership_random$W.csv $D/ownership_ca${W}_a0p3.csv
```

---

## 7. Running a distributed search

`distributed_search_balanced` is the main program. One MPI rank runs per worker, and rank 0 is
also the coordinator.

```bash
OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 \
mpirun -np 2 --bind-to none build/distributed_search_balanced \
  --index artifacts/sift1m/global_ivfpq.faiss \
  --shards artifacts/sift1m/shards_ca2_a0p3 --ownership artifacts/sift1m/ownership_ca2_a0p3.csv \
  --queries scripts/data/sift1m/sift_query.fvecs --query-format fvecs \
  --manifest scripts/data/sift1m/preparation.json --split validation --count 2000 \
  --nprobe 32 --k 100 --threads 4 --schedule lpt --placement communication_aware \
  --verify 0 --run-id demo --output results/demo.csv --timing-output results/demo_timing.csv
```

| Option | Meaning |
|---|---|
| `--index` | Global index; rank 0 uses its coarse quantizer for routing |
| `--shards`, `--ownership` | Shard folder and ownership map of one placement (they must match) |
| `--queries`, `--query-format` | Query file, `fvecs` (SIFT1M) or `u8bin` (BigANN) |
| `--manifest`, `--split`, `--count` | Which queries to use: `profiling`, `validation` or `evaluation`, and how many |
| `--nprobe`, `--k` | IVF lists probed per query; number of results per query |
| `--threads` | OpenMP threads per worker |
| `--schedule` | `static`, `dynamic` or `lpt` (default for the full system) |
| `--verify 1` | Compare every result with serial search on the global index and print `PASS`/`FAIL` |
| `--placement`, `--run-id` | Labels written into the output CSV |
| `--output` | Per-query results and timings (CSV) |
| `--timing-output` | Optional per-worker scan time and thread imbalance (CSV) |

On CARC, use one rank per node: `mpirun -np 4 --map-by ppr:1:node --bind-to none ...` inside an
allocation with `--nodes=4 --ntasks-per-node=1`.

To evaluate the run against the ground truth:

```bash
python3 scripts/evaluate_distributed.py --input results/demo.csv \
  --manifest scripts/data/sift1m/preparation.json \
  --groundtruth scripts/data/sift1m/sift_groundtruth.ivecs --output results/demo_summary.csv
```

---

## 8. Testing

The tests go from fastest to slowest. Tests 8.1–8.6 run on a laptop with SIFT1M; 8.7 runs
on CARC.

### 8.1 Build test

```bash
ls build/distributed_search_balanced build/serial_benchmark build/create_shards
ldd build/distributed_search_balanced | grep "not found"      # Linux: must print nothing
otool -L build/distributed_search_balanced | grep faiss       # macOS: libfaiss listed
```

### 8.2 MPI sanity test

```bash
mpirun -np 2 hostname                                         # laptop: same hostname twice
# CARC: two different nodes
sbatch -p debug --nodes=2 --ntasks=2 --ntasks-per-node=1 --time=00:05:00 --output=logs/mpitest_%j.out \
  --wrap="module load gcc/13.3.0 openmpi/5.0.5 && mpirun -np 2 --map-by ppr:1:node hostname"
```

**Pass:** on CARC, two different hostnames appear in the log.

### 8.3 Correctness against serial search (`--verify 1`)

This runs every query distributed and on the global index, and compares the two results.

```bash
for P in "size_balanced:ownership_2:shards_2" "random_balanced:ownership_random2:shards_random2" \
         "communication_aware:ownership_ca2_a0p3:shards_ca2_a0p3"; do
  IFS=: read PL OWN SH <<< "$P"
  for S in static dynamic lpt; do
    OMP_NUM_THREADS=2 mpirun -np 2 --bind-to none build/distributed_search_balanced \
      --index artifacts/sift1m/global_ivfpq.faiss --shards artifacts/sift1m/$SH \
      --ownership artifacts/sift1m/$OWN.csv --queries scripts/data/sift1m/sift_query.fvecs \
      --query-format fvecs --manifest scripts/data/sift1m/preparation.json --split validation \
      --count 200 --nprobe 32 --k 100 --threads 2 --schedule $S --verify 1 \
      --placement $PL --run-id verify_${PL}_$S --output results/verify_${PL}_$S.csv | grep -E "PASS|FAIL"
  done
done
```

**Pass:** 9 lines that start with `PASS:` (3 placements × 3 schedules), and no `FAIL`.

### 8.4 Regression test: no hang without `--timing-output`

An earlier version deadlocked when `--timing-output` was omitted: rank 0 waited for timing
messages that workers never sent. This test makes sure the fix holds.

```bash
timeout 120 env OMP_NUM_THREADS=2 mpirun -np 2 --bind-to none build/distributed_search_balanced \
  --index artifacts/sift1m/global_ivfpq.faiss --shards artifacts/sift1m/shards_2 \
  --ownership artifacts/sift1m/ownership_2.csv --queries scripts/data/sift1m/sift_query.fvecs \
  --query-format fvecs --manifest scripts/data/sift1m/preparation.json --split validation \
  --count 200 --nprobe 32 --k 100 --threads 2 --schedule lpt --verify 1 \
  --run-id nohang --output results/nohang.csv && echo "no-hang test: PASS"
```

**Pass:** `no-hang test: PASS` within a few seconds. Exit code 124 means it hung.

### 8.5 Identical results across placements

```bash
python3 scripts/evaluate_distributed.py --check-identical \
  results/verify_size_balanced_lpt.csv results/verify_communication_aware_lpt.csv
```

**Pass:** the script reports 0 differing queries.

### 8.6 Recall against the ground truth

```bash
python3 scripts/evaluate_distributed.py --input results/verify_*_lpt.csv \
  --manifest scripts/data/sift1m/preparation.json \
  --groundtruth scripts/data/sift1m/sift_groundtruth.ivecs --output results/verify_summary.csv
```

**Pass:** Recall@100 is the same for every placement and schedule. On SIFT1M at nprobe 32 it is
0.6327, and Recall@100 is never larger than 1. Scoring the ground truth against itself must give
1.0; we used this check to catch an off-by-one bug in the evaluator.

### 8.7 Checks built into the CARC ablation job

`slurm/ablation.slurm` aborts or flags the run when a condition fails:

| Check | Evidence file | Pass condition |
|---|---|---|
| One MPI worker per node | `rank_hosts.txt` | 4 ranks on 4 distinct hosts: `PASS: one MPI worker per compute node (4 nodes)` |
| Identical hardware | `environment.txt` | The same CPU model on every node |
| Correctness per placement | log, `check_*.csv` | `PASS: 50 queries, top-100, nprobe=512, ...` for each placement |
| No lost runs | `failed_runs.txt` | The file does not exist |
| Same results across configs | `ablation_summary.py` output | `Recall identical across configs: YES` |

---

## 9. Replicating the ablation study

The ablation answers one question: how much does each component contribute to throughput? The full
system (CA placement + 4 OpenMP threads + LPT) is compared with configurations that each remove one
component.

| Config | Placement | Threads | Schedule | Removes |
|---|---|---|---|---|
| `full` | communication-aware | 4 | lpt | nothing (reference) |
| `no_lpt` | communication-aware | 4 | static | LPT scheduling |
| `no_openmp` | communication-aware | 1 | static | OpenMP threads |
| `no_ca` | size-balanced | 4 | lpt | CA placement |
| `random` | random-balanced | 4 | lpt | CA and size-aware placement |
| `mpi_only` | size-balanced | 1 | static | everything except MPI |
| `serial` | n/a | 1 | n/a | speedup reference |

### 9.1 On CARC (the reported results)

**Prerequisites:** Sections 3.2, 4.1, 5.2 and 6.1 are done.

**1. Submit.** `submit_ablation.sh` requests 4 AMD EPYC 7513 nodes and excludes every node outside
the `a` racks (see Troubleshooting 13.3):

```bash
MAIL=<you>@usc.edu SPLIT=validation bash slurm/submit_ablation.sh   # tuning run
MAIL=<you>@usc.edu SPLIT=evaluation bash slurm/submit_ablation.sh   # final run (held-out)
```

Defaults: `SCALE=100`, `ALPHA=0.3`, 4 nodes, 1-hour limit. A full run takes about 22 minutes.
Any of `NPROBES`, `REPS`, `COUNT` and `THREADS` can be overridden through the environment (they are
passed with `--export=ALL`).

**2. What the job does.**

1. Records the environment (`environment.txt`) and checks one rank per node (`rank_hosts.txt`).
2. For each placement, runs a correctness check (`--verify 1`, 50 queries) and an untimed warm-up.
3. Runs the serial reference at each nprobe.
4. Runs 6 configs × 4 nprobe (64, 128, 256, 512) × 5 repetitions = 120 timed runs, shuffling the
   config order in each repetition. Each run has a 300 s timeout and one retry; a run that fails
   twice is listed in `failed_runs.txt` and the job continues.
5. Evaluates every run (`evaluate.py`, `evaluate_distributed.py`) and summarizes it
   (`ablation_summary.py`).

**3. Monitor.**

```bash
squeue -u $USER
tail -f logs/ablation_<jobid>.out
grep -c "^--- abl_" logs/ablation_<jobid>.out      # progress, out of 120
```

**4. Generate the tables.**

```bash
R=results/bigann100m/carc/ablation_W4_<jobid>
python3 scripts/ablation_report.py $R/ablation_summary.csv --outdir $R/report
```

This writes `report/ablation_report.md` (tables) and `report/ablation_all.csv` (one row per
config and nprobe, the input for any plot).

Always pass `--outdir`. Without it, `ablation_report.py` writes to `documentation/ablation/`.

**5. Check the result.**

```bash
head -1 $R/environment.txt            # split=evaluation alpha=0.3
cat $R/rank_hosts.txt                 # 4 distinct aXX-YY hosts
ls $R/failed_runs.txt 2>/dev/null     # should not exist
```

### 9.2 Reference results (to compare a replication against)

Final runs: **job 15120314** (validation) and **job 15249252** (evaluation). BigANN-100M, 4 workers
× 4 threads, 4× AMD EPYC 7513, 2,000 queries, 5 repetitions.

| Config (evaluation) | nprobe 64 | nprobe 128 | nprobe 256 | nprobe 512 |
|---|---|---|---|---|
| full | 1259 ± 7 | 878 ± 3 | 555 ± 5 | 329 ± 2 |
| no_lpt | −9.6% | −8.9% | −8.2% | −8.4% |
| no_openmp | −62.7% | −67.5% | −70.3% | −72.4% |
| no_ca | −2.6% | −2.3% | −2.1% | −1.9% |
| random | −2.6% | −2.6% | −2.3% | −2.0% |
| mpi_only | −64.0% | −68.6% | −71.1% | −72.8% |
| full, speedup vs serial | 5.98× | 7.85× | 10.13× | 10.82× |
| Recall@100 (all configs) | 0.550 | 0.555 | 0.556 | 0.557 |

A replication on the same node type should reproduce the full-system QPS within a few percent and
the same ranking of components. Absolute QPS depends on the CPU: Xeon nodes were about 35% slower.

---

## 10. Replicating the other experiments

### 10.1 Correctness (T1)

Run tests 8.3, 8.5 and 8.6. To repeat them on BigANN-100M on CARC, use the same commands with
`--queries data/bigann100m/query.public.10K.u8bin --query-format u8bin
--manifest data/bigann100m/preparation.json`, the BigANN artifacts and shards, and
`--groundtruth data/bigann100m/groundtruth.public.10K.ibin`. The ablation job already checks every
placement against serial search (Section 8.7).

**Expected:** SIFT1M, 0 / 2,000 queries differ between placements. BigANN-100M, Recall@100 =
0.550 / 0.555 / 0.556 / 0.557 for every config (evaluation split).

### 10.2 OpenMP scheduling: static vs LPT (T2)

```bash
for REP in 1 2 3; do for NP in 8 16 32; do for S in static lpt; do
  OMP_NUM_THREADS=4 mpirun -np 2 --bind-to none build/distributed_search_balanced \
    --index artifacts/sift1m/global_ivfpq.faiss --shards artifacts/sift1m/shards_2 \
    --ownership artifacts/sift1m/ownership_2.csv --queries scripts/data/sift1m/sift_query.fvecs \
    --query-format fvecs --manifest scripts/data/sift1m/preparation.json --split validation \
    --count 2000 --nprobe $NP --k 100 --threads 4 --schedule $S --verify 0 \
    --placement size_balanced --run-id sched_${S}_np${NP}_r${REP} \
    --output results/t2/sched_${S}_np${NP}_r${REP}.csv --timing-output results/t2/sched_${S}_np${NP}_r${REP}_timing.csv
done; done; done
python3 scripts/evaluate_distributed.py --input results/t2/sched_*_r?.csv \
  --manifest scripts/data/sift1m/preparation.json --groundtruth scripts/data/sift1m/sift_groundtruth.ivecs \
  --output results/t2/summary.csv
python3 scripts/aggregate_reps.py results/t2/summary.csv --output results/t2/summary_mean.csv
```

Create `results/t2/` first. Compare QPS and the per-worker scan time from the `_timing.csv` files.
Use per-worker scan time rather than thread imbalance: under dynamic scheduling, threads always
look balanced.

**Expected (SIFT1M, 2 × 4):** LPT beats static by +6.9% / +8.1% / +7.9% at nprobe 8 / 16 / 32. With
only 2 threads, the schedules perform about the same.

### 10.3 α sweep for communication-aware placement

```bash
sbatch -p debug --time=00:30:00 --mem=16G --cpus-per-task=2 --output=logs/alpha_sweep_%j.out \
  --wrap="source .venv/bin/activate && python3 -u scripts/alpha_sweep.py \
    --profiling-traces artifacts/bigann100m/traces_profiling_np256.csv \
    --validation-traces artifacts/bigann100m/traces_validation_np256.csv \
    --metadata artifacts/bigann100m/list_metadata.csv \
    --baseline artifacts/bigann100m/ownership_4.csv --workers 4 \
    --manifest data/bigann100m/preparation.json \
    --alphas 0.1 0.3 0.5 0.6 0.7 0.8 0.9 --outdir artifacts/bigann100m/alpha_sweep"
md5sum artifacts/bigann100m/alpha_sweep/ownership_ca_a0p*.csv artifacts/bigann100m/ownership_ca4_a0p3.csv
```

For each α, the sweep optimizes on profiling queries and scores the map on validation queries.
Output: `alpha_sweep_validation.csv` and `recommended_alpha.json`.

**Expected:** all maps have the same MD5 (`da32ebbec1e7a055247b1a07d42b11cb`). Critical-path work
is 461,778 for SB and 445,919 for CA (−3.4%), and remote workers per query is 3.0 for every map.
With 4 workers, every query contacts every worker, so α does not change the placement.

### 10.4 Placement comparison (SB vs CA vs random) and parallelization modes

These comparisons are subsets of the ablation (Section 9). The ablation already contains:

- **SB vs CA vs random** at full parallelism: `no_ca` vs `full` vs `random`.
- **Serial vs MPI-only vs hybrid:** `serial` vs `mpi_only` vs `full` (or `no_ca` for SB).

To run a single comparison by hand, use the command in Section 7 and change only `--shards` and
`--ownership` (placement), `--threads` (MPI-only = 1), or `--schedule`. Always run the compared
configurations in the same job on the same nodes, and repeat each one at least 3 times.

### 10.5 Other worker counts

`prep_index_scale.slurm` supports `SCALE=10|100`. For other worker counts, set `W`:

```bash
sbatch --export=ALL,SCALE=100,W=8,ALPHA=0.3 slurm/prep_index_scale.slurm     # maps + shards for 8 workers
NODES=8 SPLIT=evaluation bash slurm/submit_ablation.sh                        # ablation on 8 nodes
```

---

## 11. Program and script reference

### 11.1 C++ programs (`build/`)

| Program | Input | Output | Purpose |
|---|---|---|---|
| `build_index` | Base vectors | `global_ivfpq.faiss`, `list_metadata.csv` | Train the coarse quantizer and PQ, add all vectors |
| `serial_benchmark` | Index, queries, split | Per-query CSV | Single-core reference search |
| `profile_queries` | Index, queries, split, nprobe | Trace CSV (query → lists) | Input for the placement optimizer and cost model |
| `create_ownership` | Index, W | Ownership CSV | Size-balanced map (greedy, largest list first) |
| `create_shards` | Index, ownership, W | `shards_*/shard_<r>.faiss` | Split the index into one file per worker |
| `distributed_search` | Index, shards, map | Per-query CSV | Base distributed search |
| `distributed_search_timing` | Same | + timing CSV | Adds routing / scan / wait / merge timing |
| `distributed_search_balanced` | Same + `--schedule` | + timing CSV | Adds static/dynamic/LPT scheduling and per-thread busy time. **Used for every final result** |
| `hybrid/search` | Index | CSV | Early prototype, not used for the results |

### 11.2 Python scripts (`scripts/`)

| Script | What it does | Main arguments |
|---|---|---|
| `prepare_bigANN_data.py` | Downloads a BigANN subset and the official ground truth, writes the query splits | `--millions`, `--download-base` |
| `optimize_placement.py` | CA optimizer: randomized greedy moves and swaps under a storage tolerance | `--traces`, `--metadata`, `--ownership`, `--alpha`, `--workers` |
| `placement_cost.py` | Predicted remote requests, critical vectors and storage balance of a map on a trace | `--traces`, `--ownership`, `--split` |
| `ownership_tools.py random` | Random-balanced map (shuffle with a seed, round-robin) | `--from`, `--workers`, `--seed` |
| `ownership_tools.py stats` | Storage per worker and imbalance for one or more maps | map files |
| `alpha_sweep.py` | Runs the optimizer for each α, scores each map on validation traces | `--alphas`, `--outdir` |
| `evaluate.py` | Recall and QPS for serial runs | `--input`, `--groundtruth` |
| `evaluate_distributed.py` | Recall@10/20/50/100, QPS, latency, fan-out, time breakdown; `--check-identical A B` compares two runs | `--input`, `--groundtruth`, `--output` |
| `aggregate_reps.py` | Mean ± std over repetitions | `summary`, `--output` |
| `ablation_summary.py` | One row per (config, nprobe): QPS mean/std, recall, imbalance, % vs full, speedup | `--summary`, `--timing-dir`, `--serial-summary` |
| `ablation_report.py` | Markdown tables (`ablation_report.md`) and `ablation_all.csv` | summary file, `--outdir` |

### 11.3 Slurm scripts (`slurm/`)

| Script | Resources | Purpose |
|---|---|---|
| `prep_index_scale.slurm` | 1 node, 16 cores, 64–96 GB | Section 6.1 |
| `ablation.slurm` | 4 nodes, 1 task per node, exclusive, EPYC 7513 | Section 9.1 |
| `submit_ablation.sh` | Wrapper (runs on the login node) | Adds `--exclude` for non-`a` racks, then submits `ablation.slurm` |

---

## 12. Output file formats

| File | Columns / content |
|---|---|
| `ablation_raw.csv` | One row per run: `run_id, mode, placement, split, nprobe, workers, threads, count, qps, mean/p50/p95/p99_latency_ms, recall_at_{10,20,50,100}, mean_fanout, mean_remote_participants, frac_route, frac_local, frac_wait, frac_merge` |
| `ablation_summary.csv`, `ablation_all.csv` | One row per (config, nprobe): `qps_mean, qps_std, recall_at_10, recall_at_100, mean_remote, frac_wait, worker_scan_imbalance, qps_vs_full_pct, speedup_vs_serial` |
| `serial_summary.csv` | One row per nprobe: serial `qps`, latency, recall |
| `environment.txt` | Job ID, scale, workers, threads, α, split, nprobes, loaded modules, CPU model of every node |
| `rank_hosts.txt` | Hostname of each MPI rank (evidence of one worker per node) |
| `failed_runs.txt` | Only present if a run failed twice |
| Ownership CSV | `list_id,worker` for every IVF list |

`ablation_all.csv` and `ablation_summary.csv` do not record the query split. Keep them in folders
named after the job (for example `evaluation_15249252/`); `environment.txt` in the same folder
gives the split.

---

## 13. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `SyntaxError` at `:=` or in an f-string | Python 3.6 (system default on CARC) | `module load python/3.13.2`, then recreate `.venv` |
| `OpenBLAS blas_thread_init: pthread_create failed` | Too many BLAS threads on the login node | `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` |
| `error while loading shared libraries: libfaiss.so` | Faiss not on the library path | Recompile with the `-Wl,-rpath` flags of Section 4, or `export LD_LIBRARY_PATH=$FAISS_HOME/lib:$FAISS_HOME/lib64` |
| `unknown argument: ...` | Wrong option name | Compare with the table in Section 7 |
| `WARN: no communication_aware map/shards ... a0pXX` | Different α in the ablation and the prep job | Pass the same `ALPHA` to both |
| `FAIL: expected 4 ranks on 4 different nodes` | Slurm did not give 4 distinct nodes | Resubmit with `submit_ablation.sh` |
| Job `FAILED`, exit code 124, or `CANCELLED DUE TO TIME LIMIT` with a short log | An `mpirun` hung (13.3) | Submit with `submit_ablation.sh`; check `failed_runs.txt` |
| Long `PENDING (Priority)` | Low fairshare | While pending, lower the limit (`scontrol update JobId=<id> TimeLimit=01:00:00`); do not cancel and resubmit |
| `sacct -j <id>` prints nothing | Default start date is today | `sacct -j <id> -S 2026-11-20 -X --format=JobID,Elapsed,State` |
| `IsADirectoryError` in `ablation_report.py` | A folder was passed instead of a file | Pass `.../ablation_summary.csv` |
| `scp` fails with `{a,b}` in the path | Braces are not expanded on the remote side | Copy one file at a time, or use `ssh host "tar cf - files" \| tar xf -` |
| `sed: unterminated substitute pattern` on macOS | BSD sed | `sed -i ''` on macOS, `sed -i` on Linux |

### 13.1 One worker per compute node

This is enforced in three layers:

1. Slurm: `--nodes=4 --ntasks-per-node=1 --exclusive`.
2. MPI: `mpirun --map-by ppr:1:node`.
3. A check before any measurement, which aborts if the 4 ranks are not on 4 distinct hosts and
   saves `rank_hosts.txt`.

### 13.2 Comparable hardware

Discovery mixes CPU types. An early run on a mix of Xeon and EPYC nodes was about 35% slower, so
every final run uses `--constraint=epyc-7513`, and `environment.txt` records the CPU of every node.

### 13.3 `mpirun` hangs on mixed-rack allocations

Allocations that mixed `a`-rack nodes with `b`/`d`-rack nodes hung intermittently inside `mpirun`,
even for `mpirun hostname` (jobs 15128297, 15132272 and 15230512). Allocations with only `a`-rack
nodes never hung (jobs 15120314 and 15249252). The fixes:

1. `submit_ablation.sh` excludes every non-`a` EPYC 7513 node.
2. The diagnostic `mpirun` calls have a 120 s timeout, so a bad allocation fails within minutes.
3. Every timed run has a 300 s timeout and one retry, and a failure no longer stops the job.