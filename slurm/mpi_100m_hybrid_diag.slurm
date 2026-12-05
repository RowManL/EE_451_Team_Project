#!/bin/bash
#SBATCH --job-name=ivfpq_100m_hybrid
#SBATCH --partition=main
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/100m_hybrid_sweep_%j.out
#SBATCH --error=logs/100m_hybrid_sweep_%j.err

set -euo pipefail

# ==========================================
# 1. Environment
# ==========================================

PROJECT_ROOT="/project2/prasanna_933/nnoman/ivfpq-project"
cd "$PROJECT_ROOT"

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

export OMP_DYNAMIC=FALSE
export OMP_MAX_ACTIVE_LEVELS=1
export OPENBLAS_NUM_THREADS=1

# Prevent conflicting OpenMPI/OpenMP binding.
unset OMP_PROC_BIND
unset OMP_PLACES

# ==========================================
# 2. Experiment configuration
# ==========================================

WORKERS=8
COUNT=2000
TOPK=100
REPS=5

THREAD_COUNTS=(1 2 4)
NPROBES=(64 128 256 512)

INDEX="artifacts/bigann100m/global_ivfpq.faiss"
QUERIES="data/bigann100m/query.public.10K.u8bin"
MANIFEST="data/bigann100m/preparation.json"

BASE_SHARDS="artifacts/bigann100m/shards_8"
BASE_OWNER="artifacts/bigann100m/ownership_8.csv"

CA_SHARDS="artifacts/bigann100m/shards_ca8_p5"
CA_OWNER="artifacts/bigann100m/ownership_ca8_np256_p5.csv"

OUTDIR="results/bigann100m/carc/hybrid_sweep"
mkdir -p "$OUTDIR"

# ==========================================
# 3. Job information
# ==========================================

echo "=========================================="
echo "BigANN-100M Hybrid MPI + OpenMP Sweep"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "MPI ranks: $SLURM_NTASKS"
echo "CPUs/task: $SLURM_CPUS_PER_TASK"
echo "Queries: $COUNT"
echo "Top-k: $TOPK"
echo "Repetitions: $REPS"
echo "Threads/rank: ${THREAD_COUNTS[*]}"
echo "nprobe: ${NPROBES[*]}"
echo "Placements: baseline, CA"
echo "=========================================="

if [[ "$SLURM_JOB_NUM_NODES" -ne "$WORKERS" ||
      "$SLURM_NTASKS" -ne "$WORKERS" ]]; then
    echo "ERROR: Expected 8 nodes and 8 ranks."
    exit 1
fi

# ==========================================
# 4. Verify input artifacts
# ==========================================

echo "Checking input artifacts..."

for FILE in \
    "$INDEX" \
    "$QUERIES" \
    "$MANIFEST" \
    "$BASE_OWNER" \
    "$CA_OWNER"; do

    if [[ ! -s "$FILE" ]]; then
        echo "ERROR: Missing or empty file: $FILE"
        exit 1
    fi
done

for DIR in "$BASE_SHARDS" "$CA_SHARDS"; do
    for ((RANK=0; RANK<WORKERS; RANK++)); do
        FILE="$DIR/shard_${RANK}.faiss"

        if [[ ! -s "$FILE" ]]; then
            echo "ERROR: Missing shard: $FILE"
            exit 1
        fi
    done
done

if [[ ! -x ./build/distributed_search ]]; then
    echo "ERROR: Missing build/distributed_search"
    exit 1
fi

echo "PASS: All required artifacts exist."

# ==========================================
# 5. CPU affinity verification
# ==========================================

echo ""
echo "=========================================="
echo "CPU Allocation and Affinity"
echo "=========================================="

srun \
  --ntasks="$WORKERS" \
  --ntasks-per-node=1 \
  --cpus-per-task=4 \
  bash -c '
    echo "===== $(hostname) ====="
    echo "SLURM_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK"
    grep Cpus_allowed_list /proc/self/status
  '

echo ""
echo "Checking CPU affinity inside MPI ranks..."

timeout --signal=TERM --kill-after=15s 90s \
  mpirun -np "$WORKERS" \
  --map-by ppr:1:node \
  --bind-to none \
  python3 -c '
import os
import socket
import sys

cpus = sorted(os.sched_getaffinity(0))
print(
    f"NODE={socket.gethostname()} "
    f"ALLOWED_CPUS={cpus}",
    flush=True
)

if len(cpus) < 4:
    print("ERROR: Fewer than 4 logical CPUs", flush=True)
    sys.exit(1)
'

echo "PASS: MPI CPU-affinity verification"

# ==========================================
# 6. Benchmark function
# ==========================================

run_search() {

    local METHOD="$1"
    local THREADS="$2"
    local NP="$3"
    local REP="$4"
    local NQUERIES="$5"
    local VERIFY="$6"

    local SHARDS OWNER PLACEMENT

    if [[ "$METHOD" == "baseline" ]]; then
        SHARDS="$BASE_SHARDS"
        OWNER="$BASE_OWNER"
        PLACEMENT="size_balanced"
    else
        SHARDS="$CA_SHARDS"
        OWNER="$CA_OWNER"
        PLACEMENT="communication_aware"
    fi

    local RUN_ID="${METHOD}_w8_t${THREADS}_np${NP}_r${REP}_${SLURM_JOB_ID}"

    if [[ "$VERIFY" -eq 1 ]]; then
        RUN_ID="verify_${RUN_ID}"
    fi

    local OUTPUT_FILE="$OUTDIR/${RUN_ID}.csv"

    export OMP_NUM_THREADS="$THREADS"

    echo ""
    echo "=========================================="
    echo "Running: $RUN_ID"
    echo "Start: $(date -Is)"
    echo "=========================================="

    local RC=0

    timeout --signal=TERM --kill-after=30s 300s \
      mpirun -np "$WORKERS" \
      --map-by ppr:1:node \
      --bind-to none \
      ./build/distributed_search \
      --index "$INDEX" \
      --shards "$SHARDS" \
      --ownership "$OWNER" \
      --queries "$QUERIES" \
      --query-format u8bin \
      --manifest "$MANIFEST" \
      --split validation \
      --count "$NQUERIES" \
      --nprobe "$NP" \
      --k "$TOPK" \
      --threads "$THREADS" \
      --verify "$VERIFY" \
      --placement "$PLACEMENT" \
      --run-id "$RUN_ID" \
      --output "$OUTPUT_FILE" || RC=$?

    echo "Exit code: $RC"
    echo "End: $(date -Is)"

    if [[ "$RC" -ne 0 ]]; then
        echo "ERROR: Benchmark failed: $RUN_ID"
        exit "$RC"
    fi

    if [[ ! -s "$OUTPUT_FILE" ]]; then
        echo "ERROR: Missing or empty CSV: $OUTPUT_FILE"
        exit 1
    fi

    echo "PASS: $RUN_ID"
}

# ==========================================
# 7. Correctness verification
# ==========================================

echo ""
echo "=========================================="
echo "Hybrid Correctness Verification"
echo "=========================================="

for THREADS in "${THREAD_COUNTS[@]}"; do
    for METHOD in baseline ca; do

        run_search \
          "$METHOD" \
          "$THREADS" \
          128 \
          0 \
          100 \
          1

    done
done

echo "PASS: All correctness checks"

# ==========================================
# 8. Full performance sweep
# ==========================================

echo ""
echo "=========================================="
echo "Starting Full Performance Sweep"
echo "=========================================="

for THREADS in "${THREAD_COUNTS[@]}"; do

    for NP in "${NPROBES[@]}"; do

        echo ""
        echo "------------------------------------------"
        echo "Threads/rank: $THREADS"
        echo "nprobe: $NP"
        echo "------------------------------------------"

        for ((REP=1; REP<=REPS; REP++)); do

            if (( REP % 2 == 1 )); then
                METHODS=(baseline ca)
            else
                METHODS=(ca baseline)
            fi

            for METHOD in "${METHODS[@]}"; do

                run_search \
                  "$METHOD" \
                  "$THREADS" \
                  "$NP" \
                  "$REP" \
                  "$COUNT" \
                  0

            done
        done
    done
done

echo ""
echo "=========================================="
echo "All BigANN-100M Hybrid Benchmarks Completed"
echo "=========================================="
