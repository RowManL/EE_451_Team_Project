#!/bin/bash
#SBATCH --job-name=ivfpq_hybrid_diag
#SBATCH --partition=main
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/hybrid_diag_%j.out
#SBATCH --error=logs/hybrid_diag_%j.err

set -euo pipefail

# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT="/project2/prasanna_933/nnoman/ivfpq-project"
cd "$PROJECT_ROOT"

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

# --------------------------------------------------
# OpenMP configuration
# --------------------------------------------------

export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1

# Avoid imposing additional OpenMP binding until
# CPU topology and Slurm affinity are verified.
unset OMP_PROC_BIND
unset OMP_PLACES

# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

DATASET="bigann100m"
WORKERS=8
QUERIES=200
TOPK=100
REPETITIONS=3

THREAD_CONFIGS=(1 2)
NPROBES=(128 256)

INDEX="artifacts/$DATASET/global_ivfpq.faiss"
SHARDS="artifacts/$DATASET/shards_8"
OWNERSHIP="artifacts/$DATASET/ownership_8.csv"
QUERY_FILE="data/$DATASET/query.public.10K.u8bin"
MANIFEST="data/$DATASET/preparation.json"

OUTPUT_DIR="results/$DATASET/carc/diagnostic"
mkdir -p "$OUTPUT_DIR"

# --------------------------------------------------
# Validate files
# --------------------------------------------------

for FILE in \
    "$INDEX" \
    "$OWNERSHIP" \
    "$QUERY_FILE" \
    "$MANIFEST"; do

    if [[ ! -s "$FILE" ]]; then
        echo "ERROR: Missing or empty file: $FILE"
        exit 1
    fi
done

for ((RANK=0; RANK<WORKERS; RANK++)); do
    FILE="$SHARDS/shard_${RANK}.faiss"

    if [[ ! -s "$FILE" ]]; then
        echo "ERROR: Missing or empty shard: $FILE"
        exit 1
    fi
done

if [[ ! -x ./build/distributed_search ]]; then
    echo "ERROR: distributed_search executable missing"
    exit 1
fi

# --------------------------------------------------
# Job information
# --------------------------------------------------

echo "=========================================="
echo "BigANN-100M Hybrid MPI + OpenMP Diagnostic"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "MPI ranks: $SLURM_NTASKS"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "Queries: $QUERIES"
echo "Repetitions: $REPETITIONS"
echo "=========================================="

# --------------------------------------------------
# Inspect CPU allocation
# --------------------------------------------------

echo ""
echo "CPU allocation and affinity:"

srun --ntasks="$WORKERS" \
     --ntasks-per-node=1 \
     bash -c '
       echo "--------------------------------"
       echo "NODE: $(hostname)"
       echo "Available CPUs: $(nproc)"
       echo "Affinity: $(grep Cpus_allowed_list /proc/self/status)"
       lscpu | grep "Model name"
     '

# --------------------------------------------------
# MPI startup test
# --------------------------------------------------

echo ""
echo "Testing MPI startup..."

timeout --signal=TERM --kill-after=15s 60s \
    mpirun -np "$WORKERS" \
    --map-by ppr:1:node \
    --bind-to none \
    hostname

echo "PASS: MPI startup test"

# --------------------------------------------------
# Hybrid diagnostic benchmarks
# --------------------------------------------------

for THREADS in "${THREAD_CONFIGS[@]}"; do

    export OMP_NUM_THREADS="$THREADS"

    for NP in "${NPROBES[@]}"; do

        for ((REP=1; REP<=REPETITIONS; REP++)); do

            RUN_ID="diag_w8_t${THREADS}_np${NP}_r${REP}_${SLURM_JOB_ID}"

            OUTPUT_FILE="$OUTPUT_DIR/${RUN_ID}.csv"

            echo ""
            echo "=========================================="
            echo "Running: $RUN_ID"
            echo "Start: $(date)"
            echo "=========================================="

            timeout --signal=TERM --kill-after=15s 180s \
                mpirun -np "$WORKERS" \
                --map-by ppr:1:node \
                --bind-to none \
                ./build/distributed_search \
                --index "$INDEX" \
                --shards "$SHARDS" \
                --ownership "$OWNERSHIP" \
                --queries "$QUERY_FILE" \
                --query-format u8bin \
                --manifest "$MANIFEST" \
                --split validation \
                --count "$QUERIES" \
                --nprobe "$NP" \
                --k "$TOPK" \
                --threads "$THREADS" \
                --verify 0 \
                --placement size_balanced \
                --run-id "$RUN_ID" \
                --output "$OUTPUT_FILE"

            echo "Finished: $RUN_ID"
            echo "End: $(date)"

        done
    done
done

echo ""
echo "=========================================="
echo "All hybrid diagnostic tests completed"
echo "=========================================="
