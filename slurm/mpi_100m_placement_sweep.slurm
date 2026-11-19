#!/bin/bash
#SBATCH --job-name=ivfpq_100m_sweep
#SBATCH --partition=main
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/100m_sweep_%j.out
#SBATCH --error=logs/100m_sweep_%j.err

set -euo pipefail

# ==========================================
# Project and environment
# ==========================================

PROJECT_ROOT="/project2/prasanna_933/nnoman/ivfpq-project"
cd "$PROJECT_ROOT"

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1

# Avoid the previous OpenMPI PE=2 binding error.
unset OMP_PROC_BIND
unset OMP_PLACES

# ==========================================
# Experiment configuration
# ==========================================

WORKERS=8
THREADS=1
COUNT=2000
TOPK=100
REPS=1

NPROBES=(64 128 256 512)

INDEX="artifacts/bigann100m/global_ivfpq.faiss"
QUERIES="data/bigann100m/query.public.10K.u8bin"
MANIFEST="data/bigann100m/preparation.json"

BASE_SHARDS="artifacts/bigann100m/shards_8"
BASE_OWNER="artifacts/bigann100m/ownership_8.csv"

CA_SHARDS="artifacts/bigann100m/shards_ca8_p5"
CA_OWNER="artifacts/bigann100m/ownership_ca8_np256_p5.csv"

OUTDIR="results/bigann100m/carc/nprobe_sweep"
mkdir -p "$OUTDIR"

# ==========================================
# Job information
# ==========================================

echo "=========================================="
echo "BigANN-100M Placement Comparison"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "MPI ranks: $SLURM_NTASKS"
echo "Threads/rank: $THREADS"
echo "Queries: $COUNT"
echo "Top-k: $TOPK"
echo "Repetitions: $REPS"
echo "nprobe: ${NPROBES[*]}"
echo "Placements: baseline, communication-aware"
echo "=========================================="

# ==========================================
# Validate allocation
# ==========================================

if [[ "$SLURM_JOB_NUM_NODES" -ne "$WORKERS" ||
      "$SLURM_NTASKS" -ne "$WORKERS" ]]; then
    echo "ERROR: Expected 8 nodes and 8 MPI ranks"
    exit 1
fi

echo ""
echo "Allocated compute nodes:"
srun --ntasks="$WORKERS" \
     --ntasks-per-node=1 \
     hostname

# ==========================================
# Validate required files
# ==========================================

echo ""
echo "Checking required files..."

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

if [[ ! -x ./build/distributed_search ]]; then
    echo "ERROR: Missing executable: build/distributed_search"
    exit 1
fi

for DIR in "$BASE_SHARDS" "$CA_SHARDS"; do

    for ((RANK=0; RANK<WORKERS; RANK++)); do

        FILE="$DIR/shard_${RANK}.faiss"

        if [[ ! -s "$FILE" ]]; then
            echo "ERROR: Missing or empty shard: $FILE"
            exit 1
        fi

    done
done

echo "PASS: All required files found."

# ==========================================
# Verify MPI startup
# ==========================================

echo ""
echo "Checking MPI startup..."

timeout --signal=TERM --kill-after=15s 90s \
    mpirun -np "$WORKERS" \
    --map-by ppr:1:node \
    --bind-to none \
    hostname

echo "PASS: MPI startup"

# ==========================================
# Run placement comparison
# ==========================================

for NP in "${NPROBES[@]}"; do

    echo ""
    echo "=========================================="
    echo "nprobe=$NP"
    echo "=========================================="

    for ((REP=1; REP<=REPS; REP++)); do

        # Alternate execution order to reduce
        # systematic ordering effects.

        if ((REP % 2 == 1)); then
            METHODS=(baseline ca)
        else
            METHODS=(ca baseline)
        fi

        for METHOD in "${METHODS[@]}"; do

            if [[ "$METHOD" == "baseline" ]]; then

                SHARDS="$BASE_SHARDS"
                OWNER="$BASE_OWNER"
                PLACEMENT="size_balanced"

            else

                SHARDS="$CA_SHARDS"
                OWNER="$CA_OWNER"
                PLACEMENT="communication_aware"

            fi

            RUN_ID="${METHOD}_w8_t1_np${NP}_r${REP}_${SLURM_JOB_ID}"

            OUTPUT_FILE="$OUTDIR/${RUN_ID}.csv"

            echo ""
            echo "=========================================="
            echo "Running: $RUN_ID"
            echo "Start: $(date)"
            echo "=========================================="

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
                --count "$COUNT" \
                --nprobe "$NP" \
                --k "$TOPK" \
                --threads "$THREADS" \
                --verify 0 \
                --placement "$PLACEMENT" \
                --run-id "$RUN_ID" \
                --output "$OUTPUT_FILE"

            echo "Finished: $RUN_ID"
            echo "End: $(date)"
            echo "Results: $OUTPUT_FILE"

        done
    done
done

echo ""
echo "=========================================="
echo "All BigANN-100M placement benchmarks completed"
echo "=========================================="