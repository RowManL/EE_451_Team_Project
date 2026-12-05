#!/bin/bash
#SBATCH --job-name=ivfpq_100m
#SBATCH --partition=main
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/100m_benchmark_%j.out
#SBATCH --error=logs/100m_benchmark_%j.err

set -euo pipefail

# --------------------------------------------------
# Project and environment
# --------------------------------------------------

PROJECT_ROOT="/project2/prasanna_933/nnoman/ivfpq-project"
cd "$PROJECT_ROOT"

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

DATASET="bigann100m"

WORKERS="${SLURM_NTASKS}"
NODES="${SLURM_JOB_NUM_NODES}"

QUERIES=2000
TOPK=100
REPETITIONS=5

NPROBES=(128 256)

# Threads per rank
if [[ "$WORKERS" -eq 4 ]]; then
    THREAD_CONFIGS=(1 2 4)
elif [[ "$WORKERS" -eq 8 ]]; then
    THREAD_CONFIGS=(1 2)
else
    echo "ERROR: Supported worker counts are 4 and 8."
    exit 1
fi

INDEX="artifacts/$DATASET/global_ivfpq.faiss"
QUERY_FILE="data/$DATASET/query.public.10K.u8bin"
MANIFEST="data/$DATASET/preparation.json"

OUTPUT_DIR="results/$DATASET/carc/w${WORKERS}"
mkdir -p "$OUTPUT_DIR"

# --------------------------------------------------
# Ownership and shard configuration
# --------------------------------------------------

BASELINE_OWN="artifacts/$DATASET/ownership_${WORKERS}.csv"
BASELINE_SHARDS="artifacts/$DATASET/shards_${WORKERS}"

if [[ "$WORKERS" -eq 4 ]]; then
    CA_OWN="artifacts/$DATASET/ownership_ca_np256_a05.csv"
    CA_SHARDS="artifacts/$DATASET/shards_ca256"
else
    CA_OWN="artifacts/$DATASET/ownership_ca8_np256_p5.csv"
    CA_SHARDS="artifacts/$DATASET/shards_ca8_p5"
fi

# --------------------------------------------------
# Validate input files
# --------------------------------------------------

echo "=========================================="
echo "BigANN-100M Multi-Node Benchmark"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $NODES"
echo "MPI ranks: $WORKERS"
echo "Queries: $QUERIES"
echo "Top-k: $TOPK"
echo "Repetitions: $REPETITIONS"
echo "=========================================="

if [[ "$WORKERS" -ne "$NODES" ]]; then
    echo "ERROR: Expected one MPI rank per node."
    exit 1
fi

for FILE in \
    "$INDEX" \
    "$QUERY_FILE" \
    "$MANIFEST" \
    "$BASELINE_OWN" \
    "$CA_OWN"; do
    if [[ ! -s "$FILE" ]]; then
        echo "ERROR: Missing or empty file: $FILE"
        exit 1
    fi
done

for SHARD_DIR in "$BASELINE_SHARDS" "$CA_SHARDS"; do
    for ((RANK=0; RANK<WORKERS; RANK++)); do
        FILE="$SHARD_DIR/shard_${RANK}.faiss"

        if [[ ! -s "$FILE" ]]; then
            echo "ERROR: Missing shard: $FILE"
            exit 1
        fi
    done
done

if [[ ! -x ./build/distributed_search ]]; then
    echo "ERROR: Missing distributed_search executable"
    exit 1
fi

# --------------------------------------------------
# Verify allocated nodes
# --------------------------------------------------

echo ""
echo "Allocated compute nodes:"
srun --ntasks="$WORKERS" --ntasks-per-node=1 hostname

# --------------------------------------------------
# Benchmark
# --------------------------------------------------

for NP in "${NPROBES[@]}"; do
    for T in "${THREAD_CONFIGS[@]}"; do
        for ((REP=1; REP<=REPETITIONS; REP++)); do

            # Alternate placement order
            if (( REP % 2 == 1 )); then
                POLICIES=(baseline ca)
            else
                POLICIES=(ca baseline)
            fi

            for POLICY in "${POLICIES[@]}"; do

                if [[ "$POLICY" == "baseline" ]]; then
                    OWN="$BASELINE_OWN"
                    SHARDS="$BASELINE_SHARDS"
                else
                    OWN="$CA_OWN"
                    SHARDS="$CA_SHARDS"
                fi

                RUN_ID="${POLICY}_w${WORKERS}_t${T}_np${NP}_r${REP}_${SLURM_JOB_ID}"
                OUTPUT_FILE="$OUTPUT_DIR/${RUN_ID}.csv"

                echo ""
                echo "=========================================="
                echo "Running: $RUN_ID"
                echo "Start: $(date)"
                echo "=========================================="

                export OMP_NUM_THREADS="$T"

                timeout --signal=TERM --kill-after=30s 300s \
                    mpirun -np "$WORKERS" \
                        --map-by ppr:1:node \
                        --bind-to none \
                        ./build/distributed_search \
                        --index "$INDEX" \
                        --shards "$SHARDS" \
                        --ownership "$OWN" \
                        --queries "$QUERY_FILE" \
                        --query-format u8bin \
                        --manifest "$MANIFEST" \
                        --split validation \
                        --count "$QUERIES" \
                        --nprobe "$NP" \
                        --k "$TOPK" \
                        --threads "$T" \
                        --verify 0 \
                        --run-id "$RUN_ID" \
                        --output "$OUTPUT_FILE"

                echo "Finished: $RUN_ID"
                echo "End: $(date)"

            done
        done
    done
done

echo ""
echo "=========================================="
echo "All BigANN-100M benchmarks completed"
echo "=========================================="
