#!/bin/bash
#SBATCH --job-name=ivfpq_10m_ca
#SBATCH --partition=main
#SBATCH --nodes=3
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/10m_placement_%j.out
#SBATCH --error=logs/10m_placement_%j.err

set -euo pipefail

cd /project2/prasanna_933/nnoman/ivfpq-project

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1

WORKERS=3
COUNT=2000
TOPK=100
REPS=5

INDEX="artifacts/bigann10m/global_ivfpq.faiss"
QUERIES="data/bigann10m/query.public.10K.u8bin"
MANIFEST="data/bigann10m/preparation.json"

BASE_SHARDS="artifacts/bigann10m/shards_3"
BASE_OWNER="artifacts/bigann10m/ownership_3.csv"

# Update these paths to your actual CA artifacts.
CA_SHARDS="artifacts/bigann10m/shards_ca3"
CA_OWNER="artifacts/bigann10m/ownership_ca3.csv"

OUTDIR="results/bigann10m/carc/placement_sweep"
mkdir -p "$OUTDIR"

echo "=========================================="
echo "BigANN-10M Placement Comparison"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Ranks: $SLURM_NTASKS"
echo "Queries: $COUNT"
echo "Repetitions: $REPS"
echo "nprobe: 64 128 256 512"
echo "=========================================="

# Verify inputs before starting.
for file in \
    "$INDEX" "$QUERIES" "$MANIFEST" \
    "$BASE_OWNER" "$CA_OWNER"; do
    if [[ ! -s "$file" ]]; then
        echo "ERROR: Missing or empty file: $file"
        exit 1
    fi
done

for dir in "$BASE_SHARDS" "$CA_SHARDS"; do
    for ((rank=0; rank<WORKERS; rank++)); do
        file="$dir/shard_${rank}.faiss"
        if [[ ! -s "$file" ]]; then
            echo "ERROR: Missing shard: $file"
            exit 1
        fi
    done
done

if [[ ! -x ./build/distributed_search ]]; then
    echo "ERROR: distributed_search executable missing"
    exit 1
fi

echo "Allocated nodes:"
srun --ntasks=3 --ntasks-per-node=1 hostname

echo "Checking MPI startup..."
timeout 60s mpirun -np 3 \
    --map-by ppr:1:node \
    --bind-to none hostname

echo "Starting benchmarks..."

for NP in 64 128 256 512; do
    for ((REP=1; REP<=REPS; REP++)); do

        # Alternate execution order to reduce ordering bias.
        if (( REP % 2 == 1 )); then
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

            RUN_ID="${METHOD}_w3_t1_np${NP}_r${REP}_${SLURM_JOB_ID}"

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
              --threads 1 \
              --verify 0 \
              --placement "$PLACEMENT" \
              --run-id "$RUN_ID" \
              --output "$OUTDIR/${RUN_ID}.csv"

            echo "Finished: $RUN_ID"
            echo "End: $(date)"

        done
    done
done

echo ""
echo "All BigANN-10M placement benchmarks completed."