#!/bin/bash
#SBATCH --job-name=ivfpq_10m_mpi
#SBATCH --partition=main
#SBATCH --nodes=3
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/mpi_10m_%j.out
#SBATCH --error=logs/mpi_10m_%j.err

set -euo pipefail

# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT="/project2/prasanna_933/nnoman/ivfpq-project"
cd "$PROJECT_ROOT"

# --------------------------------------------------
# Load CARC modules
# --------------------------------------------------

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

# --------------------------------------------------
# MPI and OpenMP configuration
# --------------------------------------------------

export OMP_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

# --------------------------------------------------
# Dataset configuration
# --------------------------------------------------

DATASET="bigann10m"
WORKERS=3
THREADS=1
QUERIES=2000
TOPK=100

INDEX="artifacts/${DATASET}/global_ivfpq.faiss"
SHARDS="artifacts/${DATASET}/shards_${WORKERS}"
OWNERSHIP="artifacts/${DATASET}/ownership_${WORKERS}.csv"
QUERY_FILE="data/${DATASET}/query.public.10K.u8bin"
MANIFEST="data/${DATASET}/preparation.json"

OUTPUT_DIR="results/${DATASET}/carc"
mkdir -p "$OUTPUT_DIR"

# --------------------------------------------------
# Validate required files
# --------------------------------------------------

echo "=========================================="
echo "BigANN-10M Multi-Node MPI Benchmark"
echo "=========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Nodes: ${SLURM_JOB_NUM_NODES}"
echo "MPI ranks: ${SLURM_NTASKS}"
echo "Threads/rank: ${THREADS}"
echo "Queries: ${QUERIES}"
echo "Top-k: ${TOPK}"
echo "nprobe values: 64 128 256 512"
echo "=========================================="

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
    FILE="${SHARDS}/shard_${RANK}.faiss"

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
# Verify allocated physical nodes
# --------------------------------------------------

echo ""
echo "Allocated compute nodes:"
srun --ntasks="$WORKERS" --ntasks-per-node=1 hostname

# --------------------------------------------------
# Run MPI benchmarks
# --------------------------------------------------

for NPROBE in 64 128 256 512; do

    RUN_ID="mpi3_np${NPROBE}_${SLURM_JOB_ID}"
    OUTPUT_FILE="${OUTPUT_DIR}/${RUN_ID}.csv"

    echo ""
    echo "=========================================="
    echo "Running nprobe=${NPROBE}"
    echo "=========================================="

    echo "Start time: $(date)"

    mpirun -np "$WORKERS" ./build/distributed_search \
        --index "$INDEX" \
        --shards "$SHARDS" \
        --ownership "$OWNERSHIP" \
        --queries "$QUERY_FILE" \
        --query-format u8bin \
        --manifest "$MANIFEST" \
        --split validation \
        --count "$QUERIES" \
        --nprobe "$NPROBE" \
        --k "$TOPK" \
        --threads "$THREADS" \
        --verify 0 \
        --run-id "$RUN_ID" \
        --output "$OUTPUT_FILE"

    echo "Finished nprobe=${NPROBE}"
    echo "End time: $(date)"
    echo "Results: $OUTPUT_FILE"

done

echo ""
echo "=========================================="
echo "All BigANN-10M MPI benchmarks completed"
echo "=========================================="
