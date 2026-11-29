#!/bin/bash
#SBATCH --job-name=ivfpq_200m_prep
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=logs/200m_prepare_%j.out
#SBATCH --error=logs/200m_prepare_%j.err

set -euo pipefail

cd /project2/prasanna_933/nnoman/ivfpq-project

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
export PYTHONUNBUFFERED=1

PYTHON="$PWD/.venv/bin/python"

DATASET=bigann200m
WORKERS=8

DATA="data/$DATASET"
ART="artifacts/$DATASET"
TRACES="traces/$DATASET"

INDEX="$ART/global_ivfpq.faiss"
META="$ART/list_metadata.csv"
BASE_OWNER="$ART/ownership_8.csv"

NPROBES=(64 128 256 512)
ALPHAS=(0.10 0.25 0.35 0.50)

mkdir -p "$ART" "$TRACES"

log() {
    echo
    echo "=========================================="
    echo "$1"
    echo "Time: $(date -Is)"
    echo "=========================================="
}

require_file() {
    [[ -s "$1" ]] || {
        echo "ERROR: Missing or empty: $1"
        exit 1
    }
}

log "BigANN-200M Preparation"

require_file "$DATA/base.200M.u8bin"
require_file "$DATA/query.public.10K.u8bin"
require_file "$DATA/preparation.json"

for EXE in build_index create_ownership \
           create_shards profile_queries; do
    [[ -x "./build/$EXE" ]] || exit 1
done

require_file scripts/optimize_placement.py

# ==========================================
# 1. Global index
# ==========================================

log "Building global IVF-PQ index"

if [[ ! -s "$INDEX" ]]; then

    ./build/build_index \
      --database "$DATA/base.200M.u8bin" \
      --output "$ART" \
      --count 200000000 \
      --train-count 1000000 \
      --nlist 16384 \
      --pq-m 16 \
      --pq-bits 8 \
      --batch-size 50000 \
      --threads 8 \
      --seed 451

fi

require_file "$INDEX"
require_file "$META"

# ==========================================
# 2. Baseline ownership
# ==========================================

log "Generating size-balanced placement"

if [[ ! -s "$BASE_OWNER" ]]; then

    ./build/create_ownership \
      --index "$INDEX" \
      --workers "$WORKERS" \
      --output "$BASE_OWNER"

fi

require_file "$BASE_OWNER"

# ==========================================
# 3. Query profiling
# ==========================================

log "Profiling IVF-list access"

for NP in "${NPROBES[@]}"; do

    TRACE="$TRACES/np${NP}.csv"

    if [[ ! -s "$TRACE" ]]; then

        ./build/profile_queries \
          --index "$INDEX" \
          --queries "$DATA/query.public.10K.u8bin" \
          --query-format u8bin \
          --manifest "$DATA/preparation.json" \
          --split profiling \
          --count 1600 \
          --nprobe "$NP" \
          --metadata "$META" \
          --output "$TRACE"

    fi

    require_file "$TRACE"

done

# ==========================================
# 4. CA optimization
# ==========================================

log "Communication-aware optimization"

for NP in "${NPROBES[@]}"; do

    for ALPHA in "${ALPHAS[@]}"; do

        OWNER="$ART/ownership_ca8_np${NP}_a${ALPHA}.csv"
        REPORT="$ART/ownership_ca8_np${NP}_a${ALPHA}.json"

        if [[ ! -s "$OWNER" || ! -s "$REPORT" ]]; then

            "$PYTHON" scripts/optimize_placement.py \
              --traces "$TRACES/np${NP}.csv" \
              --metadata "$META" \
              --ownership "$BASE_OWNER" \
              --manifest "$DATA/preparation.json" \
              --workers "$WORKERS" \
              --alpha "$ALPHA" \
              --tolerance 0.05 \
              --passes 100 \
              --swap-candidates 4 \
              --seed 451 \
              --output "$OWNER" \
              --report "$REPORT"

        fi

        require_file "$OWNER"
        require_file "$REPORT"

    done
done

# ==========================================
# 5. Baseline shards
# ==========================================

log "Generating baseline shards"

BASE_SHARDS="$ART/shards_8"

complete=1

for ((R=0; R<WORKERS; R++)); do
    [[ -s "$BASE_SHARDS/shard_${R}.faiss" ]] \
        || complete=0
done

if [[ "$complete" -eq 0 ]]; then

    rm -rf "$BASE_SHARDS"

    ./build/create_shards \
      --index "$INDEX" \
      --ownership "$BASE_OWNER" \
      --workers "$WORKERS" \
      --output "$BASE_SHARDS"

fi

for ((R=0; R<WORKERS; R++)); do
    require_file "$BASE_SHARDS/shard_${R}.faiss"
done

log "Preparation completed successfully"
