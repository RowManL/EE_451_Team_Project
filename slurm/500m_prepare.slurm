#!/bin/bash
#SBATCH --job-name=ivfpq_500m_prep
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/500m_prepare_%j.out
#SBATCH --error=logs/500m_prepare_%j.err

set -euo pipefail

PROJECT_ROOT="/project2/prasanna_933/nnoman/ivfpq-project"
cd "$PROJECT_ROOT"

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
export OMP_MAX_ACTIVE_LEVELS=1
export PYTHONUNBUFFERED=1

PYTHON="$PROJECT_ROOT/.venv/bin/python"

DATASET=bigann500m
WORKERS=8
SEED=451

NPROBES=(64 128 256 512)
ALPHAS=(0.10 0.25 0.35 0.50)

DATA="data/$DATASET"
ART="artifacts/$DATASET"
TRACES="traces/$DATASET"

DATABASE="$DATA/base.500M.u8bin"
QUERIES="$DATA/query.public.10K.u8bin"
MANIFEST="$DATA/preparation.json"

INDEX="$ART/global_ivfpq.faiss"
METADATA="$ART/list_metadata.csv"
BASE_OWNER="$ART/ownership_8.csv"
BASE_SHARDS="$ART/shards_8"

mkdir -p "$ART" "$TRACES"

log() {
    echo
    echo "=========================================="
    echo "$1"
    echo "Time: $(date -Is)"
    echo "=========================================="
}

require_file() {
    if [[ ! -s "$1" ]]; then
        echo "ERROR: Missing or empty file: $1"
        exit 1
    fi
}

check_shards() {
    local dir="$1"
    local rank

    for ((rank=0; rank<WORKERS;rank++)); do
        [[ -s "$dir/shard_${rank}.faiss" ]] || return 1
    done
}

# ==========================================
# 1. Input verification
# ==========================================

log "BigANN-500M Preparation"

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "CPUs: $SLURM_CPUS_PER_TASK"

require_file "$DATABASE"
require_file "$QUERIES"
require_file "$MANIFEST"

for exe in build_index create_ownership create_shards profile_queries; do
    [[ -x "./build/$exe" ]] || {
        echo "ERROR: Missing executable build/$exe"
        exit 1
    }
done

require_file scripts/optimize_placement.py
[[ -x "$PYTHON" ]] || exit 1

# Validate dataset and query splits.
"$PYTHON" - <<'PY'
import json
import os
import struct

base = "data/bigann500m/base.500M.u8bin"
manifest = "data/bigann500m/preparation.json"

with open(base, "rb") as f:
    n, d = struct.unpack("<II", f.read(8))

assert n == 500000000, n
assert d == 128, d
assert os.path.getsize(base) == 8 + n * d

with open(manifest) as f:
    m = json.load(f)

splits = m["query_splits"]

assert len(splits["profiling"]) >= 1600
assert len(splits["validation"]) >= 2000
assert len(splits["evaluation"]) >= 2000

print("PASS: Dataset and query manifest")
for name, ids in splits.items():
    print(name, len(ids))
PY

# ==========================================
# 2. Global IVF-PQ index
# ==========================================

log "Stage 1: Building Global IVF-PQ Index"

if [[ ! -s "$INDEX" ]]; then

    ./build/build_index \
      --database "$DATABASE" \
      --output "$ART" \
      --count 500000000 \
      --train-count 10000000 \
      --nlist 32768 \
      --pq-m 16 \
      --pq-bits 8 \
      --batch-size 50000 \
      --threads 16 \
      --seed "$SEED"

else
    echo "Existing index found; skipping construction."
fi

require_file "$INDEX"
require_file "$METADATA"

ls -lh "$INDEX"

# ==========================================
# 3. Size-balanced ownership
# ==========================================

log "Stage 2: Size-Balanced Placement"

if [[ ! -s "$BASE_OWNER" ]]; then

    ./build/create_ownership \
      --index "$INDEX" \
      --workers "$WORKERS" \
      --output "$BASE_OWNER"
fi

require_file "$BASE_OWNER"

# ==========================================
# 4. Query profiling
# ==========================================

log "Stage 3: Query Profiling"

for NP in "${NPROBES[@]}"; do

    TRACE="$TRACES/np${NP}.csv"

    if [[ ! -s "$TRACE" ]]; then

        ./build/profile_queries \
          --index "$INDEX" \
          --queries "$QUERIES" \
          --query-format u8bin \
          --manifest "$MANIFEST" \
          --split profiling \
          --count 1600 \
          --nprobe "$NP" \
          --metadata "$METADATA" \
          --output "$TRACE"
    fi

    require_file "$TRACE"
    echo "PASS: nprobe=$NP"
done

# ==========================================
# 5. Communication-aware optimization
# ==========================================

log "Stage 4: Communication-Aware Optimization"

for NP in "${NPROBES[@]}"; do

    for ALPHA in "${ALPHAS[@]}"; do

        OWNER="$ART/ownership_ca8_np${NP}_a${ALPHA}.csv"
        REPORT="$ART/ownership_ca8_np${NP}_a${ALPHA}.json"

        if [[ ! -s "$OWNER" || ! -s "$REPORT" ]]; then

            echo "Optimizing nprobe=$NP alpha=$ALPHA"

            "$PYTHON" scripts/optimize_placement.py \
              --traces "$TRACES/np${NP}.csv" \
              --metadata "$METADATA" \
              --ownership "$BASE_OWNER" \
              --manifest "$MANIFEST" \
              --workers "$WORKERS" \
              --alpha "$ALPHA" \
              --tolerance 0.05 \
              --passes 100 \
              --swap-candidates 4 \
              --seed "$SEED" \
              --output "$OWNER" \
              --report "$REPORT"
        fi

        require_file "$OWNER"
        require_file "$REPORT"

        echo "PASS: nprobe=$NP alpha=$ALPHA"
    done
done

# ==========================================
# 6. Baseline physical shards
# ==========================================

log "Stage 5: Baseline Physical Shards"

if ! check_shards "$BASE_SHARDS"; then

    rm -rf "$BASE_SHARDS"

    export OMP_NUM_THREADS=1

    ./build/create_shards \
      --index "$INDEX" \
      --ownership "$BASE_OWNER" \
      --workers "$WORKERS" \
      --output "$BASE_SHARDS"
fi

check_shards "$BASE_SHARDS" || {
    echo "ERROR: Baseline shards incomplete"
    exit 1
}

# ==========================================
# 7. Completion
# ==========================================

log "BigANN-500M Preparation Completed"

echo "Index: $INDEX"
echo "Baseline ownership: $BASE_OWNER"
echo "Baseline shards: $BASE_SHARDS"
echo "Profiling traces: $TRACES"

echo "CA ownership maps:"
find "$ART" -maxdepth 1 \
  -name "ownership_ca8_np*_a*.csv" \
  -type f | sort

echo "PASS: Preparation completed"
