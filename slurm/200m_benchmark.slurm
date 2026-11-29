#!/bin/bash
#SBATCH --job-name=ivfpq_200m_bench
#SBATCH --partition=main
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=logs/200m_benchmark_%j.out
#SBATCH --error=logs/200m_benchmark_%j.err

set -euo pipefail

cd /project2/prasanna_933/nnoman/ivfpq-project

module purge
module load gcc/13.3.0
module load openmpi/5.0.5
module load openblas/0.3.28

export OMP_DYNAMIC=FALSE
export OMP_MAX_ACTIVE_LEVELS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

unset OMP_PROC_BIND
unset OMP_PLACES

PYTHON="$PWD/.venv/bin/python"

WORKERS=8
TOPK=100
COUNT=2000
REPS=5

NPROBES=(64 128 256 512)
THREADS=(1 2 4)
ALPHAS=(0.10 0.25 0.35 0.50)

ART="artifacts/bigann200m"
DATA="data/bigann200m"
OUTDIR="results/bigann200m/carc"

INDEX="$ART/global_ivfpq.faiss"
BASE_OWNER="$ART/ownership_8.csv"
BASE_SHARDS="$ART/shards_8"

QUERIES="$DATA/query.public.10K.u8bin"
MANIFEST="$DATA/preparation.json"

mkdir -p "$OUTDIR/validation"
mkdir -p "$OUTDIR/evaluation"

log() {
    echo
    echo "=========================================="
    echo "$1"
    echo "Time: $(date -Is)"
    echo "=========================================="
}

require_file() {
    [[ -s "$1" ]] || {
        echo "ERROR: Missing file: $1"
        exit 1
    }
}

check_shards() {
    local DIR="$1"

    for ((R=0; R<WORKERS; R++)); do
        require_file "$DIR/shard_${R}.faiss"
    done
}

# ==========================================
# 1. Verify environment
# ==========================================

log "BigANN-200M Distributed Benchmark"

echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Ranks: $SLURM_NTASKS"
echo "CPUs/task: $SLURM_CPUS_PER_TASK"

[[ "$SLURM_JOB_NUM_NODES" -eq 8 ]]
[[ "$SLURM_NTASKS" -eq 8 ]]

require_file "$INDEX"
require_file "$BASE_OWNER"
require_file "$QUERIES"
require_file "$MANIFEST"
check_shards "$BASE_SHARDS"

scontrol show hostnames "$SLURM_JOB_NODELIST"

timeout --signal=TERM --kill-after=15s 120s \
  mpirun -np 8 \
  --map-by ppr:1:node \
  --bind-to none \
  python3 -c '
import os, socket, sys
cpus = sorted(os.sched_getaffinity(0))
print(socket.gethostname(), cpus, flush=True)
if len(cpus) < 4:
    sys.exit(1)
'

# ==========================================
# 2. Search function
# ==========================================

run_search() {

    local METHOD="$1"
    local OWNER="$2"
    local SHARDS="$3"
    local NP="$4"
    local T="$5"
    local REP="$6"
    local SPLIT="$7"
    local NQUERIES="$8"
    local VERIFY="$9"
    local LABEL="${10}"

    local PLACEMENT

    if [[ "$METHOD" == baseline ]]; then
        PLACEMENT=size_balanced
    else
        PLACEMENT=communication_aware
    fi

    local RUN_ID="${LABEL}_${METHOD}_w8_t${T}_np${NP}_r${REP}_${SLURM_JOB_ID}"
    local OUTPUT="$OUTDIR/$SPLIT/${RUN_ID}.csv"

    export OMP_NUM_THREADS="$T"

    log "Running $RUN_ID"

    local RC=0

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
      --split "$SPLIT" \
      --count "$NQUERIES" \
      --nprobe "$NP" \
      --k "$TOPK" \
      --threads "$T" \
      --verify "$VERIFY" \
      --placement "$PLACEMENT" \
      --run-id "$RUN_ID" \
      --output "$OUTPUT" || RC=$?

    [[ "$RC" -eq 0 ]] || {
        echo "ERROR: Search failed: $RUN_ID"
        exit "$RC"
    }

    require_file "$OUTPUT"

    echo "PASS: $RUN_ID"
}

# ==========================================
# 3. Validate alpha candidates
# ==========================================

log "Validation-based alpha selection"

SELECTED="$OUTDIR/selected_alpha.csv"

echo "nprobe,alpha,validation_qps" > "$SELECTED"

for NP in "${NPROBES[@]}"; do

    BEST_ALPHA=""
    BEST_QPS=-1

    for ALPHA in "${ALPHAS[@]}"; do

        OWNER="$ART/ownership_ca8_np${NP}_a${ALPHA}.csv"
        SHARDS="$ART/shards_ca8_np${NP}_a${ALPHA}"

        require_file "$OWNER"

        complete=1

        for ((R=0; R<WORKERS; R++)); do
            [[ -s "$SHARDS/shard_${R}.faiss" ]] \
                || complete=0
        done

        if [[ "$complete" -eq 0 ]]; then

            rm -rf "$SHARDS"

            OMP_NUM_THREADS=1 \
              ./build/create_shards \
              --index "$INDEX" \
              --ownership "$OWNER" \
              --workers "$WORKERS" \
              --output "$SHARDS"

        fi

        check_shards "$SHARDS"

        run_search \
          ca "$OWNER" "$SHARDS" \
          "$NP" 1 0 validation 100 1 \
          "verify_a${ALPHA}"

        run_search \
          ca "$OWNER" "$SHARDS" \
          "$NP" 1 1 validation 2000 0 \
          "select_a${ALPHA}"

        CSV="$OUTDIR/validation/select_a${ALPHA}_ca_w8_t1_np${NP}_r1_${SLURM_JOB_ID}.csv"

        # Derive throughput from measured per-query
        # elapsed_seconds values in the raw CSV.
        QPS=$("$PYTHON" - "$CSV" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit("Empty validation CSV")

if "elapsed_seconds" not in rows[0]:
    raise SystemExit(
        "Missing elapsed_seconds column; "
        "verify the benchmark CSV schema"
    )

elapsed = sum(float(r["elapsed_seconds"]) for r in rows)
if elapsed <= 0:
    raise SystemExit("Invalid elapsed time")

print(len(rows) / elapsed)
PY
)

        echo "alpha=$ALPHA nprobe=$NP QPS=$QPS"

        if "$PYTHON" - "$QPS" "$BEST_QPS" <<'PY'
import sys
sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)
PY
        then
            BEST_QPS="$QPS"
            BEST_ALPHA="$ALPHA"
        fi

    done

    [[ -n "$BEST_ALPHA" ]] || exit 1

    echo "$NP,$BEST_ALPHA,$BEST_QPS" >> "$SELECTED"

    echo "Selected nprobe=$NP alpha=$BEST_ALPHA"

done

# ==========================================
# 4. Final correctness checks
# ==========================================

log "Final correctness verification"

for NP in "${NPROBES[@]}"; do

    ALPHA=$(awk -F, -v np="$NP" \
      '$1 == np {print $2}' "$SELECTED")

    OWNER="$ART/ownership_ca8_np${NP}_a${ALPHA}.csv"
    SHARDS="$ART/shards_ca8_np${NP}_a${ALPHA}"

    for T in "${THREADS[@]}"; do

        run_search \
          baseline "$BASE_OWNER" "$BASE_SHARDS" \
          "$NP" "$T" 0 validation 100 1 \
          verify

        run_search \
          ca "$OWNER" "$SHARDS" \
          "$NP" "$T" 0 validation 100 1 \
          verify

    done
done

# ==========================================
# 5. Final held-out evaluation
# ==========================================

log "Final evaluation sweep"

for T in "${THREADS[@]}"; do

    for NP in "${NPROBES[@]}"; do

        ALPHA=$(awk -F, -v np="$NP" \
          '$1 == np {print $2}' "$SELECTED")

        CA_OWNER="$ART/ownership_ca8_np${NP}_a${ALPHA}.csv"
        CA_SHARDS="$ART/shards_ca8_np${NP}_a${ALPHA}"

        for ((REP=1; REP<=REPS; REP++)); do

            if ((REP % 2 == 1)); then
                METHODS=(baseline ca)
            else
                METHODS=(ca baseline)
            fi

            for METHOD in "${METHODS[@]}"; do

                if [[ "$METHOD" == baseline ]]; then
                    OWNER="$BASE_OWNER"
                    SHARDS="$BASE_SHARDS"
                else
                    OWNER="$CA_OWNER"
                    SHARDS="$CA_SHARDS"
                fi

                run_search \
                  "$METHOD" "$OWNER" "$SHARDS" \
                  "$NP" "$T" "$REP" \
                  evaluation "$COUNT" 0 \
                  final

            done
        done
    done
done

log "BigANN-200M Benchmark Completed"

echo "Selected alpha values:"
cat "$SELECTED"

echo "Final evaluation CSV count:"
find "$OUTDIR/evaluation" -name "final_*.csv" \
  -type f | wc -l

echo "PASS: BigANN-200M experiment"
