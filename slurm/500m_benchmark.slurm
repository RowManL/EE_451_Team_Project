#!/bin/bash
#SBATCH --job-name=ivfpq_500m_bench
#SBATCH --partition=main
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/500m_benchmark_%j.out
#SBATCH --error=logs/500m_benchmark_%j.err

set -euo pipefail

PROJECT_ROOT="/project2/prasanna_933/nnoman/ivfpq-project"
cd "$PROJECT_ROOT"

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

PYTHON="$PROJECT_ROOT/.venv/bin/python"

WORKERS=8
COUNT=2000
TOPK=100
REPS=5

THREAD_COUNTS=(1 2 4)
NPROBES=(64 128 256 512)
ALPHAS=(0.10 0.25 0.35 0.50)

ART="artifacts/bigann500m"
DATA="data/bigann500m"

OUTDIR="results/bigann500m/carc"
VALIDATION="$OUTDIR/validation"
EVALUATION="$OUTDIR/evaluation"
RUNLOGS="$OUTDIR/runlogs"

INDEX="$ART/global_ivfpq.faiss"
QUERIES="$DATA/query.public.10K.u8bin"
MANIFEST="$DATA/preparation.json"

BASE_OWNER="$ART/ownership_8.csv"
BASE_SHARDS="$ART/shards_8"

mkdir -p "$VALIDATION" "$EVALUATION" "$RUNLOGS"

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

    for ((rank=0;rank<WORKERS;rank++)); do
        [[ -s "$dir/shard_${rank}.faiss" ]] || return 1
    done
}

# ==========================================
# 1. Verify environment
# ==========================================

log "BigANN-500M Benchmark"

echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NUM_NODES"
echo "Ranks: $SLURM_NTASKS"
echo "CPUs/task: $SLURM_CPUS_PER_TASK"

[[ "$SLURM_JOB_NUM_NODES" -eq 8 ]]
[[ "$SLURM_NTASKS" -eq 8 ]]

require_file "$INDEX"
require_file "$QUERIES"
require_file "$MANIFEST"
require_file "$BASE_OWNER"
check_shards "$BASE_SHARDS"

[[ -x ./build/distributed_search ]]
[[ -x ./build/create_shards ]]
[[ -x "$PYTHON" ]]

echo "Allocated nodes:"
scontrol show hostnames "$SLURM_JOB_NODELIST"

# Verify MPI startup and CPU affinity.
timeout --signal=TERM --kill-after=15s 120s \
  mpirun -np "$WORKERS" \
  --map-by ppr:1:node \
  --bind-to none \
  python3 -c '
import os, socket, sys
cpus = sorted(os.sched_getaffinity(0))
print(socket.gethostname(), cpus, flush=True)
if len(cpus) < 4:
    sys.exit(1)
'

echo "PASS: MPI startup and CPU affinity"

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
    local LOGFILE="$RUNLOGS/${RUN_ID}.log"

    export OMP_NUM_THREADS="$T"

    log "Running: $RUN_ID"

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
      --output "$OUTPUT" 2>&1 | tee "$LOGFILE"

    require_file "$OUTPUT"

    echo "PASS: $RUN_ID"
}

# Extract measured QPS from the PASS line.
extract_qps() {
    "$PYTHON" - "$1" <<'PY'
import re
import sys

text = open(sys.argv[1]).read()

matches = re.findall(
    r"measured query seconds=[0-9.eE+-]+,\s*QPS=([0-9.eE+-]+)",
    text
)

if not matches:
    raise SystemExit("ERROR: Measured QPS not found")

print(float(matches[-1]))
PY
}

# ==========================================
# 3. Validate CA candidates
# ==========================================

log "Stage 1: Alpha Validation"

SELECTED="$OUTDIR/selected_alpha.csv"
CANDIDATES="$OUTDIR/alpha_validation.csv"

echo "nprobe,alpha,validation_qps" > "$CANDIDATES"
echo "nprobe,alpha,validation_qps" > "$SELECTED"

for NP in "${NPROBES[@]}"; do

    BEST_ALPHA=""
    BEST_QPS=-1

    for ALPHA in "${ALPHAS[@]}"; do

        OWNER="$ART/ownership_ca8_np${NP}_a${ALPHA}.csv"
        SHARDS="$ART/shards_ca8_np${NP}_a${ALPHA}"

        require_file "$OWNER"

        # Generate candidate shards if missing.
        if ! check_shards "$SHARDS"; then

            rm -rf "$SHARDS"

            OMP_NUM_THREADS=1 \
              ./build/create_shards \
              --index "$INDEX" \
              --ownership "$OWNER" \
              --workers "$WORKERS" \
              --output "$SHARDS"
        fi

        check_shards "$SHARDS" || {
            echo "ERROR: Incomplete shards: $SHARDS"
            exit 1
        }

        # Verify correctness before timing.
        run_search \
          ca "$OWNER" "$SHARDS" \
          "$NP" 1 0 validation 100 1 \
          "verify_a${ALPHA}"

        # Validation timing.
        run_search \
          ca "$OWNER" "$SHARDS" \
          "$NP" 1 1 validation "$COUNT" 0 \
          "select_a${ALPHA}"

        RUN_ID="select_a${ALPHA}_ca_w8_t1_np${NP}_r1_${SLURM_JOB_ID}"
        LOGFILE="$RUNLOGS/${RUN_ID}.log"

        QPS=$(extract_qps "$LOGFILE")

        echo "$NP,$ALPHA,$QPS" >> "$CANDIDATES"

        echo "nprobe=$NP alpha=$ALPHA QPS=$QPS"

        if "$PYTHON" - "$QPS" "$BEST_QPS" <<'PY'
import sys
sys.exit(
    0 if float(sys.argv[1]) > float(sys.argv[2])
    else 1
)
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
# 4. Final correctness verification
# ==========================================

log "Stage 2: Final Correctness Verification"

for NP in "${NPROBES[@]}"; do

    ALPHA=$(awk -F, -v np="$NP" \
      '$1 == np {print $2}' "$SELECTED")

    CA_OWNER="$ART/ownership_ca8_np${NP}_a${ALPHA}.csv"
    CA_SHARDS="$ART/shards_ca8_np${NP}_a${ALPHA}"

    for T in "${THREAD_COUNTS[@]}"; do

        run_search \
          baseline "$BASE_OWNER" "$BASE_SHARDS" \
          "$NP" "$T" 0 validation 100 1 \
          verify

        run_search \
          ca "$CA_OWNER" "$CA_SHARDS" \
          "$NP" "$T" 0 validation 100 1 \
          verify

    done
done

echo "PASS: Correctness verification"

# ==========================================
# 5. Full held-out evaluation
# ==========================================

log "Stage 3: Complete Evaluation Sweep"

for T in "${THREAD_COUNTS[@]}"; do

    for NP in "${NPROBES[@]}"; do

        ALPHA=$(awk -F, -v np="$NP" \
          '$1 == np {print $2}' "$SELECTED")

        CA_OWNER="$ART/ownership_ca8_np${NP}_a${ALPHA}.csv"
        CA_SHARDS="$ART/shards_ca8_np${NP}_a${ALPHA}"

        for ((REP=1; REP<=REPS; REP++)); do

            # Alternate execution order.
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

# ==========================================
# 6. Completion
# ==========================================

log "BigANN-500M Experiment Completed"

echo "Selected alpha:"
cat "$SELECTED"

echo "Final evaluation files:"
find "$EVALUATION" \
  -name "final_*.csv" \
  -type f | wc -l

echo "Results: $OUTDIR"
echo "PASS: Complete BigANN-500M experiment"