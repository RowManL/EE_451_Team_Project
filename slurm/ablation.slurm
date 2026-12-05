#!/bin/bash
# AI acknowledgment: drafted with the help of Claude (Anthropic) and reviewed,
# tested and adapted by the team for this project.
#
# Stage 3: leave-one-out ablation at one scale, one MPI worker per node.
#   sbatch --nodes=4 --ntasks=4 --export=ALL,SCALE=10  slurm/ablation.slurm
#   sbatch --nodes=4 --ntasks=4 --export=ALL,SCALE=500 --mem=96G --time=08:00:00 slurm/ablation.slurm
# Strong scaling (same scale, more nodes; prep artifacts for each W first):
#   for W in 2 4 8; do sbatch --nodes=$W --ntasks=$W --export=ALL,SCALE=100 slurm/ablation.slurm; done
#
# FULL system = communication-aware placement + 4 OpenMP threads + LPT scheduling.
#   config     placement            threads schedule  removes
#   full       communication_aware  4       lpt       nothing (reference)
#   no_lpt     communication_aware  4       static    LPT thread scheduling   (T2)
#   no_openmp  communication_aware  1       static    intra-node threads
#   no_ca      size_balanced        4       lpt       query-aware placement
#   random     random_balanced      4       lpt       size-aware placement too
#   mpi_only   size_balanced        1       static    everything (plain MPI baseline)
#   serial     (1 core, no MPI)                       reference for speedup
#
# Rigor built in:
#   * aborts unless ranks land on W DISTINCT nodes (rank_hosts.txt is the evidence)
#   * --exclusive nodes; CPU model of every node logged (environment.txt)
#   * one --verify 1 correctness run per placement (vs serial search) before timing
#   * one untimed warm-up per placement (page cache), discarded
#   * configs run in a different random order every repetition (no drift bias)
#   * evaluate + summarize automatically at the end (mean, std, 95% CI)
#SBATCH --job-name=ee451_ablation
#SBATCH --partition=main
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --exclusive
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ablation_%j.out
##SBATCH --constraint=<cpu-model>   # optional: pin every run to one node type (see `sinfo -o "%f"`)
set -euo pipefail
: "${SCALE:?set SCALE=10|100|200|500}"
PROJECT=${PROJECT:-$SLURM_SUBMIT_DIR}
BIN=${BIN:-./build}
THREADS=${THREADS:-4}
COUNT=${COUNT:-2000}
SPLIT=${SPLIT:-validation}           # 'evaluation' only for the final frozen run (T7)
NPROBES=(${NPROBES:-64 128 256 512})
if [[ -z "${REPS:-}" ]]; then REPS=$(( SCALE <= 100 ? 5 : 3 )); fi
TOPK=100

cd "$PROJECT"; mkdir -p logs
module purge; module load gcc/13.3.0 openmpi/5.0.5 openblas/0.3.28
source .venv/bin/activate
export OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores

W=$SLURM_NNODES
D=data/bigann${SCALE}m; A=artifacts/bigann${SCALE}m
# alpha: explicit > James' recommended_alpha JSON (same rule as prep_index_scale) > 0.3
if [[ -z "${ALPHA:-}" ]]; then
  if [[ -s $A/recommended_alpha_W${W}.json ]]; then
    ALPHA=$(python3 -c "import json;print(json.load(open('$A/recommended_alpha_W${W}.json'))['alpha'])")
  else ALPHA=0.3; echo "WARN: using default alpha 0.3 (not the frozen alpha)"; fi
fi
ATAG="a$(printf '%s' "$ALPHA" | tr . p)"
IDX=$A/global_ivfpq.faiss; QRY=$D/query.public.10K.u8bin; MAN=$D/preparation.json
GT=$D/groundtruth.public.10K.ibin
OUT=results/bigann${SCALE}m/carc/ablation_W${W}_${SLURM_JOB_ID}
mkdir -p "$OUT"
MPI=(mpirun -np "$W" --map-by ppr:1:node --bind-to none
     -x OMP_NUM_THREADS -x OMP_DYNAMIC -x OPENBLAS_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES)

declare -A OWN SH
OWN[size_balanced]=$A/ownership_${W}.csv;            SH[size_balanced]=$A/shards_${W}
OWN[random_balanced]=$A/ownership_random${W}.csv;    SH[random_balanced]=$A/shards_random${W}
OWN[communication_aware]=$A/ownership_ca${W}_${ATAG}.csv; SH[communication_aware]=$A/shards_ca${W}_${ATAG}

CONFIGS=(
  "full      communication_aware $THREADS lpt"
  "no_lpt    communication_aware $THREADS static"
  "no_openmp communication_aware 1        static"
  "no_ca     size_balanced       $THREADS lpt"
  "random    random_balanced     $THREADS lpt"
  "mpi_only  size_balanced       1        static"
)

# ---- 0. record the environment ---------------------------------------------
{
  echo "job=$SLURM_JOB_ID scale=${SCALE}M workers=$W threads=$THREADS alpha=$ALPHA split=$SPLIT"
  echo "count=$COUNT reps=$REPS nprobes=${NPROBES[*]} nodelist=$SLURM_JOB_NODELIST date=$(date -Is)"
  module list 2>&1
  "${MPI[@]}" bash -c 'echo "$(hostname): $(lscpu | grep "Model name" | sed "s/.*: *//") | cores=$(nproc)"'
} > "$OUT/environment.txt"
cat "$OUT/environment.txt"

# ---- 1. one worker per node -------------------------------------------------
"${MPI[@]}" hostname | sort > "$OUT/rank_hosts.txt"
DISTINCT=$(uniq "$OUT/rank_hosts.txt" | wc -l); LAUNCHED=$(wc -l < "$OUT/rank_hosts.txt")
if [[ $LAUNCHED -ne $W || $DISTINCT -ne $W ]]; then
  echo "FAIL: expected $W ranks on $W different nodes, got $LAUNCHED ranks on $DISTINCT nodes"; exit 1
fi
echo "PASS: one MPI worker per compute node ($W nodes)"

# ---- 2. inputs --------------------------------------------------------------
for f in "$IDX" "$QRY" "$MAN" "$GT" "$BIN/distributed_search_balanced" "$BIN/serial_benchmark"; do
  [[ -s $f ]] || { echo "ERROR: missing $f"; exit 1; }
done
declare -A HAVE
for pl in size_balanced random_balanced communication_aware; do
  if [[ -s ${OWN[$pl]} && -s ${SH[$pl]}/shard_0.faiss ]]; then HAVE[$pl]=1
  else HAVE[$pl]=0; echo "WARN: no $pl map/shards for W=$W (${OWN[$pl]}); configs using it are skipped"; fi
done

run() {  # name placement threads schedule nprobe run_id count verify [timing]
  local name=$1 pl=$2 t=$3 sched=$4 np=$5 rid=$6 cnt=$7 ver=$8 timing=${9:-1}
  local extra=(); [[ $timing == 1 ]] && extra=(--timing-output "$OUT/${rid}_timing.csv")
  OMP_NUM_THREADS=$t timeout --signal=TERM --kill-after=15s 300s "${MPI[@]}" \
    "$BIN/distributed_search_balanced" --index "$IDX" --shards "${SH[$pl]}" --ownership "${OWN[$pl]}" \
    --queries "$QRY" --query-format u8bin --manifest "$MAN" --split "$SPLIT" --count "$cnt" \
    --nprobe "$np" --k $TOPK --threads "$t" --schedule "$sched" --verify "$ver" --placement "$pl" \
    --run-id "$rid" --output "$OUT/${rid}.csv" "${extra[@]}"
}

try_run() {  # same args as run(); retries once, never kills the job
  run "$@" && return 0
  echo "WARN: $6 failed/hung, retrying once $(date +%T)"
  run "$@" && return 0
  echo "ERROR: $6 failed twice, skipped"; echo "$6" >> "$OUT/failed_runs.txt"
}

# ---- 3. correctness + warm-up per placement (not timed) ---------------------
for pl in size_balanced random_balanced communication_aware; do
  [[ ${HAVE[$pl]} == 1 ]] || continue
  echo "--- verify + warm-up: $pl"
  try_run check "$pl" "$THREADS" lpt "${NPROBES[-1]}" "check_${pl}" 50 1 0
  try_run warm  "$pl" "$THREADS" lpt "${NPROBES[0]}"  "warm_${pl}"  "$COUNT" 0 0
  rm -f "$OUT/warm_${pl}.csv"
done

# ---- 4. serial reference ----------------------------------------------------
for NP in "${NPROBES[@]}"; do
  OMP_NUM_THREADS=1 "$BIN/serial_benchmark" --index "$IDX" --queries "$QRY" --manifest "$MAN" \
    --split "$SPLIT" --count "$COUNT" --nprobe "$NP" --k $TOPK \
    --run-id "serial_np${NP}" --output "$OUT/serial_np${NP}.csv"
done

# ---- 5. timed ablation runs (order shuffled per repetition) -----------------
for REP in $(seq 1 "$REPS"); do
  mapfile -t ORDER < <(printf '%s\n' "${CONFIGS[@]}" | shuf --random-source=<(yes "$REP$SLURM_JOB_ID"))
  for NP in "${NPROBES[@]}"; do
    for C in "${ORDER[@]}"; do
      read -r NAME PL T SCHED <<< "$C"
      [[ ${HAVE[$PL]} == 1 ]] || continue
      RID="abl_${NAME}_np${NP}_r${REP}"
      echo "--- $RID ($PL, threads=$T, $SCHED) $(date +%T)"
      try_run "$NAME" "$PL" "$T" "$SCHED" "$NP" "$RID" "$COUNT" 0 1
    done
  done
done

# ---- 6. evaluate + summarize ------------------------------------------------
python3 scripts/evaluate.py --input "$OUT"/serial_np*.csv --manifest "$MAN" --groundtruth "$GT" \
  --output "$OUT/serial_summary.csv" || echo "WARN: serial evaluation failed"
python3 scripts/evaluate_distributed.py --input $(ls "$OUT"/abl_*.csv | grep -v _timing) \
  --manifest "$MAN" --groundtruth "$GT" --output "$OUT/ablation_raw.csv"
python3 scripts/ablation_summary.py --summary "$OUT/ablation_raw.csv" --timing-dir "$OUT" \
  --serial-summary "$OUT/serial_summary.csv" --scale "$SCALE" --workers "$W" \
  --output "$OUT/ablation_summary.csv"
echo "=== Done: $OUT ==="
