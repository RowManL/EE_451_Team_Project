#!/bin/bash
# AI acknowledgment: drafted with the help of Claude (Anthropic) and reviewed,
# tested and adapted by the team for this project.
#
# Prepares everything the ablation needs for one BigANN scale and worker count W:
# the three placements (size-balanced, random, communication-aware) and their shards.
# Nothing here is timed. Every step is skipped if its output already exists, so the
# job can be re-run safely.
#
# Produces in artifacts/bigann${SCALE}m/:
#   ownership_${W}.csv            + shards_${W}/             size-balanced (baseline)
#   ownership_random${W}.csv      + shards_random${W}/       random-balanced (seed 451)
#   traces_{profiling,validation}_np${TRACE_NP}.csv          which lists each query probes
#   ownership_ca${W}_${ATAG}.csv  + shards_ca${W}_${ATAG}/   communication-aware (alpha)
#   cost_{sb,random,ca}${W}_validation.json                  predicted per-query cost
#   ownership_stats_W${W}.txt                                storage balance of the 3 maps
#   alpha_inputs_W${W}.tar.gz                                bundle for James' alpha sweep
#SBATCH --job-name=ee451_prep_index
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/prep_index_%j.out
set -euo pipefail

# ---- settings (override with --export=ALL,VAR=value) ------------------------
SCALE=${SCALE:-100}
W=${W:-4}
TRACE_NP=${TRACE_NP:-256}     # nprobe used to record which lists queries touch
PROJECT=${PROJECT:-$SLURM_SUBMIT_DIR}
BIN=${BIN:-./build}
SEED=451

cd "$PROJECT"; mkdir -p logs
module purge; module load gcc/13.3.0 openmpi/5.0.5 openblas/0.3.28
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=1

D=data/bigann${SCALE}m
A=artifacts/bigann${SCALE}m
mkdir -p "$A"
MAN=$D/preparation.json
QRY=$D/query.public.10K.u8bin
IDX=$A/global_ivfpq.faiss
step() { echo; echo "=== $* ($(date +%T))"; }

# ---- alpha: explicit > James' recommended_alpha JSON > default 0.3 ----------
ALPHA_JSON=$A/recommended_alpha_W${W}.json
if [[ -n "${ALPHA:-}" ]]; then
  ALPHA_SRC="given with --export"
elif [[ -s $ALPHA_JSON ]]; then
  ALPHA=$(python3 -c "import json;print(json.load(open('$ALPHA_JSON'))['alpha'])")
  ALPHA_SRC="$ALPHA_JSON (James' alpha sweep)"
else
  ALPHA=0.3
  ALPHA_SRC="DEFAULT - not the frozen alpha yet; fine for test runs only"
fi
ATAG="a$(printf '%s' "$ALPHA" | tr . p)"
echo "SCALE=${SCALE}M  W=$W  alpha=$ALPHA ($ALPHA_SRC)  trace nprobe=$TRACE_NP"

# ---- inputs -----------------------------------------------------------------
case $SCALE in
  10)  NLIST=4096;  TRAIN=200000  ;;
  100) NLIST=16384; TRAIN=1000000 ;;
  *) echo "SCALE must be 10 or 100"; exit 1 ;;
esac
for f in "$MAN" "$QRY" "$BIN/create_ownership" "$BIN/create_shards" "$BIN/profile_queries" \
         scripts/ownership_tools.py scripts/optimize_placement.py scripts/placement_cost.py; do
  [[ -s $f ]] || { echo "ERROR: missing $f"; exit 1; }
done

# ---- 1. global index (normally reused via symlink) ------------
if [[ -s $IDX ]]; then
  step "1. reusing global index $IDX"
else
  step "1. building global index ${SCALE}M (nlist=$NLIST) - this takes hours"
  BASE=$(python3 -c "import json;print(json.load(open('$MAN'))['base_path'])")
  "$BIN/build_index" --database "$BASE" --output "$A" --count $((SCALE*1000000)) \
    --train-count $TRAIN --nlist $NLIST --pq-m 16 --pq-bits 8 --batch-size 1000000 \
    --threads "$SLURM_CPUS_PER_TASK" --seed $SEED
fi
[[ -s $A/list_metadata.csv ]] || { echo "ERROR: missing $A/list_metadata.csv"; exit 1; }

SB=$A/ownership_${W}.csv
RND=$A/ownership_random${W}.csv
CA=$A/ownership_ca${W}_${ATAG}.csv

# ---- 2. size-balanced map ---------------------------------------------------
step "2. size-balanced map W=$W"
[[ -s $SB ]] && echo "exists, skip" || \
  "$BIN/create_ownership" --index "$IDX" --workers "$W" --output "$SB"

# ---- 3. random-balanced map -------------------
step "3. random-balanced map W=$W (seed $SEED)"
[[ -s $RND ]] && echo "exists, skip" || \
  python3 scripts/ownership_tools.py random --from "$SB" --workers "$W" --seed $SEED --output "$RND"

# ---- 4. query traces --------------------------------------------------------
for S in profiling validation; do
  T=$A/traces_${S}_np${TRACE_NP}.csv
  step "4. traces $S (nprobe=$TRACE_NP)"
  [[ -s $T ]] && echo "exists, skip" || \
    "$BIN/profile_queries" --index "$IDX" --queries "$QRY" --query-format u8bin \
      --manifest "$MAN" --split $S --nprobe "$TRACE_NP" --output "$T"
done

# ---- 5. bundle for James' alpha sweep -----------
BUNDLE=$A/alpha_inputs_W${W}
step "5. alpha-sweep inputs for James -> ${BUNDLE}.tar.gz"
if [[ -s ${BUNDLE}.tar.gz ]]; then echo "exists, skip"
else
  mkdir -p "$BUNDLE"
  cp -L "$A/traces_profiling_np${TRACE_NP}.csv" "$A/traces_validation_np${TRACE_NP}.csv" \
        "$A/list_metadata.csv" "$SB" "$MAN" "$BUNDLE/"
  tar -czf "${BUNDLE}.tar.gz" -C "$A" "$(basename "$BUNDLE")"
  du -sh "${BUNDLE}.tar.gz"
fi

# ---- 6. communication-aware map (Noman's optimizer) ------
step "6. communication-aware map W=$W alpha=$ALPHA"
[[ -s $CA ]] && echo "exists, skip" || \
  python3 scripts/optimize_placement.py --traces "$A/traces_profiling_np${TRACE_NP}.csv" \
    --metadata "$A/list_metadata.csv" --ownership "$SB" --manifest "$MAN" --workers "$W" \
    --alpha "$ALPHA" --output "$CA" --report "${CA%.csv}.json"

# ---- 7. predicted cost of each map on VALIDATION queries --------------------
step "7. predicted costs (validation)"
cost() {  # ownership output
  python3 scripts/placement_cost.py --traces "$A/traces_validation_np${TRACE_NP}.csv" \
    --metadata "$A/list_metadata.csv" --ownership "$1" --workers "$W" --split validation \
    --manifest "$MAN" --output "$2"
}
cost "$SB"  "$A/cost_sb${W}_validation.json"
cost "$RND" "$A/cost_random${W}_validation.json"
cost "$CA"  "$A/cost_ca${W}_${ATAG}_validation.json"
# the ablation summary reads cost_ca<W>_validation.json: point it at the current alpha
cp "$A/cost_ca${W}_${ATAG}_validation.json" "$A/cost_ca${W}_validation.json"
python3 scripts/ownership_tools.py stats "$SB" "$RND" "$CA" | tee "$A/ownership_stats_W${W}.txt"

# ---- 8. shards for each map -------------------------------------------------
mk_shards() {
  if [[ -s $2/shard_$((W-1)).faiss ]]; then echo "$2 exists, skip"; return 0; fi
  step "8. shards $2"
  OMP_NUM_THREADS=1 "$BIN/create_shards" --index "$IDX" --ownership "$1" --workers "$W" --output "$2"
}
mk_shards "$SB"  "$A/shards_${W}"
mk_shards "$RND" "$A/shards_random${W}"
mk_shards "$CA"  "$A/shards_ca${W}_${ATAG}"

step "done: ${SCALE}M, W=$W, alpha=$ALPHA ($ALPHA_SRC)"
echo "Next: sbatch --nodes=$W --ntasks=$W --export=ALL,SCALE=$SCALE,ALPHA=$ALPHA slurm/ablation.slurm"
