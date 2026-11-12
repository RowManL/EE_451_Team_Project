
#!/usr/bin/env bash
set -euo pipefail

ROOT="artifacts/bigann100m"
OUT="results/bigann100m/local8_comparison"
MPI="$(brew --prefix open-mpi)/bin/mpirun"

mkdir -p "$OUT"

for NP in 128 256; do
  for T in 1 2; do
    for REP in 1 2 3; do

      if (( REP % 2 == 1 )); then
        POLICIES=(baseline ca)
      else
        POLICIES=(ca baseline)
      fi

      for POLICY in "${POLICIES[@]}"; do

        if [[ "$POLICY" == "baseline" ]]; then
          OWN="$ROOT/ownership_8.csv"
          SHARDS="$ROOT/shards_8"
        else
          OWN="$ROOT/ownership_ca8_np256_p5.csv"
          SHARDS="$ROOT/shards_ca8_p5"
        fi

        RUN="${POLICY}_w8_t${T}_np${NP}_r${REP}"

        echo "Running: $RUN"

        OMP_NUM_THREADS="$T" \
        OMP_DYNAMIC=FALSE \
        OPENBLAS_NUM_THREADS=1 \
        VECLIB_MAXIMUM_THREADS=1 \
        "$MPI" --bind-to none -np 8 \
          ./src/sharded/distributed_search \
          --index "$ROOT/global_ivfpq.faiss" \
          --shards "$SHARDS" \
          --ownership "$OWN" \
          --queries data/bigann100m/query.public.10K.u8bin \
          --query-format u8bin \
          --manifest data/bigann100m/preparation.json \
          --split validation \
          --count 2000 \
          --nprobe "$NP" \
          --k 100 \
          --threads "$T" \
          --verify 0 \
          --run-id "$RUN" \
          --output "$OUT/$RUN.csv"

      done
    done
  done
done
