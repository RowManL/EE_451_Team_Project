#!/bin/bash
set -euo pipefail

cd /project2/prasanna_933/nnoman/ivfpq-project

mkdir -p logs

PREP_JOB=$(sbatch --parsable slurm/200m_prepare.slurm)

echo "Preparation job submitted: $PREP_JOB"

BENCH_JOB=$(sbatch --parsable \
    --dependency=afterok:"$PREP_JOB" \
    slurm/200m_benchmark.slurm)

echo "Benchmark job submitted: $BENCH_JOB"
echo "Benchmark starts after preparation succeeds."

echo
echo "Monitor with:"
echo "squeue -u $USER"
echo "sacct -j $PREP_JOB,$BENCH_JOB"
