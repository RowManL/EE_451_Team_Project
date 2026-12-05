#!/bin/bash
set -euo pipefail

PROJECT_ROOT="/project2/prasanna_933/nnoman/ivfpq-project"
cd "$PROJECT_ROOT"

mkdir -p logs

echo "Submitting BigANN-500M preparation..."

PREP_JOB=$(sbatch --parsable \
    slurm/500m_prepare.slurm)

echo "Preparation job: $PREP_JOB"

echo "Submitting dependent benchmark..."

BENCH_JOB=$(sbatch --parsable \
    --dependency=afterok:"$PREP_JOB" \
    slurm/500m_benchmark.slurm)

echo "Benchmark job: $BENCH_JOB"

echo
echo "Submitted both jobs successfully."
echo "Benchmark starts after preparation completes."
echo
echo "Monitor:"
echo "squeue -u $USER"
echo "sacct -j $PREP_JOB,$BENCH_JOB"