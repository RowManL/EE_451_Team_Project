#!/bin/bash
#SBATCH --job-name=ivfpq_io_check
#SBATCH --partition=main
#SBATCH --nodes=4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/shard_io_%j.out
#SBATCH --error=logs/shard_io_%j.err

set -euo pipefail

cd /project2/prasanna_933/nnoman/ivfpq-project

FILE="artifacts/bigann100m/shards_4/shard_2.faiss"

echo "Checking shard access across four compute nodes"

srun --ntasks=4 --ntasks-per-node=1 bash -c '
    echo "Node: $(hostname)"
    dd if="$1" of=/dev/null bs=4M status=none
    echo "PASS: shard readable"
' bash "$FILE"

echo "All compute-node read checks passed."
