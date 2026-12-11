#!/bin/bash
#SBATCH --job-name=bst-cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/<netid>/logs/%x-%j.out
#SBATCH --error=/scratch/<netid>/logs/%x-%j.err

# Submit:  sbatch --account=$TORCH_ACCOUNT hpc/jobs/cpu.sbatch
set -euo pipefail
WORKDIR="/scratch/<netid>/bst-replication"
CMD="${1:-python -m bstrep collect}"

cd "$WORKDIR"
mkdir -p /scratch/<netid>/logs
echo "node=$(hostname)  job=$SLURM_JOB_ID"
./sing <<< "$CMD"   # singuconda takes the command on stdin
