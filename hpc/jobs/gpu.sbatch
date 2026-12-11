#!/bin/bash
#SBATCH --job-name=bst-gpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=48GB
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/<netid>/logs/%x-%j.out
#SBATCH --error=/scratch/<netid>/logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL

# Submit:  sbatch --account=$TORCH_ACCOUNT hpc/jobs/gpu.sbatch
# Override the command:  sbatch ... hpc/jobs/gpu.sbatch "python -m bstrep run baseline --stages 1"

set -euo pipefail
WORKDIR="/scratch/<netid>/bst-replication"
CMD="${1:-python -m bstrep check --target hatr}"

cd "$WORKDIR"
mkdir -p /scratch/<netid>/logs

nvidia-smi
echo "node=$(hostname)  job=$SLURM_JOB_ID"
echo "cmd: $CMD"

# singuconda: ./sing runs the read-only container (use ./singrw only to pip install)
./sing <<< "$CMD"   # singuconda takes the command on stdin
