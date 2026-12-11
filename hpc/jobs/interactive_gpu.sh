#!/bin/bash
# An interactive GPU shell. This is what you want for poking at code,
# NOT `sbatch` (sbatch needs a script and returns immediately).
# Run this ON the Torch login node, inside tmux.
set -euo pipefail
ACCOUNT="${TORCH_ACCOUNT:-CHANGE_ME}"
srun --account="$ACCOUNT" \
     --cpus-per-task=12 --gres=gpu:1 --mem=48GB --time=04:00:00 \
     --pty /bin/bash
