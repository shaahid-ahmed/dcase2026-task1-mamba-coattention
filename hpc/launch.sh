#!/bin/bash
# Run ON the Torch login node, from /scratch/<netid>/bst-replication.
# Needs ./sing (singuconda) with requirements installed -- see hpc/README.md.
#   ./hpc/launch.sh prepare              # CPU job: repos + patch, data, audio, LLM cache, checkpoint
#   ./hpc/launch.sh smoke                # GPU job: unit tests + short run of each arm, time estimates
#   ./hpc/launch.sh train [arm ...]      # one GPU job per arm (default: lclap_m1 lclap_m2 lclap_c2)
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ "$TORCH_ACCOUNT" != "CHANGE_ME" ] || { echo "set TORCH_ACCOUNT in hpc/env.sh"; exit 1; }
cd "$TORCH_WORKDIR"
[ -x ./sing ] || { echo "no ./sing here: install singuconda first (hpc/README.md)"; exit 1; }
mkdir -p "$TORCH_SCRATCH/logs"   # Slurm will not create the log folder itself

STEP="${1:-}"; shift || true
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(lclap_m1 lclap_m2 lclap_c2)
SUB=(sbatch --account="$TORCH_ACCOUNT")
# HEAD_LR=1e-4 ./hpc/launch.sh train ...   -> non-pretrained layers train at that rate
LR_FLAG="${HEAD_LR:+--head-lr $HEAD_LR}"

case "$STEP" in
  prepare)
    "${SUB[@]}" --job-name=bst-prepare --time=08:00:00 hpc/jobs/cpu.sbatch \
      "python -m bstrep setup --repos --data BSD10k-v1.2:metadata,features,audio --data BSD35k-CS:metadata,features --llm-cache --checkpoints lclap" ;;
  smoke)
    LIST=$(IFS=,; echo "${ARMS[*]}")
    "${SUB[@]}" --job-name=bst-smoke --time=02:00:00 hpc/jobs/gpu.sbatch \
      "M=external/cpjku/src/dcase2026_task1/models/modifications; (cd \$M && python tests/test_modifications.py && python tests/test_audio_tokens.py) && python -m bstrep check --target cpjku && python -m bstrep smoke --target cpjku --backbones $LIST --seeds 865021 --epochs 30 $LR_FLAG" ;;
  train)
    for arm in "${ARMS[@]}"; do
      id=$("${SUB[@]}" --parsable --job-name="bst-$arm" --time=16:00:00 hpc/jobs/gpu.sbatch \
        "python -m bstrep run cpjku --stages 1 --seeds 865021 --backbones $arm --llm off $LR_FLAG")
      echo "$(date +%F)  $arm  $id  ${HEAD_LR:+head_lr=$HEAD_LR}" | tee -a run_status/slurm_job_ids.txt
    done ;;
  *) echo "usage: $0 {prepare|smoke|train} [arm ...]"; exit 1 ;;
esac
