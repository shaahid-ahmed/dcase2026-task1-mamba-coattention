#!/bin/bash
# Run ON Torch from a login shell (ssh torch 'bash -l'), after gpu_kd/sw/ was copied to exp789/sw/. Per-fold weights: only clips that fold's own held-out models also flag (no other fold's models, which trained on this fold's test clips).
# 15 re-weighted baseline runs: lclap, head-lr 1e-4, folds 0-4, seeds 865021/22/23, weights from the S6 audit judge.
# Weights only touch training clips (training.py ignores entries that fall in val/test of a fold).
set -euo pipefail
cd /scratch/<netid>/bst-replication && source hpc/env.sh
W_DIR=/scratch/<netid>/bst-replication/exp789/sw
for f in 0 1 2 3 4; do [ -f "$W_DIR/train_audit_weights_f$f.json" ] || { echo "missing weights for fold $f"; exit 1; }; done
FOLDS="${FOLDS:-0 1 2 3 4}"
echo "# $(date +%F) S6 re-weighted baseline: lclap, head-lr 1e-4, per-fold sample weights $W_DIR/train_audit_weights_f<fold>.json" >> run_status/slurm_job_ids.txt
for f in $FOLDS; do
  for s in 865021 865022 865023; do
    id=$(/opt/slurm/bin/sbatch --parsable --account="$TORCH_ACCOUNT" --mail-type=FAIL --job-name="bst-sw-f${f}-${s}" --time=03:00:00 hpc/jobs/gpu.sbatch \
      "python -m bstrep run cpjku --stages 1 --seeds $s --backbones lclap --llm off --head-lr 1e-4 --fold $f --sample-weight-file $W_DIR/train_audit_weights_f$f.json")
    echo "$(date +%F)  lclap-sw  $id  head_lr=1e-4 seed=$s fold=$f sw=$W_DIR/train_audit_weights_f$f.json" | tee -a run_status/slurm_job_ids.txt
  done
done
