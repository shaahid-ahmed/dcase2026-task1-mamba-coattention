#!/bin/bash
# Run ON Torch from a login shell (ssh torch 'bash -l'), after all 25 bst-ho-* jobs finished.
# Per fold: build the cross-fitted teacher (exp789/teachers/f<fold>_cf), then submit 3 student runs (seeds 865021/22/23,
# head-lr 1e-4, distillation weight 0.5). Stops at the first fold whose teacher cannot be built.
set -euo pipefail
cd /scratch/<netid>/bst-replication && source hpc/env.sh
FOLDS="${FOLDS:-0 1 2 3 4}"
echo "# $(date +%F) distillation students: cross-fitted teacher, lclap, kd weight 0.5, head-lr 1e-4" >> run_status/slurm_job_ids.txt
for f in $FOLDS; do
  T=/scratch/<netid>/bst-replication/exp789/teachers/f${f}_cf
  ./sing <<< "python exp789/make_cf_teacher.py $f $T" 2>&1 | grep -v -i "warn\|INFO:\|hello\|Python 3\|gpus" || true
  [ -f "$T/bsd10k_logits.npz" ] && [ -f "$T/teacher.json" ] || { echo "teacher for fold $f missing, stopping"; exit 1; }
  for s in 865021 865022 865023; do
    id=$(/opt/slurm/bin/sbatch --parsable --account="$TORCH_ACCOUNT" --mail-type=FAIL --job-name="bst-kd-f${f}-${s}" --time=03:00:00 hpc/jobs/gpu.sbatch \
      "python -m bstrep run cpjku --stages 1 --seeds $s --backbones lclap --llm off --head-lr 1e-4 --fold $f --kd-dir $T --kd-weight 0.5")
    echo "$(date +%F)  lclap-kd  $id  head_lr=1e-4 seed=$s fold=$f kd=$T w=0.5" | tee -a run_status/slurm_job_ids.txt
  done
done
