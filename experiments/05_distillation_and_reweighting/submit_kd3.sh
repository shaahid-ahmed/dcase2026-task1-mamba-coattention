#!/bin/bash
# Run ON Torch from a login shell (ssh torch 'bash -l'). One call submits the whole 3-seed-teacher chain; Slurm dependencies
# do the waiting, so no second login is needed:
#   50 hold-out runs (folds 0-4 x parts 0-4 x seeds 865022/865023; seed 865021's 25 exist from option A)
#   -> per fold, a short teacher job (make_cf_teacher3.py) that starts only if that fold's 10 new hold-out runs succeeded
#   -> per fold, 3 students (seeds 865021/22/23, kd weight 0.5, teacher exp789/teachers/f<fold>_cf3) after the teacher job.
set -euo pipefail
cd /scratch/<netid>/bst-replication && source hpc/env.sh
FOLDS="${FOLDS:-0 1 2 3 4}"
SB="/opt/slurm/bin/sbatch --parsable --account=$TORCH_ACCOUNT --mail-type=FAIL"
LOG=run_status/slurm_job_ids.txt
echo "# $(date +%F) 3-seed cross-fitted teacher: hold-out runs seeds 865022/23, teacher jobs, students kd w 0.5 (teacher f<fold>_cf3)" >> $LOG
for f in $FOLDS; do
  ho=()
  for k in 0 1 2 3 4; do
    for s in 865022 865023; do
      id=$($SB --job-name="bst-ho3-f${f}-p${k}-${s}" --time=03:00:00 hpc/jobs/gpu.sbatch \
        "python -m bstrep run cpjku --stages 1 --seeds $s --backbones lclap --llm off --head-lr 1e-4 --fold $f --holdout-part $k")
      ho+=("$id"); echo "$(date +%F)  lclap-ho3  $id  head_lr=1e-4 seed=$s fold=$f part=$k" | tee -a $LOG
    done
  done
  T=/scratch/<netid>/bst-replication/exp789/teachers/f${f}_cf3
  dep=$(IFS=:; echo "${ho[*]}")
  tid=$($SB --job-name="bst-t3-f${f}" --time=00:30:00 --dependency=afterok:$dep hpc/jobs/gpu.sbatch \
    "python exp789/make_cf_teacher3.py $f $T")
  echo "$(date +%F)  teacher3  $tid  fold=$f out=$T after=$dep" | tee -a $LOG
  for s in 865021 865022 865023; do
    id=$($SB --job-name="bst-kd3-f${f}-${s}" --time=03:00:00 --dependency=afterok:$tid hpc/jobs/gpu.sbatch \
      "python -m bstrep run cpjku --stages 1 --seeds $s --backbones lclap --llm off --head-lr 1e-4 --fold $f --kd-dir $T --kd-weight 0.5")
    echo "$(date +%F)  lclap-kd3  $id  head_lr=1e-4 seed=$s fold=$f kd=$T w=0.5 after=$tid" | tee -a $LOG
  done
done
