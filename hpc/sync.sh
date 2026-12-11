#!/bin/bash
# Push/pull the codebase between this Mac and /scratch on Torch, via the
# data-transfer node. Excludes venvs, checkpoints, data and git objects.
#   ./hpc/sync.sh push
#   ./hpc/sync.sh pull-results
set -euo pipefail
LOCAL="$(cd "$(dirname "$0")/.." && pwd)/bst-replication"
REMOTE="torch-dtn:/scratch/<netid>/bst-replication"
EX=(--exclude '.git' --exclude '.venv*' --exclude '__pycache__' --exclude '.DS_Store'
    --exclude 'checkpoints' --exclude 'data' --exclude 'external' --exclude 'scratch'
    --exclude 'results' --exclude 'slurm_job_ids.txt')   # Torch owns these; a push must not overwrite them

case "${1:-}" in
  push)         rsync -avhP "${EX[@]}" "$LOCAL/" "$REMOTE/"
                # job scripts live outside bst-replication; the jobs expect them at hpc/
                rsync -avhP --exclude '.DS_Store' --exclude 'logs' "$(dirname "$LOCAL")/hpc/" "$REMOTE/hpc/" ;;
  pull-results) rsync -avhP "$REMOTE/results/" "$LOCAL/results/" ;;
  *) echo "usage: $0 {push|pull-results}"; exit 1 ;;
esac
