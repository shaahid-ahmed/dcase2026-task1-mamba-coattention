# Copy to hpc/env.sh and fill in, then `source hpc/env.sh`.
export TORCH_ACCOUNT="CHANGE_ME"                 # your Slurm project, e.g. torch_pr_123_general
export TORCH_NETID="CHANGE_ME"                   # your NYU NetID
export TORCH_SCRATCH="/scratch/$TORCH_NETID"
export TORCH_WORKDIR="$TORCH_SCRATCH/bst-replication"
