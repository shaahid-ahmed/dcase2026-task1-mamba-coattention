# NYU Torch setup — <netid>

Scaffolding for running `bst-replication` on NYU HPC (Torch). Files here are
tailored to NetID **<netid>**; the only placeholder left is your Slurm project ID.

## One-time, on this Mac

```bash
cd "$(dirname "$0")/.."            # the Project folder
./hpc/install_ssh_config.sh        # appends the Torch block to ~/.ssh/config
ssh torch                          # Duo 2FA, then you're on a login node
```

`install_ssh_config.sh` backs up `~/.ssh/config` before touching it and is safe
to re-run (it replaces its own block rather than duplicating it).

## One-time, things only you can do

1. **HPC account** — request it [here](https://www.nyu.edu/life/information-technology/research-computing-services/high-performance-computing/high-performance-computing-nyu-it/hpc-accounts-and-eligibility.html).
   If your CS advisor isn't in the sponsor list, use Prof. Bello (`jb2843`).
2. **Slurm project ID** — create one [here](https://services.rt.nyu.edu/docs/hpc/getting_started/Slurm_Accounts/creating_hpc_projects/),
   then put it in `hpc/env.sh` as `TORCH_ACCOUNT`. Nothing submits without it.
3. **NYU VPN** or an on-campus network — required before `ssh` resolves at all.

## Then

```bash
source hpc/env.sh
./hpc/sync.sh push                 # rsync code to /scratch/<netid> via the DTN
```

On Torch, in `/scratch/<netid>/bst-replication`, install
[singuconda](https://github.com/beasteers/singuconda#Install) once — it gives you
`./sing` (read-only, for running) and `./singrw` (writable, for `pip install`).
Install this project's deps once under `./singrw`:

```bash
./singrw
pip install -r requirements.txt
pip install -e external/cpjku     # or: python -m bstrep setup --deps
exit
```

## Day-to-day

```bash
ssh torch
tmux new -s bst                              # survive a closed laptop
sbatch --account=$TORCH_ACCOUNT hpc/jobs/gpu.sbatch
squeue -u <netid>                             # job state + node name
tail -f /scratch/<netid>/logs/bst-gpu-<jobid>.out
```

Pass a different command without editing the script:

```bash
sbatch --account=$TORCH_ACCOUNT hpc/jobs/gpu.sbatch "python -m bstrep run baseline --stages 1 --backbones lclap"
```

For an interactive shell on a GPU (editing, debugging, `nvidia-smi` watching):

```bash
./hpc/jobs/interactive_gpu.sh                # srun --pty, blocks until allocated
```

## Three corrections to the class tips doc

- **`sbatch` needs a script.** `sbatch --cpus-per-task=4 --mem=12GB ...` with no
  script argument submits nothing. For a batch run use the files in `jobs/`; for
  an interactive node use `srun --pty` (or `salloc`), which is what
  `jobs/interactive_gpu.sh` wraps.
- **No HostName editing for your IDE.** The doc has you rewrite `HostName cs676`
  each time you get a new node. The wildcard block in `ssh_config_torch` matches
  every compute-node prefix (`cs* cl* gr* ga* gh* gl* gb*`) and hops through the
  login node, so `ssh gh042` just works — point Cursor/VSCode Remote-SSH at the
  node name directly. The doc's example also has two typos: a stray `6` in
  `ProxyJump <NETID>6@...` and the author's own NetID left in `User jw3596`.
- **Torch doesn't accept SSH keys** — logins are Duo 2FA only. Remote-SSH opens
  several connections, so without connection reuse you'd get a push notification
  per connection. The config sets `ControlMaster auto` with a 10-minute
  `ControlPersist`, which authenticates once and reuses the channel. (A GitHub
  SSH key is unaffected — that's a key *from* Torch *to* github.com, and the
  class doc's advice there stands.)

## Watch out

- `nvidia-smi` during a run. HPC emails about GPU under-utilization and can kill
  jobs whose 2-hour average sits under their threshold.
- Do real work on compute nodes only — login nodes are slow and memory-capped.
- `/scratch` is purged periodically. Checkpoints you care about go elsewhere;
  see the [storage table](https://services.rt.nyu.edu/docs/hpc/storage/intro_and_data_management/#hpc-storage-comparison-table).

## Troubleshooting log

### `Password:` prompt with no device code (open as of 2026-11-24)
Symptom: `ssh torch` gives `(<netid>@login.torch.hpc.nyu.edu) Password:` and
rejects the NetID password three times. No PIN, so nothing to paste into
microsoft.com/devicelogin.

Ruled out locally. With `ssh -v -F /dev/null` (none of this config), the client
negotiates `keyboard-interactive` correctly and the server's first challenge is
a bare `Password:` carrying no instruction text. The documented flow delivers a
URL and PIN in that challenge, so the server is on a password path, not the
Entra device-code path. Nothing on this Mac affects that.

Next: confirm the NetID password at start.nyu.edu, and ask hpc@nyu.edu whether
<netid> is provisioned on Torch. Mention that keyboard-interactive returns a
password prompt with no device code.

Expected good output, for comparison:

    ssh torch
    <instruction text with https://microsoft.com/devicelogin and a PIN>
    # browser: enter PIN -> <netid>@nyu.edu -> password -> Approve with MFA (Duo)
    # terminal: press Enter

### `REMOTE HOST IDENTIFICATION HAS CHANGED!`
Expected, not an attack: `login.torch.hpc.nyu.edu` rotates across `log-1`,
`log-2`, `log-3`, each with its own host key. The config block relaxes host-key
checking for Torch hosts only, which is NYU's own recommendation for this
rotation. To clear a stale entry:

    ssh-keygen -R login.torch.hpc.nyu.edu

### Re-testing with this config out of the picture

    ssh -O exit torch 2>/dev/null; rm -f ~/.ssh/cm-*
    ssh -v -F /dev/null -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null <netid>@login.torch.hpc.nyu.edu

Watch for `Authentications that can continue:` and whether the
keyboard-interactive challenge carries a PIN.

### Note
`LogLevel` here is `INFO`, not NYU's suggested `ERROR`, so server messages
carrying the device code are never suppressed.

> Note: `install_ssh_config.sh` and `ssh_config_torch` are not in this copy (they hold account details). Add your own `torch` entry to `~/.ssh/config`.
