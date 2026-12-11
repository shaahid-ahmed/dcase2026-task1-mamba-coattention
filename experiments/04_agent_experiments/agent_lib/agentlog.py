"""Shared logging helper for every weight-programming agent run. Copy next to your script or import by path.
Guarantees: append-only ledger flushed to disk after EVERY call, per-run folder, final RESULT.md + results.json, file hashes.
Usage:
    from agentlog import Run
    run = Run(task="trackA_write", root="/scratch/<netid>/bst-replication/agent_runs", model="opus", effort="xhigh")
    run.log("score_call", {"edit_id": 3, "acc": 80.1, "hf": 79.4})      # one line per action, never skipped
    run.save_artifact("final_weights.npz", path_to_file)                  # copies + hashes into the run folder
    run.finish(status="done", summary={"hf_test": None}, notes="what happened, incl. failures and nulls")
"""
import json, os, time, hashlib, shutil, datetime, sys, platform

def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()[:16]

class Run:
    def __init__(self, task, root, model="unknown", effort="unknown", budget=None):
        self.task = task; self.t0 = time.time()
        self.id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(root, task, self.id); os.makedirs(self.dir, exist_ok=False)
        self.ledger_path = os.path.join(self.dir, "ledger.jsonl"); self.artifacts = {}
        self.n = 0
        self.log("start", {"task": task, "model": model, "effort": effort, "budget": budget, "python": sys.version.split()[0], "host": platform.node()})
        print(f"[agentlog] run dir: {self.dir}", flush=True)

    def log(self, kind, payload=None):
        self.n += 1
        rec = {"n": self.n, "t": round(time.time() - self.t0, 2), "kind": kind, "data": payload}
        with open(self.ledger_path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n"); f.flush(); os.fsync(f.fileno())

    def save_artifact(self, name, src):
        dst = os.path.join(self.dir, name); os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(src, dst)
        self.artifacts[name] = _sha(dst); self.log("artifact", {"name": name, "sha256_16": self.artifacts[name]})

    def finish(self, status, summary, notes=""):
        res = {"task": self.task, "run_id": self.id, "status": status, "seconds": round(time.time() - self.t0, 1),
               "calls_logged": self.n, "summary": summary, "artifacts": self.artifacts, "notes": notes}
        json.dump(res, open(os.path.join(self.dir, "results.json"), "w"), indent=1, default=str)
        with open(os.path.join(self.dir, "RESULT.md"), "w") as f:
            f.write(f"# {self.task} {self.id}\n\nstatus: {status}\n\n## summary\n```\n{json.dumps(summary, indent=1, default=str)}\n```\n\n## notes\n{notes}\n\n## files\n")
            for k, v in sorted(self.artifacts.items()): f.write(f"- {k}  sha256[:16]={v}\n")
        self.log("finish", {"status": status}); print(f"[agentlog] finished {status}: {self.dir}", flush=True)
        return self.dir
