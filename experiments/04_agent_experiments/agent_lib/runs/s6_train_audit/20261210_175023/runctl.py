"""Reattach to the one s6_train_audit run folder across separate python processes.
agentlog.Run() always creates a new folder, so we rebuild the object around the existing folder:
n = current ledger line count, t0 = original start time, artifacts kept in a sidecar json."""
import sys, os, json
LIB = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib"
sys.path.insert(0, LIB)
from agentlog import Run
RUN_DIR = LIB + "/runs/s6_train_audit/20261210_175023"
T0 = 1796943023.8185441
SIDE = RUN_DIR + "/.artifacts_state.json"

class _R(Run):
    def save_artifact(self, name, src):
        super().save_artifact(name, src)
        json.dump(self.artifacts, open(SIDE, "w"))

def get_run():
    r = object.__new__(_R)
    r.task = "s6_train_audit"; r.t0 = T0; r.id = "20261210_175023"; r.dir = RUN_DIR
    r.ledger_path = RUN_DIR + "/ledger.jsonl"
    r.n = sum(1 for _ in open(r.ledger_path))
    r.artifacts = json.load(open(SIDE)) if os.path.exists(SIDE) else {}
    return r
