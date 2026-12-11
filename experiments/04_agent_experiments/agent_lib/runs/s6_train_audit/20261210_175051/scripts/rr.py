import sys, os, json, time
LIB="/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib"
sys.path.insert(0, LIB)
from agentlog import Run
RUN_DIR=LIB+"/runs/s6_train_audit/20261210_175051"
def get_run():
    r = object.__new__(Run)
    r.task="s6_train_audit"; r.id="20261210_175051"; r.dir=RUN_DIR
    r.ledger_path=RUN_DIR+"/ledger.jsonl"
    r.artifacts={}
    first=json.loads(open(r.ledger_path).readline()) if os.path.exists(r.ledger_path) and os.path.getsize(r.ledger_path) else {}
    r.t0=first.get("t0", first.get("t", 1796943051.435057)) if isinstance(first,dict) else 1796943051.435057
    r.t0=1796943051.435057
    r.n=sum(1 for _ in open(r.ledger_path)) if os.path.exists(r.ledger_path) else 0
    return r
