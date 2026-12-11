# Client for server.py. Use: import sys; sys.path.insert(0, S); from cmd import call; call({"op": ...})
import os, json, time, uuid
QDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q")
R = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib/runs/s5_bias/20261210_175045"
LIB = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib"

def call(c):
    cid = f"{time.time():.6f}_{uuid.uuid4().hex[:6]}"
    tmp = os.path.join(QDIR, cid + ".tmp"); json.dump(c, open(tmp, "w")); os.replace(tmp, os.path.join(QDIR, cid + ".cmd.json"))
    out = os.path.join(QDIR, cid + ".out.json")
    while not os.path.exists(out): time.sleep(0.05)
    r = json.load(open(out)); os.remove(out)
    if not r["ok"]: print("SERVER ERROR:", r["error"]); print(r.get("tb", ""))
    return r

def log(kind, payload): return call({"op": "log", "kind": kind, "payload": payload})
def art(name, path): return call({"op": "artifact", "name": name, "path": path})

def summ(res):
    """Compact view of a score result."""
    r = res["result"]
    lf = {k: round(v["change"], 3) for k, v in r["lofo_per_fold"].items()}
    lt = {k: v["theta"] for k, v in r["lofo_per_fold"].items()}
    print(f"theta={r['theta']} val={r['val_mean_change']:+.3f} (se {r['val_se']:.3f}, {r['models_positive']}/15 pos) "
          f"LOFO={r['lofo_mean_change']:+.3f} folds={lf} pos={sum(v > 0 for v in lf.values())}/5 lofo_thetas={lt} "
          f"mean|b|={r['mean_abs_bias']:.3f}")
    print("fold_mean:", {k: round(v, 3) for k, v in r["fold_mean_change"].items()})
    pc = r["per_class_recall_change"]; print("recall_change:", {k: v for k, v in pc.items()})
