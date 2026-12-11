# Long-lived driver: holds ONE agentlog Run and ONE Sandbox (so the 40-call budget is enforced in one process).
# Commands arrive as JSON files in QDIR; responses are written next to them.
import sys, os, json, time, traceback
LIB = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/results/weight_space_programming_2026-12/agent_lib"
QDIR = sys.argv[1]
sys.path.insert(0, LIB); sys.path.insert(0, os.path.join(LIB, "s5_inputs"))
from agentlog import Run
from bias_sandbox import Sandbox

run = Run(task="s5_bias", root=os.path.join(LIB, "runs"), model="claude-opus-5-5", effort="medium", budget=40)
sb = None
os.makedirs(QDIR, exist_ok=True)
json.dump({"run_dir": run.dir}, open(os.path.join(QDIR, "READY.json"), "w"))

def handle(c):
    global sb
    op = c["op"]
    if op == "info":
        return {"run_dir": run.dir, "used": (sb.used if sb else None),
                "class_names": (sb.class_names if sb else None), "top_level": (sb.top_level if sb else None)}
    if op == "sandbox":
        sb = Sandbox(run, budget=40); return {"ok": True, "class_names": sb.class_names, "top_level": sb.top_level}
    if op == "log":
        run.log(c["kind"], c["payload"]); return {"ok": True}
    if op == "artifact":
        return {"ok": True, "ret": str(run.save_artifact(c["name"], c["path"]))}
    if op == "score":
        return sb.score(c["path"])
    if op == "control":
        return sb.score_control(c["path"], c["label"])
    if op == "shuffled":
        return sb.score_shuffled(c["path"], int(c["k"]))
    if op == "finish":
        return {"ok": True, "ret": str(run.finish(c["status"], c["summary"], c["notes"]))}
    raise ValueError(f"unknown op {op}")

while True:
    for fn in sorted(os.listdir(QDIR)):
        if not fn.endswith(".cmd.json"): continue
        p = os.path.join(QDIR, fn); c = json.load(open(p)); os.remove(p)
        out = p.replace(".cmd.json", ".out.json")
        try: res = {"ok": True, "result": handle(c)}
        except Exception as e: res = {"ok": False, "error": repr(e), "tb": traceback.format_exc()}
        json.dump(res, open(out + ".tmp", "w"), default=str); os.replace(out + ".tmp", out)
        if c["op"] == "exit": sys.exit(0)
    time.sleep(0.1)
