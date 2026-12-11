import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
from runctl import get_run
r = get_run(); OUT = r.dir + "/audit_answers.jsonl"
done = [json.loads(l)["item"] for l in open(OUT)] if os.path.exists(OUT) else []
nxt = len(done)
batch = json.load(open(sys.argv[1]))
for d in batch:
    assert d["item"] == f"T{nxt:04d}", (d["item"], nxt)
    assert d["choice"] in ("A", "B", "both", "neither") and d["confidence"] in (1,2,3,4,5) and d["reason"]
    rec = {"item": d["item"], "choice": d["choice"], "confidence": d["confidence"], "reason": d["reason"]}
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
    r.log("judgment", rec); nxt += 1
    if nxt % 100 == 0:
        rows = [json.loads(l) for l in open(OUT)]
        c = {k: sum(x["choice"] == k for x in rows) for k in ("A", "B", "both", "neither")}
        r.log("note", {"running_counts_after": nxt, **c}); print("COUNTS", nxt, c)
print("answered through", f"T{nxt-1:04d}")
