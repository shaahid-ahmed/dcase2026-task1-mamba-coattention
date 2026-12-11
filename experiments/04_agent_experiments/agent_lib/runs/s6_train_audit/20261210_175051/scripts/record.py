import sys, json, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rr
r = rr.get_run()
ans_path = rr.RUN_DIR + "/audit_answers.jsonl"
batch = json.load(open(sys.argv[1]))
done = []
if os.path.exists(ans_path):
    done = [json.loads(l) for l in open(ans_path)]
seen = {d["item"] for d in done}
counts = collections.Counter(d["choice"] for d in done)
for a in batch:
    item, choice, conf, reason = a
    assert item not in seen, item
    assert choice in ("A","B","both","neither") and conf in (1,2,3,4,5)
    d = {"item": item, "choice": choice, "confidence": conf, "reason": reason}
    with open(ans_path, "a") as f:
        f.write(json.dumps(d) + "\n"); f.flush(); os.fsync(f.fileno())
    r.log("judgment", d)
    seen.add(item); counts[choice] += 1
    n = len(seen)
    if n % 100 == 0:
        r.log("note", {"progress": n, "counts": {k: counts.get(k,0) for k in ("A","B","both","neither")}})
print(len(seen), dict(counts))
