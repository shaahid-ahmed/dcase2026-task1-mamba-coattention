# Stage B/C: pre-declared finals evaluated ONCE on test. Usage: final7.py DECLARATION.json
# declaration = {"selected_on": "...", "K": 5, "finals": {"name": [[mod,head],...]}, "random_controls": {...}}
import sys, json, glob
from lib7 import *
decl = json.load(open(sys.argv[1])); arm = "lclap"
out = {}
for seed in (865021, 865022, 865023):
    run = find_run(arm, seed); model, cfg, va, te, specs, sr = build(run)
    tb, tids = cache_batches(te, sr); ab = HeadAblator(model)
    res = {"baseline": metrics(logits_of(model, tb), te, specs)}
    for name, heads in decl["finals"].items():
        ab.ablate([tuple(x) for x in heads]); res[name] = metrics(logits_of(model, tb), te, specs)
    ab.reset(); out[seed] = res; print(seed, json.dumps(res), flush=True)
    json.dump(out, open(decl.get("out", "final7_results.json"), "w"))
