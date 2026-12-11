# Stage A: single-head ablation sweep on VALIDATION only (baseline lclap, one checkpoint). Usage: sweep7.py ARM SEED SHARD NSHARDS
import sys, json, time
from lib7 import *
arm, seed, shard, nsh = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
run = find_run(arm, seed); model, cfg, va, te, specs, sr = build(run)
t0 = time.time(); vb, vids = cache_batches(va, sr); print("cached val", len(va), f"{time.time()-t0:.0f}s", flush=True)
ab = HeadAblator(model); print("attention modules", len(ab.mods), "heads", len(ab.heads), [m.num_heads for _, m in ab.mods], flush=True)
base = metrics(logits_of(model, vb), va, specs); print("val baseline", base, flush=True)
out = f"sweep_{arm}_{seed}_shard{shard}.json"; res = {"run": run, "baseline": base, "heads": {}}
for k, (i, h) in enumerate(ab.heads):
    if k % nsh != shard: continue
    ab.ablate([(i, h)]); r = metrics(logits_of(model, vb), va, specs); res["heads"][f"{i}.{h}"] = r
    print(f"head {i}.{h} acc {r['acc']:.2f} nll {r['nll']:.4f} hf {r['hf']:.2f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(res, open(out, "w"))
ab.reset(); print("done", flush=True)
