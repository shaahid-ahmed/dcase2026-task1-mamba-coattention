# Experiment 8b: average the weights of the 3 seed checkpoints of an arm (same pretrained start), evaluate val and test once.
import sys, json, glob, torch
from lib7 import *
arm = sys.argv[1]; runs = [find_run(arm, s) for s in (865021, 865022, 865023)]
model, cfg, va, te, specs, sr = build(runs[0])
sds = [torch.load(glob.glob(r + "/checkpoints/*.ckpt")[0], map_location="cpu", weights_only=False)["state_dict"] for r in runs]
keys = [k for k in sds[0] if k.startswith("embedding_model.") or k.startswith("fusion_head.")]
avg = {k: (sum(sd[k].float() for sd in sds) / 3).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k] for k in keys}
vb, _ = cache_batches(va, sr); tb, _ = cache_batches(te, sr)
res = {"seed_models": {}}
for s, r in zip((865021, 865022, 865023), runs):
    m1, *_ = build(r); res["seed_models"][s] = {"val": metrics(logits_of(m1, vb), va, specs), "test": metrics(logits_of(m1, tb), te, specs)}; del m1
model.load_state_dict(avg, strict=True)
res["soup"] = {"val": metrics(logits_of(model, vb), va, specs), "test": metrics(logits_of(model, tb), te, specs)}
print(json.dumps(res, indent=1)); json.dump(res, open(f"soup8_{arm}.json", "w"))
