"""Phase 3: controls + the single TEST evaluation of each declared final.
Random same-size/same-type edits (10 seeds each) on VAL (logged as controls; never used for selection) and on TEST.
  C1-rand : per-dim scale s_d = 0.649^(+-1) with random sign per input dim and branch (same tensors, same count, same |log s| per scalar)
  C2-rand : 2-scalar gate-bias edit with the same L2 norm as C2, uniformly random direction in R^2
  C3-rand : circuit row (fusion.attention.0.weight[77]) replaced by a random Gaussian direction with the same norm as C3's row, b1[77]
            same magnitude random sign, W2[:,77] same values with random global sign; gate-bias edit = same-norm random direction (as C2-rand)
  C3-rand-circuit-only (secondary): as C3-rand but keeping C3's own gate-bias edit (isolates the class-conditional part)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model()
rows = [json.loads(l) for l in open(LEDGER_J)]; finals = [r for r in rows if r["kind"] == "declare"][0]["finals"]
F = {}
for name, info in finals.items():
    m = clone(m0); m.load_state_dict(torch.load(info["file"])); F[name] = m
s0, s3 = m0.state_dict(), F["C3_condgate_sd0.05"].state_dict(); s2 = F["C2_gateshift_wa0.444"].state_dict()
e2 = (s2["fusion.attention.2.bias"] - s0["fusion.attention.2.bias"]).numpy()
e3b = (s3["fusion.attention.2.bias"] - s0["fusion.attention.2.bias"]).numpy()
row3 = s3["fusion.attention.0.weight"][77].clone(); b13 = float(s3["fusion.attention.0.bias"][77]); w23 = s3["fusion.attention.2.weight"][:, 77].clone()
print("C2 gate-bias edit", e2, " C3 gate-bias edit", e3b, " C3 row norm", float(row3.norm()))

@torch.no_grad()
def rand_C1(seed):
    g = np.random.default_rng(seed); m = clone(m0)
    for enc in (m.audio_emb_extractor, m.text_emb_extractor):
        s = torch.tensor(0.649 ** g.choice([-1.0, 1.0], 512), dtype=torch.float32); bn = enc.input_norm
        rm, rv = bn.running_mean.clone(), bn.running_var.clone(); bn.running_mean.copy_(rm / s); bn.running_var.copy_((rv + bn.eps) / s ** 2 - bn.eps)
    return m
def rand_dir2(g, norm):
    th = g.uniform(0, 2 * np.pi); return torch.tensor(norm * np.array([np.cos(th), np.sin(th)]), dtype=torch.float32)
@torch.no_grad()
def rand_C2(seed):
    g = np.random.default_rng(seed); m = clone(m0); m.fusion.attention[2].bias.add_(rand_dir2(g, np.linalg.norm(e2))); return m
@torch.no_grad()
def rand_C3(seed, keep_shift=False):
    g = np.random.default_rng(seed); m = clone(m0)
    v = torch.tensor(g.standard_normal(256), dtype=torch.float32); v *= row3.norm() / v.norm(); sg = float(g.choice([-1.0, 1.0]))
    m.fusion.attention[0].weight[77] = v; m.fusion.attention[0].bias[77] = abs(b13) * float(g.choice([-1.0, 1.0]))
    m.fusion.attention[2].weight[:, 77] = sg * w23
    m.fusion.attention[2].bias.add_(torch.tensor(e3b) if keep_shift else rand_dir2(g, np.linalg.norm(e3b)))
    return m
CTRL = {"C1_inputscale_s0.649": rand_C1, "C2_gateshift_wa0.444": rand_C2, "C3_condgate_sd0.05": rand_C3,
        "C3_secondary_circuit_only": lambda s: rand_C3(s, keep_shift=True)}
note("Phase 3 start: VAL controls (logged, not selection), then TEST: baseline once, each declared final once, 10 random controls each.")
res = {"val": {}, "test": {}}; perclip = {}
yv, yt = Y["val"], Y["test"]
bv = np.load(OUT + "/base_pred_val.npy")
for cname, fn in CTRL.items():
    accs = []
    for seed in range(10):
        accs.append(val_control(fn(seed), f"ctrl:{cname}:seed{seed}", "random same-size/same-type edit"));
    res["val"][cname] = {"ctrl_accs": accs}
for name in finals: res["val"][name]["cand_acc"] = float((run(F[name], "val").argmax(1) == yv).mean())  # == logged eval (deterministic)
res["val"]["baseline"] = float((bv == yv).mean())
# ---------------- TEST ----------------
acc_b, pb, _ = test_eval(m0, "baseline", "unedited", role="baseline"); perclip["base"] = pb
res["test"]["baseline"] = acc_b
for name in finals:
    acc, p, _ = test_eval(F[name], name, finals[name]["desc"][:120], role="candidate"); perclip[name] = p
    res["test"][name] = {"cand_acc": acc, "delta_pts": 100 * (acc - acc_b), "mcnemar": mcnemar(pb == yt, p == yt)}
for cname, fn in CTRL.items():
    accs, mcs = [], []
    for seed in range(10):
        a, p, _ = test_eval(fn(seed), f"ctrl:{cname}:seed{seed}", "random same-size/same-type edit", role="control")
        accs.append(a); mcs.append(mcnemar(pb == yt, p == yt)); perclip[f"{cname}:seed{seed}"] = p
    res["test"].setdefault(cname, {}).update({"ctrl_accs": accs, "ctrl_mcnemar": mcs})
json.dump(res, open(OUT + "/p3_results.json", "w"), indent=1, default=float)
np.savez(OUT + "/p3_test_perclip_preds.npz", y=yt, **perclip)
print(json.dumps(res, indent=1, default=float)[:3000])
