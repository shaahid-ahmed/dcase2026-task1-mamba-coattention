"""Summarise phase 3 (no new forward passes): candidates vs baseline vs random same-size edits, McNemar, per-class changes."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import OUT, CLASSES, LEDGER_J, mcnemar
import json, numpy as np
R = json.load(open(OUT + "/p3_results.json")); P = np.load(OUT + "/p3_test_perclip_preds.npz"); yt = P["y"]; pb = P["base"]
rows = [json.loads(l) for l in open(LEDGER_J)]; finals = [r for r in rows if r["kind"] == "declare"][0]["finals"]
nval = len([r for r in rows if r["kind"] == "val"]); vb = R["val"]["baseline"]; tb = R["test"]["baseline"]
print(f"VAL evals used (edit budget): {nval}/60.  baseline VAL {100*vb:.2f}  TEST {100*tb:.2f} (n_test={len(yt)})\n")
print(f"{'candidate':28s} {'edit':>5s} | {'VAL d':>6s} {'VALctrl mean+-sd [min,max]':>30s} | {'TEST acc':>8s} {'d pts':>6s} {'b/c':>7s} {'p':>6s} {'p*3':>5s} | {'TESTctrl mean+-sd [min,max]':>30s} {'#ctrl>=cand':>11s}")
out = {}
for name in list(finals) + ["C3_secondary_circuit_only"]:
    vc = np.array(R["val"][name]["ctrl_accs"]); tc = np.array(R["test"][name]["ctrl_accs"])
    if name in finals:
        vcand = R["val"][name]["cand_acc"]; t = R["test"][name]; mc = t["mcnemar"]
        print(f"{name:28s} {finals[name]['edit']['n_scalars_changed']:5d} | {100*(vcand-vb):+6.2f} {100*(vc.mean()-vb):+7.2f}+-{100*vc.std():.2f} [{100*(vc.min()-vb):+.2f},{100*(vc.max()-vb):+.2f}] | "
              f"{100*t['cand_acc']:8.2f} {t['delta_pts']:+6.2f} {mc['gain_b']:3d}/{mc['loss_c']:<3d} {mc['p']:6.3f} {min(1,3*mc['p']):5.2f} | "
              f"{100*(tc.mean()-tb):+7.2f}+-{100*tc.std():.2f} [{100*(tc.min()-tb):+.2f},{100*(tc.max()-tb):+.2f}] {int((tc>=t['cand_acc']).sum()):>6d}/10")
        out[name] = {"val_delta": 100 * (vcand - vb), "test_delta": t["delta_pts"], "mcnemar": mc, "ctrl_test_mean_delta": 100 * (tc.mean() - tb), "ctrl_test_sd": 100 * tc.std(),
                     "n_ctrl_ge_cand_test": int((tc >= t["cand_acc"]).sum()), "n_ctrl_ge_cand_val": int((vc >= vcand).sum())}
    else:
        print(f"{name:28s} {'261':>5s} | {'':6s} {100*(vc.mean()-vb):+7.2f}+-{100*vc.std():.2f} [{100*(vc.min()-vb):+.2f},{100*(vc.max()-vb):+.2f}] | {'':8s} {'':6s} {'':7s} {'':6s} {'':5s} | "
              f"{100*(tc.mean()-tb):+7.2f}+-{100*tc.std():.2f} [{100*(tc.min()-tb):+.2f},{100*(tc.max()-tb):+.2f}]")
        out[name] = {"ctrl_val_mean_delta": 100 * (vc.mean() - vb), "ctrl_test_mean_delta": 100 * (tc.mean() - tb), "ctrl_test_sd": 100 * tc.std()}
# candidate vs its controls, paired on test (McNemar of candidate vs each control; report median p)
print("\nPaired TEST McNemar candidate vs each of its 10 random controls (median b/c, median p):")
for name in finals:
    ms = [mcnemar(P[f"{name}:seed{s}"] == yt, P[name] == yt) for s in range(10)]
    print(f"  {name:28s} median b={np.median([m['gain_b'] for m in ms]):.0f} c={np.median([m['loss_c'] for m in ms]):.0f} median p={np.median([m['p'] for m in ms]):.3f}")
# C2 vs C3 overlap and gate-direction dose on test: C2-ctrl accuracies vs the sign of their effective logit shift
print("\nPer-class TEST changes (n, baseline acc -> candidate acc, gains/losses):")
for name in finals:
    p = P[name]; ch = []
    for c in range(23):
        k = yt == c; g = int(((pb != c) & (p == c) & k).sum()); l = int(((pb == c) & (p != c) & k).sum())
        if g or l: ch.append(f"{CLASSES[c]}({k.sum()}): {100*(pb[k]==c).mean():.1f}->{100*(p[k]==c).mean():.1f} +{g}/-{l}")
    print(f"  {name}: changed preds {int((p!=pb).sum())}\n     " + "\n     ".join(ch))
grp = np.array([c.split("-")[0] for c in CLASSES])
for name in finals:
    p = P[name]; print(f"  {name}: top-level group acc {100*(grp[pb]==grp[yt]).mean():.2f} -> {100*(grp[p]==grp[yt]).mean():.2f}")
json.dump(out, open(OUT + "/p3_summary.json", "w"), indent=1, default=float)
