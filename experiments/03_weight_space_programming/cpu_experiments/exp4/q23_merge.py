"""Q2 (uniform weight averaging vs best single vs logit ensemble) and Q3 (permutation alignment + interpolation paths).
Only checkpoints sharing the SAME fold split are combined; evaluation on that fold's test split; choices selected on val."""
import json, sys, time
from lib4 import *
import torch.nn.functional as F

OUT = S + "/exp4"
rows, interp = [], []
ALPHAS = np.linspace(0, 1, 9)

def ev(sd, s, mode, reset=False):
    if reset: sd = bn_reset(sd, s["train"], mode)
    m = build(sd, mode); lv, lt = logits(m, s["val"], mode), logits(m, s["test"], mode)
    yt = torch.tensor(D()["y"][s["test"]])
    return dict(val=acc(lv, s["val"]), test=acc(lt, s["test"]), test_nll=float(F.cross_entropy(lt, yt)), lt=lt, lv=lv)

def rec(fold, mode, method, r, **kw):
    rows.append(dict(fold=fold, mode=mode, method=method, val=r["val"], test=r["test"], test_nll=r.get("test_nll"), **kw))
    print(f"  f{fold} {mode:5s} {method:42s} val={r['val']:.2f} test={r['test']:.2f}", flush=True)

for mode, members in [("both", V_SAME), ("audio", ["model_output", "model_output_mixup03", "model_output_mixup02_hloss07"])]:
    sp = perm_spec(mode)
    for f in range(5):
        t0 = time.time()
        s = splits(V_BASE, f, mode)
        for v in members:  # verify identical split before combining (leak guard)
            sv = splits(v, f, mode)
            assert all(np.array_equal(sv[k], s[k]) for k in s), (v, f, mode)
        sds = {v: shared_sd(v, f, mode) for v in members}
        base = sds[V_BASE]
        # --- singles
        single = {}
        for v in members:
            r = ev(sds[v], s, mode); single[v] = r; rec(f, mode, f"single:{SHORT[v]}", r)
            rec(f, mode, f"single:{SHORT[v]}+BNreset", ev(sds[v], s, mode, True))
        bv = max(members, key=lambda v: single[v]["val"])
        rec(f, mode, "best_single(val-selected)", single[bv], chosen=SHORT[bv])
        # --- logit ensemble (mean logits)
        lv = torch.stack([single[v]["lv"] for v in members]).mean(0); lt = torch.stack([single[v]["lt"] for v in members]).mean(0)
        rec(f, mode, "logit_ensemble(all members)", dict(val=acc(lv, s["val"]), test=acc(lt, s["test"]),
            test_nll=float(F.cross_entropy(lt, torch.tensor(D()["y"][s["test"]])))))
        # --- weight-space merges, anchor = baseline
        aligned = {"none": [sds[v] for v in members]}
        wm_perms = {v: weight_matching(base, sds[v], sp) for v in members if v != V_BASE}
        aligned["WM"] = [base] + [apply_perm(sds[v], wm_perms[v], sp) for v in members if v != V_BASE]
        am_perms = {v: activation_matching(base, sds[v], s["train"], mode) for v in members if v != V_BASE}
        aligned["AM"] = [base] + [apply_perm(sds[v], am_perms[v], sp) for v in members if v != V_BASE]
        merged_val = {}
        for al, L in aligned.items():
            avg = lerp(L, [1 / len(L)] * len(L))
            for reset in (False, True):
                name = f"avg[{al}]" + ("+BNreset" if reset else "+BNavg")
                r = ev(avg, s, mode, reset); rec(f, mode, name, r); merged_val[name] = r
                # matched-norm random-noise control around the anchor (same per-tensor perturbation norm)
                nz = [ev(noise_like_delta(base, avg, seed, sp), s, mode, reset) for seed in range(3)]
                rec(f, mode, f"noise_ctrl(norm of {name})", dict(val=np.mean([x["val"] for x in nz]), test=np.mean([x["test"] for x in nz]),
                    test_nll=np.mean([x["test_nll"] for x in nz])),
                    pert_rel_norm=float((flat(avg) - flat(base)).norm() / flat(base).norm()))
        bm = max(merged_val, key=lambda k: merged_val[k]["val"])
        rec(f, mode, "best_weight_merge(val-selected)", merged_val[bm], chosen=bm)
        # --- extended set incl. balanced_med (same test/val split, train = BSD10k train + 813 BSD35k-CS clips)
        if mode == "both":
            sb = splits(V_BAL, f, mode); assert all(np.array_equal(sb[k], s[k]) for k in s)
            ext = shared_sd(V_BAL, f, mode); rb = ev(ext, s, mode); rec(f, mode, "single:balmed", rb)
            lv2 = (lv * len(members) + rb["lv"]) / (len(members) + 1); lt2 = (lt * len(members) + rb["lt"]) / (len(members) + 1)
            rec(f, mode, "ext5:logit_ensemble", dict(val=acc(lv2, s["val"]), test=acc(lt2, s["test"])))
            L5n = aligned["none"] + [ext]; L5w = aligned["WM"] + [apply_perm(ext, weight_matching(base, ext, sp), sp)]
            for al, L in [("none", L5n), ("WM", L5w)]:
                for reset in (False, True):
                    rec(f, mode, f"ext5:avg[{al}]" + ("+BNreset" if reset else "+BNavg"), ev(lerp(L, [0.2] * 5), s, mode, reset))
        # --- Q3 interpolation paths (both mode only), anchor base -> other
        if mode == "both":
            for v in members[1:]:
                for al, other in [("none", sds[v]), ("WM", apply_perm(sds[v], wm_perms[v], sp)), ("AM", apply_perm(sds[v], am_perms[v], sp))]:
                    for reset in (False, True):
                        for a in ALPHAS:
                            r = ev(lerp([base, other], [1 - a, a]), s, mode, reset)
                            interp.append(dict(fold=f, pair=f"base-{SHORT[v]}", align=al, bn="reset" if reset else "interp",
                                               alpha=float(a), val=r["val"], test=r["test"], test_nll=r["test_nll"]))
        print(f"fold {f} {mode} done in {time.time()-t0:.0f}s", flush=True)
        json.dump(dict(rows=rows, interp=interp), open(OUT + "/q23_results.json", "w"))
import pandas as pd
pd.DataFrame(rows).to_csv(OUT + "/q23_rows.csv", index=False); pd.DataFrame(interp).to_csv(OUT + "/q3_interp.csv", index=False)
print("done")
