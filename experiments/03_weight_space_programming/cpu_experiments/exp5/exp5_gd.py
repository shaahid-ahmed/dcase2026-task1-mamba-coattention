"""(a2) 'Stays at/above?': train the pooled-embedding residual r(x) = phi(x) R + b by gradient descent from
ZERO init vs from the CLOSED-FORM init, same data, same budget, frozen Kucukoglu head, 5 folds.
VAL is split 80/20 (stratified, seed=fold): V1 = fit/training data for both arms (the closed-form solve also uses only V1,
with the (target, phi, alpha, s) that proxy A selected on VAL), V2 = early stopping + lr choice. TEST only reported.
Full-batch Adam, 300 steps, lr in {1e-4, 1e-3, 1e-2}."""
import sys, json, numpy as np, torch
EXP5 = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp5"
sys.path.insert(0, EXP5); sys.path.insert(0, EXP5.replace("exp5", "exp"))
from lib5 import head_targets, fit_predict, Phi, mcnemar
from common import data, load, split_idx
from sklearn.model_selection import train_test_split
torch.set_num_threads(8)
ids, A, T, y = data(); PA = json.load(open(EXP5 + "/proxyA_kuc.json"))
STEPS, LRS, EVERY = 300, (1e-4, 1e-3, 1e-2), 10
out = {}
for f in range(5):
    m = load(f); [p.requires_grad_(False) for p in m.parameters()]
    fn = lambda a, t: m(audio_emb=a, text_emb=t)[1]
    va, te = split_idx(f, ids, "val"), split_idx(f, ids, "test")
    v1, v2 = train_test_split(va, test_size=0.2, stratify=y[va], random_state=f)
    out[f] = {}
    for name, mods in (("audio", ("a",)), ("both", ("a", "t"))):
        kt, kp, al, s = PA["folds"][str(f)][name]["cfg"]
        X = {"a": A, "t": T}; phis, inits = {}, {}
        for md in mods:
            tg = head_targets(fn, A[v1], T[v1], y[v1], md)
            _, (phi, R, b) = fit_predict(kt, kp, al, X[md][v1], y[v1], tg, X[md][v1[:1]], seed=f)
            phis[md] = phi; inits[md] = (s * R, s * b)
        F = {md: {sp: torch.tensor(phis[md](X[md][ix])) for sp, ix in (("v1", v1), ("v2", v2), ("te", te))} for md in mods}
        base = {sp: torch.tensor(X[md][ix]) for md in ("a", "t") for sp, ix in ((md + "v1", v1), (md + "v2", v2), (md + "te", te))}
        Y = {sp: torch.tensor(y[ix]) for sp, ix in (("v1", v1), ("v2", v2), ("te", te))}
        def acc(params, sp):
            with torch.no_grad():
                xa = base["a" + sp] + (F["a"][sp] @ params["a"][0] + params["a"][1] if "a" in mods else 0)
                xt = base["t" + sp] + (F["t"][sp] @ params["t"][0] + params["t"][1] if "t" in mods else 0)
                return (fn(xa, xt).argmax(1) == Y[sp]).float().mean().item(), (fn(xa, xt).argmax(1) == Y[sp]).numpy()
        res = {}
        for arm in ("zero", "closed_form"):
            best = None; curves = {}
            for lr in LRS:
                params = {md: [torch.tensor(inits[md][0] if arm == "closed_form" else np.zeros_like(inits[md][0]), requires_grad=True),
                               torch.tensor(inits[md][1] if arm == "closed_form" else np.zeros_like(inits[md][1]), requires_grad=True)] for md in mods}
                opt = torch.optim.Adam([p for md in mods for p in params[md]], lr=lr); curve = []
                for step in range(STEPS + 1):
                    if step % EVERY == 0:
                        a2, _ = acc(params, "v2"); at, okt = acc(params, "te"); curve.append((step, a2, at))
                        if best is None or (round(a2, 6), -step, -lr) > (round(best[1], 6), -best[0], -best[3]): best = (step, a2, at, lr, okt)
                    if step == STEPS: break
                    xa = base["av1"] + (F["a"]["v1"] @ params["a"][0] + params["a"][1] if "a" in mods else 0)
                    xt = base["tv1"] + (F["t"]["v1"] @ params["t"][0] + params["t"][1] if "t" in mods else 0)
                    loss = torch.nn.functional.cross_entropy(fn(xa, xt), Y["v1"]); opt.zero_grad(); loss.backward(); opt.step()
                curves[lr] = curve
            res[arm] = {"test_step0": curves[LRS[0]][0][2], "ES_step": best[0], "ES_lr": best[3], "ES_v2": best[1], "ES_test": best[2],
                        "final_test_at_ES_lr": curves[best[3]][-1][2], "min_test_along_ES_lr_curve": min(c[2] for c in curves[best[3]]),
                        "curve_ES_lr": curves[best[3]], "_ok": best[4]}
        b0 = acc({md: [torch.zeros_like(torch.tensor(inits[md][0])), torch.zeros_like(torch.tensor(inits[md][1]))] for md in mods}, "te")[1]
        for arm in res:
            res[arm]["ES_mcnemar_vs_base"] = mcnemar(b0, res[arm].pop("_ok"))
        out[f][name] = res
        z, c = res["zero"], res["closed_form"]
        print(f"fold {f} {name:5s} cfg={kt},{kp},{al},{s} | base {b0.mean():.4f} | zero: ES@{z['ES_step']} lr{z['ES_lr']} test {z['ES_test']:.4f} final {z['final_test_at_ES_lr']:.4f} "
              f"| CF: step0 {c['test_step0']:.4f} ES@{c['ES_step']} lr{c['ES_lr']} test {c['ES_test']:.4f} final {c['final_test_at_ES_lr']:.4f} min {c['min_test_along_ES_lr_curve']:.4f}", flush=True)
json.dump(out, open(EXP5 + "/gd_continuation.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
