"""Phase 2 step 6.
 (a) H3'+H2: gate shift (w_a=0.444) + label-free bias equalisation on that model's unlabeled val outputs.
 (b) H3'' class-conditional arbitration circuit, fit on TRAIN only: repurpose the least-used tanh unit j of the gate MLP to compute
     s(x) = 0.5*(s_a(fa)+s_t(ft)),  s_b(f) = sum_c r_c <f - mean_b, mu_bc - mean_b>/||mu_bc - mean_b||^2,
     r_c = centred per-predicted-class precision difference (audio - text solo) on TRAIN; gate logit diff += kappa*s(x)
     (tanh kept in its linear regime with a small epsilon). Global mean gate re-set to 0.444 on TRAIN. kappa set label-free so that
     the TRAIN sd of the audio gate is 0.05 or 0.10 (baseline sd 0.028)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model(); prior = np.bincount(Y["train"], minlength=23) / len(Y["train"])
note("Step 6: (a) H3' gate 0.444 + H2 equalise; (b) H3'' TRAIN-fit class-conditional gate circuit (one repurposed gate unit), kappa from TRAIN gate sd 0.05 / 0.10.")

def set_mean_gate(m, target):
    lo, hi = -4.0, 4.0
    for _ in range(40):
        mid = (lo + hi) / 2; m2 = clone(m)
        with torch.no_grad(): m2.fusion.attention[2].bias.add_(torch.tensor([mid / 2, -mid / 2]))
        _, act = run(m2, "train", capture=True); g = float(act["gate"][:, 0].mean())
        lo, hi = (mid, hi) if g < target else (lo, mid)
    return m2, g, float(act["gate"][:, 0].std())

# (a)
mg, g, _ = set_mean_gate(m0, 0.444)
d = equalise_bias(run(mg, "val"), prior); np.save(OUT + "/delta_equalise_gate0444.npy", d)
val_eval(final_bias_add(mg, d), "H3'+H2: gate w_a=0.444 + equalise_bias", f"gate bias shift (2) + final bias delta (23), |delta|max={np.abs(d).max():.3f}", m0=m0)

# (b) circuit from TRAIN
_, act = run(m0, "train", capture=True); ytr = Y["train"]
tr = np.load(OUT + "/p1_train_acts.npz"); pa, pt = tr["la"].argmax(1), tr["lt"].argmax(1)
def prec(p): return np.array([(ytr[p == c] == c).mean() if (p == c).any() else 0.0 for c in range(23)])
r = prec(pa) - prec(pt); r = r - r.mean()
def scorer(F):
    mb = F.mean(0); M = np.stack([F[ytr == c].mean(0) for c in range(23)]) - mb
    G = (r[:, None] * M / (M ** 2).sum(1, keepdims=True)).sum(0)      # direction
    return G, -G @ mb
Ga, ga0 = scorer(act["fa"]); Gt, gt0 = scorer(act["ft"])
g_vec = 0.5 * np.concatenate([Ga, Gt]); g0 = 0.5 * (ga0 + gt0)
s_tr = np.concatenate([act["fa"], act["ft"]], 1) @ g_vec + g0
print("TRAIN s(x): sd", s_tr.std(), " corr with (audio right - text right) on one-right clips:",
      np.corrcoef(s_tr[(pa == ytr) ^ (pt == ytr)], (pa == ytr)[(pa == ytr) ^ (pt == ytr)])[0, 1])
# least-used gate unit on TRAIN
W1 = m0.fusion.attention[0].weight.detach().numpy(); b1 = m0.fusion.attention[0].bias.detach().numpy()
W2 = m0.fusion.attention[2].weight.detach().numpy()
h = np.tanh(np.concatenate([act["fa"], act["ft"]], 1) @ W1.T + b1); contrib = (W2[0] - W2[1]) ** 2 * h.var(0)
j = int(contrib.argmin()); print("repurposed gate unit", j, "contribution var", contrib[j], "(max", contrib.max(), ")")
eps = 0.05 / (np.abs(s_tr).max() + 1e-9)
X = np.concatenate([act["fa"], act["ft"]], 1); b2 = m0.fusion.attention[2].bias.detach().numpy()
def gate_np(kappa, D):
    W1e, b1e, W2e = W1.copy(), b1.copy(), W2.copy()
    W1e[j] = eps * g_vec; b1e[j] = eps * g0; W2e[0, j] = kappa / (2 * eps); W2e[1, j] = -kappa / (2 * eps)
    l = np.tanh(X @ W1e.T + b1e) @ W2e.T + b2 + np.array([D / 2, -D / 2])
    return 1 / (1 + np.exp(-(l[:, 0] - l[:, 1])))
def solve_D(kappa, target=0.444):
    lo, hi = -4.0, 4.0
    for _ in range(50):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if gate_np(kappa, mid).mean() < target else (lo, mid)
    return mid
for target_sd in (0.05, 0.10):
    lo, hi = 0.0, 50.0
    for _ in range(40):                     # label-free: kappa s.t. TRAIN gate sd == target_sd (mean held at 0.444)
        mid = (lo + hi) / 2; sd = gate_np(mid, solve_D(mid)).std(); lo, hi = (mid, hi) if sd < target_sd else (lo, mid)
    kappa = mid; D = solve_D(kappa)
    m1 = clone(m0)
    with torch.no_grad():
        m1.fusion.attention[0].weight[j] = torch.tensor(eps * g_vec, dtype=torch.float32)
        m1.fusion.attention[0].bias[j] = float(eps * g0)
        m1.fusion.attention[2].weight[0, j] = float(kappa / (2 * eps)); m1.fusion.attention[2].weight[1, j] = float(-kappa / (2 * eps))
        m1.fusion.attention[2].bias.add_(torch.tensor([D / 2, -D / 2], dtype=torch.float32))
    _, a2 = run(m1, "train", capture=True); gm, gsd = float(a2["gate"][:, 0].mean()), float(a2["gate"][:, 0].std())
    val_eval(m1, f"H3'':class-cond gate sd={target_sd}", f"unit {j} of fusion.attention.0 repurposed (257) + W2[:,{j}] (2) + gate bias (2); kappa={kappa:.2f} TRAIN gate mean {gm:.3f} sd {gsd:.3f}", m0=m0)
    torch.save(m1.state_dict(), OUT + f"/cand_condgate_sd{target_sd}.pt")
