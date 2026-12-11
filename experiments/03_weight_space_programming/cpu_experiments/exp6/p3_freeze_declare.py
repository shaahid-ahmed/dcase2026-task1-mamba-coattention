"""Freeze the 3 final candidates (state_dicts + md5), describe edits, declare them in the ledger BEFORE any test evaluation.
Reconstructs each edit deterministically from TRAIN-only quantities and checks it reproduces the logged VAL accuracy (no new VAL eval:
we compare VAL predictions to the saved valpred_XX.npy of the original ledgered evaluation)."""
import sys, hashlib; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model()

def set_mean_gate(m, target):
    lo, hi = -4.0, 4.0
    for _ in range(40):
        mid = (lo + hi) / 2; m2 = clone(m)
        with torch.no_grad(): m2.fusion.attention[2].bias.add_(torch.tensor([mid / 2, -mid / 2]))
        _, act = run(m2, "train", capture=True); g = float(act["gate"][:, 0].mean())
        lo, hi = (mid, hi) if g < target else (lo, mid)
    return m2

C = {}
C["C1_inputscale_s0.649"] = (input_scale(m0, 0.649, 0.649), 4,
    "H1 (pre-registered, a priori s=E[keep]=0.649 from mask_pct=0.7 code): input_norm running_mean/=s, running_var=(rv+eps)/s^2-eps, both branches. "
    "2048 buffer scalars (0 trainable params); 1 effective DOF.")
C["C2_gateshift_wa0.444"] = (set_mean_gate(m0, 0.444), 18,
    "H3' global re-weighting toward text: fusion.attention.2.bias += [D/2,-D/2], D set label-free so TRAIN mean audio gate = 0.444 "
    "(target taken from val eval #15's contribution ratio; selected among w_a in {.482,.444,.40}). 2 scalars; 1 effective DOF.")
mc = clone(m0); mc.load_state_dict(torch.load(OUT + "/cand_condgate_sd0.05.pt"))
C["C3_condgate_sd0.05"] = (mc, 22,
    "H3'' = C2-style global shift (mean gate .444) + TRAIN-fit class-conditional arbitration circuit in repurposed (dead) gate unit 77 "
    "(fusion.attention.0.weight[77] 256, .bias[77] 1, fusion.attention.2.weight[:,77] 2, fusion.attention.2.bias 2 = 261 scalars); "
    "kappa set label-free (TRAIN gate sd 0.05). Best VAL of all 23 evals (winner's-curse risk).")
finals = {}
for name, (m, k, desc) in C.items():
    pv = run(m, "val").argmax(1); ref = np.load(OUT + f"/valpred_{k:02d}.npy")
    assert (pv == ref).all(), f"{name} does not reproduce eval #{k}"
    p = OUT + f"/final_{name}.pt"; torch.save(m.state_dict(), p); h = hashlib.md5(open(p, "rb").read()).hexdigest()
    dr = diff_report(m0, m); ntr = n_params(m0, True)
    finals[name] = {"desc": desc, "val_eval": k, "file": p, "md5": h, "edit": dr,
                    "n_trainable_changed": sum(v for t, v in dr["tensors"].items() if "running_" not in t), "n_trainable_total": ntr}
    print(name, "reproduces val eval", k, "| changed", dr["n_scalars_changed"], "frac", f"{dr['frac_of_all_float_scalars']:.2e}", dr["tensors"])
note("Exploration stopped at 23/60 VAL evals: all gains are within VAL selection noise (best +0.91 pts, uncorrected McNemar p=0.020, "
     "Bonferroni over 23 evals ~0.46). Declaring 3 finals; test thresholds: Bonferroni alpha=0.05/3 per candidate. Phase-3 controls: 10 random "
     "same-size/same-type edits per candidate (C1: per-dim random-sign log-scale with identical |log s|; C2: same-norm random direction of the 2-scalar "
     "gate-bias edit; C3: random circuit direction (same norms) + same-norm random gate-bias direction; plus C3-secondary: random circuit with C3's own "
     "global shift), on VAL (logged as controls, not selection) and TEST, + unedited baseline.")
declare_finals(finals)
