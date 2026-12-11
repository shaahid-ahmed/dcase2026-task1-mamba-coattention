"""Experiment 4 helpers: checkpoint loading, permutation spec for Kucukoglu BaseClassifier,
weight matching / activation matching (Git Re-Basin style), BN reset, evaluation."""
import sys, os, csv, copy, numpy as np, torch
from scipy.optimize import linear_sum_assignment
S = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad"
sys.path.insert(0, S + "/exp")
from common import data, BaseClassifier  # noqa
torch.set_num_threads(8)
MO = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/kucukoglu/model_outputs"
V_BASE = "model_output"
V_SAME = ["model_output", "model_output_mixup03", "model_output_xswap_noise", "model_output_mixup02_hloss07"]
V_BAL = "model_output_balanced_med"
SHORT = {"model_output": "base", "model_output_mixup03": "mix03", "model_output_xswap_noise": "xswap",
         "model_output_mixup02_hloss07": "mix02h07", "model_output_balanced_med": "balmed"}

_D = None
def D():
    global _D
    if _D is None:
        ids, A, T, y = data()
        _D = dict(ids=ids, A=torch.tensor(A), T=torch.tensor(T), y=np.asarray(y))
    return _D

def splits(variant, fold, mode="both"):
    """index arrays (into ids) for train/val/test restricted to BSD10k clips"""
    ids = D()["ids"]; pos = {int(s): i for i, s in enumerate(ids)}
    out = {"train": [], "val": [], "test": []}
    for r in csv.DictReader(open(f"{MO}/{variant}/{mode}/fold_{fold}/splits.csv")):
        i = pos.get(int(r["index"]))
        if i is not None: out[r["split"]].append(i)
    return {k: np.array(sorted(set(v))) for k, v in out.items()}

def ckpt(variant, fold, mode="both"):
    sd = torch.load(f"{MO}/{variant}/{mode}/fold_{fold}/best_model.pth", map_location="cpu", weights_only=False)
    return sd["model_state"], sd["config"]

def shared_sd(variant, fold, mode="both"):
    """state dict restricted to the 23-class path (drops hierarchical top_class_predictor)"""
    st, _ = ckpt(variant, fold, mode)
    return {k: v.clone().float() if v.is_floating_point() else v.clone() for k, v in st.items() if not k.startswith("top_class_predictor")}

def make_model(mode="both"):
    return BaseClassifier(hidden_size=128, num_classes=23, emb_size_audio=512,
                          emb_size_text=512 if mode == "both" else 0, dropout=0.1,
                          use_batch_norm=True, mode=mode)

def build(sd, mode="both"):
    m = make_model(mode); m.load_state_dict(sd); m.eval(); return m

@torch.no_grad()
def logits(m, idx, mode="both"):
    d = D(); a = d["A"][idx]
    t = d["T"][idx] if mode == "both" else None
    return m(audio_emb=a, text_emb=t)[1]

def acc(lg, idx):
    return float((lg.argmax(1).numpy() == D()["y"][idx]).mean() * 100)

@torch.no_grad()
def bn_reset(sd, train_idx, mode="both"):
    """Recompute BN running stats on clean train-split embeddings (full batch, no weight update)."""
    m = make_model(mode); m.load_state_dict(sd); m.eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm1d):
            mod.reset_running_stats(); mod.momentum = None; mod.train()
    logits(m, train_idx, mode)
    m.eval(); return {k: v.clone() for k, v in m.state_dict().items()}

# ---------------- permutation spec ----------------
def perm_spec(mode="both"):
    """key -> tuple of perm-group per axis. 'FUSE2' = P_fuse applied to both halves of the concat input."""
    sp = {}
    def lin(name, out_g, in_g):
        sp[name + ".weight"] = (out_g, in_g); sp[name + ".bias"] = (out_g,)
    def bn(name, g):
        for s in ("weight", "bias", "running_mean", "running_var"): sp[f"{name}.{s}"] = (g,)
    mods = ["audio"] + (["text"] if mode == "both" else [])
    for m in mods:
        p = f"{m}_emb_extractor"; R = f"res_{m}"
        bn(f"{p}.input_norm", None)
        lin(f"{p}.input_projection.0", R, None)
        for i in range(3):
            B = f"blk_{m}{i}"
            lin(f"{p}.residual_blocks.{i}.linear1", B, R); bn(f"{p}.residual_blocks.{i}.norm1", B)
            lin(f"{p}.residual_blocks.{i}.linear2", R, B); bn(f"{p}.residual_blocks.{i}.norm2", R)
        lin(f"{p}.output_projection.0", f"op_{m}", R)
        lin(f"{p}.output_projection.3", "fuse", f"op_{m}")
        bn(f"{p}.output_norm", "fuse")
    if mode == "both":
        lin("fusion.attention.0", "att", "FUSE2")
        lin("fusion.attention.2", None, "att")
    lin("latent_projector.0", "l1", "fuse"); lin("latent_projector.3", "l2", "l1"); lin("latent_projector.6", "l3", "l2")
    for j in range(2):
        lin(f"residual_classifier.{j}.linear1", f"rc{j}", "l3"); bn(f"residual_classifier.{j}.norm1", f"rc{j}")
        lin(f"residual_classifier.{j}.linear2", "l3", f"rc{j}"); bn(f"residual_classifier.{j}.norm2", "l3")
    lin("class_predictor.0", "c", "l3"); lin("class_predictor.3", None, "c")
    return sp

def _idx(g, perms):
    if g == "FUSE2":
        p = perms["fuse"]; return torch.cat([p, p + len(p)])
    return perms[g]

def apply_perm(sd, perms, spec):
    out = {}
    for k, v in sd.items():
        if k in spec:
            w = v
            for ax, g in enumerate(spec[k]):
                if g is not None: w = w.index_select(ax, _idx(g, perms))
            out[k] = w.clone()
        else:
            out[k] = v.clone()
    return out

def group_sizes(sd, spec):
    gs = {}
    for k, axes in spec.items():
        for ax, g in enumerate(axes):
            if g is not None and g != "FUSE2": gs[g] = sd[k].shape[ax]
    return gs

def identity_perms(sd, spec):
    return {g: torch.arange(n) for g, n in group_sizes(sd, spec).items()}

# Matching cost uses learnable weights/biases only. (v1 also included BN running_mean; its large magnitudes
# dominated the cost: on fold 0, where members share an init, v1 WM returned only 23% identity units and
# lowered first-layer corr 0.36->0.19; weight/bias only returns 100% identity there. v1 outputs kept as *_v1.)
COST_SUFFIX = ("weight", "bias")

def weight_matching(sd_a, sd_b, spec, max_iter=100, seed=0):
    """Git Re-Basin weight matching: find perms of B maximizing sum <W_a, P W_b P'>."""
    rng = np.random.default_rng(seed)
    perms = identity_perms(sd_a, spec); groups = sorted(perms)
    for it in range(max_iter):
        changed = False
        for g in rng.permutation(groups):
            n = len(perms[g]); C = torch.zeros(n, n)
            for k, axes in spec.items():
                if not k.endswith(COST_SUFFIX): continue
                for ax, gg in enumerate(axes):
                    if gg not in (g, "FUSE2" if g == "fuse" else "__"): continue
                    wa, wb = sd_a[k], sd_b[k]
                    for ax2, g2 in enumerate(axes):  # permute other axes of B
                        if ax2 != ax and g2 is not None: wb = wb.index_select(ax2, _idx(g2, perms))
                    if gg == "FUSE2":  # split concat axis in two halves
                        for h in range(2):
                            sa = wa.narrow(ax, h * n, n).movedim(ax, 0).reshape(n, -1)
                            sb = wb.narrow(ax, h * n, n).movedim(ax, 0).reshape(n, -1)
                            C += sa @ sb.T
                    else:
                        C += wa.movedim(ax, 0).reshape(n, -1) @ wb.movedim(ax, 0).reshape(n, -1).T
            r, c = linear_sum_assignment(C.numpy(), maximize=True)
            newp = torch.tensor(c)
            old = C[torch.arange(n), perms[g]].sum(); new = C[torch.arange(n), newp].sum()
            if new > old + 1e-6:
                perms[g] = newp; changed = True
        if not changed: break
    return perms

# ---------------- activation matching ----------------
def _hook_points(m, mode):
    """group -> list of modules whose forward OUTPUT carries that group's units"""
    hp = {}
    for mm in ["audio"] + (["text"] if mode == "both" else []):
        e = getattr(m, f"{mm}_emb_extractor")
        hp[f"res_{mm}"] = [e.input_projection] + list(e.residual_blocks)
        for i in range(3): hp[f"blk_{mm}{i}"] = [e.residual_blocks[i].norm1]
        hp[f"op_{mm}"] = [e.output_projection[1]]
        hp.setdefault("fuse", []).append(e.output_norm)
    if mode == "both": hp["att"] = [m.fusion.attention[1]]
    lp = m.latent_projector
    hp["l1"] = [lp[1]]; hp["l2"] = [lp[4]]; hp["l3"] = [lp[7]] + list(m.residual_classifier)
    for j in range(2): hp[f"rc{j}"] = [m.residual_classifier[j].norm1]
    hp["c"] = [m.class_predictor[1]]
    return hp

@torch.no_grad()
def collect_acts(sd, idx, mode):
    m = build(sd, mode); hp = _hook_points(m, mode); store = {g: [] for g in hp}; hs = []
    for g, mods in hp.items():
        for mod in mods:
            hs.append(mod.register_forward_hook(lambda mod, i, o, g=g: store[g].append(o.detach().clone())))
    logits(m, idx, mode)
    for h in hs: h.remove()
    return {g: torch.cat(v, 0) for g, v in store.items()}  # stack positions along sample axis

def activation_matching(sd_a, sd_b, idx, mode):
    xa, xb = collect_acts(sd_a, idx, mode), collect_acts(sd_b, idx, mode)
    perms = {}
    for g in xa:
        a = (xa[g] - xa[g].mean(0)) / (xa[g].std(0) + 1e-6)
        b = (xb[g] - xb[g].mean(0)) / (xb[g].std(0) + 1e-6)
        C = (a.T @ b) / a.shape[0]
        r, c = linear_sum_assignment(C.numpy(), maximize=True)
        perms[g] = torch.tensor(c)
    return perms

# ---------------- arithmetic ----------------
def lerp(sds, ws):
    out = {}
    for k in sds[0]:
        if sds[0][k].is_floating_point(): out[k] = sum(w * s[k] for w, s in zip(ws, sds))
        else: out[k] = sds[0][k].clone()
    return out

def noise_like_delta(sd_ref, sd_other, seed, spec):
    """sd_ref + Gaussian noise whose per-tensor L2 norm equals ||sd_other - sd_ref|| (learnable params only;
    BN running stats copied from sd_ref)."""
    g = torch.Generator().manual_seed(seed); out = {}
    for k, v in sd_ref.items():
        if v.is_floating_point() and not ("running_" in k):
            dn = (sd_other[k] - v).norm()
            e = torch.randn(v.shape, generator=g); out[k] = v + e / (e.norm() + 1e-12) * dn
        else:
            out[k] = v.clone()
    return out

def flat(sd, keys=None):
    keys = keys or [k for k in sd if sd[k].is_floating_point() and "running_" not in k]
    return torch.cat([sd[k].flatten() for k in keys])
