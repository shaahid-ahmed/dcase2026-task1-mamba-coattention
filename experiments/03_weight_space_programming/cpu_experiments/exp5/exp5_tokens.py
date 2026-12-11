"""(b) Real HTS-AT tokens, 400-clip subset (CP-JKU fold 0: 200 VAL for fitting/selection, 200 TEST for reporting;
each 100 single-window + 100 multi-window). Encoder/head = CP-JKU B0 no-prior run (seed 865021).
1) zero-init property of M1 / C1a / C1b / C1c on real tokens (bit-exact), and gradient flow at step 0;
2) closed-form solve of the readout (out-proj) on FROZEN features from the module at random init
   (Mamba stack + attention pool for M1; pool only for C1a; transformer for C1b; within-window Mamba for C1c),
   plus token/window statistics and the pooled embedding itself as controls; targets in the 512-d audio space;
   (target, alpha, s) chosen by 5-fold cross-fitting on the 200 VAL clips; evaluated once on the 200 TEST clips."""
import sys, time, json, numpy as np, torch
EXP5 = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp5"
MODS = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/modifications"
sys.path.insert(0, EXP5); sys.path.insert(0, MODS)
from lib5 import head_targets, centroid_target, ridge, mcnemar, logits_of, ALPHAS, SCALES
from mamba_block import BiMambaEncoder, lengths_to_mask
from controls import C1aAttentionPool, C1bTransformer, C1cWithinWindowMamba, _attention_pool
from sklearn.model_selection import StratifiedKFold
torch.set_num_threads(8)
d = np.load(EXP5 + "/tokens/cpjku_f0_subset.npz")
TOK = torch.tensor(d["tok32"]); L = torch.tensor(d["L"]); y = d["y"]; W = d["W"]; split = d["split"]
ZA = d["z"][:, :512].copy(); ZT = d["z"][:, 512:].copy()
head = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.GELU(), torch.nn.Dropout(0.0), torch.nn.Linear(1024, 23))
head.load_state_dict(torch.load(EXP5 + "/tokens/cpjku_nollm_head.pt", weights_only=True)); head.eval()
fn = lambda a, t: head(torch.cat([a, t], 1))
va, te = np.where(split == "val")[0], np.where(split == "test")[0]
out = {"n_val": int(len(va)), "n_test": int(len(te))}

def build(kind, seed):
    torch.manual_seed(seed)
    m = {"M1": lambda: BiMambaEncoder(token_dim=768, clap_audio_dim=512),
         "C1a": lambda: C1aAttentionPool(768, clap_audio_dim=512),
         "C1b": lambda: C1bTransformer(768, clap_audio_dim=512, max_len=96),
         "C1c": lambda: C1cWithinWindowMamba(768, steps_per_window=32, clap_audio_dim=512)}[kind]()
    return m.eval()

def pooled_features(kind, m, tok, lens):
    """Input of the zero-init readout (the 256-d attention-pooled vector), for the module at its current weights."""
    mask = lengths_to_mask(lens, tok.shape[1])
    if kind == "M1":
        x = m.encode_sequence(tok, lens)
    elif kind == "C1a":
        x = m.in_proj(m.in_norm(tok))
    elif kind == "C1b":
        x = m.final_norm(m.encoder(m.pos_encoding(m.in_proj(m.in_norm(tok))), src_key_padding_mask=~mask))
    else:  # C1c: replicate forward up to the pool
        b, l, c = tok.shape; spw = m.steps_per_window; nw = (l + spw - 1) // spw
        xx = m.in_proj(m.in_norm(tok)).view(b * nw, spw, -1); wm = mask.view(b * nw, spw)
        for layer in m.layers: xx = layer(xx, wm, wm.sum(1).clamp(min=1))
        x = m.final_norm(xx).view(b, nw * spw, -1)[:, :l]
    return _attention_pool(x, mask, m.pool_query, m.pool_proj)

# ---- 1) zero-init property on real tokens + step-0 gradient flow ----------------------------------------------
zi = {}
for kind in ("M1", "C1a", "C1b", "C1c"):
    m = build(kind, 0); t0 = time.time(); outs = []
    with torch.no_grad():
        for i in range(0, 400, 50):
            corr, _ = m(TOK[i:i + 50], L[i:i + 50], torch.tensor(ZA[i:i + 50])); outs.append(corr)
    corr = torch.cat(outs); el = time.time() - t0
    zi[kind] = {"max_abs_diff_vs_B0_embedding": float((corr - torch.tensor(ZA)).abs().max()), "bit_exact": bool(torch.equal(corr, torch.tensor(ZA))),
                "params": int(sum(p.numel() for p in m.parameters())), "cpu_ms_per_clip_fwd": 1000 * el / 400}
    print(kind, zi[kind], flush=True)
out["zero_init"] = zi

def grad_report(m, idx):
    m.zero_grad(); tok, lens = TOK[idx], L[idx]
    corr, _ = m(tok, lens, torch.tensor(ZA[idx]))
    loss = torch.nn.functional.cross_entropy(fn(corr, torch.tensor(ZT[idx])), torch.tensor(y[idx])); loss.backward()
    g_read = float(sum(p.grad.norm() ** 2 for n, p in m.named_parameters() if n.startswith("readout")) ** 0.5)
    ups = [(n, p.grad) for n, p in m.named_parameters() if not n.startswith("readout")]
    g_up = float(sum((g.norm() ** 2 if g is not None else torch.tensor(0.0)) for _, g in ups) ** 0.5)
    n_nonzero = sum(int(g is not None and bool((g != 0).any())) for _, g in ups)
    return {"loss": float(loss), "grad_norm_readout": g_read, "grad_norm_upstream": g_up, "upstream_tensors_with_nonzero_grad": n_nonzero, "upstream_tensors": len(ups)}

gidx = va[np.random.default_rng(0).choice(len(va), 64, replace=False)]

# ---- 2) closed-form readout on frozen features ---------------------------------------------------------------
tg_all = head_targets(fn, ZA, ZT, y, "a")          # per-clip grad / gn targets (no cross-clip info)
feats = {"pooled_emb(no tokens)": ZA}
with torch.no_grad():
    mask = lengths_to_mask(L, 96).unsqueeze(-1).float(); n = mask.sum(1)
    mean = (TOK * mask).sum(1) / n; mx = TOK.masked_fill(mask == 0, -1e9).max(1).values
    sd = (((TOK - mean[:, None]) ** 2 * mask).sum(1) / n).sqrt()
    feats["token_stats(mean,max,std)"] = torch.cat([mean, mx, sd], 1).numpy()
    win = torch.tensor(d["win"]); wmask = (torch.arange(3)[None] < torch.tensor(W)[:, None]).unsqueeze(-1)
    feats["window_stats(mean,max of per-window emb)"] = torch.cat([torch.tensor(ZA), win.masked_fill(~wmask, -1e9).max(1).values], 1).numpy()
    for kind in ("M1", "C1a", "C1b", "C1c"):
        for seed in ((0, 1, 2) if kind == "M1" else (0,)):
            m = build(kind, seed)
            feats[f"{kind}_init_seed{seed}"] = torch.cat([pooled_features(kind, m, TOK[i:i + 50], L[i:i + 50]) for i in range(0, 400, 50)]).numpy()

def cv_select(F, yfit_targets_y, idx, seed=0):
    yy = yfit_targets_y; table = {}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, np.minimum(W[idx], 2)))  # 23 classes too sparse to stratify on y
    for kt in ("grad", "gn", "centroid"):
        for al in ALPHAS:
            res = np.zeros((len(idx), 512), np.float32)
            for fi, ev in folds:
                gi, ge = idx[fi], idx[ev]
                D = centroid_target(ZA[gi], yy[fi], ZA[gi], yy[fi]) if kt == "centroid" else tg[kt][fi]
                R, b = ridge(F[gi], D, al); res[ev] = F[ge] @ R + b
            for s in SCALES:
                table[(kt, al, s)] = float((logits_of(fn, ZA[idx] + s * res, ZT[idx]).argmax(1) == y[idx]).mean())
    best = max(table, key=lambda k: (round(table[k], 6), -k[2], k[1]))
    return best, table

def fit_apply(F, cfg, yv, tgv):
    kt, al, s = cfg
    D = centroid_target(ZA[va], yv, ZA[va], yv) if kt == "centroid" else tgv[kt]
    R, b = ridge(F[va], D, al); return R, b

base_ok = logits_of(fn, ZA[te], ZT[te]).argmax(1) == y[te]
out["base_test_acc"] = float(base_ok.mean()); out["base_by_W"] = {g: float(base_ok[m].mean()) for g, m in (("W1", W[te] == 1), ("W2+", W[te] >= 2))}
rows = {}
tg = {k: tg_all[k][va] for k in ("grad", "gn")}
for name, F in feats.items():
    best, table = cv_select(F, y[va], va)
    R, b = fit_apply(F, best, y[va], tg); s = best[2]
    new_ok = logits_of(fn, ZA[te] + s * (F[te] @ R + b), ZT[te]).argmax(1) == y[te]
    r = {"cfg": list(best), "cv_val_base": table[(best[0], best[1], 0.0)], "cv_val_best": table[best],
         "test_delta_pts": 100 * float(new_ok.mean() - base_ok.mean()), "mcnemar": mcnemar(base_ok, new_ok),
         "W1_delta_pts": 100 * float(new_ok[W[te] == 1].mean() - base_ok[W[te] == 1].mean()), "W1_mcnemar": mcnemar(base_ok[W[te] == 1], new_ok[W[te] == 1]),
         "W2+_delta_pts": 100 * float(new_ok[W[te] >= 2].mean() - base_ok[W[te] >= 2].mean()), "W2+_mcnemar": mcnemar(base_ok[W[te] >= 2], new_ok[W[te] >= 2])}
    if s > 0:
        rr, sh = [], []
        for k in range(10):
            g = np.random.default_rng(100 + k); Rr = g.standard_normal(R.shape).astype(np.float32); Rr *= np.linalg.norm(R) / np.linalg.norm(Rr)
            br = g.standard_normal(b.shape).astype(np.float32); br *= np.linalg.norm(b) / np.linalg.norm(br)
            rr.append((logits_of(fn, ZA[te] + s * (F[te] @ Rr + br), ZT[te]).argmax(1) == y[te]).mean())
        for k in range(5):
            ysh = np.random.default_rng(200 + k).permutation(y[va]); tsh = head_targets(fn, ZA[va], ZT[va], ysh, "a")
            R2, b2 = fit_apply(F, best, ysh, {kk: tsh[kk] for kk in ("grad", "gn")})
            sh.append((logits_of(fn, ZA[te] + s * (F[te] @ R2 + b2), ZT[te]).argmax(1) == y[te]).mean())
        r["random_readout_same_norm_delta_pts"] = [100 * float(np.mean(rr) - base_ok.mean()), 100 * float(np.std(rr))]
        r["shuffled_labels_same_cfg_delta_pts"] = [100 * float(np.mean(sh) - base_ok.mean()), 100 * float(np.std(sh))]
    rows[name] = r
    print(f"{name:42s} cfg={best} cvVal {r['cv_val_base']:.3f}->{r['cv_val_best']:.3f} | TEST {r['test_delta_pts']:+.1f} pts "
          f"(b={r['mcnemar']['gain_b']} c={r['mcnemar']['loss_c']} p={r['mcnemar']['p']:.2f}) W1 {r['W1_delta_pts']:+.1f} W2+ {r['W2+_delta_pts']:+.1f} "
          f"| rand {r.get('random_readout_same_norm_delta_pts', ['-'])[0]} shuf {r.get('shuffled_labels_same_cfg_delta_pts', ['-'])[0]}", flush=True)
    if name == "M1_init_seed0":
        # step-0 gradient flow: zero-init readout vs the closed-form readout just solved (target cfg from VAL)
        m = build("M1", 0); gz = grad_report(m, gidx)
        with torch.no_grad():
            m.readout.weight.copy_(torch.tensor(s * R.T)); m.readout.bias.copy_(torch.tensor(s * b))
        gc = grad_report(m, gidx)
        out["grad_flow_step0"] = {"zero_init": gz, "closed_form_init": gc}; print("grad flow", out["grad_flow_step0"], flush=True)
out["closed_form_readout"] = rows
json.dump(out, open(EXP5 + "/tokens_subset_results.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
