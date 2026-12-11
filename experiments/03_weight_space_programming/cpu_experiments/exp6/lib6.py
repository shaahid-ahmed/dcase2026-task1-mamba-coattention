"""Experiment 6: LLM-in-the-loop weight-space programming on the Kucukoglu 'both' head, fold 0.

Budget enforcement:
  * val_eval(...)  : one forward pass of a candidate model over the VAL split. Hard cap 60 (EDIT budget).
  * val_control(...): phase-3 random-edit controls on VAL (logged separately, never used for selection).
  * declare_finals(...): must be called (and written to the ledger) before any test_eval of a candidate.
  * test_eval(...) : refuses a candidate that was not declared, refuses a second test eval of the same candidate,
                     refuses more than 3 declared candidates. Controls/baseline on test are logged as such.
Everything is appended to ledger.jsonl (machine) and ledger.txt (human).
"""
import sys, os, json, time, copy, numpy as np, torch
EXP = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad"
OUT = EXP + "/exp6"
sys.path.insert(0, EXP + "/exp")
from common import data, load, split_idx, CLASSES  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

torch.set_num_threads(8)
LEDGER_J = OUT + "/ledger.jsonl"
LEDGER_T = OUT + "/ledger.txt"
VAL_BUDGET = 60
MAX_FINALS = 3
FOLD = 0

_ids, _A, _T, _y = data()
SPL = {s: split_idx(FOLD, _ids, s) for s in ("train", "val", "test")}
A = {s: torch.tensor(_A[i]) for s, i in SPL.items()}
T = {s: torch.tensor(_T[i]) for s, i in SPL.items()}
Y = {s: _y[i] for s, i in SPL.items()}


def base_model():
    return load(FOLD)


def n_params(m, trainable_only=False):
    sd = m.state_dict()
    return sum(v.numel() for k, v in sd.items() if v.is_floating_point() and (not trainable_only or "running_" not in k))


def diff_report(m0, m1):
    """Which tensors / how many scalars differ between two models."""
    s0, s1 = m0.state_dict(), m1.state_dict(); tens = {}; tot = 0
    for k in s0:
        if not s0[k].is_floating_point(): continue
        d = (s0[k] != s1[k]).sum().item()
        if d: tens[k] = int(d); tot += d
    N = n_params(m0)
    return {"n_scalars_changed": int(tot), "frac_of_all_float_scalars": tot / N, "n_total": N, "tensors": tens}


@torch.no_grad()
def run(m, split, capture=False, a=None, t=None):
    """Eval-mode forward. Returns logits (np) and optionally a dict of intermediate activations."""
    m.eval(); a = A[split] if a is None else a; t = T[split] if t is None else t
    fa = m.audio_emb_extractor(a); ft = m.text_emb_extractor(t)
    fused, g = m.fusion(fa, ft)
    acts = {"fa": fa, "ft": ft, "gate": g, "fused": fused}
    z = fused
    for i, layer in enumerate(m.latent_projector):
        z = layer(z)
        if isinstance(layer, torch.nn.LeakyReLU): acts[f"lp{i}"] = z
    for j, b in enumerate(m.residual_classifier):
        z = b(z); acts[f"rc{j}"] = z
    h = m.class_predictor[1](m.class_predictor[0](z)); acts["cp_h"] = h
    lg = m.class_predictor[3](h)
    acts["logits"] = lg
    if capture: return lg.numpy(), {k: v.numpy() for k, v in acts.items()}
    return lg.numpy()


def _ledger_rows():
    if not os.path.exists(LEDGER_J): return []
    return [json.loads(l) for l in open(LEDGER_J)]


def _append(row):
    row["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LEDGER_J, "a") as f: f.write(json.dumps(row, default=float) + "\n")
    _append_text(row)


def _append_text(row):
    with open(LEDGER_T, "a") as f:
        if row["kind"] == "val":
            f.write(f"[VAL #{row['n']:02d}] {row['name']:<40s} acc={100*row['acc']:.2f}  d={row['delta_pts']:+.2f}pts  "
                    f"chg={row['n_pred_changed']}  edit={row['edit'].get('n_scalars_changed','?')} scalars | {row['desc']}\n")
        elif row["kind"] == "val_control":
            f.write(f"[VAL-CTRL] {row['name']:<40s} acc={100*row['acc']:.2f}  d={row['delta_pts']:+.2f}pts | {row['desc']}\n")
        elif row["kind"] == "declare":
            f.write(f"[DECLARE FINALS] {json.dumps(row['finals'])}\n")
        elif row["kind"].startswith("test"):
            f.write(f"[{row['kind'].upper()}] {row['name']:<40s} acc={100*row['acc']:.2f}  d={row['delta_pts']:+.2f}pts | {row['desc']}\n")
        elif row["kind"] == "note":
            f.write(f"[NOTE {row['time']}]\n{row['text']}\n")
        else:
            f.write(f"[{row['kind']}] {json.dumps({k: v for k, v in row.items() if k not in ('kind',)}, default=float)[:400]}\n")


def rebuild_text_ledger():
    rows = _ledger_rows()
    if os.path.exists(LEDGER_T): os.remove(LEDGER_T)
    for r in rows: _append_text(r)


def note(text):
    _append({"kind": "note", "text": text})


_BASE_PRED = {}


def _base_pred(split):
    if split not in _BASE_PRED:
        p = OUT + f"/base_pred_{split}.npy"
        if os.path.exists(p): _BASE_PRED[split] = np.load(p)
    return _BASE_PRED.get(split)


def perclass(pred, y):
    return {CLASSES[c]: (float((pred[y == c] == c).mean()) if (y == c).any() else None) for c in range(23)}


def val_eval(m, name, desc, m0=None, extra=None, logits_fn=None):
    """Score ONE candidate on VAL. Counts against the 60-eval budget."""
    rows = [r for r in _ledger_rows() if r["kind"] == "val"]
    n = len(rows) + 1
    if n > VAL_BUDGET: raise RuntimeError(f"VAL budget exhausted ({VAL_BUDGET})")
    lg = run(m, "val") if logits_fn is None else logits_fn("val")
    pred = lg.argmax(1); yv = Y["val"]; acc = float((pred == yv).mean())
    bp = _base_pred("val")
    if bp is None:   # the first evaluation must be the baseline
        np.save(OUT + "/base_pred_val.npy", pred); bp = pred; _BASE_PRED["val"] = pred
    base_acc = float((bp == yv).mean())
    ok0, ok1 = bp == yv, pred == yv
    b = int((~ok0 & ok1).sum()); c = int((ok0 & ~ok1).sum())
    row = {"kind": "val", "n": n, "name": name, "desc": desc, "acc": acc, "delta_pts": 100 * (acc - base_acc),
           "n_pred_changed": int((pred != bp).sum()), "gain_b": b, "loss_c": c,
           "mcnemar_p_uncorrected": (1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)),
           "edit": diff_report(m0, m) if (m0 is not None and m is not None) else {}, "extra": extra or {},
           "perclass": perclass(pred, yv)}
    np.save(OUT + f"/valpred_{n:02d}.npy", pred)
    _append(row)
    print(f"[VAL #{n:02d}] {name}: acc={100*acc:.2f} ({row['delta_pts']:+.2f} pts) changed={row['n_pred_changed']} b={b} c={c} "
          f"p_unc={row['mcnemar_p_uncorrected']:.3f} edit={row['edit'].get('n_scalars_changed','-')}", flush=True)
    return acc, pred, lg


def val_control(m, name, desc, logits_fn=None):
    lg = run(m, "val") if logits_fn is None else logits_fn("val")
    pred = lg.argmax(1); acc = float((pred == Y["val"]).mean()); bp = _base_pred("val")
    row = {"kind": "val_control", "name": name, "desc": desc, "acc": acc, "delta_pts": 100 * (acc - float((bp == Y['val']).mean()))}
    _append(row); return acc


def declare_finals(finals):
    """finals: dict name -> description (incl. the frozen edit file). Must happen before test."""
    prev = [r for r in _ledger_rows() if r["kind"] == "declare"]
    if prev: raise RuntimeError("finals already declared")
    if len(finals) > MAX_FINALS: raise RuntimeError("too many finals")
    _append({"kind": "declare", "finals": finals})


def test_eval(m, name, desc, role, logits_fn=None):
    """role: 'candidate' (declared, once), 'baseline' (once), 'control' (random same-size edits of a candidate)."""
    rows = _ledger_rows(); dec = [r for r in rows if r["kind"] == "declare"]
    if not dec: raise RuntimeError("declare finals before touching test")
    finals = dec[0]["finals"]
    done = [r for r in rows if r["kind"].startswith("test")]
    if role == "candidate":
        if name not in finals: raise RuntimeError(f"{name} not declared")
        if any(r["name"] == name and r["kind"] == "test_candidate" for r in done): raise RuntimeError("already tested")
    if role == "baseline" and any(r["kind"] == "test_baseline" for r in done): raise RuntimeError("baseline already tested")
    lg = run(m, "test") if logits_fn is None else logits_fn("test")
    pred = lg.argmax(1); acc = float((pred == Y["test"]).mean())
    if role == "baseline": np.save(OUT + "/base_pred_test.npy", pred); _BASE_PRED["test"] = pred
    bp = _base_pred("test")
    _append({"kind": f"test_{role}", "name": name, "desc": desc, "acc": acc,
             "delta_pts": 100 * (acc - float((bp == Y['test']).mean())) if bp is not None else 0.0})
    return acc, pred, lg


def mcnemar(ok0, ok1):
    b = int((~ok0 & ok1).sum()); c = int((ok0 & ~ok1).sum())
    return {"gain_b": b, "loss_c": c, "p": 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)}
