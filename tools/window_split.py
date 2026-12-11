"""Test hF of each run split by clip length (single vs multiple 10 s CLAP windows). No retraining.

Run on Torch from the bst-replication folder, after writing the test ids with interp/cpjku_split_ids.py:
    python tools/window_split.py results/cpjku_test_ids_fold0.txt
"""
import math, re, sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interp.core import LAMBDA_TOP, hierarchical_prf, top_code

R = Path("results")
ids = Path(sys.argv[1]).read_text().split()
audio = Path("data/BSD10k-v1.2/audio")
windows = np.array([max(1, math.ceil(sf.info(str(audio / f"{i}.wav")).duration / 10 - 1e-6)) for i in ids])
print(f"test clips {len(ids)}; by window count:", {int(k): int((windows == k).sum()) for k in np.unique(windows)})

preds, truth = {}, None
for cap in sorted((R / "cpjku_capture").glob("s1_*_865021")):
    z = np.load(cap / "features_bsd10k_logits.npz", allow_pickle=True)
    row = {f: n for n, f in enumerate(z["file_ids"])}
    take = np.array([row[i] for i in ids])
    names = [str(c) for c in z["label_names"]]
    y = np.array([names.index(str(c)) for c in z["labels"][take]])
    assert truth is None or (truth == y).all()
    truth, classes = y, names
    preds[cap.name] = z["logits"][take].argmax(1)

C = len(classes)
tops = [top_code(c) for c in classes]
credit = np.array([[1.0 if p == g else (LAMBDA_TOP * 0.5 if tops[p] == tops[g] else 0.0)
                    for g in range(C)] for p in range(C)])


def hf(pred, true):
    """Same macro hF as interp.core.hierarchical_prf, vectorised for the bootstrap."""
    c = credit[pred, true]
    n_p, n_t = np.bincount(pred, minlength=C), np.bincount(true, minlength=C)
    ok = (n_p > 0) & (n_t > 0)
    P = np.bincount(pred, c, minlength=C)[ok] / n_p[ok]
    Rc = np.bincount(true, c, minlength=C)[ok] / n_t[ok]
    return 100 * float(np.mean(np.where(P + Rc > 0, 2 * P * Rc / np.maximum(P + Rc, 1e-12), 0)))


print("\ncheck: recomputed overall hF vs the training log")
for tag, p in preds.items():
    ref = hierarchical_prf([classes[i] for i in truth], [classes[i] for i in p])["hF"] * 100
    logged = float(re.findall(r"test/hierarchical_f1\D+(0\.\d+)", (R / "logs" / f"{tag}.log").read_text(errors="replace"))[-1]) * 100
    assert abs(hf(p, truth) - ref) < 1e-6
    print(f"  {tag:<40} {hf(p, truth):6.2f}  log {logged:6.2f}")

single, multi = np.where(windows == 1)[0], np.where(windows > 1)[0]
print(f"\nhF by group (single n={len(single)}, multi n={len(multi)})")
for tag, p in preds.items():
    print(f"  {tag:<40} single {hf(p[single], truth[single]):6.2f}   multi {hf(p[multi], truth[multi]):6.2f}")

rng = np.random.default_rng(0)
strata = [[g[truth[g] == c] for c in range(C) if (truth[g] == c).any()] for g in (single, multi)]
boot = [[np.concatenate([rng.choice(s, len(s)) for s in group]) for group in strata] for _ in range(4000)]


def compare(a, b):
    if a not in preds or b not in preds:
        return
    d = lambda idx: hf(preds[a][idx], truth[idx]) - hf(preds[b][idx], truth[idx])
    point = [d(single), d(multi)]
    point.append(point[1] - point[0])
    s = np.array([[d(i), d(j)] for i, j in boot])
    s = np.column_stack([s, s[:, 1] - s[:, 0]])
    lo, hi = np.percentile(s, [2.5, 97.5], axis=0)
    print(f"  {a[3:-7]} minus {b[3:-7]}")
    for k, name in enumerate(("single", "multi", "multi-single")):
        print(f"      {name:<13} {point[k]:+6.2f}  [{lo[k]:+6.2f}, {hi[k]:+6.2f}]")


print("\npaired differences, 95% bootstrap interval over clips (stratified by class)")
for suffix in ("nollm_865021", "nollm_hlr1e-4_865021"):
    m1 = f"s1_lclap_m1_{suffix}"
    for other in ("lclap", "lclap_c1a", "lclap_c1b", "lclap_c1c"):
        compare(m1, f"s1_{other}_{suffix}")


# Robustness: macro hF swings widely when a class has only a few clips in a group.
print("\nclasses with fewer than 10 test clips in a group (single, multi):")
n1, n2 = np.bincount(truth[single], minlength=C), np.bincount(truth[multi], minlength=C)
print("  ", {classes[c]: (int(n1[c]), int(n2[c])) for c in range(C) if min(n1[c], n2[c]) < 10})
keep = np.where((n1 >= 10) & (n2 >= 10))[0]
sk, mk = single[np.isin(truth[single], keep)], multi[np.isin(truth[multi], keep)]


def hf_keep(pred, true):
    """Macro hF averaged over the well-populated classes only."""
    c = credit[pred, true]
    out = []
    for k in keep:
        P = c[pred == k].mean() if (pred == k).any() else 0.0
        Rc = c[true == k].mean()
        out.append(2 * P * Rc / (P + Rc) if P + Rc > 0 else 0.0)
    return 100 * float(np.mean(out))


def clip_credit(pred, true):
    """Average hierarchical credit per clip (not class balanced)."""
    return 100 * float(credit[pred, true].mean())


for title, fn, s_idx, m_idx in ((f"macro hF over the {len(keep)} classes with >=10 clips in both groups", hf_keep, single, multi),
                                ("mean hierarchical credit per clip", clip_credit, single, multi)):
    print(f"\n{title}")
    for tag, p in preds.items():
        print(f"  {tag:<40} single {fn(p[s_idx], truth[s_idx]):6.2f}   multi {fn(p[m_idx], truth[m_idx]):6.2f}")
    print("  paired differences with 95% interval")
    for suffix in ("nollm_865021", "nollm_hlr1e-4_865021"):
        for other in ("lclap", "lclap_c1a", "lclap_c1c"):
            a, b = f"s1_lclap_m1_{suffix}", f"s1_{other}_{suffix}"
            if b not in preds:
                continue
            d = lambda i: fn(preds[a][i], truth[i]) - fn(preds[b][i], truth[i])
            s = np.array([[d(i), d(j)] for i, j in boot[:2000]])
            s = np.column_stack([s, s[:, 1] - s[:, 0]])
            lo, hi = np.percentile(s, [2.5, 97.5], axis=0)
            pt = [d(s_idx), d(m_idx)]
            pt.append(pt[1] - pt[0])
            print(f"    m1 - {other:<10} {'1e-4' if 'hlr' in suffix else '4e-6'}  " + "  ".join(
                f"{n} {pt[k]:+.2f} [{lo[k]:+.2f},{hi[k]:+.2f}]" for k, n in enumerate(("single", "multi", "diff"))))
