"""End-to-end smoke test on synthetic data - no datasets or GPUs needed.

It builds a fake BSD-like dataset (23 classes in 5 families, 512-d "audio" and
"text" embeddings with family- and class-level structure, where text is only
informative for some classes), trains the REAL baseline HATR model from
external/baseline/models.py for two seeds, saves the checkpoints in the exact
format the baseline/Kucukoglu repos write, fakes a CP-JKU capture, and runs every
analysis. If this passes, the pipeline is wired correctly; numbers are meaningless.

    python -m interp.demo_synthetic --baseline-repo external/baseline --out results/demo
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .adapters import _import_from
from .core import seed_everything

CLASSES = ["m-sp", "m-si", "m-m", "is-p", "is-s", "is-w", "is-k", "is-e", "sp-s", "sp-c", "sp-p",
           "fx-o", "fx-v", "fx-m", "fx-h", "fx-a", "fx-n", "fx-ex", "fx-el", "ss-n", "ss-i", "ss-u", "ss-s"]


def make_data(root: Path, n_per_class: int = 60, d: int = 512, seed: int = 0):
    rng = np.random.default_rng(seed)
    tops = sorted({c.split("-")[0] for c in CLASSES}, key=lambda t: CLASSES.index(next(c for c in CLASSES if c.startswith(t + "-"))))
    top_c = {t: rng.normal(0, 1, d) for t in tops}
    cls_a = {c: rng.normal(0, 0.35, d) for c in CLASSES}
    cls_t = {c: rng.normal(0, 0.45, d) for c in CLASSES}
    (root / "audio").mkdir(parents=True, exist_ok=True)
    (root / "text").mkdir(parents=True, exist_ok=True)
    rows, meta = [], []
    sid = 100000
    for ci, c in enumerate(CLASSES):
        t = c.split("-")[0]
        text_informative = ci % 3 != 0
        for _ in range(n_per_class):
            a = 0.5 * top_c[t] + cls_a[c] + rng.normal(0, 2.0, d)
            tx = (top_c[t] * 0.3 + cls_t[c] if text_informative else rng.normal(0, 1, d)) + rng.normal(0, 2.0, d)
            np.save(root / "audio" / f"{sid}.npy", (a / np.linalg.norm(a)).astype(np.float32))
            np.save(root / "text" / f"{sid}.npy", (tx / np.linalg.norm(tx)).astype(np.float32))
            rows.append({"index": str(sid), "audio_emb_filepath": str((root / "audio" / f"{sid}.npy").resolve()),
                         "text_emb_filepath": str((root / "text" / f"{sid}.npy").resolve()),
                         "top_class": t, "top_class_idx": tops.index(t), "class": c, "class_idx": ci})
            meta.append({"sound_id": str(sid), "uploader": f"user{rng.integers(0, 40)}",
                         "confidence": int(rng.integers(1, 6))})
            sid += 1
    df = pd.DataFrame(rows)
    df.to_csv(root / "processed_dataset.csv", index=False)
    pd.DataFrame(meta).to_csv(root / "metadata.csv", index=False)
    json.dump({c: i for i, c in enumerate(CLASSES)}, open(root / "class_dict.json", "w"), indent=2)
    return df


def train_hatr(models_mod, df, run_dir: Path, fold: int, seed: int, epochs: int = 40):
    """Train the repo's BaseClassifier with its own defaults and save in repo format."""
    seed_everything(seed)
    rng = np.random.default_rng(0)  # same split for every member, like the real repos' fixed fold seed
    idx = rng.permutation(len(df))
    n_test = len(df) // 5
    test, train = idx[:n_test], idx[n_test:]
    cfg = {"hidden_size": 128, "num_classes": len(CLASSES), "emb_size_audio": 512, "emb_size_text": 512,
           "dropout": 0.1, "use_batch_norm": True, "mode": "both"}
    net = models_mod.BaseClassifier(**cfg)
    A = torch.from_numpy(np.stack([np.load(p) for p in df["audio_emb_filepath"]]))
    T = torch.from_numpy(np.stack([np.load(p) for p in df["text_emb_filepath"]]))
    Y = torch.tensor(df["class_idx"].values)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.01)
    tr = torch.as_tensor(train)
    for _ in range(epochs):
        net.train()
        for b in torch.split(tr[torch.randperm(len(tr))], 64):
            if len(b) < 2:
                continue
            _, logits, *_ = net(audio_emb=A[b], text_emb=T[b])
            loss = lossf(logits, Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    out = run_dir / f"fold_{fold}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": net.state_dict(), "config": cfg}, out / "best_model.pth")
    pd.concat([df.iloc[train][["index"]].assign(split="train"),
               df.iloc[test][["index"]].assign(split="test")]).to_csv(out / "splits.csv", index=False)


def fake_cpjku_capture(df, cap: Path, seed: int = 0):
    """A tiny CP-JKU-shaped head (audio 512 + text 512 + llm 1024 -> 23) on random-but-structured data."""
    rng = np.random.default_rng(seed)
    cap.mkdir(parents=True, exist_ok=True)
    n = len(df)
    A = np.stack([np.load(p) for p in df["audio_emb_filepath"]])
    T = np.stack([np.load(p) for p in df["text_emb_filepath"]])
    C = len(CLASSES)
    tops = [c.split("-")[0] for c in CLASSES]
    E = rng.normal(0, 1, (C, 1024)).astype(np.float32)
    for t in set(tops):  # give families a shared component so geometry has signal
        shared = rng.normal(0, 1.5, 1024)
        for i, tt in enumerate(tops):
            if tt == t:
                E[i] += shared
    q = np.zeros((n, C), np.float32)
    y = df["class_idx"].values
    q[np.arange(n), y] = rng.uniform(0.0, 0.6, n)
    q += rng.dirichlet(np.ones(C) * 0.3, n).astype(np.float32)
    q /= q.sum(1, keepdims=True)
    z = np.concatenate([A, T, q @ E], 1).astype(np.float32)
    head = nn.Sequential(nn.Linear(2048, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, C))
    Z, Y = torch.from_numpy(z), torch.from_numpy(np.asarray(y, dtype=np.int64))
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for _ in range(60):
        loss = nn.functional.cross_entropy(head(Z), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        logits = head(Z).numpy()
    np.savez(cap / "features_bsd10k_logits.npz", file_ids=df["index"].values.astype(str), z=z, logits=logits,
             labels=df["class"].values.astype(str), label_names=np.asarray(CLASSES), llm_prior=q,
             uploader=np.asarray([f"user{i % 40}" for i in range(n)]), confidence=np.full(n, 3.0))
    torch.save({"fusion_head": head.state_dict(), "llm_class_embedding": torch.from_numpy(E),
                "blocks": [("audio", 512), ("text", 512), ("llm", 1024)]}, cap / "head.pt")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--baseline-repo", default="external/baseline")
    p.add_argument("--out", default="results/demo")
    a = p.parse_args(argv)
    out = Path(a.out)
    data = out / "synthetic_data"
    df = make_data(data)
    models_mod = _import_from(Path(a.baseline_repo) / "models.py", "baseline_models_demo")
    for name, seed in (("member_a", 1), ("member_b", 2)):
        train_hatr(models_mod, df, out / "runs" / name / "both", fold=0, seed=seed)
    fake_cpjku_capture(df, out / "cpjku_capture")

    from . import run_all
    run_all.main(["hatr", "--repo", a.baseline_repo, "--run-dir", str(out / "runs" / "member_a" / "both"),
                  "--data-dir", str(data), "--fold", "0", "--metadata-csv", str(data / "metadata.csv"),
                  "--out", str(out / "interp_hatr")])
    run_all.main(["cpjku", "--capture-dir", str(out / "cpjku_capture"), "--out", str(out / "interp_cpjku")])
    run_all.main(["ensemble", "--fold", "0", "--out", str(out / "interp_ensemble"),
                  "--member", f"a={a.baseline_repo}:{out / 'runs' / 'member_a' / 'both'}:{data}",
                  "--member", f"b={a.baseline_repo}:{out / 'runs' / 'member_b' / 'both'}:{data}"])
    print("\nDemo finished. Outputs in", out.resolve())


if __name__ == "__main__":
    sys.exit(main())
