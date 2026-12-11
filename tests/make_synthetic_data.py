"""Synthetic stand-in data in the exact on-disk formats of the real datasets.

Used to test every pipeline end to end without the 11-47 GB downloads. Never use it for results.

    python tests/make_synthetic_data.py --out /tmp/bst-synth/data [--per-class 14] [--ckpt-dir ...]

Writes, under --out:
  BSD10k-v1.2/{audio/<sound_id>.wav, metadata/BSD10k_metadata.csv, metadata/BST_description.csv,
               features/clap_audio_embeddings/<id>.npy, features/clap_text_embeddings/<id>.npy}
  BSD35k-CS/  (same layout; also some "-other" rows, which every repo must filter out)
  processed_metadata/<six run folders>/predictions.jsonl   (CP-JKU's cached LLM outputs)
and, with --ckpt-dir, random-weight stand-ins for lclap.pt and the ConvNeXt checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bstrep import pins  # noqa: E402

FAMILIES = {"m": "Music", "is": "Instrument samples", "sp": "Speech", "fx": "Sound effects", "ss": "Soundscapes"}


def class_table():
    rows, fam_idx = [], {f: i + 1 for i, f in enumerate(FAMILIES)}
    counters = {}
    for c in pins.CLASSES:
        f = c.split("-")[0]
        counters[f] = counters.get(f, 0) + 1
        rows.append({"class_key": c, "class_idx": fam_idx[f] * 100 + counters[f], "class_key_long": f"{FAMILIES[f]} / {c}",
                     "top_level": FAMILIES[f], "second_level": c, "description": f"Sounds of type {c}.",
                     "examples": f"example of {c}"})
    for f, i in fam_idx.items():
        rows.append({"class_key": f, "class_idx": i * 100, "class_key_long": FAMILIES[f], "top_level": FAMILIES[f],
                     "second_level": "", "description": f"{FAMILIES[f]} (top level)", "examples": ""})
        rows.append({"class_key": f"{f}-other", "class_idx": i * 100 + 99, "class_key_long": f"{FAMILIES[f]} / other",
                     "top_level": FAMILIES[f], "second_level": "other", "description": "other", "examples": ""})
    return rows


def make_dataset(root: Path, name: str, per_class: int, rng, id0: int, sr=44100, extra_rows=False, audio=True):
    table = class_table()
    second = [r for r in table if r["class_key"] in pins.CLASSES]
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    for sub in ("audio", "features/clap_audio_embeddings", "features/clap_text_embeddings"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    with open(root / "metadata" / "BST_description.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    centers = {r["class_key"]: rng.normal(size=512) for r in table}
    meta, sid = [], id0
    pool = [(r, per_class) for r in second]
    if extra_rows:
        # "-other" rows (CP-JKU and the HATR repos filter them). Top-level-only rows are left out:
        # CP-JKU does not filter them, so they cannot be in the real BSD35k-CS (its stage 2 ran).
        pool += [(r, 3) for r in table if r["class_key"].endswith("-other")]
    for r, n in pool:
        k = pins.CLASSES.index(r["class_key"]) if r["class_key"] in pins.CLASSES else 0
        for j in range(n):
            sid += int(rng.integers(1, 50))
            dur = float(rng.uniform(0.4, 4.0)) if j % 7 else 12.0    # a few long clips
            t = np.arange(int(sr * dur)) / sr
            y = 0.2 * np.sin(2 * np.pi * (110 + 40 * k) * t) + 0.05 * rng.normal(size=t.size)
            if audio:
                sf.write(root / "audio" / f"{sid}.wav", y.astype(np.float32), sr, subtype="PCM_16")
            for kind, scale in (("clap_audio_embeddings", 1.2), ("clap_text_embeddings", 1.6)):
                v = centers[r["class_key"]] + scale * rng.normal(size=512)
                np.save(root / "features" / kind / f"{sid}.npy", (v / np.linalg.norm(v)).astype(np.float32))
            meta.append({"sound_id": sid, "class": r["class_key"], "class_idx": r["class_idx"],
                         "class_top": r["class_key"].split("-")[0],
                         "confidence": "" if name == "BSD35k-CS" else int(rng.integers(1, 6)),
                         "uploader": f"user{int(rng.integers(0, 40))}", "license": "https://creativecommons.org/licenses/by/4.0/",
                         "title": f"{r['class_key']} sound {j}", "tags": f"{r['class_key']} synthetic test",
                         "description": f"A synthetic {r['description']}"})
    rng.shuffle(meta)
    meta_name = "BSD10k" if name.startswith("BSD10k") else name
    with open(root / "metadata" / f"{meta_name}_metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    return meta


def write_llm_cache(root: Path, ds: str, meta: list[dict], rng) -> None:
    for (d, kind), rel in pins.LLM_CACHE_FILES.items():
        if d != ds:
            continue
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "w") as out:
            for i, m in enumerate(meta):
                if kind == "class_probabilities":
                    true = m["class"] if m["class"] in pins.CLASSES else "other"
                    other = pins.CLASSES[int(rng.integers(0, 23))]
                    p = float(rng.uniform(0.4, 0.9))
                    resp = [{"label": true, "probability": p}, {"label": other, "probability": round(1 - p, 3)}]
                    raw = json.dumps(resp)
                else:
                    raw = f"A short recording: {m['title']}."
                out.write(json.dumps({"dataset_index": i, "raw_response": raw}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-class", type=int, default=14)
    ap.add_argument("--ckpt-dir", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = Path(a.out)
    m10 = make_dataset(out / "BSD10k-v1.2", "BSD10k-v1.2", a.per_class, rng, 1000)
    m35 = make_dataset(out / "BSD35k-CS", "BSD35k-CS", max(4, a.per_class // 2), rng, 900000, extra_rows=True)
    write_llm_cache(out / "processed_metadata", "BSD10k", m10, rng)
    write_llm_cache(out / "processed_metadata", "BSD35k-CS", m35, rng)
    print(f"BSD10k-v1.2: {len(m10)} clips, BSD35k-CS: {len(m35)} clips -> {out}")
    if a.ckpt_dir:
        import torch
        ck = Path(a.ckpt_dir)
        ck.mkdir(parents=True, exist_ok=True)
        import laion_clap
        m = laion_clap.CLAP_Module(enable_fusion=False)
        sd = {k: v for k, v in m.model.state_dict().items()}
        sd["text_branch.embeddings.position_ids"] = torch.arange(514)[None]
        torch.save({"state_dict": sd}, ck / "lclap.pt")
        try:
            from audioset_convnext_inf.pytorch.convnext import ConvNeXt
            net = ConvNeXt(in_chans=1, num_classes=527, use_torchaudio=False)
            net.downsample_layers[0][0] = torch.nn.Conv2d(1, 96, kernel_size=(4, 4), stride=(4, 4))
            torch.save({"model": net.state_dict()}, ck / pins.CHECKPOINTS["convnext"][1])
        except ImportError:
            print("audioset_convnext_inf not installed: no ConvNeXt stand-in")
        print(f"random-weight checkpoints -> {ck}")


if __name__ == "__main__":
    main()
