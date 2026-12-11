"""Adapters give every trained model the same interface for the analyses.

An adapter owns:
  * `model`      - an nn.Module whose forward takes the modality tensors
                   positionally (in `modalities` order) and returns [N, C] logits.
                   This is what nnsight wraps and Captum differentiates.
  * `sites`      - readable name -> dotted module path inside `model`, the places
                   where activations are read or patched.
  * `evalset`    - the aligned inputs/labels it should be analysed on.

Two families are supported:

HATR (official baseline and Kucukoglu_NYU, which is a fork of it)
    Checkpoint format written by both repos' train_test.py:
        <run_dir>/fold_<k>/best_model.pth  = {"model_state": ..., "config": {...}}
        <run_dir>/fold_<k>/splits.csv      = columns index, split (train/val/test)
    plus <data_dir>/processed_dataset.csv and class_dict.json from build_dataset.py.

CP-JKU (fusion head on captured features)
    Produced by interp/cpjku_capture.py while CP-JKU's own training script exports
    its predictions: features_<name>.npz (z = head input, logits, labels) and
    head.pt (fusion_head + LLM class-embedding weights + block sizes).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .core import EvalSet, top_code


def _import_from(path: Path, module_name: str):
    """Import a single .py file from an external repo without polluting sys.path."""
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


class Adapter:
    name: str = "model"
    modalities: list[str] = []
    model: nn.Module
    sites: dict[str, str] = {}
    evalset: EvalSet | None = None

    def forward(self, *xs: torch.Tensor) -> torch.Tensor:
        return self.model(*xs)

    @torch.no_grad()
    def logits(self, inputs: dict[str, torch.Tensor], batch_size: int = 512) -> torch.Tensor:
        xs = [inputs[m] for m in self.modalities]
        n = xs[0].shape[0]
        return torch.cat(
            [self.model(*[x[i : i + batch_size] for x in xs]) for i in range(0, n, batch_size)], 0
        )

    def fusion_weights(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor | None:
        return None

    def class_vectors(self) -> tuple[torch.Tensor, str] | None:
        """A [C, d] matrix of per-class vectors to compare with the taxonomy."""
        return None


# ---------------------------------------------------------------------------
# HATR (baseline / Kucukoglu)
# ---------------------------------------------------------------------------
class _HATRWrapper(nn.Module):
    """Positional forward returning logits only; `net` is the repo's BaseClassifier."""

    def __init__(self, net: nn.Module, modalities: list[str]):
        super().__init__()
        self.net = net
        self.modalities = modalities

    def forward(self, *xs):
        kw = {}
        for name, x in zip(self.modalities, xs):
            kw[{"audio": "audio_emb", "text": "text_emb", "aux": "aux_emb"}[name]] = x
        out = self.net(**kw)
        return out[1]  # (z, logits, ...) in both repos


class HATRAdapter(Adapter):
    def __init__(self, repo_dir: str | Path, run_dir: str | Path, data_dir: str | Path,
                 fold: int = 0, split: str = "test", name: str | None = None,
                 aux_col: str | None = None, metadata_csv: str | Path | None = None):
        repo_dir, run_dir, data_dir = Path(repo_dir), Path(run_dir), Path(data_dir)
        models_py = repo_dir / "models.py"
        if not models_py.exists():
            models_py = repo_dir / "scripts" / "models.py"  # Kucukoglu layout
        mod = _import_from(models_py, f"hatr_models_{abs(hash(str(models_py)))}")

        ckpt = torch.load(run_dir / f"fold_{fold}" / "best_model.pth", map_location="cpu",
                          weights_only=False)
        cfg = dict(ckpt["config"])
        net = mod.BaseClassifier(**cfg)
        net.load_state_dict(ckpt["model_state"])
        net.eval()

        mode = cfg.get("mode", "both")
        mods = {"both": ["audio", "text"], "audio": ["audio"], "text": ["text"]}[mode]
        if cfg.get("emb_size_aux", 0):
            mods = mods + ["aux"]
        self.modalities = mods
        self.model = _HATRWrapper(net, mods).eval()
        self.name = name or f"{run_dir.parent.name}/{run_dir.name}/fold{fold}"

        self.sites = {}
        if "audio" in mods:
            self.sites["audio_encoder"] = "net.audio_emb_extractor"
        if "text" in mods:
            self.sites["text_encoder"] = "net.text_emb_extractor"
        if "aux" in mods:
            self.sites["aux_encoder"] = "net.aux_emb_extractor"
        self.sites["latent"] = "net.latent_projector"
        for i, _ in enumerate(net.residual_classifier):
            self.sites[f"res_block_{i}"] = f"net.residual_classifier.{i}"

        self.evalset = load_hatr_evalset(run_dir, data_dir, fold, split, mods,
                                         aux_col=aux_col, metadata_csv=metadata_csv)

    @torch.no_grad()
    def fusion_weights(self, inputs):
        net = self.model.net
        if not getattr(net, "use_attention_fusion", False):
            return None
        captured = {}

        def hook(module, inp, out):  # must return None, or it would replace the output
            captured["w"] = out[1].detach()

        h = net.fusion.register_forward_hook(hook)
        try:
            self.logits(inputs, batch_size=10**9)
        finally:
            h.remove()
        return captured.get("w")

    def class_vectors(self):
        last = [m for m in self.model.net.class_predictor.modules() if isinstance(m, nn.Linear)][-1]
        return last.weight.detach().clone(), "final linear layer of class_predictor"


def load_hatr_evalset(run_dir: Path, data_dir: Path, fold: int, split: str,
                      modalities: list[str], aux_col: str | None = None,
                      metadata_csv: str | Path | None = None) -> EvalSet:
    df = pd.read_csv(data_dir / "processed_dataset.csv")
    df["index"] = df["index"].astype(str)
    splits = pd.read_csv(Path(run_dir) / f"fold_{fold}" / "splits.csv")
    splits["index"] = splits["index"].astype(str)
    keep = splits.loc[splits["split"] == split, "index"] if split != "all" else splits["index"]
    df = df[df["index"].isin(set(keep))].reset_index(drop=True)

    with open(data_dir / "class_dict.json") as f:
        class_dict = json.load(f)
    class_names = [None] * len(class_dict)
    for code, idx in class_dict.items():
        class_names[int(idx)] = code

    cols = {"audio": "audio_emb_filepath", "text": "text_emb_filepath", "aux": aux_col or "aux_emb_filepath"}
    inputs = {}
    for m in modalities:
        arr = np.stack([np.load(p).astype(np.float32).reshape(-1) for p in df[cols[m]]])
        inputs[m] = torch.from_numpy(arr)

    extra = {}
    if metadata_csv is not None and Path(metadata_csv).exists():
        meta = pd.read_csv(metadata_csv)
        meta["sound_id"] = meta["sound_id"].astype(str)
        meta = meta.set_index("sound_id")
        for col in ("uploader", "confidence"):
            if col in meta.columns:
                extra[col] = [meta[col].get(i, None) if i in meta.index else None for i in df["index"]]

    return EvalSet(inputs=inputs, y=torch.tensor(df["class_idx"].values, dtype=torch.long),
                   class_names=class_names, ids=df["index"].tolist(), extra=extra)


# ---------------------------------------------------------------------------
# CP-JKU fusion head on captured features
# ---------------------------------------------------------------------------
class _CPJKUHead(nn.Module):
    """forward(audio_text, llm) or forward(audio, text, llm) -> logits.

    Rebuilds CP-JKU's `fusion_head` (Linear/GELU/Dropout stack ending in Linear)
    from its state dict; the input is the concatenation of the modality blocks.
    """

    def __init__(self, head_state: dict, modalities: list[str]):
        super().__init__()
        idx = sorted({int(k.split(".")[0]) for k in head_state})
        layers = []
        for j in range(max(idx) + 1):
            w = head_state.get(f"{j}.weight")
            if w is not None:
                lin = nn.Linear(w.shape[1], w.shape[0])
                lin.weight.data.copy_(w)
                lin.bias.data.copy_(head_state[f"{j}.bias"])
                layers.append(lin)
            elif j % 3 == 1:
                layers.append(nn.GELU())
            else:
                layers.append(nn.Dropout(0.0))
        self.head = nn.Sequential(*layers)
        self.modalities = modalities

    def forward(self, *xs):
        return self.head(torch.cat(xs, dim=-1))


class CPJKUHeadAdapter(Adapter):
    def __init__(self, capture_dir: str | Path, features_file: str = "features_bsd10k_logits.npz",
                 split_ids: list[str] | None = None, name: str = "cpjku"):
        capture_dir = Path(capture_dir)
        head = torch.load(capture_dir / "head.pt", map_location="cpu", weights_only=False)
        feats = np.load(capture_dir / features_file, allow_pickle=True)
        z = torch.from_numpy(feats["z"].astype(np.float32))
        blocks = head["blocks"]  # ordered list of (name, size)
        names = [b[0] for b in blocks]
        sizes = [int(b[1]) for b in blocks]
        assert sum(sizes) == z.shape[1], f"block sizes {sizes} do not add up to z dim {z.shape[1]}"
        parts = torch.split(z, sizes, dim=1)

        class_names = [str(c) for c in feats["label_names"]]
        labels = [str(c) for c in feats["labels"]]
        ids = [str(i) for i in feats["file_ids"]]
        keep = [i for i, c in enumerate(labels) if c in class_names]
        if split_ids is not None:
            sid = set(map(str, split_ids))
            keep = [i for i in keep if ids[i] in sid]
        keep_t = torch.tensor(keep, dtype=torch.long)

        self.modalities = names
        self.model = _CPJKUHead(head["fusion_head"], names).eval()
        self.name = name
        self.E = head.get("llm_class_embedding")
        lin_idx = [k.split(".")[0] for k in head["fusion_head"] if k.endswith("weight")]
        self.sites = {f"hidden_{i}": f"head.{int(j) + 1}" for i, j in enumerate(lin_idx[:-1])}
        self.evalset = EvalSet(
            inputs={n: p[keep_t] for n, p in zip(names, parts)},
            y=torch.tensor([class_names.index(labels[i]) for i in keep], dtype=torch.long),
            class_names=class_names,
            ids=[ids[i] for i in keep],
            extra={k: [feats[k][i] for i in keep] for k in ("uploader", "confidence") if k in feats.files},
        )

    def class_vectors(self):
        if self.E is None:
            return None
        return torch.as_tensor(self.E).float(), "LLM class-embedding matrix E (m = q^T E)"


def get_site(envoy, path: str):
    """Walk an nnsight Envoy (or nn.Module) along a dotted path; digits index ModuleLists."""
    e = envoy
    for p in path.split("."):
        e = e[int(p)] if p.isdigit() else getattr(e, p)
    return e


# ---------------------------------------------------------------------------
# Members known only through saved logits (Kucukoglu's fine-tuned CLAP member)
# ---------------------------------------------------------------------------
class _FixedLogits(nn.Module):
    """Looks up stored logits by row; inputs are row indices (float, as one 'modality')."""

    def __init__(self, logits: torch.Tensor):
        super().__init__()
        self.register_buffer("table", logits)

    def forward(self, row):
        return self.table[row.long().flatten()]


class PrecomputedLogitsAdapter(Adapter):
    """fold_<k>/test_logits.npy, test_labels.npy, test_ids.npy (Kucukoglu's
    extract_finetune_logits.py). Usable in ensemble_diversity only: there is no
    network to probe or patch."""

    def __init__(self, run_dir: str | Path, data_dir: str | Path, fold: int = 0, name: str | None = None):
        d = Path(run_dir) / f"fold_{fold}"
        logits = torch.from_numpy(np.load(d / "test_logits.npy")).float()
        labels = np.load(d / "test_labels.npy")
        ids = [str(i) for i in np.load(d / "test_ids.npy", allow_pickle=True).tolist()]
        with open(Path(data_dir) / "class_dict.json") as f:
            class_dict = json.load(f)
        class_names = [None] * len(class_dict)
        for code, idx in class_dict.items():
            class_names[int(idx)] = code
        self.modalities = ["row"]
        self.model = _FixedLogits(logits).eval()
        self.sites = {}
        self.name = name or f"{Path(run_dir).parent.name}/fold{fold}"
        self.evalset = EvalSet(inputs={"row": torch.arange(len(ids)).float()[:, None]},
                               y=torch.as_tensor(labels, dtype=torch.long), class_names=class_names, ids=ids)
