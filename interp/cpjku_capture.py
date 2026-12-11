"""Run CP-JKU's own training script while capturing what its fusion head sees.

Every CP-JKU run started by `python -m bstrep run cpjku` goes through this file, so each trained
model leaves a capture behind. It also skips the BSD2k export if that dataset is
absent (the original script would crash at the end of training).

Usage (inside the CP-JKU environment, from external/cpjku):

    CAPTURE_DIR=../../results/cpjku_capture/<run-name> \
    python ../../interp/cpjku_capture.py <exactly the arguments you would pass to
        python -m dcase2026_task1.experiments.training ...>

How it works: after training, CP-JKU reloads the best checkpoint and calls
`predict_logits_for_records(model, records, ...)` once per dataset (BSD2k, BSD10k,
BSD35k-CS) to export logits. We wrap that function: a forward pre-hook on
`model.fusion_head` records its input z for every batch, in the same order as the
returned file ids. Nothing in the training run itself changes.

Options (environment variables, all optional):
    CAPTURE_EXPORTS       datasets to export logits for after training, comma-separated
                          (default "BSD10k,BSD2k"; add BSD35k-CS when the run teaches stage 2:
                          that export alone predicts 33.8k clips)
    CAPTURE_EXPORT_LIMIT  only export the first N clips of each dataset (smoke tests)
    CAPTURE_LONGEST_FIRST=1  order train/val/test clips longest first, so a smoke run with
                          --max-train-items tests peak GPU memory, not an easy subset
    CAPTURE_SLIM=1        after the run, strip optimizer state from the saved checkpoint
                          (about 3x smaller; stage-3 initialisation only needs the weights)

Output in CAPTURE_DIR:
    features_<export-name>.npz  file_ids, z [N, D], logits [N, C], labels, label_names,
                                 llm_prior q [N, C] (if the run uses the LLM prior),
                                 uploader, confidence
    head.pt                      fusion_head state dict, LLM class-embedding matrix E,
                                 and the block layout of z: [(name, size), ...]
    run_dir.txt                  the CP-JKU run folder this capture belongs to
    timing.json                  seconds per training / validation batch (runtime estimates)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import dcase2026_task1.experiments.training as T  # noqa: E402  (needs the CP-JKU env)

CAPTURE_DIR = Path(os.environ.get("CAPTURE_DIR", "interp_capture")).resolve()
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
_original_predict = T.predict_logits_for_records
_original_write = T.write_logits_npz
_pending: dict = {}


def _block_layout(model) -> list[tuple[str, int]]:
    emb = model.embedding_model
    total = int(emb.output_dim)
    blocks: list[tuple[str, int]] = []
    rm = getattr(emb, "retrieval_model", None)
    if rm is not None and hasattr(rm, "audio_projection") and hasattr(rm, "text_projection"):
        a = int(rm.audio_projection.out_features)
        t = int(rm.text_projection.out_features)
        if a + t == total:
            blocks = [("audio", a), ("text", t)]
    if not blocks:
        blocks = [("audio_text", total)]
    if getattr(model, "llm_class_embedding_bank", None) is not None:
        blocks.append(("llm", int(model.llm_class_embedding_bank.weight.shape[1])))
    return blocks


def _to_float(v) -> float:
    """BSD35k-CS has an empty confidence column; BSD10k has 1-5."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _wrapped_predict(model, records, **kwargs):
    if not records:
        return [], np.zeros((0, 0), dtype=np.float32)
    zs: list[torch.Tensor] = []
    hook = model.fusion_head.register_forward_pre_hook(
        lambda m, inp: zs.append(inp[0].detach().float().cpu())
    )
    try:
        file_ids, logits = _original_predict(model, records, **kwargs)
    finally:
        hook.remove()

    z = torch.cat(zs, 0).numpy() if zs else np.zeros((0, 0), np.float32)
    by_id = {T.resolve_record_file_id(r): r for r in records}
    rows = [by_id.get(str(fid), {}) for fid in file_ids]
    payload = {
        "file_ids": np.asarray([str(f) for f in file_ids]),
        "z": z.astype(np.float32),
        "logits": np.asarray(logits, dtype=np.float32),
        "labels": np.asarray([str(r.get("class")) for r in rows]),
        "uploader": np.asarray([str(r.get("uploader")) for r in rows]),
        "confidence": np.asarray([_to_float(r.get("confidence")) for r in rows], dtype=np.float64),
    }
    _pending["payload"] = payload
    _pending["rows"] = rows
    _pending["uses_llm"] = getattr(model, "llm_class_embedding_bank", None) is not None

    head = {
        "fusion_head": {k: v.detach().cpu() for k, v in model.fusion_head.state_dict().items()},
        "llm_class_embedding": (model.llm_class_embedding_bank.weight.detach().cpu()
                                if getattr(model, "llm_class_embedding_bank", None) is not None else None),
        "blocks": _block_layout(model),
    }
    torch.save(head, CAPTURE_DIR / "head.pt")
    return file_ids, logits


def _wrapped_write(path, file_ids, logits, label_specs):
    if len(file_ids) == 0:
        _pending.clear()
        return
    _original_write(path, file_ids, logits, label_specs)
    payload = _pending.pop("payload", None)
    rows = _pending.pop("rows", [])
    if payload is not None:
        payload["label_names"] = np.asarray([s.class_name for s in label_specs])
        if _pending.pop("uses_llm", False) and rows:
            id2label = {i: s.class_name for i, s in enumerate(label_specs)}
            q = T.build_llm_prior_weights([r.get("metadata", r) for r in rows], id2label=id2label)
            payload["llm_prior"] = q.numpy().astype(np.float32)
        name = Path(path).stem
        np.savez(CAPTURE_DIR / f"features_{name}.npz", **payload)
        print(f"[capture] captured head inputs for {name}: z {payload['z'].shape} -> {CAPTURE_DIR}")




_original_load_records = T.load_full_dataset_records


EXPORTS = {x.strip() for x in os.environ.get("CAPTURE_EXPORTS", "BSD10k,BSD2k").split(",") if x.strip()}
EXPORT_LIMIT = int(os.environ["CAPTURE_EXPORT_LIMIT"]) if os.environ.get("CAPTURE_EXPORT_LIMIT") else None


def _load_records_or_skip(dataset_name, root):
    """CP-JKU exports BSD2k, BSD10k and BSD35k-CS logits after every run. Skip datasets that
    are absent (it would crash at the very end) or not requested (saves up to an hour)."""
    if dataset_name not in EXPORTS:
        print(f"[capture] {dataset_name}: export not requested (CAPTURE_EXPORTS), skipping")
        return []
    if not Path(root).exists():
        print(f"[capture] {dataset_name} not found at {root}: skipping its prediction export")
        return []
    records = _original_load_records(dataset_name, root)
    return records[:EXPORT_LIMIT] if EXPORT_LIMIT else records


class _Timing:
    """Lightning callback: wall-clock seconds per training and validation batch."""

    def __init__(self):
        self.t = {"train": [], "val": []}
        self.n = {"train": [], "val": []}
        self._s = None

    def _start(self, *a, **k):
        self._s = time.perf_counter()

    def _end(self, kind, batch):
        if self._s is None:
            return
        self.t[kind].append(time.perf_counter() - self._s)
        try:
            self.n[kind].append(int(len(batch["waveforms"]) if isinstance(batch, dict) and "waveforms" in batch
                                    else len(next(iter(batch.values())) if isinstance(batch, dict) else batch[0])))
        except Exception:  # noqa: BLE001
            self.n[kind].append(0)
        self._s = None

    def dump(self):
        out = {}
        for kind in ("train", "val"):
            t, n = self.t[kind][1:], self.n[kind][1:]       # drop the first (warm-up) batch
            if t:
                out[kind] = {"batches": len(t), "sec_per_batch": sum(t) / len(t),
                             "items": sum(n), "sec_per_item": (sum(t) / max(1, sum(n))) if sum(n) else None}
        (CAPTURE_DIR / "timing.json").write_text(json.dumps(out, indent=2))


def _install_timing():
    import lightning.pytorch as pl

    timing = _Timing()

    class TimingCallback(pl.Callback):
        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            timing._start()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            timing._end("train", batch)

        def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            timing._start()

        def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
            timing._end("val", batch)

        def on_fit_end(self, trainer, pl_module):
            timing.dump()

    orig_init = pl.Trainer.__init__

    def init(self, *a, **kw):
        kw["callbacks"] = list(kw.get("callbacks") or []) + [TimingCallback()]
        if kw.get("logger") is None:
            # CP-JKU passes logger=None when W&B is off, so Lightning picks TensorBoard. On images
            # that also ship TensorFlow/JAX built for numpy 2 (Kaggle), importing TensorBoard crashes
            # under laion-clap's numpy<2. A CSV logger records the same metrics; training is unchanged.
            from lightning.pytorch.loggers import CSVLogger
            kw["logger"] = CSVLogger(save_dir=kw.get("default_root_dir") or ".", name="csv_logs")
        return orig_init(self, *a, **kw)

    pl.Trainer.__init__ = init


def _slim(run_dir: Path) -> None:
    for ck in (run_dir / "checkpoints").glob("*.ckpt"):
        obj = torch.load(str(ck), map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and set(obj) - {"state_dict"}:
            torch.save({"state_dict": obj["state_dict"]}, str(ck))
            print(f"[capture] slimmed {ck.name}: {ck.stat().st_size / 1e9:.2f} GB")


_original_run = T.run_experiment


def _wrapped_run(args):
    run_dir = Path(_original_run(args))
    (CAPTURE_DIR / "run_dir.txt").write_text(str(run_dir.resolve()))
    if os.environ.get("CAPTURE_SLIM") == "1":
        _slim(run_dir)
    return run_dir


def _longest_first():
    orig = T.get_experiment_records

    def size(r):
        try:
            return os.path.getsize(r["audio_path"])
        except OSError:
            return 0

    def wrapped(*a, **k):
        return tuple(sorted(x, key=size, reverse=True) for x in orig(*a, **k))

    T.get_experiment_records = wrapped


if __name__ == "__main__":
    if os.environ.get("CAPTURE_LONGEST_FIRST") == "1":
        _longest_first()
    _install_timing()
    T.run_experiment = _wrapped_run
    T.load_full_dataset_records = _load_records_or_skip
    T.predict_logits_for_records = _wrapped_predict
    T.write_logits_npz = _wrapped_write
    sys.argv = ["dcase2026_task1.experiments.training"] + sys.argv[1:]
    T.main()
