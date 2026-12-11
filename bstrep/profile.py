"""Where things live, on a Mac/Linux machine ("local") or in a Kaggle notebook ("kaggle").

Override anything with environment variables:
    BST_PROFILE   local | kaggle            (default: kaggle if /kaggle/working exists)
    BST_WORK      repos, results, logs      (local: this folder; kaggle: /kaggle/working/bst)
    BST_DATA      folder holding BSD10k-v1.2/, BSD35k-CS/, processed_metadata/
    BST_CKPT      backbone checkpoints      (local: <work>/checkpoints; kaggle: scratch)
    BST_SCRATCH   big temporary files       (local: <work>/scratch; kaggle: /tmp/bst)
    BST_CPJKU_BATCH, BST_CPJKU_WORKERS   CP-JKU per-step batch (accumulation keeps 18) and loader workers
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the bst-replication folder (code)


def _find_under(base: Path, rel: str, depth: int = 4) -> Path | None:
    """First folder F under base (up to `depth` levels) such that F/rel exists."""
    if not base.exists():
        return None
    frontier = [base]
    for _ in range(depth + 1):
        nxt = []
        for d in frontier:
            if (d / rel).exists():
                return d
            try:
                nxt += [c for c in d.iterdir() if c.is_dir() and not c.name.startswith(".")]
            except (PermissionError, OSError):
                pass
        frontier = nxt
    return None


@dataclass
class Profile:
    name: str
    work: Path
    data: Path
    ckpt: Path
    scratch: Path
    extra_ckpt_dirs: list[Path] = field(default_factory=list)

    # ---- derived paths ----
    @property
    def ext(self) -> Path:
        return self.work / "external"

    @property
    def results(self) -> Path:
        return self.work / "results"

    @property
    def logs(self) -> Path:
        return self.results / "logs"

    @property
    def on_kaggle(self) -> bool:
        return self.name == "kaggle"

    def repo(self, name: str) -> Path:
        return self.ext / name

    def bsd(self, name: str) -> Path:
        """BSD10k-v1.2 or BSD35k-CS root (audio/, metadata/, features/)."""
        return self.data / name

    def find_ckpt(self, filename: str) -> Path | None:
        for d in [self.ckpt, *self.extra_ckpt_dirs]:
            if (d / filename).exists():
                return d / filename
        return None

    def as_dict(self) -> dict:
        return {k: str(v) for k, v in {
            "profile": self.name, "code": ROOT, "work": self.work, "data": self.data,
            "checkpoints": self.ckpt, "scratch": self.scratch, "external": self.ext,
            "results": self.results}.items()}


def detect() -> Profile:
    name = os.environ.get("BST_PROFILE") or ("kaggle" if Path("/kaggle/working").is_dir() else "local")
    if name == "kaggle":
        work = Path(os.environ.get("BST_WORK", "/kaggle/working/bst"))
        scratch = Path(os.environ.get("BST_SCRATCH", "/tmp/bst"))
        # Data: an attached Kaggle dataset/notebook output, else what `setup --data` downloaded.
        data_env = os.environ.get("BST_DATA")
        if data_env:
            data = Path(data_env)
        else:
            hit = _find_under(Path("/kaggle/input"), "BSD10k-v1.2/metadata/BSD10k_metadata.csv")
            data = hit if hit is not None else scratch / "data"
        ckpt = Path(os.environ.get("BST_CKPT", scratch / "checkpoints"))
        extra = []
        hit = _find_under(Path("/kaggle/input"), "checkpoints", depth=3)
        if hit is not None:
            extra.append(hit / "checkpoints")
        if data_env is None and data != scratch / "data" and (data / "checkpoints").exists():
            extra.append(data / "checkpoints")
    else:
        work = Path(os.environ.get("BST_WORK", ROOT))
        scratch = Path(os.environ.get("BST_SCRATCH", work / "scratch"))
        data = Path(os.environ.get("BST_DATA", work / "data"))
        ckpt = Path(os.environ.get("BST_CKPT", work / "checkpoints"))
        extra = [data / "checkpoints"]
    return Profile(name, work.resolve() if work.exists() else work, data, ckpt, scratch, extra)


def hardware() -> dict:
    info = {"python": sys.version.split()[0], "platform": sys.platform}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["gpus"] = [{"name": torch.cuda.get_device_name(i),
                             "mem_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 1)}
                            for i in range(torch.cuda.device_count())]
        info["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except ImportError:
        info["torch"] = None
    info["cpus"] = os.cpu_count()
    return info


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def session_hours() -> float | None:
    """Hours since this container started (Kaggle: the notebook session)."""
    try:
        return float(Path("/proc/uptime").read_text().split()[0]) / 3600
    except (OSError, ValueError):
        return None


if __name__ == "__main__":
    p = detect()
    print(json.dumps({**p.as_dict(), "hardware": hardware()}, indent=2))
