"""Point each repo at the single copy of the data, the way each one expects it.

Datasets are linked folder by folder (audio/, metadata/, features/clap_*), never copied, so
nothing is duplicated and features a repo creates itself (Kucukoglu's ConvNeXt embeddings)
land in a writable folder inside that repo, also when the data is read-only (Kaggle inputs).
"""
from __future__ import annotations

import os
from pathlib import Path

from . import pins
from .profile import Profile


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if Path(os.readlink(dst)) == src:
            return
        dst.unlink()
    elif dst.exists():
        return                      # a real folder/file is already there: leave it alone
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except FileExistsError:         # created by a parallel run a moment ago
        pass


def unlink_all(p: Profile) -> int:
    """Remove every symlink this workspace created (before saving a Kaggle output, so the output
    holds results only, never a link into the 11 GB dataset). Git internals are left alone."""
    n = 0
    if not p.work.exists():
        return 0
    for q in list(p.work.rglob("*")):
        if q.is_symlink() and "/.git/" not in str(q):
            q.unlink()
            n += 1
    return n


def link_dataset(src_root: Path, dst_root: Path) -> bool:
    if not src_root.exists():
        return False
    dst_root.mkdir(parents=True, exist_ok=True)
    for part in ("audio", "metadata"):
        if (src_root / part).exists():
            link(src_root / part, dst_root / part)
    feats = src_root / "features"
    if feats.exists():
        (dst_root / "features").mkdir(exist_ok=True)
        for f in feats.iterdir():
            link(f, dst_root / "features" / f.name)
    return True


def link_all(p: Profile) -> list[str]:
    notes = []
    for repo in ("baseline", "kucukoglu"):
        r = p.repo(repo)
        if not r.exists():
            continue
        for ds in ("BSD10k-v1.2", "BSD35k-CS"):
            if link_dataset(p.bsd(ds), r / "data" / ds):
                notes.append(f"{repo}/data/{ds}")
    k = p.repo("kucukoglu")
    cnx = p.find_ckpt(pins.CHECKPOINTS["convnext"][1])
    if k.exists() and cnx:
        link(cnx, k / "convNeXt_model" / cnx.name)
        notes.append("kucukoglu/convNeXt_model checkpoint")
    c = p.repo("cpjku")
    if c.exists():
        # CP-JKU expects data/BSD10k (dataset folder renamed) and data/processed_metadata
        for ds, name in (("BSD10k-v1.2", "BSD10k"), ("BSD35k-CS", "BSD35k-CS")):
            if link_dataset(p.bsd(ds), c / "data" / name):
                notes.append(f"cpjku/data/{name}")
        if (p.data / "processed_metadata").exists():
            link(p.data / "processed_metadata", c / "data" / "processed_metadata")
            notes.append("cpjku/data/processed_metadata")
        if (p.data / "BSD2k").exists():
            link_dataset(p.data / "BSD2k", c / "data" / "BSD2k")
        ck = c / "checkpoints"
        ck.mkdir(exist_ok=True)
        for key in ("lclap", "m2d"):
            f = p.find_ckpt(pins.CHECKPOINTS[key][1])
            if f:
                link(f, ck / f.name)
                notes.append(f"cpjku/checkpoints/{f.name}")
    return notes
