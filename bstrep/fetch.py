"""Clone the three code bases, install dependencies, download data and checkpoints."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from . import pins
from .cpjku_patch import apply_cpjku_modifications_patch
from .profile import ROOT, Profile, free_gb

CHUNK = 1 << 22


def sh(cmd: list[str], cwd: Path | None = None, check: bool = True) -> int:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(map(str, cmd))}")
    return r.returncode


# ------------------------------------------------------------------ repos
def clone_repos(p: Profile, names=("baseline", "cpjku", "kucukoglu")) -> None:
    p.ext.mkdir(parents=True, exist_ok=True)
    for name in names:
        url, commit = pins.REPOS[name]
        d = p.repo(name)
        if d.is_symlink():
            d.unlink()
        if not (d / ".git").exists():
            sh(["git", "clone", "--quiet", url, d])
        head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if head != commit:
            sh(["git", "-C", d, "fetch", "--quiet", "origin"])
            sh(["git", "-C", d, "checkout", "--quiet", commit])
        print(f"  {name} @ {commit[:7]}")
        if name == "cpjku":
            # Modifications 1/2 + controls live in the vendor repo's own package
            # tree but are not part of its upstream git history -- every (re)clone
            # or commit-checkout needs them re-applied. Idempotent; see cpjku_patch.py.
            apply_cpjku_modifications_patch(p)


def install_deps(p: Profile, convnext: bool = True) -> None:
    """One environment for all three systems (tested with Python 3.11)."""
    pip = [sys.executable, "-m", "pip", "install", "--quiet"]
    sh(pip + ["-r", ROOT / "requirements.txt"])
    sh(pip + ["-e", p.repo("cpjku")])
    if convnext:
        sh(pip + [pins.CONVNEXT_PIP], check=False)


# ------------------------------------------------------------------ downloads
def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def download(url: str, out: Path, expected_md5: str | None = None) -> Path:
    """Resumable download (HTTP Range) with optional MD5 check."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and expected_md5 and md5(out) == expected_md5:
        print(f"  {out.name}: present, checksum OK")
        return out
    part = out.with_suffix(out.suffix + ".part")
    done = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "bstrep/1.0", **({"Range": f"bytes={done}-"} if done else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        if done and r.status != 206:      # server ignored the range: start over
            done = 0
        total = int(r.headers.get("Content-Length", 0)) + done
        mode = "ab" if done else "wb"
        print(f"  {out.name}: downloading {total / 1e9:.2f} GB" + (f" (resuming at {done / 1e9:.2f})" if done else ""), flush=True)
        with open(part, mode) as f:
            got, last = done, 0
            while True:
                b = r.read(CHUNK)
                if not b:
                    break
                f.write(b)
                got += len(b)
                if total and got - last > total / 20:
                    print(f"    {100 * got / total:5.1f}%", flush=True)
                    last = got
    part.rename(out)
    if expected_md5:
        actual = md5(out)
        if actual != expected_md5:
            out.unlink()
            raise SystemExit(f"checksum mismatch for {out.name}: {actual} != {expected_md5} (file removed, rerun)")
        print("    checksum OK")
    return out


def _flatten(root: Path, expected: str) -> None:
    """If an archive added one extra top folder (root/X/expected), move its content up."""
    if (root / expected).exists():
        return
    kids = [c for c in root.iterdir() if c.is_dir()]
    for k in kids:
        if (k / expected).exists():
            for item in k.iterdir():
                shutil.move(str(item), root / item.name)
            k.rmdir()
            return


def extract(zip_path: Path, dest: Path, expected: str) -> None:
    if (dest / expected).exists() and any((dest / expected).iterdir()):
        print(f"  {dest.name}/{expected}: already extracted")
        return
    print(f"  extracting {zip_path.name} -> {dest}", flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    _flatten(dest, expected)


PARTS = {"metadata.zip": "metadata", "features.zip": "features", "audio.zip": "audio"}


def zenodo_files(record: str, pinned: dict) -> dict:
    """{file name: (url, md5)} from the Zenodo API (authoritative), else from the pins."""
    base = os.environ.get("BST_ZENODO_BASE", "https://zenodo.org")      # overridable for tests
    try:
        req = urllib.request.Request(f"{base}/api/records/{record}", headers={"User-Agent": "bstrep/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            rec = json.load(r)
        out = {f["key"]: (f["links"]["self"], str(f.get("checksum", "")).replace("md5:", "") or None)
               for f in rec.get("files", [])}
        if out:
            print(f"  Zenodo record {rec.get('id', record)}: {', '.join(sorted(out))}")
            return out
    except Exception as e:  # noqa: BLE001
        print(f"  (Zenodo API not reachable: {type(e).__name__}; using pinned file list)")
    return {k: (f"{base}/records/{record}/files/{k}?download=1", v) for k, v in pinned.items()}


def get_dataset(p: Profile, dataset: str, parts=("metadata", "features"), keep_zips: bool = False) -> None:
    record, pinned = pins.ZENODO[dataset]
    files = None
    root = p.bsd(dataset)
    raw = p.scratch / "zips" / dataset
    for fname in pinned:
        part = PARTS[fname]
        if part not in parts:
            continue
        if (root / part).exists() and any((root / part).iterdir()):
            print(f"  {dataset}/{part}: present")
            continue
        if files is None:
            files = zenodo_files(record, pinned)
        if fname not in files:
            raise SystemExit(f"Zenodo record {record} has no {fname} (files: {sorted(files)})")
        url, md5sum = files[fname]
        zip_gb, unzip_gb = {("BSD10k-v1.2", "audio"): (8.7, 11.3), ("BSD35k-CS", "audio"): (35.2, 45.5)}.get(
            (dataset, part), (0.2, 0.5))
        if free_gb(raw) < zip_gb + 0.5 or free_gb(root) < unzip_gb + (zip_gb if raw.drive == root.drive and
                                                                       str(raw).startswith(str(root)) else 0):
            raise SystemExit(f"Not enough disk for {dataset}/{part}: need {zip_gb:.1f} GB at {raw} "
                             f"({free_gb(raw):.0f} free) and {unzip_gb:.1f} GB at {root} ({free_gb(root):.0f} free)")
        z = download(url, raw / fname, md5sum)
        extract(z, root, part)
        if not keep_zips:
            z.unlink()


def get_llm_cache(p: Profile) -> None:
    root = p.data / "processed_metadata"
    if all((root / rel).exists() for rel in pins.LLM_CACHE_FILES.values()):
        print("  processed_metadata: present")
        return
    z = download(os.environ.get("BST_LLM_CACHE_URL", pins.LLM_CACHE_URL), p.scratch / "zips" / "processed_metadata.zip")
    tmp = p.scratch / "llm_cache_unpack"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(z) as zz:
        zz.extractall(tmp)
    # locate the folder that holds the run folders
    probe = next(iter(pins.LLM_CACHE_FILES.values())).split("/")[0]
    hits = list(tmp.rglob(probe))
    if not hits:
        raise SystemExit(f"LLM cache zip does not contain {probe}; layout: {[str(x) for x in tmp.iterdir()]}")
    src = hits[0].parent
    root.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if not (root / item.name).exists():
            shutil.move(str(item), root / item.name)
    shutil.rmtree(tmp, ignore_errors=True)
    z.unlink()


def get_checkpoints(p: Profile, names) -> None:
    for n in names:
        url, fname, _ = pins.CHECKPOINTS[n]
        if p.find_ckpt(fname):
            print(f"  checkpoint {fname}: present ({p.find_ckpt(fname)})")
            continue
        download(url, p.ckpt / fname)


def write_stamp(p: Profile) -> None:
    p.results.mkdir(parents=True, exist_ok=True)
    (p.results / "profile.json").write_text(json.dumps(p.as_dict(), indent=2))
