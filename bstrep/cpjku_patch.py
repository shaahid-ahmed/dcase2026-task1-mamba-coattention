"""Re-applies Modifications 1 & 2 (and controls C1a/C1b/C1c/C2) to a freshly
cloned external/cpjku checkout.

``clone_repos()`` in fetch.py clones external/cpjku fresh from GitHub at a
pinned commit every time it's missing -- which includes a from-scratch
checkout on Kaggle (K-notebooks explicitly exclude external/ from the
uploaded code dataset, since it's reconstructed by `bst setup --repos`) and
on a fresh NYU HPC `/scratch` checkout. A one-off hand edit of the cloned
copy, like the first pass of this work, does not survive that -- it has to
be re-applied every time the vendor repo is (re)cloned.

The actual module code lives at the top level, in ``modifications/`` (this
file's sibling's sibling: `bst-replication/modifications/`), which Kaggle's
own code dataset copy does NOT exclude and which rsyncs/scps to HPC along
with the rest of the repo. This module's only job is to copy that into the
cloned cpjku package and apply 3 small, idempotent, additive text patches to
cpjku's own training.py. See modifications/INTEGRATION.md for what the
patches do and why each one is safe.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from .profile import ROOT, Profile

TRAINING_PY_MARKER = "models.modifications.arm"

IMPORT_OLD = '''from dcase2026_task1.models.lclap import (
    build_lclap_audio_encoder,
    build_lclap_embedding_model,
    build_lclap_text_encoder,
)'''
IMPORT_NEW = '''from dcase2026_task1.models.lclap import (
    build_lclap_audio_encoder,
    build_lclap_embedding_model,
    build_lclap_text_encoder,
)
from dcase2026_task1.models.modifications.arm import (
    build_lclap_audio_arm_embedding_model,
    build_lclap_coattention_arm_embedding_model,
)'''

RATES_OLD = '''    "lclap_kw": 48000,
    "llm": 16000,'''
RATES_NEW = '''    "lclap_kw": 48000,
    # Modifications 1/2 and their parameter-matched controls (see
    # dcase2026_task1/models/modifications/; no GPT/LLM input anywhere in any of
    # these six -- "llm" in this dict/CLI means the GPT-5.4-mini class-probability
    # prior fusion toggle, --use-llm-prior-embedding-fusion, which is unrelated and
    # unsupported with these arms; see build_embedding_model's guard below).
    "lclap_m1": 48000,
    "lclap_c1a": 48000,
    "lclap_c1b": 48000,
    "lclap_c1c": 48000,
    "lclap_m2": 48000,
    "lclap_c2": 48000,
    "llm": 16000,'''

DISPATCH_OLD = '''    if args.embedding_model == "lclap_title":
        return build_lclap_text_encoder(
            checkpoint_dir=args.checkpoint_dir,
            trust_checkpoint=args.trust_checkpoint,
            sample_rate=sample_rate,
            metadata_text_key=TITLE_METADATA_KEY,
            arch="lclap_title",
        )
    raise ValueError(f"Unsupported embedding model: {args.embedding_model!r}")'''
DISPATCH_NEW = '''    if args.embedding_model == "lclap_title":
        return build_lclap_text_encoder(
            checkpoint_dir=args.checkpoint_dir,
            trust_checkpoint=args.trust_checkpoint,
            sample_rate=sample_rate,
            metadata_text_key=TITLE_METADATA_KEY,
            arch="lclap_title",
        )
    if args.embedding_model in ("lclap_m1", "lclap_c1a", "lclap_c1b", "lclap_c1c"):
        if getattr(args, "use_llm_prior_embedding_fusion", False):
            raise ValueError(
                f"{args.embedding_model!r} is a no-GPT/no-LLM arm; rerun without "
                "--use-llm-prior-embedding-fusion."
            )
        return build_lclap_audio_arm_embedding_model(
            arm=args.embedding_model.removeprefix("lclap_"),
            checkpoint_dir=args.checkpoint_dir,
            trust_checkpoint=args.trust_checkpoint,
            sample_rate=sample_rate,
        )
    if args.embedding_model in ("lclap_m2", "lclap_c2"):
        if getattr(args, "use_llm_prior_embedding_fusion", False):
            raise ValueError(
                f"{args.embedding_model!r} is a no-GPT/no-LLM arm; rerun without "
                "--use-llm-prior-embedding-fusion."
            )
        if id2label is None:
            raise ValueError(f"id2label is required for {args.embedding_model!r}.")
        return build_lclap_coattention_arm_embedding_model(
            arm=args.embedding_model.removeprefix("lclap_"),
            num_classes=len(id2label),
            checkpoint_dir=args.checkpoint_dir,
            trust_checkpoint=args.trust_checkpoint,
            sample_rate=sample_rate,
        )
    raise ValueError(f"Unsupported embedding model: {args.embedding_model!r}")'''


def _patch_training_py(training_py: Path) -> None:
    text = training_py.read_text()
    if TRAINING_PY_MARKER in text:
        return  # already patched (e.g. restored from a previous checkout)
    missing = [name for name, old in (("import", IMPORT_OLD), ("rates", RATES_OLD), ("dispatch", DISPATCH_OLD))
               if old not in text]
    if missing:
        raise RuntimeError(
            f"cpjku_patch: training.py didn't match the expected text for: {missing}. "
            "CP-JKU's pinned commit may have changed (see pins.py); re-derive these three "
            "string patches against the new training.py by hand before re-running setup."
        )
    text = text.replace(IMPORT_OLD, IMPORT_NEW, 1)
    text = text.replace(RATES_OLD, RATES_NEW, 1)
    text = text.replace(DISPATCH_OLD, DISPATCH_NEW, 1)
    training_py.write_text(text)
    print("  cpjku_patch: patched training.py for lclap_m1/c1a/c1b/c1c/m2/c2")


HEAD_LR_MARKER = "--head-learning-rate"

LR_ARG_OLD = '''    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=0.01)
'''
LR_ARG_NEW = LR_ARG_OLD + '''    parser.add_argument("--head-learning-rate", type=float, default=None,
                        help="Learning rate for every parameter outside the pretrained CLAP model.")
'''

OPTIM_OLD = '''            optimizer = torch.optim.AdamW(
                (parameter for parameter in self.parameters() if parameter.requires_grad),
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
'''
OPTIM_NEW = '''            if args.head_learning_rate is None:
                parameter_groups = [p for p in self.parameters() if p.requires_grad]
            else:
                pretrained, new = [], []
                for name, p in self.named_parameters():
                    if p.requires_grad:
                        (pretrained if name.startswith("embedding_model.clap_module.") else new).append(p)
                if not pretrained or not new:
                    raise RuntimeError("head learning rate: could not split pretrained from new parameters")
                print(f"[lr] pretrained {sum(p.numel() for p in pretrained):,} params at {args.learning_rate}; "
                      f"new {sum(p.numel() for p in new):,} params at {args.head_learning_rate}", flush=True)
                parameter_groups = [{"params": pretrained},
                                    {"params": new, "lr": args.head_learning_rate}]
            optimizer = torch.optim.AdamW(
                parameter_groups,
                lr=args.learning_rate,
                weight_decay=args.weight_decay,
            )
'''


def _patch_head_lr(training_py: Path) -> None:
    text = training_py.read_text()
    if HEAD_LR_MARKER in text:
        return
    if text.count(LR_ARG_OLD) != 1 or text.count(OPTIM_OLD) != 1:
        raise RuntimeError("cpjku_patch: training.py didn't match the expected text for the head learning rate")
    text = text.replace(LR_ARG_OLD, LR_ARG_NEW).replace(OPTIM_OLD, OPTIM_NEW)
    tmp = training_py.with_suffix(".py.tmp")
    tmp.write_text(text)
    tmp.replace(training_py)   # atomic: a job starting now never reads half a file
    print("  cpjku_patch: added --head-learning-rate to training.py")


def apply_cpjku_modifications_patch(p: Profile) -> None:
    """Call right after clone_repos() has cloned/checked-out external/cpjku.
    Idempotent: safe to call on every `bst setup --repos`, on Mac, HPC, or Kaggle.
    """
    cpjku_root = p.repo("cpjku")
    models_dir = cpjku_root / "src" / "dcase2026_task1" / "models"
    if not models_dir.exists():
        print(f"  cpjku_patch: skipped, {models_dir} does not exist (cpjku not cloned yet?)")
        return

    dest = models_dir / "modifications"
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(ROOT / "modifications", dest, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"  cpjku_patch: copied modifications/ -> {dest}")

    training_py = cpjku_root / "src" / "dcase2026_task1" / "experiments" / "training.py"
    _patch_training_py(training_py)
    _patch_head_lr(training_py)
