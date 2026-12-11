"""Write the clip ids of CP-JKU's held-out BSD10k test split (deterministic: fixed split seed).

Run in the CP-JKU env from external/cpjku, then pass the file to run_all via --ids-file:

    python ../../interp/cpjku_split_ids.py --fold 0 --out ../../results/cpjku_test_ids_fold0.txt
"""
import argparse
from pathlib import Path

from dcase2026_task1.data.splits import get_experiment_records
from dcase2026_task1.experiments.training import resolve_record_file_id

p = argparse.ArgumentParser()
p.add_argument("--bsd10k-root", default="data/BSD10k")
p.add_argument("--fold", type=int, default=0)
p.add_argument("--n-splits", type=int, default=5)
p.add_argument("--validation-size", type=float, default=0.2)
p.add_argument("--split", default="test", choices=["train", "val", "test"])
p.add_argument("--out", required=True)
a = p.parse_args()
train, val, test = get_experiment_records(Path(a.bsd10k_root), None, False, False,
                                          a.fold, a.n_splits, a.validation_size)
records = {"train": train, "val": val, "test": test}[a.split]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text("\n".join(resolve_record_file_id(r) for r in records) + "\n")
print(f"{len(records)} {a.split} ids -> {a.out}")
