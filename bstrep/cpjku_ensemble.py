"""CP-JKU's ensemble script, tolerant of a missing BSD2k (hidden evaluation set) export.

`python -m dcase2026_task1.experiments.ensemble_predictions` requires every run to contain
bsd2k_hidden_test_logits.npz. The evaluation set is not needed to build the stage-1 ensemble that
teaches stage 2, so a missing BSD2k file is treated as empty. A missing BSD10k or BSD35k-CS export
still stops with CP-JKU's own error.
"""
import sys
from pathlib import Path

import dcase2026_task1.experiments.ensemble_predictions as E

_orig_load = E.load_logits_npz


def _load(path, expected_label_names):
    path = Path(path)
    if not path.exists() and path.name == E.PREDICTION_FILENAMES_BY_DATASET["BSD2k"]:
        print(f"[ensemble] {path.name} not in {path.parent.name}: BSD2k skipped (evaluation set not used)")
        return {}
    return _orig_load(path, expected_label_names)


E.load_logits_npz = _load

if __name__ == "__main__":
    sys.argv = ["ensemble_predictions"] + sys.argv[1:]
    E.main()
