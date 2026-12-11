"""Phase 2 step 4 (H1 mechanism check, not selection): dose-response of the mean-field input scale beyond E[keep].
If H1 is a real train/eval-regime mismatch, the gain should not keep growing as s drops below E[keep]=0.649.
Also one principled alternative of the same correction: per-dim input moment matching (clean TRAIN stats -> masked-regime running stats)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model()
note("Step 4 (H1 mechanism check, pre-committed: s=0.649 remains the H1 candidate whatever these show): s=0.5, s=0.4 dose-response.")
for s in (0.5, 0.4):
    m1 = input_scale(m0, s, s)
    tr = float((run(m1, "train").argmax(1) == Y["train"]).mean())
    val_eval(m1, f"H1-dose:input_scale s={s}", f"dose-response check (train acc {tr:.4f})", m0=m0)
note("Step 4b (H1 attribution, pre-committed: candidate stays both-branch s=0.649): one branch rescaled at a time.")
for sa, st in ((0.649, 1.0), (1.0, 0.649)):
    m1 = input_scale(m0, sa, st)
    val_eval(m1, f"H1-attr:input_scale sa={sa} st={st}", "per-branch attribution of the H1 effect", m0=m0)
