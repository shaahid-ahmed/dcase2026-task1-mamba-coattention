"""Phase 2 step 1 (H1): mean-field correction of un-rescaled training-time input masking, at the two a-priori values.
s=0.649 = E[keep] for k~U{1..358} of 512 dims (mean matching); s=0.82 = sqrt(1/1.47) (input_norm variance matching on TRAIN)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model()
note("Step 1 (H1): input_norm mean-field rescale, s chosen a priori from the augmentation code (0.649) and from TRAIN variance matching (0.82).")
for s in (0.649, 0.82):
    m1 = input_scale(m0, s, s)
    tr = float((run(m1, "train").argmax(1) == Y["train"]).mean())
    val_eval(m1, f"H1:input_scale s={s}", f"input_norm buffers of both branches <- equivalent of feeding s*x (train acc {tr:.4f})", m0=m0)
