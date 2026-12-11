"""Phase 2 step 2 (H2): label-free equalisation of the 23 final biases. delta solves mean_i softmax(l_i+delta) = train prior
over UNLABELED val inputs (val labels not used to fit). Tried on the baseline and on top of H1 (s=0.649)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model(); prior = np.bincount(Y["train"], minlength=23) / len(Y["train"])
note("Step 2 (H2): label-free final-bias equalisation (target = TRAIN class prior; statistics = softmax outputs on UNLABELED val inputs).")
for tag, mb in (("base", m0), ("H1s0.649", input_scale(m0, 0.649, 0.649))):
    lu = run(mb, "val")   # logits only; labels untouched
    d = equalise_bias(lu, prior)
    q0 = np.bincount(lu.argmax(1), minlength=23) / len(lu); q1 = np.bincount((lu + d).argmax(1), minlength=23) / len(lu)
    print(tag, "delta range", d.min().round(3), d.max().round(3), "| argmax-freq/prior before", np.round(q0 / prior, 2).min(), np.round(q0 / prior, 2).max(),
          "after", np.round(q1 / prior, 2).min(), np.round(q1 / prior, 2).max())
    np.save(OUT + f"/delta_equalise_{tag}.npy", d)
    m1 = final_bias_add(mb, d)
    val_eval(m1, f"H2:equalise_bias on {tag}", f"class_predictor.3.bias += delta (label-free, |delta|max={np.abs(d).max():.3f})", m0=m0)
