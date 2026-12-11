"""Phase 2 step 5 (revised hypothesis H3', from the step-4 attribution): the head over-weights the audio branch.
Edits that ONLY re-weight branches (no input-regime change):
  gate-shift : fusion.attention.2.bias (2 scalars) shifted so the mean audio gate on TRAIN (label-free) hits a target w_a;
  audio-scale: audio output_norm affine (weight+bias, 256 scalars) x r  (fa -> r*fa)."""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
m0 = base_model()
note("""REVISED HYPOTHESIS H3' (after step 4; evals #4-#16 attribution on already-logged predictions): H1 gains come from re-weighting branches, not from
regime matching. Baseline audio:text contribution ratio = 1.13 (||fa|| 14.2 vs ||ft|| 13.2, gate .512). Audio is the more memorised branch
(TRAIN solo 86.1 vs 83.1) but equally accurate held-out (VAL 71.7 vs 71.9; VAL median margin 4.85 vs 3.87 -> audio over-confident).
All H1 variants gain on text-right/audio-wrong clips and lose on audio-right/text-wrong clips (#15 sa=.649: +24/-1 vs +2/-12; new preds follow the
text-only prediction 40/54). Prediction: a pure re-weighting toward text (gate-bias shift; or audio output scale) reproduces the gain without any
input-regime change. Step 5 tests w_a in {0.482 (equal contributions, from TRAIN norms), 0.444 (= #15's contribution ratio 0.86), 0.40} and r=0.76.""")

def gate_shift(m, target):
    """Shift the 2 gate-logit biases by +-D/2 so the mean audio gate on TRAIN (no labels) equals target (bisection on D)."""
    def mean_gate(D):
        m2 = clone(m)
        with torch.no_grad(): m2.fusion.attention[2].bias.add_(torch.tensor([D / 2, -D / 2]))
        _, act = run(m2, "train", capture=True); return float(act["gate"][:, 0].mean()), m2
    lo, hi = -4.0, 4.0
    for _ in range(40):
        mid = (lo + hi) / 2; g, m2 = mean_gate(mid)
        lo, hi = (mid, hi) if g < target else (lo, mid)
    return m2, mid, g

for w in (0.482, 0.444, 0.40):
    m1, D, g = gate_shift(m0, w)
    val_eval(m1, f"H3':gate_shift w_a={w}", f"fusion.attention.2.bias += [{D/2:+.3f},{-D/2:+.3f}] (TRAIN mean gate {g:.3f})", m0=m0)
r = 0.76
m2 = clone(m0)
with torch.no_grad():
    m2.audio_emb_extractor.output_norm.weight.mul_(r); m2.audio_emb_extractor.output_norm.bias.mul_(r)
val_eval(m2, f"H3':audio_output_scale r={r}", "audio output_norm weight+bias x0.76 (fa -> 0.76 fa; a/t contribution 1.13 -> 0.86)", m0=m0)
