"""Q1 addendum: similarity on Linear weight matrices only (excludes BN gamma~1 which inflates Pearson corr of the
full concatenated vector). Mean over pairs of the 4 same-split variants, per fold."""
import itertools
from lib4 import *
for f in range(5):
    sds = {v: shared_sd(v, f) for v in V_SAME}
    keys = [k for k in sds[V_BASE] if k.endswith(".weight") and sds[V_BASE][k].dim() == 2]
    cs, rs = [], []
    for a, b in itertools.combinations(V_SAME, 2):
        x, y = flat(sds[a], keys).double(), flat(sds[b], keys).double()
        cs.append(float(np.corrcoef(x.numpy(), y.numpy())[0, 1])); rs.append(float((x - y).norm() / (0.5 * (x.norm() + y.norm()))))
    print(f"fold{f}: Linear-weights-only, 6 pairs: corr mean={np.mean(cs):.3f} [{min(cs):.3f},{max(cs):.3f}]  rel_L2 mean={np.mean(rs):.3f}")
