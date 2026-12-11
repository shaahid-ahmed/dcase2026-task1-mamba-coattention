import numpy as np, sys
for i in (1,2,3):
    d = np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz")
    print(f"=== model_{i}: {len(d.files)} arrays")
    for k in d.files:
        a = d[k]
        s = f"{k} {a.shape} {a.dtype}"
        if a.size>0 and a.dtype.kind in 'fiu':
            af = a.astype(np.float64)
            s += f" mean={af.mean():.4g} std={af.std():.4g} min={af.min():.4g} max={af.max():.4g}"
        print(s)
