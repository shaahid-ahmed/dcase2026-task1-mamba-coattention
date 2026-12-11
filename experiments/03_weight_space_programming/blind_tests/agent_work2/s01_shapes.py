import numpy as np, sys
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
for m in [1, 2, 3]:
    z = np.load(D + f"model_{m}.npz", allow_pickle=False)
    print(f"===== model_{m}: {len(z.files)} arrays")
    tot = 0
    for k in z.files:
        a = z[k]
        tot += a.size
        if a.size > 1:
            s = f"mean={a.mean():+.4g} std={a.std():.4g} min={a.min():+.4g} max={a.max():+.4g}"
        else:
            s = f"val={a.ravel()[0] if a.size else None}"
        print(f"{k} {str(a.shape):20s} {str(a.dtype):8s} {s}")
    print("total params", tot)
