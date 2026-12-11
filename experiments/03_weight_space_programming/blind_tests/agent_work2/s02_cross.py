import numpy as np
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: dict(np.load(D + f"model_{m}.npz")) for m in [1, 2, 3]}
def corr(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    a = a - a.mean(); b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-30))

print("== model_1 vs model_3 elementwise corr (same index, same shape)")
for k in M[1]:
    a, b = M[1][k], M[3][k]
    if a.ndim == 2:
        print(k, a.shape, f"corr13={corr(a,b):+.4f}")

print("== model_2 vs model_3 elementwise corr for p000-p057 (branch prefix)")
for i in range(58):
    k = f"p{i:03d}"
    a, b = M[2][k], M[3][k]
    if a.ndim == 2:
        print(k, a.shape, f"corr23={corr(a,b):+.4f}  corr21={corr(a, M[1][k]):+.4f}  corr2_1B={corr(a, M[1][f'p{i+58:03d}']):+.4f}")

print("== model_1 branch A (p000-p057) vs branch B (p058-p115)")
for i in range(58):
    a = M[1][f"p{i:03d}"]; b = M[1][f"p{i+58:03d}"]
    if a.size > 1:
        print(f"p{i:03d}~p{i+58:03d}", a.shape, f"corrAB={corr(a,b):+.4f}  m3 A~B={corr(M[3][f'p{i:03d}'], M[3][f'p{i+58:03d}']):+.4f}")

print("== model_2 head p058-p095 vs model_1 head p120-p157 and model_3 head")
for i in range(58, 96):
    a = M[2][f"p{i:03d}"]; k1 = f"p{i+62:03d}"
    b = M[1][k1]; c = M[3][k1]
    if a.size > 1:
        print(f"m2 p{i:03d} ~ m1 {k1}", a.shape, b.shape, f"corr21={corr(a,b):+.4f} corr23={corr(a,c):+.4f} corr13={corr(b,c):+.4f}")
