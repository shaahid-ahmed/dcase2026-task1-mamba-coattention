import numpy as np
L=lambda i: dict(np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz"))
m1,m2,m3=L(1),L(2),L(3)
def corr(a,b):
    a=a.ravel().astype(np.float64); b=b.ravel().astype(np.float64)
    return np.corrcoef(a,b)[0,1]
print("== model3 init bounds check (max|w| * sqrt(fan_in))")
for k,v in m3.items():
    if v.ndim==2: print(k, v.shape, round(float(np.abs(v).max()*np.sqrt(v.shape[1])),4), "std*sqrt(3*fan_in)=",round(float(v.std()*np.sqrt(3*v.shape[1])),4))
print("== corr model1 vs model3 (same-index weights), m1 branchA vs branchB, m2 vs m1")
for k in m1:
    if m1[k].ndim==2:
        s=f"{k} {m1[k].shape} c(m1,m3)={corr(m1[k],m3[k]):+.3f}"
        print(s)
# branch A (p000-p057) vs branch B (p058-p115)
print("== m1 branch A vs branch B, same-role arrays")
for j in range(58):
    a=f"p{j:03d}"; b=f"p{j+58:03d}"
    if m1[a].ndim>=1 and m1[a].size>1:
        print(a,b,m1[a].shape, f"corr={corr(m1[a],m1[b]):+.3f}", " m2[a] vs m1[a]:", f"{corr(m2[a],m1[a]):+.3f}", " m2[a] vs m1[b]:", f"{corr(m2[a],m1[b]):+.3f}", " m3[a] vs m3[b]:", f"{corr(m3[a],m3[b]):+.3f}" if m3[a].std()>0 else "")
print("== head: m2 p058.. vs m1 p120..")
for j in range(58,96):
    a=f"p{j:03d}"; b=f"p{j+62:03d}"
    if m2[a].size>1:
        print(a,b,m2[a].shape,m1[b].shape, f"corr(m2,m1)={corr(m2[a],m1[b]):+.3f}", f"corr(m2,m3)={corr(m2[a],m3[b]):+.3f}" if m3[b].std()>0 else "")
