import numpy as np,sys
B='/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/'
for i in (1,2,3):
    d=np.load(B+f'model_{i}.npz');print('== model',i)
    for k in d.files:
        a=d[k];s=f'{k} {a.shape} {a.dtype} mean={a.mean():.4g} std={a.std():.4g} min={a.min():.3g} max={a.max():.3g}'
        if a.ndim>=2:
            m=a.reshape(a.shape[0],-1) if a.ndim>2 else a
            sv=np.linalg.svd(m.astype(float),compute_uv=False);p=sv/sv.sum()
            s+=f' erank={np.exp(-(p*np.log(p+1e-12)).sum()):.1f} s0/s1={sv[0]/sv[1]:.2f} zero={np.mean(a==0):.3f}'
        elif a.size<=4: s+=f' val={a}'
        print(s)
