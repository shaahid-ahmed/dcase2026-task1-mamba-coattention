import numpy as np, sys
for m in ['model_1','model_2','model_3']:
    d=np.load(f'/private/tmp/wsp_blind/pkg/{m}.npz')
    print('==',m, len(d.files))
    for k in d.files:
        a=d[k]
        print(k,a.shape,a.dtype, f'mean={a.mean():.4g} std={a.std():.4g} min={a.min():.4g} max={a.max():.4g}' if a.size>0 and a.dtype.kind=='f' else a.ravel()[:5])
p=np.load('/private/tmp/wsp_blind/pkg/probe_inputs.npz')
for k in p.files:
    a=p[k]; print(k,a.shape,a.dtype,a.mean(),a.std(),a.min(),a.max())
