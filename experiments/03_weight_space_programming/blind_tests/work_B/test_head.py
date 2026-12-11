import numpy as np, sys
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from fwd import *
P='/private/tmp/wsp_blind/pkg/'
pr=np.load(P+'probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
m1=load('model_1'); m2=load('model_2')
R=ACTS['relu']
hA=branch(m1,XA,0,'relu'); hB=branch(m1,XB,58,'relu')
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
variants={}
for order in ['AB','BA']:
    c=np.concatenate([hA,hB] if order=='AB' else [hB,hA],1)
    for gact in ['relu','tanh']:
        g=lin(c,m1['p116'],m1['p117']); g=R(g) if gact=='relu' else np.tanh(g)
        gl=lin(g,m1['p118'],m1['p119'])
        for gk in ['softmax','sigmoid']:
            G=sm(gl) if gk=='softmax' else 1/(1+np.exp(-gl))
            f=G[:,0:1]*hA+G[:,1:2]*hB
            log=[]; out=head(m1,f,120,'relu',log)
            variants[(order,gact,gk)]=(np.mean([r[2] for r in log]),np.mean([r[1] for r in log]),np.median([r[3] for r in log]),G[:,0].mean(),log)
for k,v in variants.items(): print(k,'corr_var %.3f corr_mu %.3f ratio %.3f meanG0 %.3f'%v[:4])
# baselines: only A, only B, mean
for nm,f in [('onlyA',hA),('onlyB',hB),('avg',0.5*(hA+hB))]:
    log=[]; head(m1,f,120,'relu',log); print(nm,'corr_var %.3f corr_mu %.3f ratio %.3f'%(np.mean([r[2] for r in log]),np.mean([r[1] for r in log]),np.median([r[3] for r in log])))
print('best detail:')
for r in variants[('AB','relu','softmax')][4]: print('  %-18s corr_mu=%.3f corr_var=%.3f med(var/rv)=%.3f |dmu|/sd=%.3f'%r)
print('== model_2')
for X,nm in [(XA,'x_A'),(XB,'x_B')]:
    log=[]; h=branch(m2,X,0,'relu',log,'M2.'); out=head(m2,h,58,'relu',log)
    print(nm,'corr_var %.3f corr_mu %.3f ratio %.3f'%(np.mean([r[2] for r in log]),np.mean([r[1] for r in log]),np.median([r[3] for r in log])))
    if nm=='x_A':
        for r in log: print('  %-18s corr_mu=%.3f corr_var=%.3f med(var/rv)=%.3f |dmu|/sd=%.3f'%r)
# mixup simulation: does mixing probe inputs w/ lambda~Beta(a,a) bring var ratio to 1?
rng=np.random.default_rng(0)
for a in [0.2,0.4,1.0,2.0]:
    rs=[]
    for rep in range(3):
        lam=rng.beta(a,a,size=(700,1)); perm=rng.permutation(700)
        XAm=lam*XA+(1-lam)*XA[perm]; XBm=lam*XB+(1-lam)*XB[perm]
        log=[]; ha=branch(m1,XAm,0,'relu',log,'A'); hb=branch(m1,XBm,58,'relu',log,'B')
        rs.append([r[3] for r in log])
    rs=np.array(rs).mean(0); print('mixup alpha',a,'per-layer var ratio',np.round(rs,2),'median %.3f'%np.median(rs))
