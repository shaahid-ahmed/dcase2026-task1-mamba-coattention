import numpy as np, sys
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from fwd import *
P='/private/tmp/wsp_blind/pkg/'
pr=np.load(P+'probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
m1=load('model_1')
R=ACTS['relu']; rng=np.random.default_rng(1)
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def fused(XA,XB):
    hA=branch(m1,XA,0,'relu'); hB=branch(m1,XB,58,'relu')
    G=sm(lin(R(lin(np.concatenate([hA,hB],1),m1['p116'],m1['p117'])),m1['p118'],m1['p119']))
    return G[:,0:1]*hA+G[:,1:2]*hB
def drop(x,p):
    if p<=0: return x
    return x*(rng.random(x.shape)>p)/(1-p)
def headv(p,f,o,variant,pd,log):
    A=R
    if variant=='seq':
        h=drop(A(lin(f,p['p%03d'%o],p['p%03d'%(o+1)])),pd)
        h=drop(A(lin(h,p['p%03d'%(o+2)],p['p%03d'%(o+3)])),pd)
        h=drop(A(lin(h,p['p%03d'%(o+4)],p['p%03d'%(o+5)])),pd)
    elif variant=='res01':
        h=A(f+lin(drop(A(lin(f,p['p%03d'%o],p['p%03d'%(o+1)])),pd),p['p%03d'%(o+2)],p['p%03d'%(o+3)]))
        h=drop(A(lin(h,p['p%03d'%(o+4)],p['p%03d'%(o+5)])),pd)
    elif variant=='res01_noact':
        h=f+lin(drop(A(lin(f,p['p%03d'%o],p['p%03d'%(o+1)])),pd),p['p%03d'%(o+2)],p['p%03d'%(o+3)])
        h=drop(A(lin(h,p['p%03d'%(o+4)],p['p%03d'%(o+5)])),pd)
    for k,(w1,w2,b1,b2) in enumerate([(6,8,10,15),(20,22,24,29)]):
        z=lin(h,p['p%03d'%(o+w1)],p['p%03d'%(o+w1+1)])
        z=drop(A(bn(z,*bnp(p,o+b1),log,f'head{k}BN128')),pd)
        z=lin(z,p['p%03d'%(o+w2)],p['p%03d'%(o+w2+1)])
        z=bn(z,*bnp(p,o+b2),log,f'head{k}BN64')
        h=A(h+z)
    return h
def summarize(logs):
    arr=np.array([[r[1],r[2],r[3]] for r in logs]).reshape(-1,4,3).mean(0)
    return arr
for variant in ['seq','res01','res01_noact']:
  for mix in [False,True]:
    for pd in [0,0.1,0.2,0.3,0.5]:
        logs=[]
        for rep in range(4 if (mix or pd>0) else 1):
            if mix:
                lam=rng.beta(1,1,size=(700,1)); perm=rng.permutation(700)
                f=fused(lam*XA+(1-lam)*XA[perm], lam*XB+(1-lam)*XB[perm])
            else: f=fused(XA,XB)
            headv(m1,f,120,variant,pd,logs)
        a=summarize(logs)
        print(f'{variant:12s} mix={mix!s:5s} drop={pd}: ', ' | '.join('mu%.2f var%.2f r%.2f'%tuple(x) for x in a))
