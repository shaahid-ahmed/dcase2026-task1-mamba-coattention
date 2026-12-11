import numpy as np, sys, itertools
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from fwd import *
P='/private/tmp/wsp_blind/pkg/'
pr=np.load(P+'probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
p=load('model_1')
R=ACTS['relu']; I=lambda x:x; T=np.tanh
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def L(h,i): return lin(h,p['p%03d'%i],p['p%03d'%(i+1)])
def branch_pre(x,o,a0=R,a44=R,log=None,tag=''):
    h=bn(x,*bnp(p,o+48),log,tag+'in'); h=a0(L(h,o))
    for k,(w1,w2,b1,b2) in enumerate([(2,4,6,11),(16,18,20,25),(30,32,34,39)]):
        z=R(bn(L(h,o+w1),*bnp(p,o+b1),log,tag+'b%d_1024'%k)); z=bn(L(z,o+w2),*bnp(p,o+b2),log,tag+'b%d_512'%k); h=R(h+z)
    h=a44(L(h,o+44)); return bn(L(h,o+46),*bnp(p,o+53),log,tag+'out128')
def headf(f,log,a120=R,a122=R,a124=R):
    h=a122(L(a120(L(f,120)),122)); h=a124(L(h,124))
    for k,(w1,w2,b1,b2) in enumerate([(126,128,130,135),(140,142,144,149)]):
        z=R(bn(L(h,w1),*bnp(p,b1),log,'h%d128'%k)); z=bn(L(z,w2),*bnp(p,b2),log,'h%d64'%k); h=R(h+z)
    return L(R(L(h,154)),156)
def score(log): return np.mean([r[1] for r in log]),np.mean([r[2] for r in log])
print('branch variants (A,B): a0, a44')
for a0n,a0 in [('relu',R),('id',I)]:
    for a4n,a4 in [('relu',R),('id',I)]:
        log=[]; branch_pre(XA,0,a0,a4,log,'A'); branch_pre(XB,58,a0,a4,log,'B'); print(' ',a0n,a4n,'mu %.4f var %.4f'%score(log))
hA=branch_pre(XA,0); hB=branch_pre(XB,58)
print('gate variants:')
for order in ['AB','BA']:
  for gan,ga in [('relu',R),('tanh',T),('id',I)]:
    for gk in ['softmax','sigmoid']:
        c=np.concatenate([hA,hB] if order=='AB' else [hB,hA],1)
        gl=L(ga(L(c,116)),118); G=sm(gl) if gk=='softmax' else 1/(1+np.exp(-gl))
        f=G[:,:1]*hA+G[:,1:]*hB; log=[]; headf(f,log)
        print(' ',order,gan,gk,'mu %.4f var %.4f'%score(log),'G0 mean %.3f'%G[:,0].mean())
print('head first-layer acts:')
G=sm(L(R(L(np.concatenate([hA,hB],1),116)),118)); f=G[:,:1]*hA+G[:,1:]*hB
for combo in itertools.product([('relu',R),('id',I)],repeat=3):
    log=[]; headf(f,log,*[c[1] for c in combo]); print(' ',[c[0] for c in combo],'mu %.4f var %.4f'%score(log))
log=[]; f_onlyA=hA; headf(hA,log); print('only hA into head: mu %.4f var %.4f'%score(log))
log=[]; headf(hB,log); print('only hB into head: mu %.4f var %.4f'%score(log))
log=[]; headf(0.5*(hA+hB),log); print('fixed 0.5/0.5: mu %.4f var %.4f'%score(log))
