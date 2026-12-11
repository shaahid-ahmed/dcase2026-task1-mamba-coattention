import numpy as np, sys, itertools
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from fwd import *
P='/private/tmp/wsp_blind/pkg/'
pr=np.load(P+'probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
m1=load('model_1'); p=m1; m2=load('model_2')
R=ACTS['relu']; I=lambda x:x; rng=np.random.default_rng(5)
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def LN(x): return (x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1e-5)
def L2n(x): return x/np.linalg.norm(x,axis=1,keepdims=True)
def L(p,h,i): return lin(h,p['p%03d'%i],p['p%03d'%(i+1)])
def branch_pre(p,x,o):
    h=bn(x,*bnp(p,o+48)); h=R(L(p,h,o))
    for (w1,w2,b1,b2) in [(2,4,6,11),(16,18,20,25),(30,32,34,39)]:
        z=R(bn(L(p,h,o+w1),*bnp(p,o+b1))); z=bn(L(p,z,o+w2),*bnp(p,o+b2)); h=R(h+z)
    h=R(L(p,h,o+44)); return bn(L(p,h,o+46),*bnp(p,o+53))
def headf(p,f,o,log=None,blk='post'):
    h=R(L(p,R(L(p,f,o)),o+2)); h=R(L(p,h,o+4))
    for k,(w1,w2,b1,b2) in enumerate([(6,8,10,15),(20,22,24,29)]):
        z=R(bn(L(p,h,o+w1),*bnp(p,o+b1),log,'b%d128'%k)); z=bn(L(p,z,o+w2),*bnp(p,o+b2),log,'b%d64'%k)
        h=R(h+z) if blk=='post' else h+z
    h=R(L(p,h,o+34)); return L(p,h,o+36)
def m1fwd(XA,XB,bact,fnorm,log=None,retG=False):
    BA=R if bact=='relu' else I
    hA=BA(branch_pre(p,XA,0)); hB=BA(branch_pre(p,XB,58))
    G=sm(L(p,R(L(p,np.concatenate([hA,hB],1),116)),118))
    f=G[:,:1]*hA+G[:,1:]*hB
    if fnorm=='LN': f=LN(f)
    if fnorm=='L2': f=L2n(f)*np.sqrt(128)
    out=headf(p,f,120,log)
    return (out,G) if retG else out
outs={}
for bact,fnorm in [('relu','LN'),('none','none'),('none','LN'),('relu','none'),('relu','L2')]:
    rs=[];ms=[]
    for rep in range(5):
        lam=rng.beta(1,1,size=(700,1)); perm=rng.permutation(700)
        log=[]; m1fwd(lam*XA+(1-lam)*XA[perm],lam*XB+(1-lam)*XB[perm],bact,fnorm,log)
        rs.append([r[3] for r in log]); ms.append([r[1] for r in log])
    log=[]; outs[(bact,fnorm)]=m1fwd(XA,XB,bact,fnorm,log)
    print(bact,fnorm,'NO-mix: mu',np.round([r[1] for r in log],3),'ratio',np.round([r[3] for r in log],2),'| mixup a=1: mu',np.round(np.mean(ms,0),3),'ratio',np.round(np.mean(rs,0),2))
ks=list(outs)
for a,b in itertools.combinations(ks,2):
    print(a,b,'argmax agree %.3f'%(outs[a].argmax(1)==outs[b].argmax(1)).mean())
# model 2
for bact,fnorm in [('relu','none'),('none','none'),('relu','LN'),('none','LN')]:
    h=branch_pre(m2,XA,0); h=R(h) if bact=='relu' else h
    if fnorm=='LN': h=LN(h)
    log=[]; o=headf(m2,h,58,log)
    rs=[]
    for rep in range(5):
        lam=rng.beta(1,1,size=(700,1)); perm=rng.permutation(700)
        h=branch_pre(m2,lam*XA+(1-lam)*XA[perm],0); h=R(h) if bact=='relu' else h
        if fnorm=='LN': h=LN(h)
        lg=[]; headf(m2,h,58,lg); rs.append([r[3] for r in lg])
    print('M2',bact,fnorm,'mu',np.round([r[1] for r in log],3),'var',np.round([r[2] for r in log],3),'ratio',np.round([r[3] for r in log],2),'mix ratio',np.round(np.mean(rs,0),2))
