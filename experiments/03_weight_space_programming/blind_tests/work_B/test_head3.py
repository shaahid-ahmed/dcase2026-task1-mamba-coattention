import numpy as np, sys, itertools
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from fwd import *
P='/private/tmp/wsp_blind/pkg/'
pr=np.load(P+'probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
m1=load('model_1'); p=m1
R=ACTS['relu']; I=lambda x:x
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def LN(x): return (x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1e-5)
def branch_pre(p,x,o):
    # up to BNout (pre-activation)
    h=bn(x,*bnp(p,o+48))
    h=R(lin(h,p['p%03d'%o],p['p%03d'%(o+1)]))
    for (w1,w2,b1,b2) in [(2,4,6,11),(16,18,20,25),(30,32,34,39)]:
        z=R(bn(lin(h,p['p%03d'%(o+w1)],p['p%03d'%(o+w1+1)]),*bnp(p,o+b1)))
        z=bn(lin(z,p['p%03d'%(o+w2)],p['p%03d'%(o+w2+1)]),*bnp(p,o+b2))
        h=R(h+z)
    h=R(lin(h,p['p%03d'%(o+44)],p['p%03d'%(o+45)]))
    return bn(lin(h,p['p%03d'%(o+46)],p['p%03d'%(o+47)]),*bnp(p,o+53))
preA=branch_pre(p,XA,0); preB=branch_pre(p,XB,58)
def L(h,i): return lin(h,p['p%03d'%i],p['p%03d'%(i+1)])
res=[]
for bact,fnorm,first,a3,blk in itertools.product(['relu','none'],['none','LN'],['seq','res01','res01_noact','seq_noact2'],['relu','none'],['post','pre']):
    BA=R if bact=='relu' else I
    hA=BA(preA); hB=BA(preB)
    G=sm(L(R(L(np.concatenate([hA,hB],1),116)),118))
    f=G[:,:1]*hA+G[:,1:]*hB
    if fnorm=='LN': f=LN(f)
    if first=='seq': h=R(L(R(L(f,120)),122))
    elif first=='seq_noact2': h=L(R(L(f,120)),122)
    elif first=='res01': h=R(f+L(R(L(f,120)),122))
    else: h=f+L(R(L(f,120)),122)
    h=L(h,124); h=R(h) if a3=='relu' else h
    log=[]
    for k,(w1,w2,b1,b2) in enumerate([(126,128,130,135),(140,142,144,149)]):
        z=R(bn(L(h,w1),*bnp(p,b1),log,'b%d128'%k))
        z=bn(L(z,w2),*bnp(p,b2),log,'b%d64'%k)
        h=R(h+z) if blk=='post' else h+z
    a=np.array([[r[1],r[2],np.log(r[3])] for r in log])
    res.append((a[:,0].mean(),a[:,1].mean(),np.abs(a[:,2]).mean(),bact,fnorm,first,a3,blk,np.round(a[:,0],2),np.round(np.exp(a[:,2]),2)))
res.sort(key=lambda r:-r[0])
for r in res[:20]: print('mu %.3f var %.3f |logratio| %.2f'%r[:3], r[3:])
