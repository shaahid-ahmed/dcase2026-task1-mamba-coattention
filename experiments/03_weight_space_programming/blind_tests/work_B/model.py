import numpy as np
P='/private/tmp/wsp_blind/pkg/'
def load(m): d=np.load(P+m+'.npz'); return {k:d[k].astype(np.float64) for k in d.files}
R=lambda x:np.maximum(x,0)
def sm(z): z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def L(p,h,i): return h@p['p%03d'%i].T+p['p%03d'%(i+1)]
def BN(p,x,i,eps=1e-5): w,b,rm,rv=[p['p%03d'%(i+j)] for j in range(4)]; return (x-rm)/np.sqrt(rv+eps)*w+b
def branch(p,x,o):
    h=BN(p,x,o+48); h=R(L(p,h,o))
    for (w1,w2,b1,b2) in [(2,4,6,11),(16,18,20,25),(30,32,34,39)]:
        z=R(BN(p,L(p,h,o+w1),o+b1)); z=BN(p,L(p,z,o+w2),o+b2); h=R(h+z)
    h=R(L(p,h,o+44)); return BN(p,L(p,h,o+46),o+53)   # 128-d embedding, no activation
def head(p,f,o,return_hidden=False):
    h=R(L(p,R(L(p,f,o)),o+2)); h=R(L(p,h,o+4))
    for (w1,w2,b1,b2) in [(6,8,10,15),(20,22,24,29)]:
        z=R(BN(p,L(p,h,o+w1),o+b1)); z=BN(p,L(p,z,o+w2),o+b2); h=R(h+z)
    h32=R(L(p,h,o+34)); out=L(p,h32,o+36)
    return (out,h32) if return_hidden else out
def gate(p,eA,eB): return sm(L(p,R(L(p,np.concatenate([eA,eB],1),116)),118))
def m1_forward(p,XA,XB,force_gate=None):
    eA=branch(p,XA,0); eB=branch(p,XB,58); G=gate(p,eA,eB)
    if force_gate is not None: G=np.tile(np.array(force_gate,float),(len(XA),1))
    f=G[:,:1]*eA+G[:,1:]*eB
    out,h32=head(p,f,120,True)
    return dict(logits=out,G=G,eA=eA,eB=eB,h32=h32)
def m2_forward(p,X):
    e=branch(p,X,0); out,h32=head(p,e,58,True); return dict(logits=out,e=e,h32=h32)
