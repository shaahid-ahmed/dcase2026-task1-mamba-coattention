import numpy as np
P='/private/tmp/wsp_blind/pkg/'
def load(m): d=np.load(P+m+'.npz'); return {k:d[k].astype(np.float64) for k in d.files}
def lin(x,W,b): return x@W.T+b
def gelu(x):
    from math import sqrt
    import numpy as np
    from scipy.special import erf
    return 0.5*x*(1+erf(x/np.sqrt(2)))
ACTS={'relu':lambda x:np.maximum(x,0),'gelu':None,'silu':lambda x:x/(1+np.exp(-x)),'lrelu':lambda x:np.where(x>0,x,0.01*x),'elu':lambda x:np.where(x>0,x,np.exp(np.minimum(x,0))-1)}
try:
    from scipy.special import erf
    ACTS['gelu']=lambda x:0.5*x*(1+erf(x/np.sqrt(2)))
except Exception:
    ACTS['gelu']=lambda x:0.5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+0.044715*x**3)))
def bn(x,w,b,rm,rv,log=None,name=None,eps=1e-5):
    if log is not None:
        mu=x.mean(0); var=x.var(0,ddof=1)
        log.append((name,np.corrcoef(mu,rm)[0,1],np.corrcoef(var,rv)[0,1],np.median(var/rv),np.mean(np.abs(mu-rm))/np.sqrt(rv).mean()))
    return (x-rm)/np.sqrt(rv+eps)*w+b
def bnp(p,i): return [p['p%03d'%(i+j)] for j in range(4)]
def branch(p,x,o,act,log=None,tag='',resid_post_act=True):
    # o = offset of branch params
    A=ACTS[act]
    h=bn(x,*bnp(p,o+48),log,tag+'BNin512')
    h=A(lin(h,p['p%03d'%o],p['p%03d'%(o+1)]))
    for k,(w1,w2,b1,b2) in enumerate([(2,4,6,11),(16,18,20,25),(30,32,34,39)]):
        z=lin(h,p['p%03d'%(o+w1)],p['p%03d'%(o+w1+1)])
        z=A(bn(z,*bnp(p,o+b1),log,tag+f'blk{k}BN1024'))
        z=lin(z,p['p%03d'%(o+w2)],p['p%03d'%(o+w2+1)])
        z=bn(z,*bnp(p,o+b2),log,tag+f'blk{k}BN512')
        h=A(h+z) if resid_post_act else h+z
    h=A(lin(h,p['p%03d'%(o+44)],p['p%03d'%(o+45)]))
    h=lin(h,p['p%03d'%(o+46)],p['p%03d'%(o+47)])
    h=A(bn(h,*bnp(p,o+53),log,tag+'BNout128'))
    return h
def head(p,f,o,act,log=None):
    A=ACTS[act]
    h=A(lin(f,p['p%03d'%o],p['p%03d'%(o+1)]))      # 128->256
    h=A(lin(h,p['p%03d'%(o+2)],p['p%03d'%(o+3)]))  # 256->128
    h=A(lin(h,p['p%03d'%(o+4)],p['p%03d'%(o+5)]))  # 128->64
    for k,(w1,w2,b1,b2) in enumerate([(6,8,10,15),(20,22,24,29)]):
        z=lin(h,p['p%03d'%(o+w1)],p['p%03d'%(o+w1+1)])
        z=A(bn(z,*bnp(p,o+b1),log,f'head{k}BN128'))
        z=lin(z,p['p%03d'%(o+w2)],p['p%03d'%(o+w2+1)])
        z=bn(z,*bnp(p,o+b2),log,f'head{k}BN64')
        h=A(h+z)
    h=A(lin(h,p['p%03d'%(o+34)],p['p%03d'%(o+35)]))
    return lin(h,p['p%03d'%(o+36)],p['p%03d'%(o+37)])
