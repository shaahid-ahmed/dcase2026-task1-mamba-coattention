# Reconstructed forward pass (eval mode) for models 1/3 (two-branch + gate) and model 2 (single branch).
import numpy as np
def load(i): return {k:v.astype(np.float64) for k,v in np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz").items()}
relu=lambda x:np.maximum(x,0)
def bn(x,m,g,b,rm,rv,eps=1e-5): return (x-m[rm])/np.sqrt(m[rv]+eps)*m[g]+m[b]
def lin(x,m,W,b): return x@m[W].T+m[b]
def P(j,off): return f"p{j+off:03d}"
def branch(x,m,off,relu_out=True,ret_all=False):
    acts={}
    h=bn(x,m,P(48,off),P(49,off),P(50,off),P(51,off)); acts['bn_in']=h
    h=relu(lin(h,m,P(0,off),P(1,off))); acts['proj']=h
    for k,(f1,f2,g1,g2) in enumerate(((2,4,6,11),(16,18,20,25),(30,32,34,39))):
        acts[f'blk{k+1}_in']=h
        t=lin(h,m,P(f1,off),P(f1+1,off)); acts[f'blk{k+1}_pre1']=t
        t=relu(bn(t,m,P(g1,off),P(g1+1,off),P(g1+2,off),P(g1+3,off)))
        t=lin(t,m,P(f2,off),P(f2+1,off)); acts[f'blk{k+1}_pre2']=t
        t=bn(t,m,P(g2,off),P(g2+1,off),P(g2+2,off),P(g2+3,off))
        h=relu(h+t)
    acts['blk_out']=h
    h=relu(lin(h,m,P(44,off),P(45,off))); acts['down256']=h
    t=lin(h,m,P(46,off),P(47,off)); acts['pre_bn128']=t
    h=bn(t,m,P(53,off),P(54,off),P(55,off),P(56,off))
    if relu_out: h=relu(h)
    acts['out']=h
    return (h,acts) if ret_all else h
def head(f,m,off,ret_all=False,mode="seq"):
    acts={}
    y=relu(lin(f,m,P(58,off),P(59,off)))
    y2=lin(y,m,P(60,off),P(61,off))
    y=relu(y2) if mode=="seq" else relu(f+y2)
    y=relu(lin(y,m,P(62,off),P(63,off)))
    for k,(f1,f2,g1,g2) in enumerate(((64,66,68,73),(78,80,82,87))):
        acts[f'hblk{k+1}_in']=y
        t=lin(y,m,P(f1,off),P(f1+1,off)); acts[f'hblk{k+1}_pre1']=t
        t=relu(bn(t,m,P(g1,off),P(g1+1,off),P(g1+2,off),P(g1+3,off)))
        t=lin(t,m,P(f2,off),P(f2+1,off)); acts[f'hblk{k+1}_pre2']=t
        t=bn(t,m,P(g2,off),P(g2+1,off),P(g2+2,off),P(g2+3,off))
        y=relu(y+t)
    acts['hblk_out']=y
    y=relu(lin(y,m,P(92,off),P(93,off))); acts['pen32']=y
    logits=lin(y,m,P(94,off),P(95,off))
    return (logits,acts) if ret_all else logits
def gate(a,b,m,kind="softmax"):
    g=relu(np.concatenate([a,b],1)@m['p116'].T+m['p117'])
    l=g@m['p118'].T+m['p119']
    if kind=="softmax":
        e=np.exp(l-l.max(1,keepdims=True)); w=e/e.sum(1,keepdims=True)
    else: w=1/(1+np.exp(-l))
    return w,l
def model_two(xa,xb,m,gkind="softmax",ret_all=False,relu_out=True,hmode="seq"):
    a,aa=branch(xa,m,0,relu_out,True); b,ab=branch(xb,m,58,relu_out,True)
    w,l=gate(a,b,m,gkind)
    f=w[:,:1]*a+w[:,1:2]*b
    logits,ah=head(f,m,62,True,hmode)
    return (logits,dict(A=aa,B=ab,H=ah,w=w,gl=l,f=f)) if ret_all else logits
def model_one(x,m,ret_all=False,relu_out=True,hmode="seq"):
    a,aa=branch(x,m,0,relu_out,True)
    logits,ah=head(a,m,0,True,hmode)
    return (logits,dict(A=aa,H=ah)) if ret_all else logits
def synth(m,off,n,rng):
    mu=m[P(50,off)]; sd=np.sqrt(m[P(51,off)])
    return mu+sd*rng.standard_normal((n,len(mu)))
