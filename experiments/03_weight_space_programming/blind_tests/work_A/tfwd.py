# torch version of reconstructed forward, with BN-statistics capture for inversion
import numpy as np, torch
torch.set_default_dtype(torch.float32)
def load(i): return {k:torch.tensor(v.astype(np.float32) if v.dtype.kind=="f" else v) for k,v in np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz").items()}
def P(j,off): return f"p{j+off:03d}"
relu=torch.relu
class Rec:
    def __init__(s): s.items=[]
    def bn(s,x,m,g,b,rm,rv,name,eps=1e-5):
        s.items.append((name,x,m[rm],m[rv]))
        return (x-m[rm])/torch.sqrt(m[rv]+eps)*m[g]+m[b]
def branch(x,m,off,R,tag,relu_out=True):
    h=R.bn(x,m,P(48,off),P(49,off),P(50,off),P(51,off),tag+"bn_in")
    h=relu(h@m[P(0,off)].T+m[P(1,off)])
    for k,(f1,f2,g1,g2) in enumerate(((2,4,6,11),(16,18,20,25),(30,32,34,39))):
        t=h@m[P(f1,off)].T+m[P(f1+1,off)]
        t=relu(R.bn(t,m,P(g1,off),P(g1+1,off),P(g1+2,off),P(g1+3,off),tag+f"blk{k+1}a"))
        t=t@m[P(f2,off)].T+m[P(f2+1,off)]
        t=R.bn(t,m,P(g2,off),P(g2+1,off),P(g2+2,off),P(g2+3,off),tag+f"blk{k+1}b")
        h=relu(h+t)
    h=relu(h@m[P(44,off)].T+m[P(45,off)])
    t=h@m[P(46,off)].T+m[P(47,off)]
    h=R.bn(t,m,P(53,off),P(54,off),P(55,off),P(56,off),tag+"tail")
    return relu(h) if relu_out else h
def head(f,m,off,R,mode="seq"):
    y=relu(f@m[P(58,off)].T+m[P(59,off)])
    y2=y@m[P(60,off)].T+m[P(61,off)]
    y=relu(y2) if mode=="seq" else relu(f+y2)
    y=relu(y@m[P(62,off)].T+m[P(63,off)])
    for k,(f1,f2,g1,g2) in enumerate(((64,66,68,73),(78,80,82,87))):
        t=y@m[P(f1,off)].T+m[P(f1+1,off)]
        t=relu(R.bn(t,m,P(g1,off),P(g1+1,off),P(g1+2,off),P(g1+3,off),f"H{k+1}a"))
        t=t@m[P(f2,off)].T+m[P(f2+1,off)]
        t=R.bn(t,m,P(g2,off),P(g2+1,off),P(g2+2,off),P(g2+3,off),f"H{k+1}b")
        y=relu(y+t)
    pen=relu(y@m[P(92,off)].T+m[P(93,off)])
    return pen@m[P(94,off)].T+m[P(95,off)], pen, y
def gate(a,b,m,kind):
    g=relu(torch.cat([a,b],1)@m['p116'].T+m['p117'])
    l=g@m['p118'].T+m['p119']
    w=torch.softmax(l,1) if kind=="softmax" else torch.sigmoid(l)
    return w,l
def bnloss(R,only=None):
    tot=0; per={}
    for name,x,rm,rv in R.items:
        if only and not any(name.startswith(o) for o in only): continue
        mu=x.mean(0); var=x.var(0)
        l=(((mu-rm)**2)/rv).mean()+((torch.log(var+1e-8)-torch.log(rv))**2).mean()
        per[name]=float(l.detach()); tot=tot+l
    return tot,per
