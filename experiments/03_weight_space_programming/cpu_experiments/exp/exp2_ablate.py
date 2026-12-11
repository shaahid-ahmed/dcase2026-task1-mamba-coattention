from common import *
ids,A,T,y=data(); torch.manual_seed(0); rng=np.random.RandomState(0)
KS=[1,2,4,8,16,32]; res={}
def logits(m,a,t):
    with torch.no_grad(): return m(a,t)[1]
def basis(m,ix,which):
    """contrast-sensitivity directions: top eigvecs of (G_err - G_ok) where G = sum g g^T, g = d CE / d input (eval mode)"""
    a=torch.tensor(A[ix]);t=torch.tensor(T[ix]);yy=torch.tensor(y[ix])
    x=(a if which=='A' else t).clone().requires_grad_(True)
    lg=m(x,t)[1] if which=='A' else m(a,x)[1]
    loss=torch.nn.functional.cross_entropy(lg,yy,reduction='none'); g=torch.autograd.grad(loss.sum(),x)[0].numpy()
    err=(lg.argmax(1)==yy).numpy()==False
    g=g/ (np.linalg.norm(g,axis=1,keepdims=True)+1e-9)
    C=g[err].T@g[err]/max(err.sum(),1)-g[~err].T@g[~err]/max((~err).sum(),1)
    w,V=np.linalg.eigh(C); return V[:,::-1].copy(), np.linalg.eigh(np.cov((A if which=='A' else T)[ix].T))[1][:,::-1].copy()
def proj(U): return torch.tensor(np.eye(512)-U@U.T,dtype=torch.float32)
def acc(m,a,t,yy,PA=None,PT=None):
    a=a@PA if PA is not None else a; t=t@PT if PT is not None else t
    return (logits(m,a,t).argmax(1).numpy()==yy).mean()
for f in range(5):
    m=load(f); vi=split_idx(f,ids,'val'); ti=test_idx(f,ids)
    av,tv=torch.tensor(A[vi]),torch.tensor(T[vi]); at,tt=torch.tensor(A[ti]),torch.tensor(T[ti]); yv,yt=y[vi],y[ti]
    base=(acc(m,at,tt,yt),acc(m,av,tv,yv)); res[f]={'base':base}
    for which in 'AT':
        Vc,Vp=basis(m,vi,which)   # edit-direction basis from VAL only
        for k in KS:
            rnd=np.linalg.qr(rng.randn(512,k))[0]
            for name,U in [('contrast',Vc[:,:k]),('pca',Vp[:,:k]),('random',rnd)]:
                P=proj(U); kw={'PA':P} if which=='A' else {'PT':P}
                res[f][(which,k,name)]=(acc(m,at,tt,yt,**kw),acc(m,av,tv,yv,**kw))
import pickle; pickle.dump(res,open(S+"/exp/exp2.pkl","wb"))
print("branch k method | test acc mean delta vs base (pts) [val delta] ; folds where test delta>0 /5")
for which in 'AT':
    for k in KS:
        out=[]
        for name in ['contrast','pca','random']:
            dt=np.array([res[f][(which,k,name)][0]-res[f]['base'][0] for f in range(5)])*100
            dv=np.array([res[f][(which,k,name)][1]-res[f]['base'][1] for f in range(5)])*100
            out.append(f"{name}: {dt.mean():+.2f} [{dv.mean():+.2f}] {int((dt>0).sum())}/5")
        print(which,k,' | '.join(out))
print("base test acc",np.mean([res[f]['base'][0] for f in range(5)]))
