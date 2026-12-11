from common import *
ids,A,T,y=data(); R=[]
for f in range(5):
    m=load(f); vi=split_idx(f,ids,'val'); ti=test_idx(f,ids)
    def get(ix):
        a,t=torch.tensor(A[ix]),torch.tensor(T[ix])
        with torch.no_grad():
            lf,_,_=fwd(m,a,t); la,_,_=fwd(m,a,t*0,torch.ones(len(a))); lt,_,_=fwd(m,a*0,t,torch.zeros(len(a)))
        return lf.softmax(1).numpy(),la.softmax(1).numpy(),lt.softmax(1).numpy(),y[ix]
    pv=get(vi); pt=get(ti)
    def pred(P,tau,lam):
        pf,pa,ptx,_=P; ca,ct=pa.max(1),ptx.max(1); d=ca-ct
        # logit-free late fusion: fused probs + lam * confidence-weighted solo probs; solo override when |d|>tau
        w=1/(1+np.exp(-10*d))[:,None]; mix=pf+lam*(w*pa+(1-w)*ptx); p=mix.argmax(1)
        ov=np.abs(d)>tau; sol=np.where(d>0,pa.argmax(1),ptx.argmax(1)); return np.where(ov,sol,p)
    grid=[(tau,lam) for tau in [0.3,0.5,0.7,0.9,2.0] for lam in [0,0.5,1,2]]
    best=max(grid,key=lambda g:(pred(pv,*g)==pv[3]).mean())
    R.append([(pt[0].argmax(1)==pt[3]).mean(),(pred(pt,*best)==pt[3]).mean(),*best]); print(f,np.round(R[-1],3))
print("mean fused %.4f  late-fusion %.4f"%tuple(np.mean(R,0)[:2]))
