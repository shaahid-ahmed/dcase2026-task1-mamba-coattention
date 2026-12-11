import sys; sys.path.insert(0,"/private/tmp/wsp_blind/work_A")
from tfwd import *
import time
torch.manual_seed(0); torch.set_num_threads(8)
out={}
for tag,mi,off in (("m1A",1,0),("m1B",1,58),("m2A",2,0)):
    m=load(mi); N=1024; t0=time.time()
    x0=m[P(50,off)]+torch.sqrt(m[P(51,off)])*torch.randn(N,512)
    x=x0.clone().requires_grad_(True)
    opt=torch.optim.Adam([x],lr=3e-3)
    for it in range(800):
        R=Rec(); branch(x,m,off,R,"")
        Lo,per=bnloss(R)
        opt.zero_grad(); Lo.backward(); opt.step()
        if it%200==0 or it==799: print(tag,it,round(float(Lo.detach()),4),"%.0fs"%(time.time()-t0),flush=True)
    R=Rec(); branch(x.detach(),m,off,R,""); Lo,per=bnloss(R)
    print(tag,"final per-layer loss:",{k:round(v,3) for k,v in per.items()},flush=True)
    xd=x.detach().numpy().astype(np.float64)
    nrm=np.linalg.norm(xd,axis=1)
    C=np.cov(xd.T); ev=np.linalg.eigvalsh(C)[::-1]
    print(tag,"synthetic input: norm mean=%.3f sd=%.3f; top-10 eig frac=%.3f; eff.rank(participation)=%.1f"%(nrm.mean(),nrm.std(),ev[:10].sum()/ev.sum(),ev.sum()**2/(ev**2).sum()),flush=True)
    out[tag]=xd
np.savez("/private/tmp/wsp_blind/work_A/synth_inputs.npz",**out)
print("DONE",flush=True)
