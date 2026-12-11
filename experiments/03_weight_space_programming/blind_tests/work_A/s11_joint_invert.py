# Joint inversion for model 1: optimize paired (xa,xb) to match ALL BN stats incl. head, under fusion hypotheses.
import sys; sys.path.insert(0,"/private/tmp/wsp_blind/work_A")
from tfwd import *
import time
torch.manual_seed(0); torch.set_num_threads(8)
S=np.load("/private/tmp/wsp_blind/work_A/synth_inputs.npz")
m=load(1); N=1024
def fuse(a,b,kind):
    if kind in("sigmoid","softmax"):
        w,l=gate(a,b,m,kind); return w[:,:1]*a+w[:,1:2]*b,w
    if kind=="sum": return a+b,None
    if kind=="mean": return (a+b)/2,None
res={}
for kind in ("sigmoid","softmax","mean","sum"):
    xa=torch.tensor(S['m1A'],dtype=torch.float32).clone().requires_grad_(True)
    xb=torch.tensor(S['m1B'],dtype=torch.float32).clone().requires_grad_(True)
    opt=torch.optim.Adam([xa,xb],lr=2e-3); t0=time.time()
    for it in range(600):
        R=Rec(); a=branch(xa,m,0,R,"A",False); b=branch(xb,m,58,R,"B",False)
        f,w=fuse(a,b,kind); logits,pen,_=head(f,m,62,R)
        Lo,per=bnloss(R)
        opt.zero_grad(); Lo.backward(); opt.step()
    R=Rec(); a=branch(xa.detach(),m,0,R,"A",False); b=branch(xb.detach(),m,58,R,"B",False)
    f,w=fuse(a,b,kind); logits,pen,_=head(f,m,62,R); Lo,per=bnloss(R)
    hl=sum(v for k,v in per.items() if k.startswith("H")); bl=sum(v for k,v in per.items() if not k.startswith("H"))
    ca=np.mean([np.corrcoef(a[:,i].numpy(),b[:,i].numpy())[0,1] for i in range(128)])
    print(f"{kind}: total={float(Lo):.4f} head={hl:.4f} branches={bl:.4f}  mean per-dim corr(a_i,b_i)={ca:+.3f}  {('gate mean '+str(w.mean(0).numpy().round(3))+' sd '+str(w.std(0).numpy().round(3))) if w is not None else ''}  ({time.time()-t0:.0f}s)",flush=True)
    res[kind+"_xa"]=xa.detach().numpy(); res[kind+"_xb"]=xb.detach().numpy()
np.savez("/private/tmp/wsp_blind/work_A/synth_joint_m1.npz",**res)
print("DONE",flush=True)
