import sys; sys.path.insert(0,"/private/tmp/wsp_blind/work_A")
from tfwd import *
S=np.load("/private/tmp/wsp_blind/work_A/synth_inputs.npz")
def score(R):
    res={}
    for name,x,rm,rv in R.items:
        if name.startswith("H"):
            mu=x.mean(0).numpy(); var=x.var(0).numpy(); rm=rm.numpy(); rv=rv.numpy()
            r2m=1-np.sum((mu-rm)**2)/np.sum((rm-rm.mean())**2)
            res[name]=(r2m, np.median(var/rv), np.corrcoef(np.log(var+1e-9),np.log(rv))[0,1])
    return res
m1=load(1); m2=load(2)
xa=torch.tensor(S['m1A'],dtype=torch.float32); xb=torch.tensor(S['m1B'],dtype=torch.float32); x2=torch.tensor(S['m2A'],dtype=torch.float32)
print("== Model 2 (single branch)")
for relu_out in (True,False):
    for mode in ("seq","res"):
        R=Rec(); a=branch(x2,m2,0,R,"A",relu_out); head(a,m2,0,R,mode)
        s=score(R); print(f" relu_after_branchBN={relu_out} head={mode}: "+"; ".join(f"{k}: meanR2={v[0]:+.3f} varRatio={v[1]:.2f} logvar r={v[2]:+.2f}" for k,v in s.items()))
print("== Model 1 (two branches + gate)")
for relu_out in (True,False):
  for gk in ("sigmoid","softmax","sum","onlyA","onlyB","mean"):
    for mode in ("seq",):
        R=Rec(); a=branch(xa,m1,0,R,"A",relu_out); b=branch(xb,m1,58,R,"B",relu_out)
        if gk in ("sigmoid","softmax"): w,l=gate(a,b,m1,gk); f=w[:,:1]*a+w[:,1:2]*b
        elif gk=="sum": f=a+b
        elif gk=="mean": f=(a+b)/2
        elif gk=="onlyA": f=a
        else: f=b
        head(f,m1,62,R,mode)
        s=score(R); print(f" relu={relu_out} gate={gk}: "+"; ".join(f"{k}: mR2={v[0]:+.3f} vR={v[1]:.2f} r={v[2]:+.2f}" for k,v in s.items()))
        if gk in("sigmoid","softmax"): print("    gate weights mean",w.mean(0).numpy().round(3),"sd",w.std(0).numpy().round(3),"logits mean",l.mean(0).numpy().round(3))
