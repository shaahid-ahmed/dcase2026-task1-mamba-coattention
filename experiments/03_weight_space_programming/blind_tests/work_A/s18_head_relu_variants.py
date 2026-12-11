import sys; sys.path.insert(0,"/private/tmp/wsp_blind/work_A")
from tfwd import *
S=np.load("/private/tmp/wsp_blind/work_A/synth_inputs.npz"); m=load(2)
x=torch.tensor(S['m2A'],dtype=torch.float32)
R0=Rec(); a=branch(x,m,0,R0,"A",False)
def headv(f,r1,r2,r3,R):
    y=f@m['p058'].T+m['p059']; y=relu(y) if r1 else y
    y=y@m['p060'].T+m['p061']; y=relu(y) if r2 else y
    y=y@m['p062'].T+m['p063']; y=relu(y) if r3 else y
    for k,(f1,f2,g1,g2) in enumerate(((64,66,68,73),(78,80,82,87))):
        t=y@m[P(f1,0)].T+m[P(f1+1,0)]; t=relu(R.bn(t,m,P(g1,0),P(g1+1,0),P(g1+2,0),P(g1+3,0),f"H{k+1}a"))
        t=t@m[P(f2,0)].T+m[P(f2+1,0)]; t=R.bn(t,m,P(g2,0),P(g2+1,0),P(g2+2,0),P(g2+3,0),f"H{k+1}b"); y=relu(y+t)
for r1 in (1,0):
  for r2 in (1,0):
    for r3 in (1,0):
        R=Rec(); headv(a,r1,r2,r3,R)
        out=[]
        for name,xx,rm,rv in R.items:
            mu=xx.mean(0).numpy(); var=xx.var(0).numpy(); rm=rm.numpy(); rv=rv.numpy()
            out.append(f"{name}: mR2={1-np.sum((mu-rm)**2)/np.sum((rm-rm.mean())**2):+.3f} vR={np.median(var/rv):.2f}")
        print(f"relu after p058={r1} p060={r2} p062={r3}: "+"; ".join(out))
