import sys; sys.path.insert(0,"/private/tmp/wsp_blind/work_A")
import numpy as np
from fwd import *
rng=np.random.default_rng(1)
m1,m2=load(1),load(2)
def cmp(name,x,rm,rv):
    mu=x.mean(0); var=x.var(0,ddof=1)
    print(f"  {name}: mean r={np.corrcoef(mu,rm)[0,1]:+.3f} (pred avg {mu.mean():+.3f} vs stored {rm.mean():+.3f}); var r={np.corrcoef(var,rv)[0,1]:+.3f} ratio pred/stored median={np.median(var/rv):.3f}")
N=20000
for tag,m,off in (("m1A",m1,0),("m1B",m1,58),("m2",m2,0)):
    print("==",tag,"synthetic iid Gaussian input matched to BN_in running stats")
    x=synth(m,off,N,rng)
    _,A=branch(x,m,off,True,True)
    for k,(g1,g2) in enumerate(((6,11),(20,25),(34,39))):
        cmp(f"blk{k+1} BN1024",A[f'blk{k+1}_pre1'],m[P(g1+2,off)],m[P(g1+3,off)])
        cmp(f"blk{k+1} BN512 ",A[f'blk{k+1}_pre2'],m[P(g2+2,off)],m[P(g2+3,off)])
    cmp("tail BN128",A['pre_bn128'],m[P(55,off)],m[P(56,off)])
    print("  frac dead (never active) after proj:",np.mean(A['proj'].max(0)==0).round(3)," blk_out mean",A['blk_out'].mean().round(3))
