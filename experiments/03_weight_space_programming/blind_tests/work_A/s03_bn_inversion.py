# Invert BN running means: running_mean = W @ E[in] + b  (exact in expectation).
# Overdetermined cases (out_dim > in_dim) give a recoverable E[in] and a residual test.
import numpy as np
from scipy.optimize import nnls
L=lambda i: dict(np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz"))
m1,m2=L(1),L(2)
def solve(m,W,b,rm,name):
    W=m[W].astype(np.float64); b=m[b].astype(np.float64); rm=m[rm].astype(np.float64)
    y=rm-b
    x,res,rk,sv=np.linalg.lstsq(W,y,rcond=None)
    r2=1-np.sum((W@x-y)**2)/np.sum((y-y.mean())**2)
    xn,rn=nnls(W,y,maxiter=5000)
    r2n=1-np.sum((W@xn-y)**2)/np.sum((y-y.mean())**2)
    print(f"{name}: W{W.shape} LS R2={r2:.4f}; E[in]: mean={x.mean():.3f} min={x.min():.3f} frac<0={np.mean(x<0):.2f} frac<-0.05={np.mean(x<-0.05):.2f} | NNLS R2={r2n:.4f} frac==0={np.mean(xn<1e-9):.2f}")
    return x,xn
for tag,m,off in (("m1A",m1,0),("m1B",m1,58),("m2",m2,0)):
    P=lambda j: f"p{j+off:03d}"
    print("==",tag)
    solve(m,P(2),P(3),P(8),"blk1 fc1(1024x512)->BN1024")
    solve(m,P(16),P(17),P(22),"blk2 fc1->BN1024")
    solve(m,P(30),P(31),P(36),"blk3 fc1->BN1024")
    solve(m,P(4),P(5),P(13),"blk1 fc2(512x1024)->BN512 [underdet]")
    solve(m,P(46),P(47),P(55),"proj 256->128 ->BN128 [underdet]")
for tag,m,off in (("m1 head",m1,62),("m2 head",m2,0)):
    P=lambda j: f"p{j+off:03d}"
    print("==",tag)
    solve(m,P(64),P(65),P(70),"hblk1 fc1(128x64)->BN128")
    solve(m,P(78),P(79),P(84),"hblk2 fc1(128x64)->BN128")
    solve(m,P(66),P(67),P(75),"hblk1 fc2(64x128)->BN64 [square-ish underdet]")
    solve(m,P(80),P(81),P(89),"hblk2 fc2(64x128)->BN64")
