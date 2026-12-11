# Test inner activation: BN_a output ~ N(beta,gamma^2) per channel -> act -> Linear -> predicted running mean of next BN.
import numpy as np
from scipy.stats import norm
L=lambda i: dict(np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz"))
m1,m2=L(1),L(2)
z=np.random.default_rng(0).standard_normal(200000)
acts={
 "relu":lambda x:np.maximum(x,0),
 "gelu":lambda x:0.5*x*(1+np.tanh(0.79788456*(x+0.044715*x**3))),
 "silu":lambda x:x/(1+np.exp(-x)),
 "leaky0.1":lambda x:np.where(x>0,x,0.1*x),
 "elu":lambda x:np.where(x>0,x,np.exp(np.minimum(x,0))-1),
 "tanh":np.tanh,
 "identity":lambda x:x,
}
def emean(act,beta,gamma):
    return np.array([act(b+g*z).mean() for b,g in zip(beta,gamma)])
def r2(p,y): return 1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)
def test(m,g,b,W,bias,rm,name):
    beta=m[b].astype(float); gamma=m[g].astype(float); W_=m[W].astype(float); y=m[rm].astype(float)-m[bias].astype(float)
    out=[]
    for an,a in acts.items():
        p=W_@emean(a,beta,gamma)
        out.append(f"{an}:R2={r2(p,y):+.3f},r={np.corrcoef(p,y)[0,1]:+.3f}")
    print(name,"|"," ".join(out))
for tag,m,off in (("m1A",m1,0),("m1B",m1,58),("m2",m2,0)):
    P=lambda j: f"p{j+off:03d}"
    test(m,P(6),P(7),P(4),P(5),P(13),tag+" blk1 BN1024->act->fc2->BN512")
    test(m,P(20),P(21),P(18),P(19),P(27),tag+" blk2")
    test(m,P(34),P(35),P(32),P(33),P(41),tag+" blk3")
for tag,m,off in (("m1H",m1,62),("m2H",m2,0)):
    P=lambda j: f"p{j+off:03d}"
    test(m,P(68),P(69),P(66),P(67),P(75),tag+" hblk1 BN128->act->fc2->BN64")
    test(m,P(82),P(83),P(80),P(81),P(89),tag+" hblk2")
# Input projection test: BN_in output ~ N(beta,gamma^2) independent -> W000 -> act -> should give E[block1 input] recovered by lstsq
print("== input projection p000 after BN_in, compare with recovered E[blk1 input]")
for tag,m,off in (("m1A",m1,0),("m1B",m1,58),("m2",m2,0)):
    P=lambda j: f"p{j+off:03d}"
    Wb=m[P(2)].astype(float); yb=m[P(8)].astype(float)-m[P(3)].astype(float)
    Eh=np.linalg.lstsq(Wb,yb,rcond=None)[0]
    W0=m[P(0)].astype(float); b0=m[P(1)].astype(float)
    beta=m[P(49)].astype(float); gamma=m[P(48)].astype(float)
    mu=W0@beta+b0; sd_ind=np.sqrt((W0**2)@(gamma**2))
    # implied sigma under ReLU: E=mu*Phi(mu/s)+s*phi(mu/s); solve per unit
    from scipy.optimize import brentq
    def er(mu_,s): return mu_*norm.cdf(mu_/s)+s*norm.pdf(mu_/s)
    s_imp=[]
    for mi,ei in zip(mu,Eh):
        f=lambda s: er(mi,s)-ei
        try: s_imp.append(brentq(f,1e-4,100))
        except Exception: s_imp.append(np.nan)
    s_imp=np.array(s_imp)
    pred_ind=er(mu,sd_ind)
    print(tag,f"mu(preact) mean={mu.mean():.3f} sd={mu.std():.3f}; indep-sigma mean={sd_ind.mean():.3f}; E[h] recovered mean={Eh.mean():.3f}; pred(ReLU,indep) mean={pred_ind.mean():.3f} r={np.corrcoef(pred_ind,Eh)[0,1]:.3f}; implied sigma mean={np.nanmean(s_imp):.3f} (nan {np.isnan(s_imp).sum()}); corr(implied,indep)={np.corrcoef(np.nan_to_num(s_imp),sd_ind)[0,1]:.3f}")
