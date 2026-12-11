# Calibration: train the reconstructed head architecture (zero-bias init, PyTorch default weights) on teacher data
# under CE vs BCE(one-hot) vs BCE(multi-label), and compare final-layer signatures with the real models.
import numpy as np, torch, time
torch.set_num_threads(8)
class ResB(torch.nn.Module):
    def __init__(s,d,h):
        super().__init__(); s.f1=torch.nn.Linear(d,h); s.f2=torch.nn.Linear(h,d); s.b1=torch.nn.BatchNorm1d(h); s.b2=torch.nn.BatchNorm1d(d)
    def forward(s,x): return torch.relu(x+s.b2(s.f2(torch.relu(s.b1(s.f1(x))))))
def make():
    net=torch.nn.Sequential(torch.nn.Linear(128,256),torch.nn.ReLU(),torch.nn.Linear(256,128),torch.nn.ReLU(),torch.nn.Linear(128,64),torch.nn.ReLU(),
        ResB(64,128),ResB(64,128),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,23))
    for mod in net.modules():
        if isinstance(mod,torch.nn.Linear): torch.nn.init.zeros_(mod.bias)
    return net
def run(loss,seed,lr,steps=3600,bs=64):
    g=torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    T=torch.randn(23,128,generator=g); prior=torch.linspace(-1.5,1.5,23)[torch.randperm(23,generator=g)]
    net=make(); opt=torch.optim.Adam(net.parameters(),lr=lr)
    for it in range(steps):
        x=torch.randn(bs,128,generator=g); s=x@T.T/6+prior
        if loss=="ce":
            y=(s+0.7*torch.randn(bs,23,generator=g)).argmax(1); l=torch.nn.functional.cross_entropy(net(x),y)
        elif loss=="bce1":
            y=(s+0.7*torch.randn(bs,23,generator=g)).argmax(1); l=torch.nn.functional.binary_cross_entropy_with_logits(net(x),torch.nn.functional.one_hot(y,23).float())
        else:
            Y=((s+0.7*torch.randn(bs,23,generator=g))>2.2).float(); l=torch.nn.functional.binary_cross_entropy_with_logits(net(x),Y)
        opt.zero_grad(); l.backward(); opt.step()
    net.eval(); W=net[-1].weight.detach(); b=net[-1].bias.detach()
    with torch.no_grad():
        x=torch.randn(4000,128,generator=g); lo=net(x)
    rnd=W.norm(dim=1).mean()/np.sqrt(23)
    return dict(bmean=b.mean().item(),bsd=b.std().item(),meanrow_ratio=(W.mean(0).norm()/rnd).item(),
                cosrow=torch.nn.functional.cosine_similarity(W,W.mean(0,keepdim=True)).mean().item(),meanlogit=lo.mean().item(),
                wstd_ratio=(W.std()/(1/np.sqrt(32)/np.sqrt(3))).item())
t0=time.time()
for lr in (3e-4,1e-3,3e-3):
    for loss in ("ce","bce1","bceML"):
        rs=[run(loss,s,lr) for s in range(3)]
        print(f"lr={lr:g} {loss:5s}: "+"  ".join(f"{k}=" + "/".join(f"{r[k]:+.2f}" for r in rs) for k in rs[0]), f"({time.time()-t0:.0f}s)",flush=True)
print("REAL m1: bmean=+0.05 bsd=0.11 meanrow_ratio=1.62 cosrow=0.33 meanlogit(synth)=-3.6 wstd_ratio=1.47")
print("REAL m2: bmean=-0.02 bsd=0.12 meanrow_ratio=1.41 cosrow=0.28 meanlogit(synth)=-2.1 wstd_ratio=%.2f"%(np.load('/private/tmp/wsp_blind/pkg/model_2.npz')['p094'].std()/(1/np.sqrt(32)/np.sqrt(3))))
