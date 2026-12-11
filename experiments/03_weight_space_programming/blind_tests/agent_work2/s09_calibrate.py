"""Fit a low-rank+diag Gaussian input distribution (with means/vars pinned to the input-BN running stats)
so that train-mode batch statistics at every internal BN match the stored running stats.
Fit on model_2 (single-branch), then validate the fitted input-A distribution on model_1 branch A (held-out network)."""
import sys, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2")
from net import Net
torch.manual_seed(0)
W = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2/"

def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a @ b) / (a.norm() * b.norm() + 1e-12))

def bn_loss(rec, only=None):
    L = 0; n = 0
    for name, mu, var, rm, rv in rec:
        if only is not None and name not in only: continue
        L = L + (((mu - rm) ** 2) / rv).mean() + ((torch.log(var + 1e-8) - torch.log(rv)) ** 2).mean(); n += 1
    return L / n

def report(rec, tag):
    print(tag)
    for name, mu, var, rm, rv in rec:
        print(f"   {name}: meanCorr={corr(mu, rm):+.3f} meanErr/sd={float(((mu-rm).abs()/rv.sqrt()).mean()):.3f} logvarCorr={corr(var.log(), rv.log()):+.3f} varRatio(geo)={float(torch.exp((var.log()-rv.log()).mean())):.3f}")

class InputDist(torch.nn.Module):
    def __init__(self, rm, rv, r=64):
        super().__init__()
        self.rm, self.rv = rm, rv
        self.L = torch.nn.Parameter(torch.randn(512, r) * 0.05)
        self.logd = torch.nn.Parameter(torch.zeros(512))
    def sample(self, N):
        z = torch.randn(N, self.L.shape[1]); e = torch.randn(N, 512)
        n = z @ self.L.T + e * self.logd.exp()
        sd = torch.sqrt((self.L ** 2).sum(1) + self.logd.exp() ** 2)
        return self.rm + self.rv.sqrt() * n / sd
    def spectrum(self):
        C = self.L @ self.L.T + torch.diag(self.logd.exp() ** 2)
        sd = torch.sqrt(torch.diag(C)); C = C / sd[:, None] / sd[None, :]
        ev = torch.linalg.eigvalsh(C).flip(0)
        return ev

def fit(net, base, branch_act, steps=600, N=4096, r=64, drop=0.0, extra_head=True):
    rm, rv = net.p(base+50), net.p(base+51)
    dist = InputDist(rm, rv, r)
    opt = torch.optim.Adam(dist.parameters(), lr=0.02)
    for it in range(steps):
        net.rec = []
        x = dist.sample(N)
        if extra_head and not net.two:
            net.forward(x, mode='train', branch_act=branch_act, drop=drop)
        else:
            net.branch(x, base, 'train', drop)
        loss = bn_loss(net.rec)
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 200 == 0 or it == steps - 1:
            print(f"   it {it} loss {loss.item():.4f}")
    return dist, loss.item()

if __name__ == "__main__":
    net2 = Net(2)
    results = {}
    for ba in [True, False]:
        print(f"=== fit model_2 full net, branch_act={ba}")
        dist, l = fit(net2, 0, ba)
        results[ba] = (dist, l)
        with torch.no_grad():
            net2.rec = []; net2.forward(dist.sample(16384), mode='train', branch_act=ba)
            report(net2.rec, f"model_2 fitted (branch_act={ba}) final loss {bn_loss(net2.rec).item():.4f}")
    best_ba = min(results, key=lambda k: results[k][1])
    dist = results[best_ba][0]
    torch.save({'L': dist.L.detach(), 'logd': dist.logd.detach(), 'branch_act': best_ba}, W + "distA_from_m2.pt")
    ev = dist.spectrum().detach()
    print("fitted input-A correlation spectrum: top10", np.round(ev[:10].numpy(), 2), " participation ratio", float(ev.sum() ** 2 / (ev ** 2).sum()))
    # Held-out validation: model_1 branch A, using input distribution fitted on model_2
    net1 = Net(1)
    with torch.no_grad():
        x = dist.sample(16384)
        net1.rec = []; net1.branch(x, 0, 'train'); report(net1.rec, "HELD-OUT: model_1 branch A with input dist fitted on model_2")
        print("   loss", bn_loss(net1.rec).item())
        rm, rv = net1.p(50), net1.p(51)
        xg = rm + rv.sqrt() * torch.randn(16384, 512)
        net1.rec = []; net1.branch(xg, 0, 'train'); report(net1.rec, "BASELINE: model_1 branch A with diagonal Gaussian input")
        print("   loss", bn_loss(net1.rec).item())
        # cross-branch: does input-A dist explain branch B?  (B uses its own rm/rv but A's correlation)
        distB = InputDist(net1.p(108), net1.p(109)); distB.L.data = dist.L.data.clone(); distB.logd.data = dist.logd.data.clone()
        net1.rec = []; net1.branch(distB.sample(16384), 58, 'train'); report(net1.rec, "model_1 branch B with A's fitted correlation structure (B's own mean/var)")
        print("   loss", bn_loss(net1.rec).item())
        xg = net1.p(108) + net1.p(109).sqrt() * torch.randn(16384, 512)
        net1.rec = []; net1.branch(xg, 58, 'train'); print("   branch B diag-Gaussian baseline loss", bn_loss(net1.rec).item())
