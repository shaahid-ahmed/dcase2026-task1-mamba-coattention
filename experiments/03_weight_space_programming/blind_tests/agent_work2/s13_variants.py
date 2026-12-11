"""Refit the input distribution of model_2 under architecture variants and compare achievable BN-stat loss:
 - dropout rate inside residual blocks (train-mode BN stats include dropout effects)
 - whether the head's 128->256->128->64 MLP has ReLUs after each layer
 - whether residual blocks apply ReLU after the addition (re-checked with calibrated inputs)"""
import sys, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2")
from net import Net
from s09_calibrate import InputDist, bn_loss
F = torch.nn.functional
torch.manual_seed(2)

class Variant(Net):
    def __init__(self, m, head_acts=(1, 1, 1), post_res=True, drop=0.0):
        super().__init__(m); self.head_acts = head_acts; self.post_res = post_res; self.dropv = drop
    def branch(self, x, base, mode='eval', drop=0.0, input_bn_mode='eval'):
        a = self.act
        x = (x - self.p(base+50)) / torch.sqrt(self.p(base+51) + 1e-5) * self.p(base+48) + self.p(base+49)
        h = a(x @ self.p(base).T + self.p(base+1))
        for blk in range(3):
            o = base + 2 + 14*blk
            z = a(self.bn(h @ self.p(o).T + self.p(o+1), o+4, mode))
            if self.dropv > 0: z = F.dropout(z, self.dropv, training=True)
            z = self.bn(z @ self.p(o+2).T + self.p(o+3), o+9, mode)
            h = a(h + z) if self.post_res else h + z
        z = a(h @ self.p(base+44).T + self.p(base+45))
        return self.bn(z @ self.p(base+46).T + self.p(base+47), base+53, mode)
    def head(self, f, mode='eval', drop=0.0):
        a = self.act; o = 58; I = lambda t: t
        acts = [a if k else I for k in self.head_acts]
        z = acts[0](f @ self.p(o).T + self.p(o+1))
        z = acts[1](z @ self.p(o+2).T + self.p(o+3))
        h = acts[2](z @ self.p(o+4).T + self.p(o+5))
        for blk in range(2):
            q = o + 6 + 14*blk
            z = a(self.bn(h @ self.p(q).T + self.p(q+1), q+4, mode))
            if self.dropv > 0: z = F.dropout(z, self.dropv, training=True)
            z = self.bn(z @ self.p(q+2).T + self.p(q+3), q+9, mode)
            h = a(h + z) if self.post_res else h + z
        z = a(h @ self.p(o+34).T + self.p(o+35))
        return z @ self.p(o+36).T + self.p(o+37)

def fit_variant(net, steps=350, N=4096):
    dist = InputDist(net.p(50), net.p(51), 64)
    opt = torch.optim.Adam(dist.parameters(), lr=0.02)
    for it in range(steps):
        net.rec = []; net.forward(dist.sample(N), mode='train', branch_act=False)
        loss = bn_loss(net.rec); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        net.rec = []; net.forward(dist.sample(16384), mode='train', branch_act=False)
        per = {r[0]: float(torch.exp((r[2].log() - r[4].log()).mean())) for r in net.rec}
        return bn_loss(net.rec).item(), per

for name, kw in [('baseline (ReLU after head MLP layers, post-res ReLU, no dropout)', {}),
                 ('no ReLU after 128->64 head layer', dict(head_acts=(1, 1, 0))),
                 ('no ReLU after 256->128 head layer', dict(head_acts=(1, 0, 1))),
                 ('no ReLUs in head MLP', dict(head_acts=(0, 0, 0))),
                 ('no post-residual ReLU', dict(post_res=False)),
                 ('dropout 0.1 in blocks', dict(drop=0.1)),
                 ('dropout 0.3 in blocks', dict(drop=0.3)),
                 ('dropout 0.5 in blocks', dict(drop=0.5))]:
    l, per = fit_variant(Variant(2, **kw))
    print(f"{name}: fitted loss {l:.4f}  var ratios: " + " ".join(f"{k}:{v:.2f}" for k, v in per.items()), flush=True)
