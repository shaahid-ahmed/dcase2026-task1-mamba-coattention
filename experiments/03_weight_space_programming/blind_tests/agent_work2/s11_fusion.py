"""(1) Fit branch-B input distribution for model_1 (branch BN stats only).
(2) With A-dist (from model_2) and B-dist, test fusion hypotheses against model_1 post-fusion BN stats.
(3) Output analysis: logits / sigmoid / softmax statistics for model_1 and model_2 under fitted inputs."""
import sys, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2")
from net import Net
from s09_calibrate import InputDist, bn_loss, report, corr, fit
torch.manual_seed(1)
W = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2/"
np.set_printoptions(precision=3, suppress=True, linewidth=200)
net1, net2 = Net(1), Net(2)
sA = torch.load(W + "distA_from_m2.pt")
BA = sA['branch_act']; print("branch_act chosen by model_2 fit:", BA)
distA2 = InputDist(net2.p(50), net2.p(51)); distA2.L.data = sA['L']; distA2.logd.data = sA['logd']
distA1 = InputDist(net1.p(50), net1.p(51)); distA1.L.data = sA['L']; distA1.logd.data = sA['logd']
print("=== fit model_1 branch B input distribution (branch-B BN stats only)")
distB, lB = fit(net1, 58, BA, steps=600, extra_head=False)
torch.save({'L': distB.L.detach(), 'logd': distB.logd.detach()}, W + "distB_from_m1.pt")
evB = distB.spectrum().detach(); evA = distA1.spectrum().detach()
print("input-B corr spectrum top10", evB[:10].numpy(), "PR", float(evB.sum()**2 / (evB**2).sum()))
print("input-A corr spectrum top10", evA[:10].numpy(), "PR", float(evA.sum()**2 / (evA**2).sum()))
# similarity of fitted correlation structures A vs B
def corrmat(d):
    C = d.L @ d.L.T + torch.diag(d.logd.exp()**2); s = torch.sqrt(torch.diag(C)); return (C / s[:, None] / s[None, :]).detach()
CA, CB = corrmat(distA1), corrmat(distB)
iu = torch.triu_indices(512, 512, 1)
print("corr between fitted A and B input correlation matrices (off-diag):", corr(CA[iu[0], iu[1]], CB[iu[0], iu[1]]))
post = {f"p{i:03d}" for i in [130, 135, 144, 149]}
N = 16384
with torch.no_grad():
    xA, xB = distA1.sample(N), distB.sample(N)
    print("=== fusion hypotheses vs model_1 post-fusion BN stats (A,B sampled independently)")
    for ba in [True, False]:
        for gate in ['softmax', 'sigmoid', 'none']:
            net1.rec = []
            out, g = net1.forward(xA, xB, mode='train', branch_act=ba, gate=gate, return_gate=True)
            recs = [r for r in net1.rec if r[0] in post]
            print(f"branch_act={ba} gate={gate}: post-fusion loss={bn_loss(recs).item():.4f}  " + " ".join(f"{r[0]}:mc={corr(r[1], r[3]):+.3f},vr={float(torch.exp((r[2].log()-r[4].log()).mean())):.2f}" for r in recs))
    # single-branch ablations: only A, only B (gate forced)
    for nm, (a, b) in {'A only': (1., 0.), 'B only': (0., 1.), '0.5/0.5': (.5, .5)}.items():
        hA = torch.relu(net1.branch(xA, 0, 'train')) if BA else net1.branch(xA, 0, 'train')
        hB = torch.relu(net1.branch(xB, 58, 'train')) if BA else net1.branch(xB, 58, 'train')
        net1.rec = []; net1.head(a * hA + b * hB, 'train'); print(f"fixed gate {nm}: post-fusion loss={bn_loss(net1.rec).item():.4f}")
    # Gate statistics under eval mode
    net1.rec = None
    out1, g = net1.forward(xA, xB, mode='eval', branch_act=BA, gate='softmax', return_gate=True)
    print("gate (softmax) weight on branch A: mean %.3f sd %.3f min %.3f max %.3f; quantiles" % (g[:, 0].mean(), g[:, 0].std(), g[:, 0].min(), g[:, 0].max()), np.quantile(g[:, 0].numpy(), [.01, .1, .5, .9, .99]))
    # contribution scales of the two branches into fusion
    hA = torch.relu(net1.branch(xA, 0, 'eval')); hB = torch.relu(net1.branch(xB, 58, 'eval'))
    print("branch output norms: |hA| mean %.2f, |hB| mean %.2f; cos(mean hA, mean hB)=%.3f" % (hA.norm(dim=1).mean(), hB.norm(dim=1).mean(), corr(hA.mean(0), hB.mean(0))))
    out2 = net2.forward(distA2.sample(N), mode='eval', branch_act=BA)
    for nm, o in [('model_1', out1), ('model_2', out2)]:
        s = torch.sigmoid(o); p = torch.softmax(o, 1)
        print(f"=== {nm} outputs: logit mean per class", o.mean(0).numpy())
        print(f"    logit sd per class", o.std(0).numpy())
        print(f"    overall logit mean {o.mean():.3f}; frac logits>0 {float((o>0).float().mean()):.3f}; mean sum-of-sigmoids per sample {float(s.sum(1).mean()):.2f}; mean max softmax {float(p.max(1).values.mean()):.3f}; argmax class histogram", np.bincount(o.argmax(1).numpy(), minlength=23))
        print(f"    mean sigmoid per class", s.mean(0).numpy())
    print("corr of per-class mean logits m1 vs m2:", corr(out1.mean(0), out2.mean(0)), " corr per-class mean sigmoid:", corr(torch.sigmoid(out1).mean(0), torch.sigmoid(out2).mean(0)))
    print("corr of per-class mean logits (centered per sample) m1 vs m2:", corr((out1 - out1.mean(1, keepdim=True)).mean(0), (out2 - out2.mean(1, keepdim=True)).mean(0)))
    torch.save({'out1': out1, 'out2': out2}, W + "outs.pt")
