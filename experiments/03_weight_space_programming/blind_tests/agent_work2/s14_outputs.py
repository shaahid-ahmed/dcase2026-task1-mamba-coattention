"""Output-level probes: logits at the mean input; sensitivity of model_1 to each branch; agreement of model_1 vs model_2
on identical A-inputs; untrained model_3 behaviour; correlation of the two models' outputs."""
import sys, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2")
from net import Net
from s09_calibrate import InputDist, corr
torch.manual_seed(3)
W = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/agent_work2/"
np.set_printoptions(precision=2, suppress=True, linewidth=200)
net1, net2, net3 = Net(1), Net(2), Net(3)
sA = torch.load(W + "distA_from_m2.pt"); sB = torch.load(W + "distB_from_m1.pt")
dA = InputDist(net1.p(50), net1.p(51)); dA.L.data = sA['L']; dA.logd.data = sA['logd']
dB = InputDist(net1.p(108), net1.p(109)); dB.L.data = sB['L']; dB.logd.data = sB['logd']
N = 16384
with torch.no_grad():
    mA, mB = net1.p(50)[None], net1.p(108)[None]
    o1 = net1.forward(mA, mB, branch_act=False); o2 = net2.forward(net2.p(50)[None], branch_act=False)
    print("logits at mean input  m1:", o1.numpy()); print("logits at mean input  m2:", o2.numpy())
    print("corr:", corr(o1[0], o2[0]))
    xA, xB = dA.sample(N), dB.sample(N)
    out1, g = net1.forward(xA, xB, branch_act=False, return_gate=True)
    out2 = net2.forward(xA, branch_act=False)
    # per-sample agreement between model_1 and model_2 on the same A inputs (B random)
    pc = [corr(out1[i], out2[i]) for i in range(2000)]
    print("per-sample corr of logit vectors m1 vs m2 (same xA, independent xB): mean %.3f" % np.mean(pc))
    print("per-class corr across samples m1 vs m2:", np.array([corr(out1[:, c], out2[:, c]) for c in range(23)]))
    # Sensitivity: variance of model_1 logits explained by A vs B (resample one input holding the other fixed)
    out1_Afix = net1.forward(xA, dB.sample(N), branch_act=False)
    out1_Bfix = net1.forward(dA.sample(N), xB, branch_act=False)
    vA = ((out1 + out1_Afix) / 2).var(0).mean() / out1.var(0).mean()
    rA = torch.stack([torch.tensor(corr(out1[:, c], out1_Afix[:, c])) for c in range(23)]).mean()
    rB = torch.stack([torch.tensor(corr(out1[:, c], out1_Bfix[:, c])) for c in range(23)]).mean()
    print("model_1: mean per-class corr of logits when only B is resampled (=share driven by A): %.3f ; when only A resampled (share driven by B): %.3f" % (rA, rB))
    # model_3 (untrained): behaviour
    o3 = net3.forward(xA, xB, branch_act=False)
    print("model_3 logits: mean %.3f sd(across samples, avg over classes) %.3f ; per-class means" % (o3.mean(), o3.std(0).mean()), o3.mean(0).numpy())
    print("model_3 across-sample logit sd relative to model_1:", float(o3.std(0).mean() / out1.std(0).mean()))
    # effective rank of output covariance
    for nm, o in [('m1', out1), ('m2', out2), ('m3', o3)]:
        C = torch.cov(o.T); ev = torch.linalg.eigvalsh(C).flip(0)
        print(nm, "output cov eigen top5", ev[:5].numpy(), " participation ratio %.2f" % float(ev.sum()**2 / (ev**2).sum()))
    # classwise output correlation structure (co-activation) vs classifier row-cos structure
    Cc1 = torch.corrcoef(out1.T); Cc2 = torch.corrcoef(out2.T)
    iu = torch.triu_indices(23, 23, 1)
    print("output co-activation corr structure m1 vs m2:", corr(Cc1[iu[0], iu[1]], Cc2[iu[0], iu[1]]))
    print("mean off-diag output corr m1 %.3f m2 %.3f" % (Cc1[iu[0], iu[1]].mean(), Cc2[iu[0], iu[1]].mean()))
    # per-sample mean logit (sum-direction) variability: under softmax-CE this direction is unconstrained
    for nm, o in [('m1', out1), ('m2', out2)]:
        s = o.mean(1); r = o - s[:, None]
        print(nm, "var of per-sample mean logit / mean per-class var: %.3f" % float(s.var() / o.var(0).mean()))
