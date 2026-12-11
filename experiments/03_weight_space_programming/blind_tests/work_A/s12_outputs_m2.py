# Output analysis on BN-calibrated synthetic inputs for model 2 (fully calibrated) - logits, sigmoid/softmax views
import sys; sys.path.insert(0,"/private/tmp/wsp_blind/work_A")
from tfwd import *
np.set_printoptions(precision=2,suppress=True,linewidth=200)
S=np.load("/private/tmp/wsp_blind/work_A/synth_inputs.npz")
m2=load(2)
x=torch.tensor(S['m2A'],dtype=torch.float32)
R=Rec(); a=branch(x,m2,0,R,"A",False); logits,pen,hy=head(a,m2,0,R)
Lg=logits.detach().numpy().astype(np.float64)
print("per-class mean logit:",Lg.mean(0))
print("per-class sd logit:  ",Lg.std(0))
print("overall mean logit %.2f; frac logits>0: %.3f"%(Lg.mean(),(Lg>0).mean()))
p=1/(1+np.exp(-Lg))
print("sigmoid view: mean prob per class:",p.mean(0))
print("sigmoid view: sum of mean probs (expected #labels) = %.2f; #classes p>0.5 per sample: mean %.2f, dist %s"%(p.mean(0).sum(),(p>0.5).sum(1).mean(),np.bincount((p>0.5).sum(1),minlength=6)[:8]))
e=np.exp(Lg-Lg.max(1,keepdims=True)); q=e/e.sum(1,keepdims=True)
print("softmax view: mean max prob %.3f; entropy mean %.2f nats (max %.2f); argmax histogram %s"%(q.max(1).mean(),(-(q*np.log(q+1e-12)).sum(1)).mean(),np.log(23),np.bincount(Lg.argmax(1),minlength=23)))
# penultimate stats
pn=pen.detach().numpy(); print("penultimate 32: frac zero %.2f, dead units %d"%((pn==0).mean(),(pn.max(0)==0).sum()))
# decomposition: logit = W pen + b ; common component
W=m2['p094'].numpy(); common=(pn@W.mean(0)).mean(); print("mean contribution of shared row component to logits: %.2f"%common)
C=np.corrcoef(Lg.T); iu=np.triu_indices(23,1); print("logit corr offdiag quantiles",np.quantile(C[iu],[0,.05,.5,.95,1]).round(2))
np.save("/private/tmp/wsp_blind/work_A/m2_logits_synth.npy",Lg)
