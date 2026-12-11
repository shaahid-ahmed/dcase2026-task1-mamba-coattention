import sys; sys.path.insert(0,"/private/tmp/wsp_blind/work_A")
import numpy as np, torch
F=np.load("/private/tmp/wsp_blind/work_A/func_compare.npz")
L=lambda i: {k:v.astype(np.float64) for k,v in np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz").items()}
m1,m2=L(1),L(2)
def wcos(W):
    Wc=W-W.mean(0); n=Wc/np.linalg.norm(Wc,axis=1,keepdims=True); return n@n.T
def gcos(G): n=G/np.linalg.norm(G,axis=1,keepdims=True); return n@n.T
M=np.mean([np.corrcoef(F['L1'].T),np.corrcoef(F['L2'].T),wcos(m1['p156']),wcos(m2['p094']),gcos(F['GA1']),gcos(F['G2'])],0)
adj=np.array([M[i,i+1] for i in range(22)]); obs=adj.mean()
rng=np.random.default_rng(0); null=[]
for _ in range(20000):
    p=rng.permutation(23); Mp=M[np.ix_(p,p)]; null.append(np.mean([Mp[i,i+1] for i in range(22)]))
null=np.array(null); print("adjacent-index similarity: observed mean %.3f, null mean %.3f sd %.3f, p(one-sided)=%.4f"%(obs,null.mean(),null.std(),(null>=obs).mean()))
print("adjacent pairs sims:",np.round(adj,2))
# --- calibration simulation: does softmax+Adam produce a large shared negative logit offset like BCE does?
torch.manual_seed(0)
def run(loss,seed,steps=3600,lr=1e-3,wd=0.0):
    g=torch.Generator().manual_seed(seed)
    T=torch.randn(23,64,generator=g)
    net=torch.nn.Sequential(torch.nn.Linear(64,64),torch.nn.BatchNorm1d(64),torch.nn.ReLU(),torch.nn.Linear(64,32),torch.nn.ReLU(),torch.nn.Linear(32,23))
    for mod in net:
        if isinstance(mod,torch.nn.Linear): torch.nn.init.zeros_(mod.bias)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    thr=None
    for it in range(steps):
        x=torch.randn(64,64,generator=g); s=x@T.T/8
        if loss=="ce":
            y=(s+0.5*torch.randn(64,23,generator=g)).argmax(1); l=torch.nn.functional.cross_entropy(net(x),y)
        elif loss=="bce_onehot":
            y=(s+0.5*torch.randn(64,23,generator=g)).argmax(1); Y=torch.nn.functional.one_hot(y,23).float(); l=torch.nn.functional.binary_cross_entropy_with_logits(net(x),Y)
        else:  # multilabel, ~2 labels/sample
            Y=(s>1.35).float(); l=torch.nn.functional.binary_cross_entropy_with_logits(net(x),Y)
        opt.zero_grad(); l.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        x=torch.randn(4000,64,generator=g); lo=net(x); h=net[:5](x); W=net[5].weight
        shared=(h@W.mean(0)).mean().item()
        rowsum_neg=(W.sum(1)<0).float().mean().item()
        cosmean=torch.nn.functional.cosine_similarity(W,W.mean(0,keepdim=True)).mean().item()
    return lo.mean().item(), shared, net[5].bias.sum().item(), rowsum_neg, cosmean, (W.mean(0).norm()/(W.norm(dim=1).mean()/np.sqrt(23))).item()
for loss in ("ce","bce_onehot","bce_multi"):
    for wd in (0.0,0.05):
        r=[run(loss,s,wd=wd) for s in range(3)]
        print(f"{loss:11s} wd={wd}: mean logit {[round(a[0],2) for a in r]}; shared-row contrib {[round(a[1],2) for a in r]}; bias sum {[round(a[2],2) for a in r]}; frac rows with neg sum {[round(a[3],2) for a in r]}; mean cos(row,meanrow) {[round(a[4],2) for a in r]}; |meanrow|/random-expect {[round(a[5],2) for a in r]}",flush=True)
print("REAL: m1 shared contrib see s12/s13; m1 |meanrow|/random-expect=%.2f, m2=%.2f; mean cos(row,meanrow) m1=%.2f m2=%.2f"%(
  np.linalg.norm(m1['p156'].mean(0))/(np.linalg.norm(m1['p156'],axis=1).mean()/np.sqrt(23)),
  np.linalg.norm(m2['p094'].mean(0))/(np.linalg.norm(m2['p094'],axis=1).mean()/np.sqrt(23)),
  np.mean((m1['p156']@m1['p156'].mean(0))/np.linalg.norm(m1['p156'],axis=1)/np.linalg.norm(m1['p156'].mean(0))),
  np.mean((m2['p094']@m2['p094'].mean(0))/np.linalg.norm(m2['p094'],axis=1)/np.linalg.norm(m2['p094'].mean(0)))))
