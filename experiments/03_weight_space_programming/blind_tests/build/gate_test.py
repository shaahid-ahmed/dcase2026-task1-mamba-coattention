import sys,numpy as np,torch
sys.path.insert(0,"/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/kucukoglu/scripts")
from models import BaseClassifier
K="/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/kucukoglu/model_outputs/model_output"
S="/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad"
sd=torch.load(K+"/both/fold_0/best_model.pth",map_location="cpu",weights_only=False);c=sd['config']
m=BaseClassifier(hidden_size=128,num_classes=23,emb_size_audio=512,emb_size_text=512,dropout=c['dropout'],use_batch_norm=True,mode="both");m.load_state_dict(sd['model_state']);m.eval()
P=np.load("/private/tmp/wsp_blind/pkg/probe_inputs.npz");A=torch.tensor(P['x_A']);T=torch.tensor(P['x_B']);y=np.load(S+"/probe_labels_PRIVATE.npy")
g=torch.Generator().manual_seed(0)
def run(a,t):
    with torch.no_grad(): _,lg,_,at=m(a,t)
    return (lg.argmax(1).numpy()==y).mean(), at[:,0].mean().item(), at[:,0].numpy()
def noise(x): n=torch.randn(x.shape,generator=g); n=n/n.norm(dim=1,keepdim=True)*x.norm(dim=1,keepdim=True); return n
def shuf(x): return x[torch.randperm(len(x),generator=g)]
print("cond                      acc    mean gate-on-audio")
for name,(a,t) in {"clean":(A,T),"audio=noise":(noise(A),T),"text=noise":(A,noise(T)),"audio=shuffled":(shuf(A),T),"text=shuffled":(A,shuf(T)),"audio=0":(A*0,T),"text=0":(A,T*0)}.items():
    acc,ga,_=run(a,t); print(f"{name:24s} {acc:.3f}  {ga:.3f}")
# per-clip: does gate on clean track which branch alone is more accurate?
with torch.no_grad():
    _,la,_,_=m(A,T*0); _,lt,_,_=m(A*0,T)
ca=(la.argmax(1).numpy()==y); ct=(lt.argmax(1).numpy()==y)
_,_,gc=run(A,T)
print("audio-only(text zeroed) acc",ca.mean(),"text-only acc",ct.mean())
from itertools import product
mask=ca!=ct
if mask.sum()>5:
    lab=ca[mask]; s=gc[mask]
    from numpy import argsort
    r=np.argsort(np.argsort(s)); n1=lab.sum(); n0=len(lab)-n1
    auc=(r[lab].sum()-n1*(n1-1)/2)/(n1*n0); print("gate AUC (audio-better vs text-better), n=",mask.sum(),"AUC",round(auc,3))
