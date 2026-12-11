import sys; sys.path.insert(0,sys.path[0])
from common import *
ids,A,T,y=data(); print("data",A.shape,T.shape,np.bincount(y))
res=[]
for f in range(5):
    m=load(f); ti=test_idx(f,ids); a=torch.tensor(A[ti]);t=torch.tensor(T[ti]);yy=y[ti]
    with torch.no_grad():
        _,lg,_,g=m(a,t); _,la,_,_=m(a,t*0); _,lt,_,_=m(a*0,t)
    pb,pa,pt=lg.argmax(1).numpy(),la.argmax(1).numpy(),lt.argmax(1).numpy()
    err=pb!=yy
    fa=((pb==pa)&(pb!=pt))[err].mean(); ft=((pb==pt)&(pb!=pa))[err].mean(); fboth=((pb==pt)&(pb==pa))[err].mean()
    # weights: scale of two encoders & first linear
    na=m.audio_emb_extractor.input_projection[0].weight.norm().item(); nt=m.text_emb_extractor.input_projection[0].weight.norm().item()
    # gate: how much of the logit variance on clean inputs does gate control: swap gate to fixed .5
    with torch.no_grad():
        fa_=m.audio_emb_extractor(a); ft_=m.text_emb_extractor(t); fused=0.5*fa_+0.5*ft_
        z=m.latent_projector(fused)
        for b in m.residual_classifier: z=b(z)
        pfix=m.class_predictor(z).argmax(1).numpy()
    res.append(dict(fold=f,n=len(ti),acc=(pb==yy).mean(),acc_audio_only=(pa==yy).mean(),acc_text_only=(pt==yy).mean(),
      err_follow_text_only=ft,err_follow_audio_only=fa,err_both_agree=fboth,gate_audio=g[:,0].mean().item(),gate_sd=g[:,0].std().item(),
      fixed_gate_changes=(pfix!=pb).mean(),fixed_gate_acc=(pfix==yy).mean(),W1_norm_audio=na,W1_norm_text=nt))
import json; 
for r in res: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})
print("MEAN",{k:round(float(np.mean([r[k] for r in res])),3) for k in res[0] if k not in('fold',)})
json.dump(res,open(S+"/exp/exp1_res.json","w"),default=float)
