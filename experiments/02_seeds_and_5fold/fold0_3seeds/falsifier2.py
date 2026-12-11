import glob,json,numpy as np
from scipy.stats import binomtest
s=np.load("split_f0.npz"); tid=s["tid"]; y=s["y"]; D=s["D"]
multi=D>10.0
runs={}
for d in sorted(glob.glob("runs/*")):
    c=json.load(open(d+"/config.json")); sm=json.load(open(d+"/summary.json"))["test_results"][0]
    t=c["training"]; arm=c["embedding_model"]
    hl=t.get("head_learning_rate") or t.get("head_lr")
    z=np.load(d+"/bsd10k_logits.npz",allow_pickle=True)
    L=np.stack([z[str(i)] for i in tid]); p=L.argmax(1)
    acc=(p==y).mean()
    runs[(arm,"lo" if d.split("/")[1][9:15]<"170000" else "hi")]=(p,acc,sm["test/accuracy"],sm["test/hierarchical_f1"])
json.dump({"keys":[list(k) for k in runs]},open("keys.json","w"))
def mcn(a,b):  # b correct a wrong vs a correct b wrong
    n01=int(((~a)&b).sum()); n10=int((a&~b).sum())
    return n10,n01,(binomtest(n01,n01+n10,.5).pvalue if n01+n10 else 1.0)
for lr in("lo","hi"):
    base=runs.get(("lclap",lr))
    if not base: continue
    cb=base[0]==y
    print(f"\n== lr {lr}: baseline acc single {cb[~multi].mean():.4f} (n={(~multi).sum()}) multi {cb[multi].mean():.4f} (n={multi.sum()})")
    for (arm,l),(p,acc,_,hf) in sorted(runs.items()):
        if l!=lr or arm=="lclap": continue
        c=p==y
        o=[]
        for nm,m in(("single",~multi),("multi",multi)):
            dlt=c[m].mean()-cb[m].mean(); a,b,pv=mcn(cb[m],c[m]); o.append(f"{nm} {dlt*100:+.2f}pp (b-only {a}, arm-only {b}, p={pv:.2f})")
        print(f"{arm:10s} all {100*(c.mean()-cb.mean()):+.2f}pp | "+" | ".join(o))
