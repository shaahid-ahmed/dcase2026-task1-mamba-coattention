import glob,json,numpy as np,collections
s=np.load("split_f0.npz"); tid=s["tid"]; y=s["y"]; multi=s["D"]>10
R=collections.defaultdict(dict)
for d in sorted(glob.glob("runs/*")):
    ts=d.split("/")[1][:15]
    if ts<"20261207_170000": continue   # 4e-6 batch
    c=json.load(open(d+"/config.json")); sm=json.load(open(d+"/summary.json"))["test_results"][0]
    seed=c["training"]["seed"]; arm=c["embedding_model"]
    z=np.load(d+"/bsd10k_logits.npz",allow_pickle=True); p=np.stack([z[str(i)] for i in tid]).argmax(1)
    R[arm][seed]=dict(hf=100*sm["test/hierarchical_f1"],acc=100*(p==y).mean(),c=(p==y))
arms=["lclap","lclap_c1a","lclap_c1b","lclap_c1c","lclap_m1","lclap_m2","lclap_c2"]
seeds=sorted({k for a in R for k in R[a]}); print("seeds",seeds)
print(f"{'arm':10s} "+" ".join(f"{k:>7d}" for k in seeds)+"   mean   sd   (hF1)")
for a in arms:
    v=[R[a][k]["hf"] for k in seeds if k in R[a]]
    print(f"{a:10s} "+" ".join(f"{R[a][k]['hf']:7.2f}" if k in R[a] else "     - " for k in seeds)+f"  {np.mean(v):6.2f} {np.std(v,ddof=1):4.2f}")
def pair(a,b,key="hf"):
    d=np.array([R[a][k][key]-R[b][k][key] for k in seeds if k in R[a] and k in R[b]]); return d
print("\npaired delta hF1 (same seed), mean [per-seed], t-style se")
for a,b in[("lclap_m1","lclap"),("lclap_m2","lclap"),("lclap_c1a","lclap"),("lclap_c1b","lclap"),("lclap_c1c","lclap"),("lclap_c2","lclap"),("lclap_m1","lclap_c1c"),("lclap_m1","lclap_c1b"),("lclap_m2","lclap_c2"),("lclap_m2","lclap_m1")]:
    d=pair(a,b); print(f"{a:10s} - {b:10s} {d.mean():+.2f}  {np.round(d,2)}  se {d.std(ddof=1)/np.sqrt(len(d)):.2f}")
print("\nM1 - baseline by window type (accuracy pp, per seed)")
for a in["lclap_m1","lclap_c1c","lclap_c1a","lclap_m2"]:
    o=[]
    for nm,m in(("single",~multi),("multi",multi)):
        d=[100*(R[a][k]["c"][m].mean()-R["lclap"][k]["c"][m].mean()) for k in seeds]; o.append(f"{nm} {np.mean(d):+.2f} {np.round(d,2)}")
    print(a," | ".join(o))
