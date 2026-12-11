import glob,json,numpy as np,collections
sp=np.load("split_f0.npz"); tid=sp["tid"]; y=sp["y"]
cfg=json.load(open(sorted(glob.glob("runs/*"))[0]+"/config.json")); names=[l["class_name"] for l in cfg["labels"]]
def hf(yt,yp):
    pm=lambda a,b:1.0 if a==b else (0.375 if a.split("-")[0]==b.split("-")[0] else 0.0)
    f=[]
    for c in names:
        pr=[pm(t,p) for t,p in zip(yt,yp) if p==c]; rc=[pm(t,p) for t,p in zip(yt,yp) if t==c]
        P=np.mean(pr) if pr else 0.0; R=np.mean(rc) if rc else 0.0; f.append(0 if P+R==0 else 2*P*R/(P+R))
    return 100*float(np.mean(f))
yt=[names[i] for i in y]
L=collections.defaultdict(dict)
for d in sorted(glob.glob("runs/*")):
    if d.split("/")[1][:15]<"20261207_170000": continue
    c=json.load(open(d+"/config.json")); z=np.load(d+"/bsd10k_logits.npz",allow_pickle=True)
    L[c["embedding_model"]][c["training"]["seed"]]=np.stack([z[str(i)] for i in tid])
def sm(x): e=np.exp(x-x.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
def H(P): return hf(yt,[names[i] for i in P.argmax(1)])
seeds=[865021,865022,865023]
# sanity: single-run hF1 vs summary
print("single baseline hF1 recomputed:",[round(H(L['lclap'][s]),2) for s in seeds],"(summary 79.77 80.42 79.56)")
print("\n3-seed probability ensemble per arm:")
for a in["lclap","lclap_c1a","lclap_c1b","lclap_c1c","lclap_m1","lclap_m2","lclap_c2"]:
    ind=[H(L[a][s]) for s in seeds]; ens=H(sum(sm(L[a][s]) for s in seeds)/3)
    print(f"{a:10s} single mean {np.mean(ind):.2f}  3-seed ensemble {ens:.2f}  gain {ens-np.mean(ind):+.2f}")
allarms=["lclap","lclap_c1a","lclap_c1b","lclap_c1c","lclap_m1","lclap_m2","lclap_c2"]
print("\nall 21 runs ensemble:",round(H(sum(sm(L[a][s]) for a in allarms for s in seeds)/21),2))
print("baseline x3 + c1a x3:",round(H(sum(sm(L[a][s]) for a in["lclap","lclap_c1a"] for s in seeds)/6),2))
print("baseline + m1 + m2 (9 runs):",round(H(sum(sm(L[a][s]) for a in["lclap","lclap_m1","lclap_m2"] for s in seeds)/9),2))
# 2-model ensembles of baseline seeds (pairs)
import itertools
print("baseline seed pairs:",[round(H((sm(L['lclap'][a])+sm(L['lclap'][b]))/2),2) for a,b in itertools.combinations(seeds,2)])
