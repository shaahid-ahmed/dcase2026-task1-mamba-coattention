import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster,dendrogram
from scipy.spatial.distance import squareform
np.set_printoptions(precision=2,suppress=True,linewidth=220)
F=np.load("/private/tmp/wsp_blind/work_A/func_compare.npz")
L=lambda i: {k:v.astype(np.float64) for k,v in np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz").items()}
m1,m2=L(1),L(2)
def wcos(W):
    Wc=W-W.mean(0); n=Wc/np.linalg.norm(Wc,axis=1,keepdims=True); return n@n.T
def gcos(G):
    n=G/np.linalg.norm(G,axis=1,keepdims=True); return n@n.T
mats={"m1_logitcorr":np.corrcoef(F['L1'].T),"m2_logitcorr":np.corrcoef(F['L2'].T),"m1_wcos":wcos(m1['p156']),"m2_wcos":wcos(m2['p094']),"m1_gradcos":gcos(F['GA1']),"m2_gradcos":gcos(F['G2'])}
iu=np.triu_indices(23,1)
names=list(mats); print("pairwise agreement (corr of upper triangles):")
for i in range(len(names)):
    print(" ",names[i],[round(np.corrcoef(mats[names[i]][iu],mats[n][iu])[0,1],2) for n in names])
M=np.mean([mats[n] for n in names],0)
D=1-M; np.fill_diagonal(D,0); D=(D+D.T)/2
Z=linkage(squareform(D,checks=False),'average')
dn=dendrogram(Z,no_plot=True); print("consensus leaf order:",dn['leaves'])
for k in (2,3,4,5,6,7,8):
    cl=fcluster(Z,k,'maxclust'); groups=[list(np.where(cl==g)[0]) for g in np.unique(cl)]
    print(k,"groups:",groups)
# within-group vs between-group similarity, per model separately, at k=5
cl=fcluster(Z,5,'maxclust')
same=(cl[:,None]==cl[None,:])
for n in names:
    A=mats[n]; print(f"  {n}: within-group mean {A[same & ~np.eye(23,dtype=bool)].mean():+.2f}  between {A[~same].mean():+.2f}")
print("consensus similarity matrix (ordered):")
o=dn['leaves']; print("    "+" ".join(f"{j:5d}" for j in o))
for i in o: print(f"{i:3d} "+" ".join(f"{M[i,j]:+.2f}" for j in o))
# implication structure (on synthetic logits): P(c on | d on), on = logit>0
for tag in ("L1","L2"):
    On=F[tag]>0; pc=On.mean(0)
    print(tag,"P(on) per class:",pc)
    cond=np.array([[ (On[:,c]&On[:,d]).sum()/max(On[:,d].sum(),1) for d in range(23)] for c in range(23)])
    pairs=[(c,d,cond[c,d],cond[d,c]) for c in range(23) for d in range(23) if c!=d and cond[c,d]>0.9 and cond[d,c]<0.6 and On[:,d].sum()>20]
    print(tag,"candidate parent<-child (P(parent|child)>0.9, P(child|parent)<0.6):",[(c,d,round(a,2),round(b,2)) for c,d,a,b in pairs])
    # mutual exclusivity
    ex=[(c,d) for c in range(23) for d in range(c+1,23) if (On[:,c]&On[:,d]).sum()==0 and On[:,c].sum()>30 and On[:,d].sum()>30]
    print(tag,"#never-co-active pairs:",len(ex),"of",23*22//2)
    print(tag,"co-activation count distribution #on per sample:",np.bincount(On.sum(1),minlength=12)[:14])
