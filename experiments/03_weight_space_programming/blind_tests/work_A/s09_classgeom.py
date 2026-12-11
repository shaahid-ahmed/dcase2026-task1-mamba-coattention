# Class geometry in the final layer: Gram/cosine of class rows, consistency across m1 and m2 (function-space via shared input not yet), hierarchical clustering
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
np.set_printoptions(precision=2,suppress=True,linewidth=200)
L=lambda i: {k:v.astype(np.float64) for k,v in np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz").items()}
m1,m2=L(1),L(2)
def cos(W):
    Wc=W-W.mean(0)  # remove common (shared negative) component
    n=Wc/np.linalg.norm(Wc,axis=1,keepdims=True); return n@n.T
for tag,W in (("m1",m1['p156']),("m2",m2['p094'])):
    C=cos(W)
    Z=linkage(W-W.mean(0),'average',metric='cosine')
    d=dendrogram(Z,no_plot=True)
    print(tag,"dendrogram leaf order:",d['leaves'])
    for k in (3,4,5,6):
        print(tag,k,"clusters:",fcluster(Z,k,'maxclust'))
    iu=np.triu_indices(23,1)
    print(tag,"offdiag cos (centered) quantiles",np.quantile(C[iu],[0,.05,.5,.95,1]).round(2))
C1=cos(m1['p156']); C2=cos(m2['p094']); iu=np.triu_indices(23,1)
print("corr of class-class weight-cosine matrices m1 vs m2 (not function-aligned):",np.corrcoef(C1[iu],C2[iu])[0,1].round(3))
