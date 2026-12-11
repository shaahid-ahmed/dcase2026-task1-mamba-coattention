import numpy as np, sys
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from model import sm, load
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
O=np.load('/private/tmp/wsp_blind/work_B/outputs.npz'); L1=O['L1']; P1=sm(L1); am=L1.argmax(1)
m1=load('model_1'); m2=load('model_2'); m3=load('model_3')
names=['mus:perc-loop','mus:1-instr-loop','mus:multi-instr','is:perc','is:string','is:wind','is:piano/keys','is:synth','sp:solo','sp:conv/crowd','sp:synthetic','fx:objects','fx:vehicles','fx:machines','fx:human','fx:animals','fx:nature-elem','fx:experimental','fx:electronic/UI','ss:nature','ss:indoor','ss:urban','ss:synthetic']
blocks=np.array([0]*3+[1]*5+[2]*3+[3]*8+[4]*4)
def blockstat(S,label):
    iu=np.triu_indices(23,1); same=blocks[iu[0]]==blocks[iu[1]]
    obs=S[iu][same].mean()-S[iu][~same].mean()
    rng=np.random.default_rng(0); null=[]
    for _ in range(5000):
        b=rng.permutation(blocks); s=b[iu[0]]==b[iu[1]]; null.append(S[iu][s].mean()-S[iu][~s].mean())
    print(f'{label:38s} within-minus-between={obs:.3f}  perm p={np.mean(np.array(null)>=obs):.4f}')
def clus(S,label,k=5):
    D=1-S; np.fill_diagonal(D,0); D=(D+D.T)/2; D=np.clip(D,0,None)
    Z=linkage(squareform(D,checks=False),'average'); cl=fcluster(Z,k,'maxclust')
    print(f'  {label} average-linkage k={k}:'); 
    for c in sorted(set(cl)): print('    ',[names[i] for i in np.where(cl==c)[0]])
    d=dendrogram(Z,no_plot=True,labels=names); print('   leaf order:',' | '.join(d['ivl']))
# 1) co-activation: correlation of log-probs (centered logits) across items
Lc=L1-L1.mean(1,keepdims=True)
S_co=np.corrcoef(P1.T)
S_lco=np.corrcoef(Lc.T)
# 2) confusion: second-best counts (symmetrized, normalized)
srt=np.argsort(-L1,1); C=np.zeros((23,23))
for i in range(700): C[srt[i,0],srt[i,1]]+=1; 
# soft confusion: expected prob mass off-diagonal
Cs=np.zeros((23,23))
for c in range(23): Cs[c]=P1[am==c].sum(0)
Cs=Cs/Cs.sum(1,keepdims=True); np.fill_diagonal(Cs,0); Cs=(Cs+Cs.T)/2; Csn=Cs/Cs.max(); np.fill_diagonal(Csn,1)
# 3) weight-row similarity of final layer
W=m1['p156']; Wn=W/np.linalg.norm(W,axis=1,keepdims=True); S_w=Wn@Wn.T
W2=m2['p094']; W2n=W2/np.linalg.norm(W2,axis=1,keepdims=True); S_w2=W2n@W2n.T
W3=m3['p156']; W3n=W3/np.linalg.norm(W3,axis=1,keepdims=True); S_w3=W3n@W3n.T
# 4) notes-based: class centroid of TF-IDF of notes (argmax)
import re, collections
notes=[l.rstrip('\n').split('\t',1)[1] for l in open('/private/tmp/wsp_blind/pkg/probe_notes.txt',encoding='utf-8')]
toks=[re.findall(r"[a-z]+",n.lower()) for n in notes]; vocab={w:i for i,w in enumerate(sorted({w for t in toks for w in t}))}
X=np.zeros((700,len(vocab)))
for i,t in enumerate(toks):
    for w in t: X[i,vocab[w]]+=1
idf=np.log(700/(1+(X>0).sum(0))); X=X*idf; X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-9
cent=np.array([X[am==c].mean(0) for c in range(23)]); cent/=np.linalg.norm(cent,axis=1,keepdims=True); S_t=cent@cent.T
# 5) input-space class centroids (x_A, x_B)
pr=np.load('/private/tmp/wsp_blind/pkg/probe_inputs.npz')
cA=np.array([pr['x_A'][am==c].mean(0) for c in range(23)]); cA-=pr['x_A'].mean(0); cA/=np.linalg.norm(cA,axis=1,keepdims=True)
cB=np.array([pr['x_B'][am==c].mean(0) for c in range(23)]); cB-=pr['x_B'].mean(0); cB/=np.linalg.norm(cB,axis=1,keepdims=True)
for S,lab in [(S_co,'co-activation corr(prob)'),(S_lco,'co-activation corr(centered logits)'),(Csn,'soft confusion'),(S_w,'m1 final-layer row cosine'),(S_w2,'m2 final-layer row cosine'),(S_w3,'m3 (untrained) row cosine [control]'),(S_t,'notes TF-IDF class centroids'),(cA@cA.T,'x_A class centroids'),(cB@cB.T,'x_B class centroids')]:
    blockstat(S,lab)
clus(S_lco,'centered-logit co-activation')
clus(Csn,'soft confusion')
clus(S_w,'m1 final-layer weights')
clus(S_t,'notes TF-IDF')
print('top confusions (soft, symmetrized):')
iu=np.triu_indices(23,1); o=np.argsort(-Cs[iu])[:15]
for k in o: i,j=iu[0][k],iu[1][k]; print(f'   {names[i]:18s} <-> {names[j]:18s} {Cs[i,j]:.3f}  same block={blocks[i]==blocks[j]}')
np.save('/private/tmp/wsp_blind/work_B/names.npy',np.array(names))
