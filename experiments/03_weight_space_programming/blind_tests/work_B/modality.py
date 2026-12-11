import numpy as np, re, sys
from scipy.stats import spearmanr, rankdata
pr=np.load('/private/tmp/wsp_blind/pkg/probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
notes=[l.rstrip('\n').split('\t',1)[1] for l in open('/private/tmp/wsp_blind/pkg/probe_notes.txt',encoding='utf-8')]
N=700
# (a) cross-modal retrieval
S=XA@XB.T
def rk(S): return np.array([(S[i]>S[i,i]).sum()+1 for i in range(N)])
for nm,M in [('A->B',S),('B->A',S.T)]:
    r=rk(M); print(f'{nm} retrieval: R@1 {np.mean(r<=1):.3f} R@5 {np.mean(r<=5):.3f} R@10 {np.mean(r<=10):.3f} median rank {np.median(r):.0f} (chance R@1={1/N:.4f})')
print('matched cos mean %.3f sd %.3f; unmatched mean %.3f'%(np.diag(S).mean(),np.diag(S).std(),(S.sum()-np.trace(S))/(N*N-N)))
mA,mB=XA.mean(0),XB.mean(0); print('modality gap: |meanA| %.3f |meanB| %.3f cos(meanA,meanB) %.3f'%(np.linalg.norm(mA),np.linalg.norm(mB),mA@mB/np.linalg.norm(mA)/np.linalg.norm(mB)))
# effective dimensionality
for nm,X in [('A',XA),('B',XB)]:
    ev=np.linalg.eigvalsh(np.cov(X.T))[::-1]; pr_=ev.sum()**2/(ev**2).sum(); print(f'{nm}: participation ratio dim {pr_:.1f}, top-10 var frac {ev[:10].sum()/ev.sum():.3f}')
# (b) TF-IDF of notes
stop=set('a an the of and or with in on to is it its this that as by for from at be are some likely sound sounds audio clip short recording brief very small single features feature which into one two has have their there also like while can may could being been than then over under through out up down off about'.split())
toks=[[w for w in re.findall(r"[a-z0-9]+",n.lower()) if w not in stop] for n in notes]
vocab={w:i for i,w in enumerate(sorted({w for t in toks for w in t}))}
T=np.zeros((N,len(vocab)))
for i,t in enumerate(toks):
    for w in t: T[i,vocab[w]]+=1
df=(T>0).sum(0); idf=np.log(N/(1+df)); T=T*idf; T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9
ST=T@T.T; SA=XA@XA.T; SB=XB@XB.T
iu=np.triu_indices(N,1)
rA=spearmanr(ST[iu],SA[iu])[0]; rB=spearmanr(ST[iu],SB[iu])[0]; rAB=spearmanr(SA[iu],SB[iu])[0]
def partial(rxy,rxz,ryz): return (rxy-rxz*ryz)/np.sqrt((1-rxz**2)*(1-ryz**2))
print(f'RSA Spearman: notes~A {rA:.3f}  notes~B {rB:.3f}  A~B {rAB:.3f};  partial notes~A|B {partial(rA,rB,rAB):.3f}  notes~B|A {partial(rB,rA,rAB):.3f}')
# Mantel-ish permutation for difference
# (c) NN consistency
for nm,Sx in [('A',SA),('B',SB),('cross A->B',S),('cross B->A',S.T)]:
    M=Sx.copy()
    if not nm.startswith('cross'): np.fill_diagonal(M,-9)
    else: np.fill_diagonal(M,-9)
    nn=M.argmax(1); v=ST[np.arange(N),nn]
    print(f'NN in {nm:10s}: mean TF-IDF cos(note_i, note_NN) {v.mean():.3f}; frac>0.3 {np.mean(v>0.3):.3f}')
SR=ST.copy(); np.fill_diagonal(SR,-9); print('oracle (NN by TF-IDF itself): %.3f; random pair: %.3f'%(SR.max(1).mean(),ST[iu].mean()))
# (d) near-duplicate notes
pairs=[(i,j) for i,j in zip(*iu) if ST[i,j]>0.8]
print('near-duplicate-note pairs (TF-IDF cos>0.8):',len(pairs))
pa=np.array([SA[i,j] for i,j in pairs]); pb=np.array([SB[i,j] for i,j in pairs])
pctA=np.array([ (SA[iu]<SA[i,j]).mean() for i,j in pairs]); pctB=np.array([(SB[iu]<SB[i,j]).mean() for i,j in pairs])
print(f'  cos in A: mean {pa.mean():.3f} (median pct {np.median(pctA):.4f}); cos in B: mean {pb.mean():.3f} (median pct {np.median(pctB):.4f}); frac B>A {np.mean(pb>pa):.3f}; frac B>0.95 {np.mean(pb>0.95):.3f}, A>0.95 {np.mean(pa>0.95):.3f}')
for i,j in pairs[:12]: print(f'   ({i},{j}) tfidf {ST[i,j]:.2f} cosA {SA[i,j]:.3f} cosB {SB[i,j]:.3f} :: {notes[i][:70]} || {notes[j][:70]}')
# exact-identical notes
from collections import defaultdict
g=defaultdict(list)
for i,n in enumerate(notes): g[n.strip().lower()].append(i)
ex=[v for v in g.values() if len(v)>1]
print('groups of exactly identical notes:',len(ex))
for v in ex[:10]:
    i,j=v[0],v[1]; print(f'   {v} cosA {SA[i,j]:.4f} cosB {SB[i,j]:.4f} :: {notes[i][:80]}')
np.save('/private/tmp/wsp_blind/work_B/tfidf_sim.npy',ST)
