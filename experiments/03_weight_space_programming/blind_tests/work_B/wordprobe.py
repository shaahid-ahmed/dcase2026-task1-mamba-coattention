import numpy as np, re
pr=np.load('/private/tmp/wsp_blind/pkg/probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
notes=[l.rstrip('\n').split('\t',1)[1] for l in open('/private/tmp/wsp_blind/pkg/probe_notes.txt',encoding='utf-8')]
N=700; rng=np.random.default_rng(0); folds=rng.permutation(N)%5
def auc(y,s):
    from scipy.stats import rankdata
    r=rankdata(s); n1=y.sum(); n0=len(y)-n1; return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
def ridge_cls(X,y,lam=1.0):
    s=np.zeros(N)
    for f in range(5):
        tr=folds!=f; te=~tr; Xt=X[tr]; mu=Xt.mean(0); Xc=Xt-mu; yt=y[tr]-y[tr].mean()
        w=np.linalg.solve(Xc.T@Xc+lam*np.eye(X.shape[1]),Xc.T@yt); s[te]=(X[te]-mu)@w
    return s
words={'acoustic/content':['piano','snare','cello','clarinet','trumpet','laugh','water','rain','bird','birds','voice','female','male','glass','door','drum','loop','bass','synth','engine','train','crowd','pad'],
       'metadata-ish':['bpm','stereo','likely','field','recorded','recording','spain','spanish','london','berlin','steinway','neumann','zoom','sample','multisample','minor','one','kit','pack','30','second','multisampled','construction','yamaha','mic','miked','inch']}
res={}
for grp,ws in words.items():
    print('==',grp)
    for w in ws:
        y=np.array([1 if re.search(r'\b'+re.escape(w)+r'\b',n.lower()) else 0 for n in notes])
        if y.sum()<6: continue
        aA=auc(y,ridge_cls(XA,y)); aB=auc(y,ridge_cls(XB,y))
        res.setdefault(grp,[]).append((aA,aB)); print(f'   {w:13s} n={y.sum():3d}  AUC x_A {aA:.3f}  x_B {aB:.3f}  {"B>A" if aB>aA else "A>B"}')
for grp,v in res.items(): v=np.array(v); print(grp,'mean AUC A %.3f B %.3f, B wins %d/%d'%(v[:,0].mean(),v[:,1].mean(),(v[:,1]>v[:,0]).sum(),len(v)))
# BPM regression
bpm=np.array([float(m.group(1)) if (m:=re.search(r'(\d{2,3})\s*-?\s*bpm',n.lower())) else np.nan for n in notes]); idx=np.where(~np.isnan(bpm))[0]
print('BPM items',len(idx))
for nm,X in [('A',XA),('B',XB)]:
    Xi=X[idx]; y=bpm[idx]; pred=np.zeros(len(idx))
    for k in range(len(idx)):
        tr=np.arange(len(idx))!=k; mu=Xi[tr].mean(0); Xc=Xi[tr]-mu; yt=y[tr]-y[tr].mean()
        w=np.linalg.solve(Xc.T@Xc+0.3*np.eye(512),Xc.T@yt); pred[k]=(Xi[k]-mu)@w+y[tr].mean()
    print(f'  BPM LOO ridge from x_{nm}: r={np.corrcoef(pred,y)[0,1]:.3f}  MAE={np.abs(pred-y).mean():.1f} (baseline MAE {np.abs(y-y.mean()).mean():.1f})')
# exact duplicates within each input
SA=XA@XA.T; SB=XB@XB.T; iu=np.triu_indices(N,1)
for nm,S in [('A',SA),('B',SB)]:
    v=S[iu]; print(f'{nm}: pairs cos>0.999: {(v>0.999).sum()}, >0.99: {(v>0.99).sum()}, >0.95: {(v>0.95).sum()}, max {v.max():.5f}')
ST=np.load('/private/tmp/wsp_blind/work_B/tfidf_sim.npy')
for i,j in zip(*iu):
    if SB[i,j]>0.999 or SA[i,j]>0.99: print(f'  ({i},{j}) cosA {SA[i,j]:.4f} cosB {SB[i,j]:.5f} tfidf {ST[i,j]:.2f} :: {notes[i][:60]} || {notes[j][:60]}')
