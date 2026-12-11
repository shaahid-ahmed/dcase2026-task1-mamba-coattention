import numpy as np, sys
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from model import *
from scipy.stats import spearmanr, pearsonr
O=np.load('/private/tmp/wsp_blind/work_B/outputs.npz'); m1=load('model_1')
names=list(np.load('/private/tmp/wsp_blind/work_B/names.npy'))
eA,eB=O['eA'],O['eB']; G=O['G1'][:,0]
def glogit(a,b): z=L(m1,R(L(m1,np.concatenate([a,b],1),116)),118); return z[:,0]-z[:,1]
g=glogit(eA,eB)
gA=glogit(eA,np.tile(eB.mean(0),(700,1))); gB=glogit(np.tile(eA.mean(0),(700,1)),eB)
print('gate logit (A-B): sd %.3f'%g.std())
print('  B mean-ablated (only eA varies): r with orig %.3f, sd %.3f'%(pearsonr(g,gA)[0],gA.std()))
print('  A mean-ablated (only eB varies): r with orig %.3f, sd %.3f'%(pearsonr(g,gB)[0],gB.std()))
# R2 decomposition by OLS on gA,gB
X=np.c_[gA,gB,np.ones(700)]; w=np.linalg.lstsq(X,g,rcond=None)[0]; print('  OLS g ~ gA + gB: coef',np.round(w,3),'R2 %.3f'%(1-((g-X@w)**2).sum()/((g-g.mean())**2).sum()))
# class-level: is gate tracking relative branch confidence / agreement with fused?
a1=O['L1'].argmax(1); PA=sm(O['L1A']); PB=sm(O['L1B'])
rows=[]
for c in range(23):
    m=a1==c
    if m.sum()<5: continue
    rows.append((c,G[m].mean(),PA[m,c].mean(),PB[m,c].mean()))
rows=np.array(rows)
print('class-level spearman(G_A, P_A(c)-P_B(c)) = %.3f (n=%d classes)'%(spearmanr(rows[:,1],rows[:,2]-rows[:,3])[0],len(rows)))
for r in rows[np.argsort(rows[:,1])]: print(f'   {names[int(r[0])]:18s} G_A={r[1]:.3f}  P_Aonly(c)={r[2]:.3f}  P_Bonly(c)={r[3]:.3f}')
# does gate help? compare fused vs fixed 0.5 gate on agreement with each single branch & confidence
Lfix=m1_forward(m1,np.load(P+'probe_inputs.npz')['x_A'].astype(float),np.load(P+'probe_inputs.npz')['x_B'].astype(float),[0.5,0.5])['logits']
print('fused (learned gate) vs fixed 0.5/0.5 argmax agreement: %.3f'%(Lfix.argmax(1)==a1).mean())
