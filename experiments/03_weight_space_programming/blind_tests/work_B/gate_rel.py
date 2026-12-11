import numpy as np, re, sys
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from model import *
from scipy.stats import spearmanr
O=np.load('/private/tmp/wsp_blind/work_B/outputs.npz')
pr=np.load(P+'probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
notes=[l.rstrip('\n').split('\t',1)[1] for l in open(P+'probe_notes.txt',encoding='utf-8')]
names=list(np.load('/private/tmp/wsp_blind/work_B/names.npy'))
m1=load('model_1'); m2=load('model_2'); m3=load('model_3')
# ---- model relations: weight correlations
def corr(a,b): return np.corrcoef(a.ravel(),b.ravel())[0,1]
print('== weight correlations (same-shape tensors)')
pairs=[('p000','p000','p000'),('p002','p002','p002'),('p016','p016','p016'),('p030','p030','p030'),('p044','p044','p044'),('p046','p046','p046')]
for k1,k2,k3 in pairs: print(f'  branchA {k1}: corr(m1,m2) {corr(m1[k1],m2[k2]):+.3f}  corr(m1,m3) {corr(m1[k1],m3[k3]):+.3f}  corr(m2,m3) {corr(m2[k2],m3[k3]):+.3f}')
for kB in ['p058','p060','p074','p088','p102','p104']: print(f'  branchB {kB}: corr(m1,m3) {corr(m1[kB],m3[kB]):+.3f}  corr(m1B,m1A same-shape) {corr(m1[kB],m1["p%03d"%(int(kB[1:])-58)]):+.3f}  corr(m1B,m2A) {corr(m1[kB],m2["p%03d"%(int(kB[1:])-58)]):+.3f}')
for k1,k2 in [('p120','p058'),('p122','p060'),('p124','p062'),('p126','p064'),('p156','p094')]: print(f'  head {k1}/{k2}: corr(m1,m2) {corr(m1[k1],m2[k2]):+.3f} corr(m1,m3) {corr(m1[k1],m3[k1]):+.3f} corr(m2,m3) {corr(m2[k2],m3[k1]):+.3f}')
for k in ['p116','p118']: print(f'  gate {k}: corr(m1,m3) {corr(m1[k],m3[k]):+.3f}')
# functional relation: agreement
L1,L2,L3=O['L1'],O['L2'],O['L3']; a1,a2=L1.argmax(1),L2.argmax(1)
print('argmax agreement m1 vs m2(x_A): %.3f ; m1-gateA-only vs m2: %.3f'%((a1==a2).mean(),(O['L1A'].argmax(1)==a2).mean()))
print('m3 logits: std %.2e range %.2e ; gate std %.2e'%(L3.std(),L3.max()-L3.min(),O['G3'][:,0].std()))
blocks=np.array([0]*3+[1]*5+[2]*3+[3]*8+[4]*4); print('top-level block agreement m1 vs m2: %.3f'%(blocks[a1]==blocks[a2]).mean())
# ---- gate analysis
G=O['G1'][:,0]  # weight on A (x_A branch)
PA=sm(O['L1A']); PB=sm(O['L1B'])
confA=PA.max(1); confB=PB.max(1)
entA=-(PA*np.log(PA+1e-12)).sum(1); entB=-(PB*np.log(PB+1e-12)).sum(1)
feat={'cos(x_A,x_B)':(XA*XB).sum(1),'confA (head on A only)':confA,'confB (head on B only)':confB,'confA-confB':confA-confB,'entB-entA':entB-entA,
      'A/B argmax agree':(PA.argmax(1)==PB.argmax(1)).astype(float),'|eA|':np.linalg.norm(O['eA'],axis=1),'|eB|':np.linalg.norm(O['eB'],axis=1),'|eA|-|eB|':np.linalg.norm(O['eA'],axis=1)-np.linalg.norm(O['eB'],axis=1),
      'note length (words)':np.array([len(n.split()) for n in notes]),'#"likely" in note':np.array([n.lower().count('likely') for n in notes]),
      'x_B typicality (mean cos to others)':(XB@XB.T).mean(1),'x_A typicality':(XA@XA.T).mean(1)}
print('== gate G_A (weight on x_A branch): mean %.3f sd %.3f'%(G.mean(),G.std()))
for k,v in feat.items(): print(f'   spearman(G_A, {k:34s}) = {spearmanr(G,v)[0]:+.3f}')
print('== mean G_A by m1 predicted class')
for c in np.argsort([G[a1==c].mean() if (a1==c).any() else 0 for c in range(23)]):
    print(f'   {c:2d} {names[c]:18s} n={np.sum(a1==c):3d} G_A={G[a1==c].mean():.3f}')
bn=['music','instr-sample','speech','sfx','soundscape']
for b in range(5): print(f'   block {bn[b]:12s} G_A={G[blocks[a1]==b].mean():.3f}')
# extremes
o=np.argsort(G)
print('== lowest G_A (B dominates):'); [print(f'   [{i}] G_A={G[i]:.2f} pred={names[a1[i]]} :: {notes[i][:100]}') for i in o[:8]]
print('== highest G_A (A dominates):'); [print(f'   [{i}] G_A={G[i]:.2f} pred={names[a1[i]]} :: {notes[i][:100]}') for i in o[-8:]]
# when modalities disagree, who wins?
dis=PA.argmax(1)!=PB.argmax(1)
winA=(a1==PA.argmax(1))&dis; winB=(a1==PB.argmax(1))&dis
print('disagreements A-only vs B-only heads: %d; fused follows A %d, B %d, neither %d'%(dis.sum(),winA.sum(),winB.sum(),(dis&~winA&~winB).sum()))
print('   mean G_A when fused follows A: %.3f, follows B: %.3f'%(G[winA].mean(),G[winB].mean()))
# counterfactual: swap/perturb inputs to see gate sensitivity
eA,eB=O['eA'],O['eB']
G_noB=gate(m1,eA,np.zeros_like(eB))[:,0]; G_noA=gate(m1,np.zeros_like(eA),eB)[:,0]
G_shufB=gate(m1,eA,eB[np.random.default_rng(0).permutation(700)])[:,0]
print('counterfactual gate: eB=0 -> G_A %.3f; eA=0 -> G_A %.3f; eB shuffled (mismatched pair) -> G_A %.3f (orig %.3f)'%(G_noB.mean(),G_noA.mean(),G_shufB.mean(),G.mean()))
# linear decomposition: gate logit difference contributions from eA part vs eB part
H=np.concatenate([eA,eB],1)@m1['p116'].T+m1['p117']
print('gate hidden ReLU active frac %.3f'%(H>0).mean())
d=(m1['p118'][0]-m1['p118'][1]); 
print('gate first-layer weight norm on eA cols %.3f vs eB cols %.3f'%(np.linalg.norm(m1['p116'][:,:128]),np.linalg.norm(m1['p116'][:,128:])))
