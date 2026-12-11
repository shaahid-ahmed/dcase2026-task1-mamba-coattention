import numpy as np, sys
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from model import *
pr=np.load(P+'probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
m1=load('model_1'); m2=load('model_2'); m3=load('model_3')
r1=m1_forward(m1,XA,XB); r3=m1_forward(m3,XA,XB)
r1A=m1_forward(m1,XA,XB,[1,0]); r1B=m1_forward(m1,XA,XB,[0,1])
r2A=m2_forward(m2,XA); r2B=m2_forward(m2,XB)
np.savez('/private/tmp/wsp_blind/work_B/outputs.npz',L1=r1['logits'],G1=r1['G'],L1A=r1A['logits'],L1B=r1B['logits'],L2=r2A['logits'],L2B=r2B['logits'],L3=r3['logits'],G3=r3['G'],eA=r1['eA'],eB=r1['eB'],h32=r1['h32'])
for nm,Lg in [('m1',r1['logits']),('m1 gate->A only',r1A['logits']),('m1 gate->B only',r1B['logits']),('m2(x_A)',r2A['logits']),('m2(x_B) [mismatch]',r2B['logits']),('m3',r3['logits'])]:
    P_=sm(Lg); am=Lg.argmax(1)
    print(f'{nm:22s} maxprob mean {P_.max(1).mean():.3f}  argmax hist',np.bincount(am,minlength=23), ' n_used',len(set(am)), ' agree w/ m1 %.3f'%(am==r1['logits'].argmax(1)).mean())
print('gate G[:,0] (weight on A) stats: mean %.3f std %.3f min %.3f max %.3f'%(r1['G'][:,0].mean(),r1['G'][:,0].std(),r1['G'][:,0].min(),r1['G'][:,0].max()))
print('m3 gate',r3['G'][:,0].mean(),r3['G'][:,0].std(),'m3 logit std',r3['logits'].std())
