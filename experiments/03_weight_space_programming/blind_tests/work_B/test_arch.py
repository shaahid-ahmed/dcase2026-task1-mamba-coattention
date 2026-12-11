import numpy as np, sys
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from fwd import *
P='/private/tmp/wsp_blind/pkg/'
pr=np.load(P+'probe_inputs.npz'); XA=pr['x_A'].astype(np.float64); XB=pr['x_B'].astype(np.float64)
m1=load('model_1'); m2=load('model_2')
def show(log):
    for r in log: print('  %-18s corr_mu=%.3f corr_var=%.3f med(var/rv)=%.3f |dmu|/sd=%.3f'%r)
for act in ['relu','gelu','silu','lrelu','elu']:
  for rpa in [True,False]:
    log=[]
    hA=branch(m1,XA,0,act,log,'A.',rpa); hB=branch(m1,XB,58,act,log,'B.',rpa)
    s=np.mean([r[2] for r in log]); sm=np.mean([r[1] for r in log]); rat=np.median([r[3] for r in log])
    print(act,'resid_post_act',rpa,'mean corr_var %.3f corr_mu %.3f med ratio %.3f'%(s,sm,rat))
act='relu'
log=[]; hA=branch(m1,XA,0,act,log,'A.'); hB=branch(m1,XB,58,act,log,'B.'); show(log)
print('swapped inputs:')
log=[]; branch(m1,XB,0,act,log,'A<-xB.'); branch(m1,XA,58,act,log,'B<-xA.'); show(log)
