import time
from lib4 import *
for mode in ["both","audio"]:
    sd=shared_sd(V_BASE,0,mode); sp=perm_spec(mode)
    missing=[k for k in sd if k not in sp and 'num_batches' not in k]; extra=[k for k in sp if k not in sd]
    print(mode,'unspecced',missing,'extra',extra)
    s=splits(V_BASE,0,mode); te=s['test']
    l0=logits(build(sd,mode),te,mode)
    perms={g:torch.randperm(n) for g,n in group_sizes(sd,sp).items()}
    l1=logits(build(apply_perm(sd,perms,sp),mode),te,mode)
    print('perm invariance max|dlogit|',(l0-l1).abs().max().item(),'acc',acc(l0,te))
    t=time.time(); p=weight_matching(sd,apply_perm(sd,perms,sp),sp); print('WM time',time.time()-t)
    # recovered perm should undo: apply_perm(permuted, p) == sd
    sdr=apply_perm(apply_perm(sd,perms,sp),p,sp); print('WM recovers exact', max((sdr[k]-sd[k]).abs().max().item() for k in sd if sd[k].is_floating_point()))
    t=time.time(); p=activation_matching(sd,apply_perm(sd,perms,sp),s['train'],mode); print('AM time',time.time()-t)
    sdr=apply_perm(apply_perm(sd,perms,sp),p,sp); print('AM recovers exact', max((sdr[k]-sd[k]).abs().max().item() for k in sd if sd[k].is_floating_point()))
    sb=bn_reset(sd,s['train'],mode); print('bn reset acc',acc(logits(build(sb,mode),te,mode),te))
print(sum(v.numel() for v in shared_sd(V_BASE,0).values()))
