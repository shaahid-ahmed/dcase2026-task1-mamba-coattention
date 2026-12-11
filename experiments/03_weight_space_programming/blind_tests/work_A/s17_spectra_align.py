import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
L=lambda i: {k:v.astype(np.float64) for k,v in np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz").items()}
m1,m2,m3=L(1),L(2),L(3)
def erank(W):
    s=np.linalg.svd(W,compute_uv=False); p=s**2/np.sum(s**2); return np.exp(-np.sum(p*np.log(p+1e-12))), s[0]/s.mean()
print("== spectra: effective rank (entropy) and s_max/s_mean: trained m1 | m2 | init m3")
for k in ['p000','p002','p004','p016','p018','p030','p032','p044','p046','p058','p116','p118','p120','p122','p124','p126','p128','p140','p142','p154','p156']:
    e1=erank(m1[k]); e3=erank(m3[k]); 
    k2={'p116':None,'p118':None,'p058':None}.get(k,k)
    if k in('p120','p122','p124','p126','p128','p140','p142','p154','p156'): k2='p%03d'%(int(k[1:])-62)
    e2=erank(m2[k2]) if k2 else (np.nan,np.nan)
    print(f"{k} {m1[k].shape}: m1 erank={e1[0]:.1f} smax/mean={e1[1]:.2f} | m2 erank={e2[0]:.1f} {e2[1]:.2f} | init erank={e3[0]:.1f} {e3[1]:.2f}")
def subspace_overlap(A,B,k):
    Ua=np.linalg.svd(A,full_matrices=False)[2][:k].T; Ub=np.linalg.svd(B,full_matrices=False)[2][:k].T
    return np.linalg.norm(Ua.T@Ub)**2/k
k=32
print("== input-space (row space of first-layer p000) top-%d right-singular subspace overlap (random expectation %.3f)"%(k,k/512))
print(" m1A vs m2  : %.3f"%subspace_overlap(m1['p000'],m2['p000'],k))
print(" m1A vs m1B : %.3f"%subspace_overlap(m1['p000'],m1['p058'],k))
print(" m1B vs m2  : %.3f"%subspace_overlap(m1['p058'],m2['p000'],k))
print(" m1A vs m3  : %.3f"%subspace_overlap(m1['p000'],m3['p000'],k))
# input-BN-scaled effective first-layer (W * gamma/sqrt(var)) to include BN_in
def eff(m,o):
    s=m['p%03d'%(48+o)]/np.sqrt(m['p%03d'%(51+o)]+1e-5); return m['p%03d'%(0+o)]*s[None,:]
print(" effective (BN_in folded) m1A vs m2: %.3f, m1A vs m1B: %.3f, m1B vs m2: %.3f"%(subspace_overlap(eff(m1,0),eff(m2,0),k),subspace_overlap(eff(m1,0),eff(m1,58),k),subspace_overlap(eff(m1,58),eff(m2,0),k)))
# Cross-layer alignment inside residual blocks: W2 @ W1 (512x512) structure; compare trained vs init
print("== cross-layer alignment within blocks: trace(W2W1)/(||W2||F||W1||F) (sign of identity-like / anti-identity residual)")
for o,tag in ((0,'m1A'),(58,'m1B')):
    for f1,f2 in ((2,4),(16,18),(30,32)):
        W1=m1['p%03d'%(f1+o)]; W2=m1['p%03d'%(f2+o)]
        M=W2@W1; print(f" {tag} blk fc1 p{f1+o:03d}/fc2 p{f2+o:03d}: trace-cos={np.trace(M)/np.linalg.norm(M)/np.sqrt(512):+.3f}; init m3 value={np.trace(m3['p%03d'%(f2+o)]@m3['p%03d'%(f1+o)])/np.linalg.norm(m3['p%03d'%(f2+o)]@m3['p%03d'%(f1+o)])/np.sqrt(512):+.3f}")
# p044->p046 alignment: fraction of p046 row-energy in top singular subspace of p044 output
W1=m1['p044']; W2=m1['p046']; U=np.linalg.svd(W1,full_matrices=False)[0][:,:32]
print("== p046 rows energy in top-32 output subspace of p044: %.3f (random %.3f)"%(np.linalg.norm(W2@U)**2/np.linalg.norm(W2)**2,32/256))
W1=m3['p044']; W2=m3['p046']; U=np.linalg.svd(W1,full_matrices=False)[0][:,:32]; print("   init: %.3f"%(np.linalg.norm(W2@U)**2/np.linalg.norm(W2)**2))
# BN gammas: any near-zero (pruned) channels? sparsity
print("== sparsity: frac |w|<1e-3 per trained matrix (m1): ",{k:round(float(np.mean(np.abs(v)<1e-3)),3) for k,v in m1.items() if v.ndim==2})
print("== BN gamma min across all BNs m1: %.3f; m2: %.3f"%(min(m1[k].min() for k in ['p006','p011','p020','p025','p034','p039','p048','p053','p064','p069','p078','p083','p092','p097','p106','p111','p130','p135','p144','p149']),min(m2[k].min() for k in ['p006','p011','p020','p025','p034','p039','p048','p053','p068','p073','p082','p087'])))
print("== BN gamma mean by depth (m1A): blk1 %.3f/%.3f blk2 %.3f/%.3f blk3 %.3f/%.3f"%tuple(m1[k].mean() for k in ['p006','p011','p020','p025','p034','p039']))
print("== tail BN beta A vs B corr %.3f; gamma corr %.3f; rm corr %.3f"%(np.corrcoef(m1['p054'],m1['p112'])[0,1],np.corrcoef(m1['p053'],m1['p111'])[0,1],np.corrcoef(m1['p055'],m1['p113'])[0,1]))
# gate row decomposition
W=m1['p118']; d=W[0]-W[1]; c=(W[0]+W[1])/2
print("== gate: |common|=%.3f |diff|=%.3f; bias diff=%.4f; p116 input split usage A/B row-energy: %.3f/%.3f"%(np.linalg.norm(c),np.linalg.norm(d),m1['p119'][0]-m1['p119'][1],np.linalg.norm(m1['p116'][:,:128])**2,np.linalg.norm(m1['p116'][:,128:])**2))
