import sys; sys.path.insert(0,"/private/tmp/wsp_blind/work_A")
from tfwd import *
from scipy.cluster.hierarchy import linkage,fcluster,dendrogram
np.set_printoptions(precision=2,suppress=True,linewidth=220)
S=np.load("/private/tmp/wsp_blind/work_A/synth_inputs.npz"); J=np.load("/private/tmp/wsp_blind/work_A/synth_joint_m1.npz")
m1=load(1); m2=load(2)
def m1fwd(xa,xb):
    R=Rec(); a=branch(xa,m1,0,R,"A",False); b=branch(xb,m1,58,R,"B",False)
    w,l=gate(a,b,m1,"sigmoid"); f=w[:,:1]*a+w[:,1:2]*b; lo,pen,_=head(f,m1,62,R); return lo,w,a,b
def m2fwd(x):
    R=Rec(); a=branch(x,m2,0,R,"A",False); lo,pen,_=head(a,m2,0,R); return lo
xa=torch.tensor(J['sigmoid_xa']); xb=torch.tensor(J['sigmoid_xb']); x2=torch.tensor(S['m2A'],dtype=torch.float32)
# logits m1
lo1,w,a,b=m1fwd(xa,xb); L1=lo1.detach().numpy().astype(float)
L2=m2fwd(x2).detach().numpy().astype(float)
print("m1 per-class mean logit:",L1.mean(0)); print("m1 overall mean %.2f, frac>0 %.3f, mean #p>0.5 %.2f"%(L1.mean(),(L1>0).mean(),(L1>0).sum(1).mean()))
w_=w.detach().numpy(); print("gate: corr(wA,wB) across samples=%.3f; share wA/(wA+wB) mean %.3f sd %.3f min %.3f max %.3f"%(np.corrcoef(w_[:,0],w_[:,1])[0,1],(w_[:,0]/w_.sum(1)).mean(),(w_[:,0]/w_.sum(1)).std(),(w_[:,0]/w_.sum(1)).min(),(w_[:,0]/w_.sum(1)).max()))
# per-class mean-logit agreement m1 vs m2
print("corr of per-class mean logit m1 vs m2: %.3f"%np.corrcoef(L1.mean(0),L2.mean(0))[0,1])
print("corr of per-class logit SD m1 vs m2: %.3f"%np.corrcoef(L1.std(0),L2.std(0))[0,1])
# logit correlation matrices
C1=np.corrcoef(L1.T); C2=np.corrcoef(L2.T); iu=np.triu_indices(23,1)
print("corr between logit-correlation matrices m1 vs m2: %.3f"%np.corrcoef(C1[iu],C2[iu])[0,1])
# Jacobian (mean input-gradient) per class wrt branch-A input
def meangrad(fn,x):
    x=x.clone().requires_grad_(True); lo=fn(x); G=[]
    for c in range(23):
        g,=torch.autograd.grad(lo[:,c].sum(),x,retain_graph=True); G.append(g.mean(0).numpy())
    return np.array(G,dtype=float)
GA1=meangrad(lambda x: m1fwd(x,xb)[0],xa); GB1=meangrad(lambda x: m1fwd(xa,x)[0],xb); G2=meangrad(m2fwd,x2)
def ncos(A,B):
    A=A/np.linalg.norm(A,axis=1,keepdims=True); B=B/np.linalg.norm(B,axis=1,keepdims=True); return A@B.T
K=ncos(GA1,G2); print("cos(mean grad wrt input) m1-branchA vs m2, diagonal:",np.diag(K)); off=K[~np.eye(23,dtype=bool)]
print("  diag mean %.3f vs offdiag mean %.3f (sd %.3f); argmax match rate %.2f"%(np.diag(K).mean(),off.mean(),off.std(),np.mean(K.argmax(1)==np.arange(23))))
KB=ncos(GB1,G2); print("cos m1-branchB grads vs m2 grads diag mean %.3f offdiag %.3f (B lives in different input distribution)"%(np.diag(KB).mean(),KB[~np.eye(23,dtype=bool)].mean()))
KAB=ncos(GA1,GB1); print("cos m1 branchA-grad vs branchB-grad same class: diag mean %.3f offdiag %.3f"%(np.diag(KAB).mean(),KAB[~np.eye(23,dtype=bool)].mean()))
# relative influence A vs B: variance of logits when shuffling one branch's inputs
perm=torch.randperm(xa.shape[0])
LsA=m1fwd(xa[perm],xb)[0].detach().numpy(); LsB=m1fwd(xa,xb[perm])[0].detach().numpy()
print("logit change when A input shuffled: rms %.2f; when B shuffled: rms %.2f; logit sd %.2f"%(np.sqrt(((LsA-L1)**2).mean()),np.sqrt(((LsB-L1)**2).mean()),L1.std()))
print("per-class rms change A-shuffle:",np.sqrt(((LsA-L1)**2).mean(0)))
print("per-class rms change B-shuffle:",np.sqrt(((LsB-L1)**2).mean(0)))
# Gram of class gradients (input-space), clustering, consistency
GG1=ncos(GA1,GA1); GG2=ncos(G2,G2); print("corr of class-class grad-cos matrices m1A vs m2: %.3f"%np.corrcoef(GG1[iu],GG2[iu])[0,1])
np.savez("/private/tmp/wsp_blind/work_A/func_compare.npz",L1=L1,L2=L2,GA1=GA1,GB1=GB1,G2=G2)
