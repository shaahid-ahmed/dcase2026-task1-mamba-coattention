import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
L=lambda i: {k:v.astype(np.float64) for k,v in np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz").items()}
m1,m2,m3=L(1),L(2),L(3)
print("== gate p118 (2x128), p119")
W=m1['p118']; b=m1['p119']
print("bias",b,"sum",b.sum()," row norms",np.linalg.norm(W,axis=1)," corr(row0,row1)=%.3f"%np.corrcoef(W[0],W[1])[0,1])
print("row sums",W.sum(1)," init(m3) row norms",np.linalg.norm(m3['p118'],axis=1))
print("p116 norm per row mean %.3f vs init %.3f; p116 cols for A half vs B half: col-norm mean A=%.4f B=%.4f"%(np.linalg.norm(m1['p116'],axis=1).mean(),np.linalg.norm(m3['p116'],axis=1).mean(),np.linalg.norm(m1['p116'][:,:128],axis=0).mean(),np.linalg.norm(m1['p116'][:,128:],axis=0).mean()))
print("p116 init col norm A=%.4f B=%.4f"%(np.linalg.norm(m3['p116'][:,:128],axis=0).mean(),np.linalg.norm(m3['p116'][:,128:],axis=0).mean()))
print("== weight std ratio trained/init per layer (m1 vs m3) and m2 vs m3")
for k in m1:
    if m1[k].ndim==2:
        r2=""
        print(k,m1[k].shape,"m1/m3 std=%.2f"%(m1[k].std()/m3[k].std()))
print("== final layer")
for tag,m,W,b in (("m1",m1,'p156','p157'),("m2",m2,'p094','p095')):
    Wf=m[W]; bf=m[b]
    print(tag,"bias:",bf," sum=%.3f"%bf.sum())
    print(tag,"row norms:",np.linalg.norm(Wf,axis=1))
    print(tag,"row sums (W@1):",Wf.sum(1))
    print(tag,"col-sum over classes (sum_c W[c,:]) norm=%.3f vs random expectation %.3f"%(np.linalg.norm(Wf.sum(0)),np.sqrt(23)*np.linalg.norm(Wf,axis=0).mean()))
    print(tag,"mean row direction cos with rows:",(Wf@Wf.mean(0))/np.linalg.norm(Wf,axis=1)/np.linalg.norm(Wf.mean(0)))
    pen=m['p154' if tag=='m1' else 'p092']
    print(tag,"penultimate(64->32) bias:",m['p155' if tag=='m1' else 'p093'])
    print(tag,"frac negative final weights: %.3f"%np.mean(Wf<0))
    s=np.linalg.svd(Wf,compute_uv=False); print(tag,"final W singular values:",s)
