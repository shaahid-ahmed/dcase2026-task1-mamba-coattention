from common import *
ids,A,T,y=data(); R=[]
for f in range(5):
    m=load(f); ti=test_idx(f,ids); a=torch.tensor(A[ti]);t=torch.tensor(T[ti]);yy=y[ti]
    with torch.no_grad():
        _,lg,_,g=m(a,t); _,la,_,_=m(a,t*0); _,lt,_,_=m(a*0,t)
    pb,pa,pt=[x.argmax(1).numpy() for x in (lg,la,lt)]
    cb,ca,ct=pb==yy,pa==yy,pt==yy
    R.append([cb.mean(),(ca|ct).mean(),(cb|ca|ct).mean(),((ca|ct)&~cb).mean(),(cb&~ca&~ct).mean()])
R=np.array(R).mean(0); print("fused acc %.3f | oracle(audio-only or text-only right) %.3f | oracle incl fused %.3f | fused-wrong but a single branch right %.3f | fused-right but neither branch alone %.3f"%tuple(R))
