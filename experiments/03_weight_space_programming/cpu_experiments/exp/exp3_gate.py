from common import *
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge
ids,A,T,y=data(); out=[]
def solo(m,a,t):
    with torch.no_grad():
        la,_,_=fwd(m,a,t*0,torch.ones(len(a))); lt,_,_=fwd(m,a*0,t,torch.zeros(len(a)))
    return la,lt
def feats(m,a,t):
    la,lt=solo(m,a,t); pa,pt=la.softmax(1),lt.softmax(1)
    with torch.no_grad(): _,fa,ft=fwd(m,a,t)
    ent=lambda p:-(p*(p+1e-9).log()).sum(1)
    return dict(conf=pa.max(1).values-pt.max(1).values, ent=ent(pt)-ent(pa),
                norm=fa.norm(dim=1)-ft.norm(dim=1), cos=torch.cosine_similarity(fa,ft,dim=1)),la,lt,fa,ft
rows=[]
for f in range(5):
    m=load(f); vi=split_idx(f,ids,'val'); ti=test_idx(f,ids)
    av,tv,yv=torch.tensor(A[vi]),torch.tensor(T[vi]),y[vi]; at,tt,yt=torch.tensor(A[ti]),torch.tensor(T[ti]),y[ti]
    Fv,lav,ltv,fav,ftv=feats(m,av,tv); Ft,lat,ltt,fat,ftt=feats(m,at,tt)
    ca,ct=(lav.argmax(1).numpy()==yv),(ltv.argmax(1).numpy()==yv); dis=ca!=ct
    r=dict(fold=f,n_dis_val=int(dis.sum()))
    for k,v in Fv.items():
        try: r["auc_"+k]=roc_auc_score(ca[dis],v.numpy()[dis])
        except: r["auc_"+k]=np.nan
    def acc(wa,a=at,t=tt,yy=yt):
        with torch.no_grad(): lg,_,_=fwd(m,a,t,wa)
        return (lg.argmax(1).numpy()==yy).mean()
    r['acc_learned']=acc(None); r['acc_fixed']=acc(torch.full((len(at),),0.5))
    # (a) confidence gate: w_a=sigmoid(k*conf diff), k chosen on val
    best=max([0,2,5,10,20,50],key=lambda k:acc(torch.sigmoid(k*Fv['conf']),av,tv,yv)); r['k_conf']=best
    r['acc_conf_gate']=acc(torch.sigmoid(best*Ft['conf']))
    # (b) closed-form linear gate (ridge on val disagreements), written as w_a=sigmoid(beta*(r.[fa;ft]+c))
    Xv=torch.cat([fav,ftv],1).numpy(); Xt=torch.cat([fat,ftt],1).numpy()
    if dis.sum()>20:
        rg=Ridge(alpha=1e3).fit(Xv[dis],2.0*ca[dis]-1.0); sv=rg.predict(Xv); st=rg.predict(Xt)
        sd=sv.std()+1e-9; bestb=max([0,1,2,4,8],key=lambda b:acc(torch.sigmoid(torch.tensor(b*sv/sd,dtype=torch.float32)),av,tv,yv)); r['beta']=bestb
        r['acc_linear_gate']=acc(torch.sigmoid(torch.tensor(bestb*st/sd,dtype=torch.float32)))
    # oracle for reference
    cat=(lat.argmax(1).numpy()==yt); ctt=(ltt.argmax(1).numpy()==yt)
    wo=torch.tensor(np.where(cat&~ctt,1.0,np.where(ctt&~cat,0.0,0.5)),dtype=torch.float32); r['acc_oracle_gate']=acc(wo)
    rows.append(r); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})
import pandas as pd; df=pd.DataFrame(rows); print(df.mean(numeric_only=True).round(4).to_string())
df.to_csv(S+"/exp/exp3.csv",index=False)
