# Compare raw input-BN statistics between branch A, branch B, and model 2
import numpy as np
L=lambda i: {k:v.astype(np.float64) for k,v in np.load(f"/private/tmp/wsp_blind/pkg/model_{i}.npz").items()}
m1,m2=L(1),L(2)
mA,vA=m1['p050'],m1['p051']; mB,vB=m1['p108'],m1['p109']; m2m,m2v=m2['p050'],m2['p051']
c=lambda a,b: np.corrcoef(a,b)[0,1]
print("E||x||^2: A=%.3f B=%.3f m2=%.3f"%((vA+mA**2).sum(),(vB+mB**2).sum(),(m2v+m2m**2).sum()))
print("||E x||^2: A=%.4f B=%.4f m2=%.4f"%((mA**2).sum(),(mB**2).sum(),(m2m**2).sum()))
print("corr mean A,B=%.3f  var A,B=%.3f  |mean| A,B=%.3f  mean A,m2=%.3f var A,m2=%.3f  var B,m2=%.3f"%(c(mA,mB),c(vA,vB),c(abs(mA),abs(mB)),c(mA,m2m),c(vA,m2v),c(vB,m2v)))
print("corr(meanA, -meanB)=%.3f; cos(meanA,meanB)=%.3f"%(c(mA,-mB),mA@mB/np.linalg.norm(mA)/np.linalg.norm(mB)))
print("var ratio B/A: mean %.3f sd %.3f"%((vB/vA).mean(),(vB/vA).std()))
# noise floor for running-mean EMA: estimate disagreement m1A vs m2 (same input)
print("rms(meanA-mean_m2)=%.5f vs rms(meanA)=%.5f -> EMA noise level"%(np.sqrt(np.mean((mA-m2m)**2)),np.sqrt(np.mean(mA**2))))
print("rms(varA-var_m2)/rms(varA - mean)=%.3f"%(np.sqrt(np.mean((vA-m2v)**2))/vA.std()))
# Top-variance dims overlap
tA=set(np.argsort(-vA)[:50]); tB=set(np.argsort(-vB)[:50]); print("top-50 var dims overlap A/B:",len(tA&tB))
print("var A quantiles",np.quantile(vA,[0,.1,.5,.9,1]).round(5)," B",np.quantile(vB,[0,.1,.5,.9,1]).round(5))
# BN_in affine params (learned): gamma/beta comparisons
print("gamma A vs m2 corr=%.3f, beta A vs m2 corr=%.3f, gamma A vs B=%.3f, beta A vs B=%.3f"%(c(m1['p048'],m2['p048']),c(m1['p049'],m2['p049']),c(m1['p048'],m1['p106']),c(m1['p049'],m1['p107'])))
