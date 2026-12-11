import numpy as np
P='/private/tmp/wsp_blind/pkg/'
m1=np.load(P+'model_1.npz'); m2=np.load(P+'model_2.npz')
p=np.load(P+'probe_inputs.npz'); XA=p['x_A']; XB=p['x_B']
print('norms A',np.linalg.norm(XA,axis=1)[:5], np.linalg.norm(XA,axis=1).std(),'B',np.linalg.norm(XB,axis=1)[:5])
def cmp(x,rm,rv,name):
    mu=x.mean(0); var=x.var(0)
    print(name,'corr mean %.4f corr var %.4f  ratio var(mean) %.3f  mse mean %.3g'%(np.corrcoef(mu,rm)[0,1],np.corrcoef(var,rv)[0,1],(var/rv).mean(), ((mu-rm)**2).mean()))
for nm,(rm,rv) in {'m1 BN p048(branchA?)':(m1['p050'],m1['p051']),'m1 BN p106(branchB?)':(m1['p108'],m1['p109']),'m2 BN p048':(m2['p050'],m2['p051'])}.items():
    cmp(XA,rm,rv,nm+' vs x_A'); cmp(XB,rm,rv,nm+' vs x_B')
# cross-item
print('A-B row cos diag mean', (XA*XB).sum(1).mean(), ' A-A mean cos', (XA@XA.T).mean(), 'B-B', (XB@XB.T).mean())
print('m1 p050 vs m2 p050 corr', np.corrcoef(m1['p050'],m2['p050'])[0,1], 'm1 p108 vs m2 p050', np.corrcoef(m1['p108'],m2['p050'])[0,1])
