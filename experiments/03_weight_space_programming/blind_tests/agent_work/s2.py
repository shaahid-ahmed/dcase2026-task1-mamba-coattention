import numpy as np
B='/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/'
d=np.load(B+'model_2.npz');g=lambda i:d['p%03d'%i]
bn=lambda x,i:(x-g(i+2))/np.sqrt(g(i+3)+1e-5)*g(i)+g(i+1)
rng=np.random.default_rng(0)
for name,x in [('in_bn_first',None)]:
    x=rng.normal(g(50),np.sqrt(g(51)),(4000,512))
    x=bn(x,48)  # hypothesis: p048 is input BN
    r=np.maximum(x@g(0).T+g(1),0)
    for blk,(a,b,bnA,bnB) in enumerate([(2,4,6,11),(16,18,20,25),(30,32,34,39)]):
        z=r@g(a).T+g(a+1)
        print('blk',blk,'pre-BN1024 mean/var vs running', z.mean().round(2),z.var(0).mean().round(2),g(bnA+2).mean().round(2),g(bnA+3).mean().round(2))
        h=np.maximum(bn(z,bnA),0); z2=h@g(b).T+g(b+1)
        print('   pre-BN512 var',z2.var(0).mean().round(2),'run',g(bnB+3).mean().round(2))
        r=np.maximum(bn(z2,bnB)+r,0)
    print('resid var',r.var(0).mean())
