import numpy as np, re, collections, sys
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from model import sm
O=np.load('/private/tmp/wsp_blind/work_B/outputs.npz')
notes=[l.rstrip('\n').split('\t',1)[1] for l in open('/private/tmp/wsp_blind/pkg/probe_notes.txt',encoding='utf-8')]
assert len(notes)==700
L1=O['L1']; P1=sm(L1); am=L1.argmax(1)
srt=np.sort(L1,1); margin=srt[:,-1]-srt[:,-2]
stop=set('a an the of and or with in on to is it its this that as by for from at be are some likely sound sounds audio clip short recording brief very small single features feature which into one two has have their there also like while can may could being been than then over under through out up down off about'.split())
tok=lambda s:[w for w in re.findall(r"[a-z]+",s.lower()) if w not in stop and len(w)>2]
docs=[set(tok(n)) for n in notes]
df=collections.Counter(w for d in docs for w in d)
mode=sys.argv[1] if len(sys.argv)>1 else 'kw'
for c in range(23):
    idx=np.where(am==c)[0]
    cnt=collections.Counter(w for i in idx for w in docs[i])
    # enrichment: log-odds with smoothing
    sc={w:(cnt[w]+0.5)/(len(idx)+1)/((df[w]+0.5)/(700+1)) for w in cnt if cnt[w]>=2}
    top=sorted(sc,key=lambda w:-sc[w]*np.log1p(cnt[w]))[:14]
    print(f'== class {c}: n_argmax={len(idx)} mean maxprob={P1[idx,c].mean() if len(idx) else 0:.2f}')
    print('   enriched:',', '.join(f'{w}({cnt[w]})' for w in top))
    if mode=='full':
        order=idx[np.argsort(-margin[idx])][:7]
        for i in order: print(f'   [{i}] p={P1[i,c]:.2f} m={margin[i]:.1f} :: {notes[i][:150]}')
