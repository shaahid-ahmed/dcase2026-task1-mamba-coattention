import numpy as np, sys, re
sys.path.insert(0,'/private/tmp/wsp_blind/work_B')
from model import sm
O=np.load('/private/tmp/wsp_blind/work_B/outputs.npz'); L1=O['L1']; P1=sm(L1); am=L1.argmax(1)
notes=[l.rstrip('\n').split('\t',1)[1] for l in open('/private/tmp/wsp_blind/pkg/probe_notes.txt',encoding='utf-8')]
for c in [2,9,12,15,17,20]:
    # rank by logit minus logsumexp of others (logit margin vs. rest)
    z=L1[:,c]-np.log(np.exp(np.delete(L1,c,1)).sum(1))
    print('== class',c,'top by one-vs-rest log-odds (argmax shown)')
    for i in np.argsort(-z)[:6]: print(f'   [{i}] lo={z[i]:.1f} am={am[i]} :: {notes[i][:120]}')
print('== keyword checks')
for kw in ['explosion','gunshot','fire','bird','dog','frog','insect','car ','engine','helicopter','train','choir','sing','orchestra','song']:
    idx=[i for i,n in enumerate(notes) if kw in n.lower()]
    print(f'{kw:12s} n={len(idx):3d} argmax classes:',np.bincount(am[idx],minlength=23) if idx else '')
