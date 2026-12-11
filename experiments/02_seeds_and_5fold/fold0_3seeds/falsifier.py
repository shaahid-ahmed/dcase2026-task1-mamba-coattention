import csv,glob,json,sys,numpy as np,soundfile as sf
from sklearn.model_selection import StratifiedKFold
B="/Users/shaah/bst-kaggle/upload/bst-data/BSD10k-v1.2"
rows=list(csv.DictReader(open(B+"/metadata/BSD10k_metadata.csv")))
ids=[int(r["sound_id"]) for r in rows]; cidx=np.array([int(r["class_idx"]) for r in rows])
skf=StratifiedKFold(5,shuffle=True,random_state=566182)
te=np.array(next(iter([t for i,(a,t) in enumerate(skf.split(np.zeros(len(ids)),cidx)) if i==0])))
tid=[ids[i] for i in te]
import os
dur={}
cache="dur.json"
if os.path.exists(cache): dur=json.load(open(cache))
else:
    for i in ids:
        dur[str(i)]=sf.info(f"{B}/audio/{i}.wav").duration
    json.dump(dur,open(cache,"w"))
D=np.array([dur[str(i)] for i in tid])
classes=sorted(set(cidx)); lab={c:k for k,c in enumerate(classes)}
y=np.array([lab[cidx[i]] for i in te])
print("test n",len(tid),"dur quantiles",np.percentile(D,[0,25,50,75,90,100]).round(1),"frac>10s",(D>10).mean().round(3))
np.savez("split_f0.npz",tid=np.array(tid),y=y,D=D)
