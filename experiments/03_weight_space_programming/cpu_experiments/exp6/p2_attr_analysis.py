"""Free analysis (no new VAL passes): gains/losses of logged VAL evals by branch-correctness category (from evals #1-#3), and TRAIN-side
branch norms / contribution ratio under input rescaling. Output: p2_attr_analysis_log.txt"""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *; from edits6 import *
yv=Y['val']; b=np.load(OUT+'/valpred_01.npy'); bl=np.load(OUT+'/p1_val_branch_logits.npz'); pa=bl['la'].argmax(1); pt=bl['lt'].argmax(1)
ca,ct=pa==yv,pt==yv
cat={'audio-right/text-wrong':ca&~ct,'text-right/audio-wrong':ct&~ca,'both-right':ca&ct,'both-wrong':~ca&~ct}
for k in (4,6,7,8,13,15,16,17,18,19,20,21,22,23):
    p=np.load(OUT+f'/valpred_{k:02d}.npy'); ok0=b==yv; ok1=p==yv
    print(f'#{k:02d} '+' | '.join(f"{n}: +{int((~ok0&ok1&m).sum())}/-{int((ok0&~ok1&m).sum())}" for n,m in cat.items()))
m0=base_model()
for sa,st in ((1,1),(0.649,0.649),(0.649,1.0),(1.0,0.649)):
    m=input_scale(m0,sa,st); _,act=run(m,'train',capture=True)
    print(f'TRAIN sa={sa} st={st}: ||fa||={np.linalg.norm(act["fa"],axis=1).mean():.2f} ||ft||={np.linalg.norm(act["ft"],axis=1).mean():.2f} gate_a={act["gate"][:,0].mean():.3f} a/t contribution={np.mean(act["gate"][:,0]*np.linalg.norm(act["fa"],axis=1))/np.mean(act["gate"][:,1]*np.linalg.norm(act["ft"],axis=1)):.3f}')
