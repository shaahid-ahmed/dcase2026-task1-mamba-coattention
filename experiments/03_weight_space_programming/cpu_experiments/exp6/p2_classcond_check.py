"""Free check: does per-class branch reliability (audio-only minus text-only) on TRAIN predict the same on VAL (logged evals #2/#3)?"""
import sys; sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp6")
from lib6 import *
from scipy.stats import spearmanr, pearsonr
tr=np.load(OUT+'/p1_train_acts.npz'); ytr=tr['y']; pa_t=tr['la'].argmax(1); pt_t=tr['lt'].argmax(1)
bl=np.load(OUT+'/p1_val_branch_logits.npz'); yv=Y['val']; pa_v=bl['la'].argmax(1); pt_v=bl['lt'].argmax(1)
dt=np.array([(pa_t[ytr==c]==c).mean()-(pt_t[ytr==c]==c).mean() for c in range(23)]); dv=np.array([(pa_v[yv==c]==c).mean()-(pt_v[yv==c]==c).mean() for c in range(23)])
print('per-class (audio-text) solo acc diff: train vs val pearson %.2f spearman %.2f'%(pearsonr(dt,dv)[0],spearmanr(dt,dv)[0]))
def prec(p,y): return np.array([(y[p==c]==c).mean() if (p==c).any() else np.nan for c in range(23)])
dpt=prec(pa_t,ytr)-prec(pt_t,ytr); dpv=prec(pa_v,yv)-prec(pt_v,yv)
print('per-predicted-class precision diff: train vs val pearson %.2f spearman %.2f'%(pearsonr(dpt,dpv)[0],spearmanr(dpt,dpv)[0]))
