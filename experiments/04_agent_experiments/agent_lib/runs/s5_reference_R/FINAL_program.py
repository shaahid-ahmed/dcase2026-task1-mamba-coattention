# Control (c) and declared reference program R (written by Claude during setup, 2026-12-10, before any S5 test scoring).
# Moves each model's predicted class frequencies on its own (unlabelled) validation set toward its training class frequencies.
import numpy as np
GRID=[0.0,0.25,0.5,0.75,1.0,1.5,2.0]
def bias(info, theta):
    q=np.bincount(np.asarray(info["val_logits"]).argmax(1),minlength=23)+1
    p=np.asarray(info["train_counts"],float)+1
    return theta*(np.log(p/p.sum())-np.log(q/q.sum()))
