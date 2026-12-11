# Control (a): textbook logit adjustment, bias = -tau * log(training class prior).
import numpy as np
GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
def bias(info, theta):
    p = (np.asarray(info["train_counts"], float) + 1) / (np.sum(info["train_counts"]) + 23)
    return -theta * np.log(p)
