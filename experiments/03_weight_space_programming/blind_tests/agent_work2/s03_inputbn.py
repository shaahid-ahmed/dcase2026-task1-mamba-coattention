import numpy as np
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"
M = {m: dict(np.load(D + f"model_{m}.npz")) for m in [1, 2, 3]}
def corr(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    a = a - a.mean(); b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-30))
def sp(a, b):
    from scipy.stats import spearmanr
    return spearmanr(a, b).correlation
m1, m2 = M[1], M[2]
inA = dict(g=m1['p048'], b=m1['p049'], rm=m1['p050'], rv=m1['p051'])
inB = dict(g=m1['p106'], b=m1['p107'], rm=m1['p108'], rv=m1['p109'])
in2 = dict(g=m2['p048'], b=m2['p049'], rm=m2['p050'], rv=m2['p051'])
for name, d in [('m1A', inA), ('m1B', inB), ('m2', in2)]:
    rm, rv = d['rm'].astype(np.float64), d['rv'].astype(np.float64)
    print(name, f"sum rv={rv.sum():.4f} sum rm^2={np.sum(rm**2):.5f} E||x||^2~{rv.sum()+np.sum(rm**2):.4f} rv min/med/max={rv.min():.5f}/{np.median(rv):.5f}/{rv.max():.5f}  rv cv={rv.std()/rv.mean():.3f}")
    print("   top |rm| dims:", np.argsort(-np.abs(rm))[:10], np.round(rm[np.argsort(-np.abs(rm))[:10]], 4))
    print("   top rv dims:", np.argsort(-rv)[:10], np.round(np.sort(rv)[::-1][:10], 5))
    print("   gamma mean/std", d['g'].mean(), d['g'].std(), " beta mean/std", d['b'].mean(), d['b'].std())
for k in ['rm', 'rv', 'g', 'b']:
    print(f"{k}: corr(m1A,m1B)={corr(inA[k],inB[k]):+.3f}  corr(m2,m1A)={corr(in2[k],inA[k]):+.3f}  corr(m2,m1B)={corr(in2[k],inB[k]):+.3f}")
# z-scored means: rm/sqrt(rv)
for name, d in [('m1A', inA), ('m1B', inB), ('m2', in2)]:
    z = d['rm'] / np.sqrt(d['rv'])
    print(name, "rm/sd stats: mean", z.mean(), "std", z.std(), "max|z|", np.abs(z).max())
print("corr z m2 vs m1A", corr(in2['rm']/np.sqrt(in2['rv']), inA['rm']/np.sqrt(inA['rv'])))
print("corr z m2 vs m1B", corr(in2['rm']/np.sqrt(in2['rv']), inB['rm']/np.sqrt(inB['rv'])))
print("corr z m1A vs m1B", corr(inA['rm']/np.sqrt(inA['rv']), inB['rm']/np.sqrt(inB['rv'])))
# distribution shape of rv
import numpy as np
for name, d in [('m1A', inA), ('m1B', inB), ('m2', in2)]:
    print(name, 'rv quantiles', np.round(np.quantile(d['rv'], [0, .05, .25, .5, .75, .95, 1]), 6))
    print(name, 'rm quantiles', np.round(np.quantile(d['rm'], [0, .05, .25, .5, .75, .95, 1]), 5))
