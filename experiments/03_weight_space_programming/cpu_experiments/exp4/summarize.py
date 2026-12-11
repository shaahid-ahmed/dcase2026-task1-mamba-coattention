import pandas as pd, numpy as np, json
S = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp4"
r = pd.read_csv(S + "/q23_rows.csv")
pd.set_option("display.width", 400); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 500)
for mode in ["both", "audio"]:
    x = r[r["mode"] == mode]
    t = x.pivot_table(index="method", columns="fold", values="test", sort=False)
    t["mean"] = t.mean(1); t["std"] = t.iloc[:, :5].std(1)
    v = x.groupby("method", sort=False)["val"].mean(); t["val_mean"] = v
    print(f"\n==== {mode}: TEST accuracy per fold ====\n", t.round(2))
    ch = x[x.chosen.notna()][["fold", "method", "chosen"]] if "chosen" in x else None
    if ch is not None: print(ch.to_string(index=False))
i = pd.read_csv(S + "/q3_interp.csv")
print("\n==== Q3 interpolation: TEST acc averaged over 5 folds (rows=pair/align/bn, cols=alpha) ====")
p = i.pivot_table(index=["pair", "align", "bn"], columns="alpha", values="test", aggfunc="mean")
print(p.round(1))
print("\n==== fold 0 only (shared init) ====")
print(i[i.fold == 0].pivot_table(index=["pair", "align", "bn"], columns="alpha", values="test").round(1))
# barrier per fold: max_alpha [lin interp of endpoints - acc(alpha)]
def barrier(g):
    g = g.sort_values("alpha"); a0, a1 = g.test.iloc[0], g.test.iloc[-1]
    return float(((1 - g.alpha) * a0 + g.alpha * a1 - g.test).max())
b = i.groupby(["pair", "align", "bn", "fold"]).apply(barrier).unstack("fold")
b["mean"] = b.mean(1)
print("\n==== Q3 accuracy barrier (pp, test) per fold ====\n", b.round(1))
mid = i[np.isclose(i.alpha, 0.5)].pivot_table(index=["pair", "align", "bn"], columns="fold", values="test")
mid["mean"] = mid.mean(1); print("\n==== alpha=0.5 midpoint test acc ====\n", mid.round(1))
