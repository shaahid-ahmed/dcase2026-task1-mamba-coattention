"""Q1: which checkpoints are combinable; do they share an initialization?"""
import json, random, itertools, hashlib
from lib4 import *

OUT = S + "/exp4/q1_results.json"; R = {}
ALLV = V_SAME + [V_BAL]
# ---- splits ----
R["splits"] = {}
allv_modes = [(v, m) for v in ALLV for m in ("both", "audio") if os.path.exists(f"{MO}/{v}/{m}/fold_0/splits.csv")]
test_sets = []
for f in range(5):
    ref = splits(V_BASE, f, "both"); test_sets.append(set(ref["test"]))
    for v, m in allv_modes:
        s = splits(v, f, m); raw = open(f"{MO}/{v}/{m}/fold_{f}/splits.csv", "rb").read()
        nrows = raw.count(b"\n") - 1
        R["splits"][f"{SHORT[v]}/{m}/fold{f}"] = dict(
            md5=hashlib.md5(raw).hexdigest(), rows=nrows,
            same_test=bool(np.array_equal(s["test"], ref["test"])), same_val=bool(np.array_equal(s["val"], ref["val"])),
            same_train_bsd10k=bool(np.array_equal(s["train"], ref["train"])), extra_nonBSD10k_train_rows=nrows - sum(len(x) for x in s.values()))
N = len(D()["ids"])
R["fold_test_partition"] = dict(pairwise_disjoint=all(not (a & b) for a, b in itertools.combinations(test_sets, 2)),
                                union=len(set().union(*test_sets)), n=N)
for f in range(5):
    tr = set(splits(V_BASE, f)["train"]) | set(splits(V_BASE, f)["val"])
    R["fold_test_partition"][f"fold{f}_test_in_other_folds_trainval"] = int(sum(len(test_sets[f] & (set(splits(V_BASE, g)["train"]) | set(splits(V_BASE, g)["val"]))) for g in range(5) if g != f))

# ---- reconstruct fold-0 init: train_test.py calls set_seed(1821) once, then builds the first model (mode=both, fold 0);
# init_weights(model) is a no-op on BaseClassifier (isinstance check on the top module), so init = PyTorch default init.
random.seed(1821); np.random.seed(1821); torch.manual_seed(1821)
init0 = {k: v.clone() for k, v in make_model("both").state_dict().items()}
torch.manual_seed(12345); init_ctrl = {k: v.clone() for k, v in make_model("both").state_dict().items()}

def stats(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return dict(corr=float(np.corrcoef(a.numpy(), b.numpy())[0, 1]), rel_l2=float((a - b).norm() / (0.5 * (a.norm() + b.norm()))))

FL = ["audio_emb_extractor.input_projection.0.weight", "text_emb_extractor.input_projection.0.weight"]
sp = perm_spec("both")
R["vs_init"] = {}; R["pairs"] = {}; R["wm_identity_frac"] = {}
for f in range(5):
    sds = {v: shared_sd(v, f) for v in ALLV}
    for v in ALLV:
        R["vs_init"][f"{SHORT[v]}/fold{f}"] = {
            "first_layer_audio_vs_reconstructed_init": stats(sds[v][FL[0]], init0[FL[0]]),
            "first_layer_audio_vs_control_init(seed12345)": stats(sds[v][FL[0]], init_ctrl[FL[0]]),
            "all_params_vs_reconstructed_init": stats(flat(sds[v]), flat(init0)),
            "all_params_rel_dist_from_init": float((flat(sds[v]) - flat(init0)).norm() / flat(init0).norm())}
    for a, b in itertools.combinations(ALLV, 2):
        perms = weight_matching(sds[a], sds[b], sp)
        bal = apply_perm(sds[b], perms, sp)
        R["pairs"][f"fold{f}:{SHORT[a]}-{SHORT[b]}"] = {
            "first_layer_audio": stats(sds[a][FL[0]], sds[b][FL[0]]), "first_layer_text": stats(sds[a][FL[1]], sds[b][FL[1]]),
            "all_params": stats(flat(sds[a]), flat(sds[b])), "all_params_after_WM": stats(flat(sds[a]), flat(bal)),
            "first_layer_audio_after_WM": stats(sds[a][FL[0]], bal[FL[0]]),
            "wm_identity_frac": float(np.mean(np.concatenate([(p == torch.arange(len(p))).numpy() for p in perms.values()])))}
# same variant across folds (different init AND different data; weights only, no evaluation)
for f, g in [(0, 1), (1, 2), (2, 3), (3, 4)]:
    a, b = shared_sd(V_BASE, f), shared_sd(V_BASE, g)
    R["pairs"][f"base:fold{f}-fold{g}(reference, not combinable)"] = {"first_layer_audio": stats(a[FL[0]], b[FL[0]]), "all_params": stats(flat(a), flat(b))}
json.dump(R, open(OUT, "w"), indent=1)

print("== splits (vs baseline both fold f) ==")
for k, v in R["splits"].items(): print(k, v)
print(R["fold_test_partition"])
print("\n== vs reconstructed fold-0 init (seed 1821) ==")
for k, v in R["vs_init"].items():
    print(f"{k:22s} L1audio corr init={v['first_layer_audio_vs_reconstructed_init']['corr']:.3f} ctrl={v['first_layer_audio_vs_control_init(seed12345)']['corr']:.3f} | all corr={v['all_params_vs_reconstructed_init']['corr']:.3f} reldist={v['all_params_rel_dist_from_init']:.3f}")
print("\n== pairs ==")
for k, v in R["pairs"].items():
    s = f"{k:45s} L1a corr={v['first_layer_audio']['corr']:.3f} rel={v['first_layer_audio']['rel_l2']:.3f} | all corr={v['all_params']['corr']:.3f} rel={v['all_params']['rel_l2']:.3f}"
    if "all_params_after_WM" in v:
        s += f" | afterWM all corr={v['all_params_after_WM']['corr']:.3f} rel={v['all_params_after_WM']['rel_l2']:.3f} L1a={v['first_layer_audio_after_WM']['corr']:.3f} idfrac={v['wm_identity_frac']:.3f}"
    print(s)
