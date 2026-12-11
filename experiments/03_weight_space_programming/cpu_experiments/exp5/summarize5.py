"""Print compact tables from proxyA_{kuc,cpjku}.json, gd_continuation.json, tokens_subset_results.json."""
import json, os, numpy as np
E = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp5/"
for h in ("kuc", "cpjku"):
    p = E + f"proxyA_{h}.json"
    if not os.path.exists(p): continue
    d = json.load(open(p)); print(f"\n=== proxy A, head={h} ===")
    for f, r in d["folds"].items():
        dg = r["diag"]; print(f" fold {f}: acc train/val/test {dg['acc']['train']:.4f}/{dg['acc']['val']:.4f}/{dg['acc']['test']:.4f}  mean|y-p| train {dg['mean_|y-p|']['train']:.3f} val {dg['mean_|y-p|']['val']:.3f}  mean|grad_a| train {dg['mean_|grad_a|']['train']:.4f} val {dg['mean_|grad_a|']['val']:.4f}")
    for name in ("audio", "text", "both"):
        print(f" -- {name}")
        for f, r in d["folds"].items():
            x = r[name]; c = x["controls"]
            ctrl = "  ".join(f"{k}={v.get('mean_delta_pts', v.get('delta_pts')):+.2f}" + (f"(sd {v['sd_pts']:.2f})" if 'sd_pts' in v else "") for k, v in c.items())
            print(f"   f{f} cfg={x['cfg']} relnorm={ {k: round(v, 3) for k, v in x['rel_resid_norm'].items()} } cvVal {100*x['cv_val_acc_base']:.2f}->{100*x['cv_val_acc_best']:.2f} "
                  f"TEST {100*x['test_base']:.2f}->{100*x['test_new']:.2f} ({x['delta_pts']:+.2f}; b={x['mcnemar']['gain_b']} c={x['mcnemar']['loss_c']} p={x['mcnemar']['p']:.3f}) "
                  f"W1 {x['by_W']['W1']['delta_pts']:+.2f} W2+ {x['by_W']['W2+']['delta_pts']:+.2f}\n       controls: {ctrl}\n       shuffled-fit cfg {c['shuffled_fit_true_label_selection']['cfg']}  train-fit cfg {c['fit_on_TRAIN_select_on_VAL']['cfg']}")
        P = d["pooled"][name]
        print(f"   POOLED mean {P['mean_delta_pts']:+.2f} (sd {P['sd_delta_pts']}) acc {100*P['pooled_acc_base']:.2f}->{100*P['pooled_acc_new']:.2f} McN {P['pooled_mcnemar']} | W1(n={P['W1']['n']}) {P['W1']['delta_pts']:+.2f} p={P['W1']['mcnemar']['p']:.3f} | W2+(n={P['W2+']['n']}) {P['W2+']['delta_pts']:+.2f} p={P['W2+']['mcnemar']['p']:.3f} | diff perm p={P['W2+_minus_W1_perm_p']:.3f}")
        if len(d["folds"]) > 1:
            for k in ("random_readout_same_norm", "random_direction_same_perclip_norm", "shuffled_labels_same_cfg", "shuffled_fit_true_label_selection", "fit_on_TRAIN_select_on_VAL"):
                v = [r[name]["controls"].get(k, {}) for r in d["folds"].values()]
                v = [x.get("mean_delta_pts", x.get("delta_pts", 0.0)) for x in v]  # missing (s=0 selected) -> 0 by construction
                print(f"     control {k:36s} per-fold {np.round(v, 2)} mean {np.mean(v):+.2f}")
p = E + "gd_continuation.json"
if os.path.exists(p):
    d = json.load(open(p)); print("\n=== GD continuation (Kucukoglu) ===")
    for name in ("audio", "both"):
        rows = []
        for f, r in d.items():
            z, c = r[name]["zero"], r[name]["closed_form"]
            rows.append([100 * z["test_step0"], 100 * z["ES_test"], 100 * c["test_step0"], 100 * c["ES_test"], 100 * c["final_test_at_ES_lr"], 100 * z["final_test_at_ES_lr"], 100 * c["min_test_along_ES_lr_curve"]])
            print(f" {name} f{f}: base {rows[-1][0]:.2f} | zero-init+GD(ES) {rows[-1][1]:.2f} (step {z['ES_step']}, lr {z['ES_lr']}) | CF step0 {rows[-1][2]:.2f} CF+GD(ES) {rows[-1][3]:.2f} (step {c['ES_step']}, lr {c['ES_lr']}) CF final {rows[-1][4]:.2f} min {rows[-1][6]:.2f} | zero final {rows[-1][5]:.2f}")
        R = np.array(rows); print(f" {name} MEAN Δ vs base: zero+GD(ES) {np.mean(R[:,1]-R[:,0]):+.2f} | CF step0 {np.mean(R[:,2]-R[:,0]):+.2f} | CF+GD(ES) {np.mean(R[:,3]-R[:,0]):+.2f} | CF final {np.mean(R[:,4]-R[:,0]):+.2f} | zero final {np.mean(R[:,5]-R[:,0]):+.2f}")
p = E + "tokens_subset_results.json"
if os.path.exists(p):
    d = json.load(open(p)); print("\n=== real-token subset ===", "base test acc", d["base_test_acc"], d["base_by_W"])
    for k, v in d["zero_init"].items(): print(" zero-init", k, v)
    print(" grad flow", json.dumps(d.get("grad_flow_step0")))
    for k, r in d["closed_form_readout"].items():
        print(f" {k:42s} cfg={r['cfg']} cvVal {100*r['cv_val_base']:.1f}->{100*r['cv_val_best']:.1f} TEST {r['test_delta_pts']:+.1f} (b={r['mcnemar']['gain_b']} c={r['mcnemar']['loss_c']} p={r['mcnemar']['p']:.2f}) "
              f"W1 {r['W1_delta_pts']:+.1f} (p={r['W1_mcnemar']['p']:.2f}) W2+ {r['W2+_delta_pts']:+.1f} (p={r['W2+_mcnemar']['p']:.2f}) rand {r.get('random_readout_same_norm_delta_pts')} shuf {r.get('shuffled_labels_same_cfg_delta_pts')}")
