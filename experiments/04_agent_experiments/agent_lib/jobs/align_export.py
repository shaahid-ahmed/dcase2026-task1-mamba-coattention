# Alignment check + feature export for the language side-path experiments (run on Torch from exp789/, needs lib7.py).
# For baseline seeds (fold 0): head inputs (1024 = audio 512 joint-space + metadata-text 512), logits, labels for val/test;
# class text embeddings from the SAME fine-tuned text tower for two prompt sets; zero-shot metrics; same for pretrained CLAP.
import csv, json, glob, sys, numpy as np, torch
from lib7 import *
DESC = "/scratch/<netid>/bst-replication/external/cpjku/data/BSD10k/metadata/BST_description.csv"
rows = {r["class_key"]: r for r in csv.DictReader(open(DESC))}
def prompts(names, kind):
    out = []
    for c in names:
        r = rows[c]
        if kind == "desc": out.append(f"{r['top_level']}, {r['second_level']}: {r['description']} Examples: {r['examples']}".strip())
        else: out.append(f"the sound of {r['second_level'].lower()} ({r['top_level'].lower()})")
    return out
@torch.inference_mode()
def feats(model, batches):
    F, L = [], []
    for w, pm, md in batches:
        with torch.autocast("cuda", dtype=torch.float16):
            seq, m = model.embedding_model(w.to(DEV), pm.to(DEV), metadata=md)
            f = T.masked_mean_embedding_sequence(seq, embedding_padding_mask=m)
            lg = model.fusion_head(f)
        F.append(f.float().cpu()); L.append(lg.float().cpu())
    return torch.cat(F).numpy(), torch.cat(L).numpy()
def zs(F, Tc, recs, specs, half):
    a = F[:, :512] if half == "audio" else F[:, 512:]
    a = a / np.linalg.norm(a, axis=1, keepdims=True); t = Tc / np.linalg.norm(Tc, axis=1, keepdims=True)
    return metrics(a @ t.T * 100, recs, specs)
out = {}; save = {}
for seed in (865021, 865022, 865023, "pretrained"):
    run = find_run("lclap", 865021 if seed == "pretrained" else seed)
    model, cfg, va, te, specs, sr = build(run)
    if seed == "pretrained":   # embedding model rebuilt from the original CLAP checkpoint, no fine-tuned weights
        from types import SimpleNamespace
        args = SimpleNamespace(embedding_model="lclap", checkpoint_dir=cfg["checkpoint_dir"], trust_checkpoint=True, use_llm_prior_embedding_fusion=False)
        model.embedding_model = T.build_embedding_model(args, sample_rate=sr).to(DEV).eval()
    names = [s.class_name for s in specs]
    if seed == 865021:
        vb, _ = cache_batches(va, sr); tb, _ = cache_batches(te, sr)
    Fv, Lv = feats(model, vb); Ft, Lt = feats(model, tb)
    r = {"head_val": metrics(Lv, va, specs), "head_test": metrics(Lt, te, specs)}
    for kind in ("desc", "name"):
        with torch.inference_mode():
            Tc = model.embedding_model._text_embeddings_without_l2(prompts(names, kind), device=DEV).float().cpu().numpy()
        save[f"text_{kind}_{seed}"] = Tc
        for half in ("audio", "metatext"):
            r[f"zs_{kind}_{half}_val"] = zs(Fv, Tc, va, specs, half); r[f"zs_{kind}_{half}_test"] = zs(Ft, Tc, te, specs, half)
    out[str(seed)] = r; print(seed, json.dumps(r), flush=True)
    if seed != "pretrained":
        save[f"F_val_{seed}"] = Fv.astype(np.float16); save[f"F_test_{seed}"] = Ft.astype(np.float16)
        save[f"L_val_{seed}"] = Lv; save[f"L_test_{seed}"] = Lt
        for k, v in model.fusion_head.state_dict().items(): save[f"head_{seed}_{k}"] = v.cpu().numpy()
    if seed == 865021:   # fine-tuned text tower, for agents to embed their own class texts on CPU
        tsd = {k: v for k, v in model.embedding_model.clap_module.model.state_dict().items() if k.startswith(("text_branch", "text_transform", "text_projection"))}
        torch.save(tsd, "text_tower_lclap_f0_s865021.pt")
names = [s.class_name for s in specs]
save["val_ids"] = np.array([T.resolve_record_file_id(r) for r in va]); save["test_ids"] = np.array([T.resolve_record_file_id(r) for r in te])
save["y_val"] = np.array([names.index(r["class"]) for r in va]); save["y_test"] = np.array([names.index(r["class"]) for r in te]); save["class_names"] = np.array(names)
np.savez_compressed("align_features_f0.npz", **save); json.dump(out, open("align_results.json", "w"), indent=1); print("done")
