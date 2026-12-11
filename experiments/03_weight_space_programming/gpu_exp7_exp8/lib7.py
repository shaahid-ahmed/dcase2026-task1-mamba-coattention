import sys, json, glob, os, time, numpy as np, torch
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0, "/scratch/<netid>/bst-replication/external/cpjku/src")
from dcase2026_task1.experiments import training as T
from dcase2026_task1.data.splits import get_experiment_records
RUNS = "/scratch/<netid>/bst-replication/results/cpjku_runs"
DEV = torch.device("cuda")

def find_run(arm, seed, hlr="1e-4"):
    """hi-lr batch = timestamp >= 20261207_170000; seed read from config."""
    out = []
    for d in sorted(glob.glob(f"{RUNS}/2026120*_BSD10k_{arm}_*")):
        if os.path.basename(d)[:15] < "20261207_170000": continue
        c = json.load(open(d + "/config.json"))
        if c["embedding_model"] == arm and c["training"]["seed"] == seed: out.append(d)
    assert len(out) == 1, (arm, seed, out)
    return out[0]

class Wrapper(torch.nn.Module):
    def __init__(self, embedding_model, head, dropout):
        super().__init__(); self.embedding_model = embedding_model; self.dropout = torch.nn.Dropout(dropout); self.fusion_head = head
    def forward(self, waveforms, padding_mask, metadata=None):
        seq, m = self.embedding_model(waveforms, padding_mask, metadata=metadata)
        f = T.masked_mean_embedding_sequence(seq, embedding_padding_mask=m)
        return self.fusion_head(self.dropout(f))

def records(cfg):
    roots = {k: Path(v) for k, v in cfg["dataset_roots"].items()}
    s = cfg["split"]
    tr, va, te = get_experiment_records(bsd10k_root=roots["BSD10k"], bsd35k_root=roots["BSD35k-CS"], include_bsd35k_cs=False,
        only_bsd35k_cs=False, fold=s["fold"], n_splits=s["n_splits"], validation_size=s["validation_size"])
    specs = T.build_label_specs(tr + va + te)
    return va, te, specs

def build(run, arm=None):
    cfg = json.load(open(run + "/config.json")); t = cfg["training"]
    arm = arm or cfg["embedding_model"]
    va, te, specs = records(cfg)
    id2label = T.build_id2label(specs)
    args = SimpleNamespace(embedding_model=arm, checkpoint_dir=cfg["checkpoint_dir"], trust_checkpoint=True, use_llm_prior_embedding_fusion=False)
    sr = T.resolve_embedding_sample_rate(arm)
    emb = T.build_embedding_model(args, sample_rate=sr, id2label=id2label)
    head = T.build_prediction_head(emb.output_dim, len(specs), t["head_dropout"], hidden_layers=t["head_hidden_layers"], hidden_dim=t["head_hidden_dim"])
    m = Wrapper(emb, head, t["head_dropout"])
    ck = torch.load(glob.glob(run + "/checkpoints/*.ckpt")[0], map_location="cpu", weights_only=False)["state_dict"]
    sd = {k: v for k, v in ck.items() if k.startswith("embedding_model.") or k.startswith("fusion_head.")}
    missing = m.load_state_dict(sd, strict=True)
    return m.to(DEV).eval(), cfg, va, te, specs, sr

def cache_batches(recs, sr, bs=24, nw=8):
    ds = T.WaveformInferenceDataset(records=recs, target_sample_rate=sr)
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, collate_fn=T.collate_inference_waveforms)
    out = []; ids = []
    for b in dl:
        out.append((b["waveforms"], b["padding_mask"], b["metadata"])); ids += list(b["file_ids"])
    return out, ids

@torch.inference_mode()
def logits_of(model, batches):
    res = []
    for w, pm, md in batches:
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(w.to(DEV, non_blocking=True), pm.to(DEV, non_blocking=True), metadata=md)
        res.append(lg.float().cpu())
    return torch.cat(res).numpy()

def hf(yt, yp, names):
    pm = lambda a, b: 1.0 if a == b else (0.375 if a.split("-")[0] == b.split("-")[0] else 0.0)
    f = []
    for c in names:
        pr = [pm(t, p) for t, p in zip(yt, yp) if p == c]; rc = [pm(t, p) for t, p in zip(yt, yp) if t == c]
        P = np.mean(pr) if pr else 0.0; R = np.mean(rc) if rc else 0.0; f.append(0 if P + R == 0 else 2 * P * R / (P + R))
    return 100 * float(np.mean(f))

def metrics(lg, recs, specs):
    names = [s.class_name for s in specs]
    y = np.array([names.index(r["class"]) for r in recs]); p = lg.argmax(1)
    lp = lg - lg.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    return dict(acc=100 * float((p == y).mean()), nll=float(-lp[np.arange(len(y)), y].mean()),
                hf=hf([names[i] for i in y], [names[i] for i in p], names))

class HeadAblator:
    """Zero the output of chosen attention heads in every HTS-AT WindowAttention (mask on the input of its output projection)."""
    def __init__(self, model):
        self.mods = [(n, m) for n, m in model.embedding_model.named_modules() if type(m).__name__ == "WindowAttention"]
        self.masks = []
        for i, (n, m) in enumerate(self.mods):
            mask = torch.ones(m.dim, device=DEV); self.masks.append(mask)
            m.proj.register_forward_pre_hook(lambda mod, inp, mask=mask: (inp[0] * mask.to(inp[0].dtype),) + tuple(inp[1:]))
        self.heads = [(i, h) for i, (n, m) in enumerate(self.mods) for h in range(m.num_heads)]
    def reset(self):
        for mk in self.masks: mk.fill_(1.0)
    def ablate(self, heads):
        self.reset()
        for (i, h) in heads:
            m = self.mods[i][1]; hd = m.dim // m.num_heads; self.masks[i][h * hd:(h + 1) * hd] = 0.0
