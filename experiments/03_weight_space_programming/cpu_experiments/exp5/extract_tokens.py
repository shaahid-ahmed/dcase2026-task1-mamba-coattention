"""(b) Extract HTS-AT pre-pool tokens for <=400 clips with the project's own audio_tokens.py code path.
Encoder = CP-JKU B0 (no-LLM-prior) fine-tuned LAION-CLAP, seed 865021, fold 0 (run 05f1b7b3), i.e. the
encoder whose pooled output the CP-JKU fusion head was trained on. Clips: CP-JKU fold-0 VAL (200) and TEST (200),
each 100 single-window (W=1) + 50 W=2 + 50 W=3, random (seed 0).
Checks: (i) pooled reconstruction == stored capture z[:, :512]; (ii) head(z) == stored logits."""
import sys, time, numpy as np, torch
EXP5 = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp5"
sys.path.insert(0, EXP5)
from clapaudio import AudioCLAP, load_wave48, int16_quantize, MODS, CFG
import types
sys.path.insert(0, MODS); import audio_tokens as AT
sys.path.insert(0, "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/cpjku/src")
from dcase2026_task1.models.audio_wrappers import split_waveforms_into_segments, mean_segment_outputs
torch.set_num_threads(8)
R = "/Users/shaah/bst-kaggle/k2-output/bst/results/"
RUN = R + "cpjku_runs/20261122_191153_BSD10k_lclap_05f1b7b3/checkpoints/epochepoch=08-stepstep=003510.ckpt"
CAP = R + "cpjku_capture/s1_lclap_nollm_865021/features_bsd10k_logits.npz"
AUD = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/mechlab/workstreams/orchestrator/assets_audit_20261123T0113Z/"

sd = torch.load(RUN, map_location="cpu", weights_only=True)["state_dict"]
pre = "embedding_model.clap_module.model."
m = AudioCLAP()
msd = {k[len(pre):].replace("spectrogram_extractor.module.", "spectrogram_extractor.").replace("logmel_extractor.module.", "logmel_extractor."): v
       for k, v in sd.items() if k.startswith(pre + "audio_branch.") or k.startswith(pre + "audio_projection.")}  # CP-JKU wraps the (fixed) STFT/mel modules
miss, unexp = m.load_state_dict(msd, strict=False); miss = [k for k in miss if "num_batches_tracked" not in k]
assert not miss and not unexp, (miss[:3], unexp[:3]); m.eval()
shim = types.SimpleNamespace(model=m, enable_fusion=False, model_cfg={"audio_cfg": CFG["audio_cfg"]})
head = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.GELU(), torch.nn.Dropout(0.0), torch.nn.Linear(1024, 23))
head.load_state_dict({k[len("fusion_head."):]: v for k, v in sd.items() if k.startswith("fusion_head.")}); head.eval()

c = np.load(CAP); fid = c["file_ids"].astype(int); z = c["z"]; lg = c["logits"]; names = list(c["label_names"])
lab = np.array([names.index(l) for l in c["labels"]]); pos = {v: i for i, v in enumerate(fid)}
with torch.no_grad(): lg2 = head(torch.tensor(z)).numpy()
print("head(z) vs stored logits max|diff| %.2e ; argmax agree %.5f" % (np.abs(lg2 - lg).max(), (lg2.argmax(1) == lg.argmax(1)).mean()))
D = np.load(EXP5 + "/durations.npz"); Wof = dict(zip(D["ids"].astype(int), D["W"]))
split = {}
for s in ("train", "val", "test"):
    for l in open(AUD + f"cpjku_{s}_ids.txt"): split[int(l)] = s
for s in ("val", "test"):
    ii = np.array([pos[i] for i in fid if split.get(i) == s])
    print(f"capture {s} acc = {(lg[ii].argmax(1) == lab[ii]).mean():.4f} (n={len(ii)})")
rng = np.random.default_rng(0); sel = []
for s in ("val", "test"):
    cand = np.array(sorted(i for i in fid if split.get(i) == s))
    for w, n in ((1, 100), (2, 50), (3, 50)):
        sel += [(int(i), s) for i in rng.choice(cand[[Wof[i] == w for i in cand]], n, replace=False)]
N = len(sel); TOK = np.zeros((N, 96, 768), np.float32); LEN = np.zeros(N, int); POOL = np.zeros((N, 512), np.float32)
WIN = np.zeros((N, 3, 512), np.float32); t0 = time.time(); nwin = 0
for k, (sid, s) in enumerate(sel):
    wav = load_wave48(sid)[None]
    seg, _, bidx = split_waveforms_into_segments(wav, None, max_segment_samples=480000); seg = int16_quantize(seg)
    with torch.no_grad():
        fg = AT.extract_fine_grained_audio_tokens(shim, seg, model_device=torch.device("cpu"))   # (W,32,768)
        tok, L = AT.group_segment_sequences_by_clip(fg, bidx, batch_size=1, max_steps=96)
        proj = m.audio_projection(fg.mean(1))      # == audio_projection(HTS-AT 'embedding') per window (checked in pilot)
        pooled = mean_segment_outputs(proj, bidx, 1)[0]
    TOK[k] = tok[0].numpy(); LEN[k] = int(L[0]); POOL[k] = pooled.numpy(); WIN[k, :len(proj)] = proj.numpy(); nwin += len(proj)
el = time.time() - t0
zi = np.array([pos[s] for s, _ in sel]); za = z[zi, :512]
cos = (POOL * za).sum(1) / np.linalg.norm(POOL, axis=1) / np.linalg.norm(za, axis=1)
print(f"extracted {N} clips / {nwin} windows in {el:.1f}s ({el/nwin*1000:.0f} ms/window); L counts", np.unique(LEN, return_counts=True))
print("pooled-from-tokens vs capture z_audio: cos min %.6f median %.6f ; rel err median %.2e" % (cos.min(), np.median(cos), np.median(np.linalg.norm(POOL - za, axis=1) / np.linalg.norm(za, axis=1))))
np.savez_compressed(EXP5 + "/tokens/cpjku_f0_subset.npz", sid=np.array([s for s, _ in sel]), split=np.array([s for _, s in sel]),
    W=np.array([Wof[s] for s, _ in sel]), tok=TOK.astype(np.float16), tok32=TOK, L=LEN, pooled=POOL, win=WIN,
    z=z[zi], y=lab[zi], logits=lg[zi])
torch.save(head.state_dict(), EXP5 + "/tokens/cpjku_nollm_head.pt")
