# Timing + provenance pilot: run the project's audio_tokens.py path on real HTS-AT output for a few clips.
import sys, time, numpy as np, torch
sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp5")
sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp")
from clapaudio import build, load_wave48, int16_quantize, MODS
sys.path.insert(0, MODS)
import audio_tokens as AT
sys.path.insert(0, "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/cpjku/src")
from dcase2026_task1.models.audio_wrappers import split_waveforms_into_segments, mean_segment_outputs
from common import data
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
ids, A, T, y = data(); D = np.load("durations.npz"); W = D["W"]
t0 = time.time(); m, shim = build(); print(f"build {time.time()-t0:.1f}s")
rng = np.random.default_rng(0)
pick = np.concatenate([rng.choice(np.where(W == w)[0], 2, replace=False) for w in (1, 2, 3)])
for k in pick:
    sid = ids[k]; t0 = time.time()
    wav = load_wave48(sid)[None]
    seg, _, bidx = split_waveforms_into_segments(wav, None, max_segment_samples=480000)
    seg = int16_quantize(seg)
    t1 = time.time()
    with torch.no_grad():
        # (1) project code path, unchanged
        fg = AT.extract_fine_grained_audio_tokens(shim, seg, model_device=torch.device("cpu"))
        tok, L = AT.group_segment_sequences_by_clip(fg, bidx, batch_size=1, max_steps=96)
        # (2) pooled path, as LAIONCLAPBaseEncoder does it (second forward only for the check)
        from laion_clap.training.data import get_audio_features
        feats = [get_audio_features({}, s, 480000, data_truncating="rand_trunc", data_filling="repeatpad", audio_cfg=shim.model_cfg["audio_cfg"]) for s in seg]
        inp = {kk: torch.cat([d[kk].unsqueeze(0) for d in feats]) for kk in feats[0]}
        out = m.encode_audio(inp, device="cpu")
        raw_fg = out["fine_grained_embedding"]; emb768 = out["embedding"]
        proj = m.audio_projection(emb768); pooled = mean_segment_outputs(proj, bidx, 1)[0]
    t2 = time.time()
    # mean of the 32 kept tokens per window == HTS-AT 'embedding'?
    tokmean = fg.mean(1)
    cos = float(torch.nn.functional.cosine_similarity(pooled[None], torch.tensor(A[k])[None]))
    print(f"sid={sid} W={W[k]} raw_fg={tuple(raw_fg.shape)} kept={tuple(fg.shape)} grouped={tuple(tok.shape)} L={int(L)} "
          f"| max|tokmean-emb768|={float((tokmean-emb768).abs().max()):.2e} | cos(pooled lclap, cached A)={cos:.5f} "
          f"| load {t1-t0:.2f}s fwd(x2) {t2-t1:.2f}s")
