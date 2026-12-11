# Reads WAV headers only (no decode) to get per-clip duration and HTS-AT window count W=ceil(dur/10s).
import sys, numpy as np, soundfile as sf, time
sys.path.insert(0, "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/exp")
from common import data, B
ids, A, T, y = data()
t0 = time.time(); dur = np.zeros(len(ids)); sr = np.zeros(len(ids), int); ch = np.zeros(len(ids), int)
for k, i in enumerate(ids):
    inf = sf.info(f"{B}/BSD10k-v1.2/audio/{i}.wav"); dur[k] = inf.frames / inf.samplerate; sr[k] = inf.samplerate; ch[k] = inf.channels
# CP-JKU resamples to 48 kHz then splits into 480000-sample windows: W = ceil(n48k / 480000)
n48 = np.ceil(dur * 48000).astype(int); W = np.maximum(1, -(-n48 // 480000))
np.savez("durations.npz", ids=ids, dur=dur, sr=sr, ch=ch, W=W)
print(f"{time.time()-t0:.1f}s; W counts:", {int(w): int((W == w).sum()) for w in np.unique(W)})
print("dur quantiles", np.quantile(dur, [0, .1, .25, .5, .75, .9, .99, 1]).round(2))
print("sr", {int(s): int((sr == s).sum()) for s in np.unique(sr)}, "ch", {int(c): int((ch == c).sum()) for c in np.unique(ch)})
print("W>3 (exceeds 96-token budget):", int((W > 3).sum()))
