"""Audio-only LAION-CLAP (HTSAT-tiny) built from laion_clap source + lclap.pt, no text branch,
no network (CLAP_Module() would fetch roberta-base). Mirrors CP-JKU's lclap preprocessing:
soundfile -> channel mean -> torchaudio resample to 48k -> split into 480000-sample zero-padded
windows -> int16 quantize -> get_audio_features(rand_trunc, repeatpad) -> encode_audio.
Exposes a shim `clap_module` (with .model.encode_audio, .enable_fusion, .model_cfg) so the
project's own modifications/audio_tokens.py runs unchanged on it."""
import os, sys, json, types
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import numpy as np, torch, soundfile as sf, torchaudio.functional as AF
MODS = "/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/modifications"
CKPT = "/Users/shaah/bst-kaggle/upload/bst-data/checkpoints/lclap.pt"
AUDIO = "/Users/shaah/bst-kaggle/upload/bst-data/BSD10k-v1.2/audio"
from laion_clap.clap_module.htsat import create_htsat_model
from laion_clap.clap_module.model import CLAPAudioCfp
import laion_clap
CFG = json.load(open(os.path.join(os.path.dirname(laion_clap.__file__), "clap_module/model_configs/HTSAT-tiny.json")))

class AudioCLAP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_branch = create_htsat_model(CLAPAudioCfp(**CFG["audio_cfg"]), False, "None")
        self.audio_projection = torch.nn.Sequential(torch.nn.Linear(768, 512), torch.nn.ReLU(), torch.nn.Linear(512, 512))
    def encode_audio(self, audio, device):
        return self.audio_branch(audio, mixup_lambda=None, device=device)

def build():
    safe = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("int64"))]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ck["state_dict"].items()}
    sd = {k: v for k, v in sd.items() if k.startswith("audio_branch.") or k.startswith("audio_projection.")}
    m = AudioCLAP(); missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if "num_batches_tracked" not in k]
    assert not unexpected and not missing, (missing[:5], unexpected[:5])
    m.eval()
    shim = types.SimpleNamespace(model=m, enable_fusion=False, model_cfg={"audio_cfg": CFG["audio_cfg"]})
    return m, shim

def load_wave48(sid):
    w, sr = sf.read(f"{AUDIO}/{sid}.wav", always_2d=False, dtype="float32")
    w = np.asarray(w, np.float32); w = w if w.ndim == 1 else w.mean(axis=1)
    if sr != 48000:
        w = AF.resample(torch.as_tensor(w)[None], sr, 48000)[0].numpy()
    return torch.as_tensor(w, dtype=torch.float32)

def int16_quantize(x):
    return x.clamp(-1, 1).mul(32767.0).to(torch.int16).to(torch.float32).div(32767.0)
