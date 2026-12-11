"""Embed class texts with the FINE-TUNED CLAP text tower (fold 0, seed 865021 baseline), on CPU.
class_texts: list of 23 entries, in the class order of features_val.npz["class_names"]; each entry a string or a list of strings.
A class vector is the mean of its sentences' (unnormalised) embeddings. Returns float32 array (23, 512)."""
import os, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
_M = None
def _model():
    global _M
    if _M is None:
        import laion_clap
        m = laion_clap.CLAP_Module(enable_fusion=False)
        sd = torch.load(os.path.join(HERE, "text_tower_lclap_f0_s865021.pt"), map_location="cpu")
        own = m.model.state_dict(); assert set(sd) <= set(own), "text tower keys do not match"
        missing = [k for k in own if k.startswith(("text_branch", "text_transform", "text_projection")) and k not in sd]
        assert not missing, f"{len(missing)} text-tower tensors missing"
        m.model.load_state_dict(sd, strict=False); m.model.eval(); _M = m
    return _M
@torch.inference_mode()
def embed(class_texts):
    m = _model(); vecs = []
    for entry in class_texts:
        sents = [entry] if isinstance(entry, str) else list(entry)
        e = m.model.encode_text(m.tokenizer(sents), device="cpu").float().numpy()
        vecs.append(e.mean(0))
    return np.stack(vecs).astype(np.float32)
