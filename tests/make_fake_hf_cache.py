"""Offline stand-ins for the Hugging Face files laion_clap fetches (tokenizers + roberta-base).
Random weights, tiny byte-level vocab: for testing code paths only, never for real results."""
import json, os, sys
from pathlib import Path
from transformers import RobertaConfig, RobertaModel

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))

cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
COMMIT = "0" * 40

def snapshot(repo):
    d = cache / f"models--{repo.replace('/', '--')}"
    (d / "refs").mkdir(parents=True, exist_ok=True)
    (d / "refs" / "main").write_text(COMMIT)
    s = d / "snapshots" / COMMIT
    s.mkdir(parents=True, exist_ok=True)
    return s

def bpe_files(s, specials):
    vocab = {t: i for i, t in enumerate(specials)}
    for ch in bytes_to_unicode().values():
        vocab.setdefault(ch, len(vocab))
    (s / "vocab.json").write_text(json.dumps(vocab))
    (s / "merges.txt").write_text("#version: 0.2\n")

for repo in ("roberta-base", "facebook/bart-base"):
    s = snapshot(repo)
    bpe_files(s, ["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    (s / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 512}))
s = snapshot("bert-base-uncased")
(s / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [chr(c) for c in range(97, 123)]) + "\n")
(s / "tokenizer_config.json").write_text(json.dumps({"do_lower_case": True, "model_max_length": 512}))
(s / "config.json").write_text(json.dumps({"model_type": "bert"}))

s = snapshot("roberta-base")
LAYERS = int(os.environ.get("FAKE_ROBERTA_LAYERS", "12"))   # fewer layers: same code paths, less RAM
cfg = RobertaConfig(vocab_size=50265, hidden_size=768, num_hidden_layers=LAYERS, num_attention_heads=12,
                    intermediate_size=3072, max_position_embeddings=514, type_vocab_size=1,
                    pad_token_id=1, bos_token_id=0, eos_token_id=2)
RobertaModel(cfg).save_pretrained(s)
for repo in ("facebook/bart-base",):
    (snapshot(repo) / "config.json").write_text(json.dumps({"model_type": "bart"}))
print("fake HF cache at", cache)

# A random-weight 630k-audioset-fusion-best.pt in the Hugging Face cache, for Kucukoglu's
# fine-tune script, which calls hf_hub_download("lukewys/laion_clap", ...).
os.environ["HF_HUB_OFFLINE"] = "1"
import torch  # noqa: E402
import laion_clap  # noqa: E402
s = snapshot("lukewys/laion_clap")
if True:
    m = laion_clap.CLAP_Module(enable_fusion=True, amodel="HTSAT-tiny")
    sd = dict(m.model.state_dict())
    sd["text_branch.embeddings.position_ids"] = torch.arange(514)[None]
    torch.save({"state_dict": sd}, s / "630k-audioset-fusion-best.pt")
print("fake laion_clap fusion checkpoint in cache")
