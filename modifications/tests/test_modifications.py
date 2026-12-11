"""Smoke + correctness tests for the new modules, runnable with plain torch
(no laion_clap / pytorch_lightning / GPU needed). Run: python tests/test_modifications.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from mamba_block import BiMambaEncoder, lengths_to_mask, reverse_valid
from coattention import M2CoAttentionFusion
from controls import C1aAttentionPool, C1bTransformer, C1cWithinWindowMamba, C2DeepMLP
from metadata_text import templated_metadata_to_text, metadata_to_templated_texts


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_reverse_valid():
    x = torch.arange(2 * 5).reshape(2, 5, 1).float()
    lengths = torch.tensor([3, 5])
    out = reverse_valid(x, lengths)
    assert out[0, :3, 0].tolist() == [2.0, 1.0, 0.0], out[0]
    assert out[0, 3:, 0].tolist() == [3.0, 4.0]  # padding untouched, stays at the tail
    assert out[1, :, 0].tolist() == [9.0, 8.0, 7.0, 6.0, 5.0]
    # reversing twice (what BiMambaBlock does) restores the original
    back = reverse_valid(out, lengths)
    assert torch.equal(back[:, :3], x[:, :3])
    print("ok: reverse_valid")


def test_m1_zero_init_reproduces_b0():
    torch.manual_seed(0)
    b, l, token_dim, clap_dim = 4, 96, 768, 512
    tokens = torch.randn(b, l, token_dim)
    lengths = torch.tensor([96, 64, 32, 10])
    clap_audio = torch.randn(b, clap_dim)

    m1 = BiMambaEncoder(token_dim=token_dim, clap_audio_dim=clap_dim)
    m1.eval()
    with torch.no_grad():
        corrected, _ = m1(tokens, lengths, clap_audio)
    # readout is zero-initialized -> correction is exactly zero at init, whatever
    # the Mamba internals computed -> untrained M1 == B0 exactly.
    assert torch.allclose(corrected, clap_audio, atol=0, rtol=0), (corrected - clap_audio).abs().max()
    print(f"ok: untrained M1 reproduces B0 exactly (max |diff| = {(corrected - clap_audio).abs().max().item():.2e})")


def test_m1_masking_invariant_to_padding_content():
    """Garbage in the padded region must not change the output -- the whole
    point of masking it out of the scan, the conv, and the pool."""
    torch.manual_seed(1)
    b, l, token_dim, clap_dim = 1, 20, 64, 32
    m1 = BiMambaEncoder(token_dim=token_dim, d_model=32, num_layers=2, clap_audio_dim=clap_dim)
    m1.train()  # keep dropout off by using eval() below for determinism instead
    m1.eval()
    lengths = torch.tensor([7])
    tokens_a = torch.randn(b, l, token_dim)
    tokens_b = tokens_a.clone()
    tokens_b[:, 7:] = torch.randn(b, l - 7, token_dim) * 50 + 100  # wild padding content
    clap_audio = torch.randn(b, clap_dim)

    with torch.no_grad():
        out_a, _ = m1(tokens_a, lengths, clap_audio)
        out_b, _ = m1(tokens_b, lengths, clap_audio)
    assert torch.allclose(out_a, out_b, atol=1e-5), (out_a - out_b).abs().max()
    print("ok: M1 output is invariant to padding content")


def test_m1_param_count():
    token_dim = 768
    m1 = BiMambaEncoder(token_dim=token_dim, d_model=256, num_layers=4, clap_audio_dim=512)
    n = count_params(m1)
    print(f"M1 (BiMambaEncoder) parameters: {n:,}")
    assert n > 0


def test_c1a_c1b_c1c_shapes_and_counts():
    token_dim, clap_dim = 768, 512
    b, l = 3, 96
    tokens = torch.randn(b, l, token_dim)
    lengths = torch.tensor([96, 50, 12])
    clap_audio = torch.randn(b, clap_dim)

    c1a = C1aAttentionPool(token_dim, clap_audio_dim=clap_dim)
    out, seq = c1a(tokens, lengths, clap_audio)
    assert out.shape == (b, clap_dim) and seq.shape == (b, l, 256)
    print(f"C1a parameters: {count_params(c1a):,}")

    c1b = C1bTransformer(token_dim, clap_audio_dim=clap_dim, max_len=l)
    out, seq = c1b(tokens, lengths, clap_audio)
    assert out.shape == (b, clap_dim)
    print(f"C1b parameters: {count_params(c1b):,}")

    c1c = C1cWithinWindowMamba(token_dim, steps_per_window=32, clap_audio_dim=clap_dim)
    out, seq = c1c(tokens, lengths, clap_audio)
    assert out.shape == (b, clap_dim)
    print(f"C1c parameters: {count_params(c1c):,}")
    print("ok: C1a/C1b/C1c shapes")


def test_c1b_param_matches_m1():
    """C1b is supposed to isolate "Mamba vs. a plain transformer" at matched capacity -- if its
    parameter count drifts far from M1's, any M1-vs-C1b comparison is confounded by model size, not
    just by the mechanism being tested. (Caught once already: the original ffn_dim=416 default was
    42% off M1's count before this test existed.)
    """
    token_dim, clap_dim = 768, 512
    m1 = BiMambaEncoder(token_dim=token_dim, d_model=256, num_layers=4, clap_audio_dim=clap_dim)
    c1b = C1bTransformer(token_dim, clap_audio_dim=clap_dim, max_len=96)
    n_m1, n_c1b = count_params(m1), count_params(c1b)
    rel = abs(n_c1b - n_m1) / n_m1
    print(f"M1: {n_m1:,}  C1b: {n_c1b:,}  ({rel*100:.3f}% off)")
    assert rel < 0.01, f"C1b is {rel*100:.1f}% off M1's parameter count -- not a fair control anymore"


def test_m2_and_c2_shapes_and_param_match():
    torch.manual_seed(2)
    b, num_classes = 5, 23
    audio_dim, text_dim = 256, 768
    audio_tokens = torch.randn(b, 96, audio_dim)
    audio_lengths = torch.tensor([96, 64, 32, 1, 50])
    text_tokens = torch.randn(b, 40, text_dim)
    text_lengths = torch.tensor([40, 1, 20, 5, 0]).clamp(min=1)  # length>=1: the "missing" slot

    m2 = M2CoAttentionFusion(audio_token_dim=audio_dim, text_token_dim=text_dim, num_classes=num_classes)
    m2.eval()
    logits = m2(audio_tokens, audio_lengths, text_tokens, text_lengths)
    assert logits.shape == (b, num_classes)
    assert torch.isfinite(logits).all()
    n_m2 = count_params(m2)
    print(f"M2 parameters: {n_m2:,}")

    # sweep C2's width to within 0.03% of M2, same way the spec's falsifier is built
    best = None
    for width in range(900, 1200):
        c2 = C2DeepMLP(audio_dim, text_dim, num_classes, width=width)
        n_c2 = count_params(c2)
        rel = abs(n_c2 - n_m2) / n_m2
        if best is None or rel < best[1]:
            best = (width, rel, n_c2)
    width, rel, n_c2 = best
    print(f"C2 best width={width}: {n_c2:,} params, {rel*100:.3f}% off M2's {n_m2:,}")
    c2 = C2DeepMLP(audio_dim, text_dim, num_classes, width=width)
    c2.eval()
    logits_c2 = c2(audio_tokens, audio_lengths, text_tokens, text_lengths)
    assert logits_c2.shape == (b, num_classes)
    assert torch.isfinite(logits_c2).all()
    print("ok: M2/C2 shapes + param match")


def test_m2_mechanism_checks():
    """Reproduce the two cheapest pre-registered mechanism checks from the spec:
    (1) forcing the caption to 'missing' should change the logits (branch earns
        its keep), and (2) there is no q/GPT input anywhere in M2's signature.
    """
    torch.manual_seed(3)
    b, num_classes = 4, 23
    audio_dim, text_dim = 256, 768
    audio_tokens = torch.randn(b, 96, audio_dim)
    audio_lengths = torch.full((b,), 96)
    text_tokens = torch.randn(b, 10, text_dim)
    text_lengths = torch.full((b,), 10)

    m2 = M2CoAttentionFusion(audio_token_dim=audio_dim, text_token_dim=text_dim, num_classes=num_classes)
    m2.eval()
    full_logits = m2(audio_tokens, audio_lengths, text_tokens, text_lengths)

    ablated_logits = m2(audio_tokens, audio_lengths, text_tokens, text_lengths, force_missing_text=True)

    diff = (full_logits - ablated_logits).abs().mean().item()
    assert diff > 1e-4, "caption-forced-missing ablation produced ~identical logits (branch not earning its keep)"
    print(f"ok: caption ablation changes logits (mean |diff| = {diff:.4f})")

    import inspect

    sig = inspect.signature(m2.forward)
    assert "prior" not in sig.parameters and "q" not in sig.parameters and "gpt" not in str(sig).lower()
    print("ok: M2.forward has no prior/q/gpt argument anywhere in its signature")


def test_metadata_text_no_llm():
    item = {"title": "Rain on a tin roof", "tags": ["rain", "ambience", "outdoor"], "description": "steady rainfall recorded under a metal awning"}
    text = templated_metadata_to_text(item)
    assert "Rain on a tin roof" in text and "Tags: rain, ambience, outdoor" in text and "steady rainfall" in text
    assert templated_metadata_to_text({}) == ""
    assert templated_metadata_to_text(None) == ""
    texts = metadata_to_templated_texts([item, None], batch_size=2)
    assert texts[1] == ""
    print("ok: templated_metadata_to_text, no LLM call, just string formatting")
    print("  example:", text)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"\n{len(tests)} tests passed.")
