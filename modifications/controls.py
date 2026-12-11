"""Parameter-matched controls for Modifications 1 and 2.

C1a -- attention pooling only, no Mamba, no cross-window interaction at all
       beyond a learned readout. Isolates "better pooling" from "cross-window
       context" as an explanation for any M1 gain.
C1b -- a plain transformer encoder (not Mamba) over the same token grid,
       parameter-matched to M1, with learned positional encoding over
       (window, step). Tests whether the M1 gain is attention vs. Mamba's
       recurrent inductive bias specifically.
C1c -- Mamba, but run *within* each window only (no cross-window scan) and
       *trained* (unlike B0, where windows are frozen/untouched). Tests
       whether cross-window context specifically is what helps, as opposed to
       just having a trained temporal module at all.
C2   -- Modification 2's control: a deep feedforward head (5 hidden layers,
       width ~1039) over the same two pooled projections, same per-source
       LayerNorm and modality dropout, but *no* cross-attention at all. Tests
       whether M2's gain is cross-modal attention specifically, or just a
       bigger/deeper head at a matched parameter budget.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from .mamba_block import BiMambaBlock, lengths_to_mask, reverse_valid
except ImportError:  # pragma: no cover - allows running this file standalone
    from mamba_block import BiMambaBlock, lengths_to_mask, reverse_valid


def _attention_pool(x: torch.Tensor, mask: torch.Tensor, query: nn.Parameter, proj: nn.Linear) -> torch.Tensor:
    logits = (x * query).sum(-1)
    logits = logits.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(logits, dim=-1).unsqueeze(-1)
    weights = torch.nan_to_num(weights, nan=0.0)
    return (weights * proj(x)).sum(dim=1)


class C1aAttentionPool(nn.Module):
    """No Mamba: project tokens, attention-pool, zero-init residual into CLAP's
    audio embedding. Same read-out shape as M1, same zero-init-at-start property,
    just nothing in between the projection and the pool."""

    def __init__(self, token_dim: int, d_model: int = 256, clap_audio_dim: int = 512) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(token_dim)
        self.in_proj = nn.Linear(token_dim, d_model)
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_proj = nn.Linear(d_model, d_model)
        self.readout = nn.Linear(d_model, clap_audio_dim)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, tokens, lengths, clap_audio_embedding):
        mask = lengths_to_mask(lengths, tokens.shape[1])
        x = self.in_proj(self.in_norm(tokens))
        pooled = _attention_pool(x, mask, self.pool_query, self.pool_proj)
        correction = self.readout(pooled)
        return clap_audio_embedding + correction, x


class SinusoidalWindowStepPositionalEncoding(nn.Module):
    """Learned positional encoding over a flattened (window, step) grid, added
    before the plain transformer in C1b -- Mamba has recurrence to tell position
    apart implicitly; an attention-only control needs it made explicit."""

    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_embed[:, : x.shape[1]]


class C1bTransformer(nn.Module):
    """Parameter-matched plain transformer control for M1: 4 layers, FFN width
    ffn_dim, learned positional encoding, standard (bidirectional, unmasked
    beyond padding) self-attention -- no recurrence, no selective state space.
    """

    def __init__(
        self,
        token_dim: int,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 1244,  # swept to match BiMambaEncoder(d_model=256, num_layers=4)'s 4,031,744
                              # params to 0.004% (see tests/test_modifications.py::test_c1b_param_matches_m1);
                              # the earlier default (416) was 42% off, undermining the whole point of a
                              # parameter-matched control
        max_len: int = 96,
        clap_audio_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(token_dim)
        self.in_proj = nn.Linear(token_dim, d_model)
        self.pos_encoding = SinusoidalWindowStepPositionalEncoding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_proj = nn.Linear(d_model, d_model)
        self.readout = nn.Linear(d_model, clap_audio_dim)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, tokens, lengths, clap_audio_embedding):
        mask = lengths_to_mask(lengths, tokens.shape[1])
        x = self.in_proj(self.in_norm(tokens))
        x = self.pos_encoding(x)
        x = self.encoder(x, src_key_padding_mask=~mask)
        x = self.final_norm(x)
        pooled = _attention_pool(x, mask, self.pool_query, self.pool_proj)
        correction = self.readout(pooled)
        return clap_audio_embedding + correction, x


class C1cWithinWindowMamba(nn.Module):
    """Trained Mamba, but scanned independently per window (no cross-window
    state): reshape (B, L, C) -> (B * num_windows, steps_per_window, C), run
    BiMambaBlocks, reshape back. Everything else (zero-init residual, attention
    pool) matches M1 exactly, so the only difference is whether the scan crosses
    window boundaries.
    """

    def __init__(
        self,
        token_dim: int,
        steps_per_window: int,
        d_model: int = 256,
        num_layers: int = 4,
        d_state: int = 16,
        expand: int = 2,
        conv_kernel: int = 4,
        clap_audio_dim: int = 512,
    ) -> None:
        super().__init__()
        self.steps_per_window = steps_per_window
        self.in_norm = nn.LayerNorm(token_dim)
        self.in_proj = nn.Linear(token_dim, d_model)
        self.layers = nn.ModuleList(
            BiMambaBlock(d_model, d_state=d_state, expand=expand, conv_kernel=conv_kernel)
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_proj = nn.Linear(d_model, d_model)
        self.readout = nn.Linear(d_model, clap_audio_dim)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, tokens, lengths, clap_audio_embedding):
        b, l, c = tokens.shape
        spw = self.steps_per_window
        num_windows = (l + spw - 1) // spw
        pad = num_windows * spw - l
        if pad:
            tokens = torch.nn.functional.pad(tokens, (0, 0, 0, pad))
        mask = lengths_to_mask(lengths, l)
        if pad:
            mask = torch.nn.functional.pad(mask, (0, pad), value=False)

        x = self.in_proj(self.in_norm(tokens))  # (B, num_windows*spw, d_model)
        x = x.view(b * num_windows, spw, -1)
        win_mask = mask.view(b * num_windows, spw)
        win_lengths = win_mask.sum(dim=1).clamp(min=1)

        for layer in self.layers:
            x = layer(x, win_mask, win_lengths)
        x = self.final_norm(x)
        x = x.view(b, num_windows * spw, -1)[:, :l]
        mask = mask[:, :l]

        pooled = _attention_pool(x, mask, self.pool_query, self.pool_proj)
        correction = self.readout(pooled)
        return clap_audio_embedding + correction, x


class C2DeepMLP(nn.Module):
    """Modification 2's control: concat-then-deep-MLP instead of two-stream
    co-attention. Same per-source LayerNorm projections and modality dropout as
    M2 (so a loss isn't explained by missing those), same two inputs (audio,
    metadata-text -- no GPT), but *no cross-attention at all*: the two streams
    are each pooled with a plain mean (no learned query -- that would itself be
    a form of attention) before concatenation.
    """

    def __init__(
        self,
        audio_token_dim: int,
        text_token_dim: int,
        num_classes: int,
        proj_dim: int = 256,
        hidden_layers: int = 5,
        width: int = 1039,
        modality_dropout_p: float = 0.1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.modality_dropout_p = modality_dropout_p
        self.audio_proj = nn.Sequential(nn.LayerNorm(audio_token_dim), nn.Linear(audio_token_dim, proj_dim))
        self.text_proj = nn.Sequential(nn.LayerNorm(text_token_dim), nn.Linear(text_token_dim, proj_dim))
        self.missing_audio_token = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)
        self.missing_text_token = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)

        # ``output_dim``/``self.trunk`` (hidden_layers deep, width wide) is the part
        # that's actually parameter-matched to M2 and that the bstrep integration
        # treats as the "embedding"; the final Linear is only used when C2 is run
        # standalone (return_features=False) and is excluded from the match, same
        # as M2's own 2-layer head is excluded from what gets matched against it.
        trunk: list[nn.Module] = []
        in_dim = 2 * proj_dim
        for _ in range(hidden_layers):
            trunk += [nn.Linear(in_dim, width), nn.GELU(), nn.Dropout(dropout)]
            in_dim = width
        self.trunk = nn.Sequential(*trunk)
        self.output_dim = in_dim
        self.classifier = nn.Linear(in_dim, num_classes)

    def _mean_pool_with_dropout(self, tokens, lengths, missing_token):
        mask = lengths_to_mask(lengths, tokens.shape[1]).unsqueeze(-1).to(tokens.dtype)
        if self.training and self.modality_dropout_p > 0:
            b = tokens.shape[0]
            drop = torch.rand(b, device=tokens.device) < self.modality_dropout_p
            if drop.any():
                tokens = tokens.clone()
                tokens[drop] = missing_token.to(tokens.dtype)
                mask = mask.clone()
                mask[drop] = 0.0
                mask[drop, 0] = 1.0
        denom = mask.sum(dim=1).clamp(min=1e-6)
        return (tokens * mask).sum(dim=1) / denom

    def forward(self, audio_tokens, audio_lengths, text_tokens, text_lengths, return_features: bool = False):
        audio = self.audio_proj(audio_tokens)
        caption = self.text_proj(text_tokens)
        pooled_audio = self._mean_pool_with_dropout(audio, audio_lengths, self.missing_audio_token)
        pooled_caption = self._mean_pool_with_dropout(caption, text_lengths, self.missing_text_token)
        fused = torch.cat([pooled_audio, pooled_caption], dim=-1)
        features = self.trunk(fused)
        if return_features:
            return features
        return self.classifier(features)
