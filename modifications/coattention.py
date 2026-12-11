"""Modification 2: audio<->metadata-text co-attention transformer. No GPT or LLM
input anywhere -- not a class-probability prior, not an LLM-written caption. The
text stream is RoBERTa's per-token hidden states over a *templated* concatenation
of raw metadata (title + tags + description); see ``metadata_text.py``.

Two LXMERT/ViLBERT-style cross-modality layers: each stream self-attends, then
audio queries attend to text keys/values and text queries attend to audio
keys/values (bidirectional cross-attention), then separate per-stream FFNs.
Pre-LayerNorm throughout. Modality dropout (p=0.1 each, independent) trains a
learned "missing" token per stream so the classifier survives either source
being absent at test time.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return idx < lengths.unsqueeze(1)


class MultiHeadAttention(nn.Module):
    """Standard MHA with separate query/key-value sources (so it serves both
    self-attention, query=kv, and cross-attention, query != kv)."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        kv_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, lq, d = query.shape
        lk = key_value.shape[1]
        q = self.q_proj(query).view(b, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim**0.5)  # (B, H, Lq, Lk)
        if kv_key_padding_mask is not None:
            mask = (~kv_key_padding_mask)[:, None, None, :]  # True where to mask out
            scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)  # an all-masked row (empty kv) -> 0, not NaN
        weights = self.dropout(weights)
        out = torch.matmul(weights, v)  # (B, H, Lq, head_dim)
        out = out.transpose(1, 2).contiguous().view(b, lq, d)
        return self.out_proj(out)

    def forward_with_attn(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        kv_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Same as forward, but also returns the (B, H, Lq, Lk) attention weights
        -- used only for the mechanism check (is attention mass non-uniform?)."""
        b, lq, d = query.shape
        lk = key_value.shape[1]
        q = self.q_proj(query).view(b, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim**0.5)
        if kv_key_padding_mask is not None:
            mask = (~kv_key_padding_mask)[:, None, None, :]
            scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        out = torch.matmul(self.dropout(weights), v)
        out = out.transpose(1, 2).contiguous().view(b, lq, d)
        return self.out_proj(out), weights


def ffn(d_model: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d_model, d_model)
    )


class CoAttnLayer(nn.Module):
    """One LXMERT-style cross-modality layer: self-attn per stream, then
    bidirectional cross-attention, then separate FFNs. Pre-LayerNorm."""

    def __init__(self, d_model: int = 256, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln_self_a = nn.LayerNorm(d_model)
        self.ln_self_c = nn.LayerNorm(d_model)
        self.self_attn_a = MultiHeadAttention(d_model, num_heads, dropout)
        self.self_attn_c = MultiHeadAttention(d_model, num_heads, dropout)

        self.ln_cross_a = nn.LayerNorm(d_model)
        self.ln_cross_c = nn.LayerNorm(d_model)
        self.cross_attn_a = MultiHeadAttention(d_model, num_heads, dropout)  # audio queries, caption kv
        self.cross_attn_c = MultiHeadAttention(d_model, num_heads, dropout)  # caption queries, audio kv

        self.ln_ffn_a = nn.LayerNorm(d_model)
        self.ln_ffn_c = nn.LayerNorm(d_model)
        self.ffn_a = ffn(d_model, dropout)
        self.ffn_c = ffn(d_model, dropout)

    def forward(
        self,
        audio: torch.Tensor,
        caption: torch.Tensor,
        audio_mask: torch.Tensor,
        caption_mask: torch.Tensor,
        return_attn: bool = False,
    ):
        a_n = self.ln_self_a(audio)
        audio = audio + self.self_attn_a(a_n, a_n, audio_mask)
        c_n = self.ln_self_c(caption)
        caption = caption + self.self_attn_c(c_n, c_n, caption_mask)

        a_n, c_n = self.ln_cross_a(audio), self.ln_cross_c(caption)
        if return_attn:
            cross_a_out, cross_a_attn = self.cross_attn_a.forward_with_attn(a_n, c_n, caption_mask)
            cross_c_out, _ = self.cross_attn_c.forward_with_attn(c_n, a_n, audio_mask)
        else:
            cross_a_out = self.cross_attn_a(a_n, c_n, caption_mask)
            cross_c_out = self.cross_attn_c(c_n, a_n, audio_mask)
            cross_a_attn = None
        audio = audio + cross_a_out
        caption = caption + cross_c_out

        audio = audio + self.ffn_a(self.ln_ffn_a(audio))
        caption = caption + self.ffn_c(self.ln_ffn_c(caption))
        if return_attn:
            return audio, caption, cross_a_attn
        return audio, caption


def attention_pool(x: torch.Tensor, mask: torch.Tensor, query: nn.Parameter, proj: nn.Linear) -> torch.Tensor:
    logits = (x * query).sum(-1)
    logits = logits.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(logits, dim=-1).unsqueeze(-1)
    weights = torch.nan_to_num(weights, nan=0.0)
    return (weights * proj(x)).sum(dim=1)


class M2CoAttentionFusion(nn.Module):
    """Modification 2. Projects audio tokens (reused from Modification 1's Mamba
    output, or a single pooled CLAP audio token when M1 is off) and metadata-text
    tokens (RoBERTa per-token hidden states over the templated-metadata text) to
    d_model, runs ``num_layers`` CoAttnLayers, attention-pools each stream, and
    classifies concat(pooled_audio, pooled_caption).

    No GPT/LLM input anywhere: there is no ``prior`` argument and no path for one.
    """

    def __init__(
        self,
        audio_token_dim: int,
        text_token_dim: int,
        num_classes: int,
        d_model: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        modality_dropout_p: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.output_dim = 2 * d_model  # pooled-fused feature width; see return_features below
        self.modality_dropout_p = modality_dropout_p

        self.audio_proj = nn.Sequential(nn.LayerNorm(audio_token_dim), nn.Linear(audio_token_dim, d_model))
        self.text_proj = nn.Sequential(nn.LayerNorm(text_token_dim), nn.Linear(text_token_dim, d_model))

        self.missing_audio_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.missing_text_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.layers = nn.ModuleList(CoAttnLayer(d_model, num_heads, dropout) for _ in range(num_layers))

        self.pool_query_a = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_query_c = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_proj_a = nn.Linear(d_model, d_model)
        self.pool_proj_c = nn.Linear(d_model, d_model)

        self.head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def _apply_modality_dropout(
        self, tokens: torch.Tensor, mask: torch.Tensor, missing_token: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training or self.modality_dropout_p <= 0:
            return tokens, mask
        b = tokens.shape[0]
        drop = torch.rand(b, device=tokens.device) < self.modality_dropout_p
        if not drop.any():
            return tokens, mask
        tokens = tokens.clone()
        mask = mask.clone()
        tokens[drop] = missing_token.to(tokens.dtype)
        mask[drop] = False
        mask[drop, 0] = True  # the single "missing" slot is the only valid position
        return tokens, mask

    def forward(
        self,
        audio_tokens: torch.Tensor,
        audio_lengths: torch.Tensor,
        text_tokens: torch.Tensor,
        text_lengths: torch.Tensor,
        return_attn: bool = False,
        return_features: bool = False,
        force_missing_audio: bool = False,
        force_missing_text: bool = False,
    ):
        """return_features: return the pooled-fused feature vector (B, output_dim),
        the input to ``self.head``, instead of class logits. The ``bstrep``/CP-JKU
        integration uses this: it plugs M2 in as an "embedding model" and reuses
        the existing, shared, separately-built classification head
        (``build_prediction_head``) on top, the same way every other arm does,
        rather than M2 shipping its own parallel classifier.

        force_missing_{audio,text}: evaluation-time ablation that forces that
        stream to its learned "missing" token for every example in the batch,
        bypassing training-time modality dropout's per-example coin flip. Used by
        the mechanism check ("does the caption branch earn its keep") and the
        robustness suite's audio-silenced / caption-empty rows.
        """
        b = audio_tokens.shape[0]
        if force_missing_audio:
            audio = self.missing_audio_token.expand(b, 1, -1).to(audio_tokens.dtype)
            audio_mask = torch.ones(b, 1, dtype=torch.bool, device=audio_tokens.device)
        else:
            audio = self.audio_proj(audio_tokens)
            audio_mask = lengths_to_mask(audio_lengths, audio.shape[1])
            audio, audio_mask = self._apply_modality_dropout(audio, audio_mask, self.missing_audio_token)

        if force_missing_text:
            caption = self.missing_text_token.expand(b, 1, -1).to(text_tokens.dtype)
            caption_mask = torch.ones(b, 1, dtype=torch.bool, device=text_tokens.device)
        else:
            caption = self.text_proj(text_tokens)
            caption_mask = lengths_to_mask(text_lengths, caption.shape[1])
            caption, caption_mask = self._apply_modality_dropout(caption, caption_mask, self.missing_text_token)

        attn_maps = []
        for layer in self.layers:
            if return_attn:
                audio, caption, attn = layer(audio, caption, audio_mask, caption_mask, return_attn=True)
                attn_maps.append(attn)
            else:
                audio, caption = layer(audio, caption, audio_mask, caption_mask)

        pooled_audio = attention_pool(audio, audio_mask, self.pool_query_a, self.pool_proj_a)
        pooled_caption = attention_pool(caption, caption_mask, self.pool_query_c, self.pool_proj_c)
        fused = torch.cat([pooled_audio, pooled_caption], dim=-1)

        if return_features:
            return (fused, attn_maps) if return_attn else fused

        logits = self.head(fused)
        if return_attn:
            return logits, attn_maps
        return logits
