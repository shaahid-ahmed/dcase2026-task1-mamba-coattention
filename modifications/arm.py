"""Wires Modifications 1/2 and controls C1a/C1b/C1c/C2 into the exact
``AudioEmbeddingModel`` protocol ``training.py`` already uses (an object with
``.output_dim`` and ``forward(waveforms, padding_mask, metadata) ->
(embedding_sequence, embedding_padding_mask)``), by subclassing CP-JKU's own
``LAIONCLAPEmbeddingModel``/``LAIONCLAPBaseEncoder``. Every arm still shares
B0's frozen LAION-CLAP backbone, checkpoint loading, segment-splitting, and
(for arms that keep a GPT-summary text branch) text embedding path -- only
the audio-side token extraction and/or the fusion mechanism are new.

``ClassificationLightningModule`` is NOT touched: every arm here returns a
(B, 1, output_dim) embedding_sequence (B0's own convention, a single
"token" per clip after fusion), so the existing generic ``fusion_head``
classifies it exactly the way it already classifies B0 -- the only change in
``training.py`` itself is a new ``if args.embedding_model == "lclap_arm_X":``
branch in ``build_embedding_model`` dispatching here, and new
``EMBEDDING_SAMPLE_RATES`` entries. See ``INTEGRATION.md`` for the exact diff.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

try:
    from .mamba_block import BiMambaEncoder
    from .controls import C1aAttentionPool, C1bTransformer, C1cWithinWindowMamba, C2DeepMLP
    from .coattention import M2CoAttentionFusion
    from .audio_tokens import (
        extract_fine_grained_audio_tokens,
        extract_metadata_text_tokens,
        group_segment_sequences_by_clip,
    )
except ImportError:  # pragma: no cover - standalone-run fallback
    from mamba_block import BiMambaEncoder
    from controls import C1aAttentionPool, C1bTransformer, C1cWithinWindowMamba, C2DeepMLP
    from coattention import M2CoAttentionFusion
    from audio_tokens import (
        extract_fine_grained_audio_tokens,
        extract_metadata_text_tokens,
        group_segment_sequences_by_clip,
    )

HTSAT_TOKEN_DIM = 768  # HTS-AT-tiny's embed_dim (model_configs/HTSAT-tiny.json)
MAX_AUDIO_STEPS = 96  # pre-registered clip-level token budget (~10s clip, HTS-AT-tiny grid)
MAX_TEXT_TOKENS = 64

ARM_CHOICES = ("m1", "c1a", "c1b", "c1c", "m2", "c2")

# steps_per_window for C1c: HTS-AT-tiny's own internal window count over a 10s
# clip. If the measured grid length doesn't divide evenly, C1cWithinWindowMamba
# pads the remainder into a final partial window.
C1C_STEPS_PER_WINDOW = 32


def _audio_token_module(arm: str, token_dim: int, clap_audio_dim: int) -> torch.nn.Module:
    if arm == "m1":
        return BiMambaEncoder(token_dim=token_dim, clap_audio_dim=clap_audio_dim)
    if arm == "c1a":
        return C1aAttentionPool(token_dim=token_dim, clap_audio_dim=clap_audio_dim)
    if arm == "c1b":
        return C1bTransformer(token_dim=token_dim, clap_audio_dim=clap_audio_dim, max_len=MAX_AUDIO_STEPS)
    if arm == "c1c":
        return C1cWithinWindowMamba(
            token_dim=token_dim, steps_per_window=C1C_STEPS_PER_WINDOW, clap_audio_dim=clap_audio_dim
        )
    raise ValueError(f"{arm!r} is not an audio-token-correction arm (expected m1/c1a/c1b/c1c)")


class ArmAudioCorrectedEmbeddingModel:
    """Mixin providing M1/C1a/C1b/C1c: audio-only correction, B0's text path
    untouched. Mixed into a LAIONCLAPEmbeddingModel subclass below so it gets
    ``_audio_embeddings``, ``_text_embeddings``, checkpoint plumbing etc. for free.
    """

    def _init_audio_correction(self, arm: str) -> None:
        self.arm = arm
        self.audio_token_module = _audio_token_module(arm, HTSAT_TOKEN_DIM, self.audio_embedding_dim)

    def _corrected_audio_embeddings(self, waveforms: torch.Tensor, padding_mask: Any) -> torch.Tensor:
        from dcase2026_task1.models.audio_wrappers import mean_segment_outputs, split_waveforms_into_segments

        max_segment_samples = int(self.max_audio_seconds * self.sample_rate)
        segment_waveforms, _segment_padding_mask, segment_batch_indices = split_waveforms_into_segments(
            waveforms, padding_mask, max_segment_samples=max_segment_samples
        )
        if self.quantize_audio:
            from dcase2026_task1.models.lclap import int16_quantize_audio

            segment_waveforms = int16_quantize_audio(segment_waveforms.to(dtype=torch.float32))

        model = self.clap_module.model
        model_device = next(model.parameters()).device
        pooled_audio = self._audio_embeddings(waveforms, padding_mask)  # (B, 512), B0's own path

        fine_grained = extract_fine_grained_audio_tokens(
            self.clap_module, segment_waveforms, model_device=model_device
        )
        tokens, lengths = group_segment_sequences_by_clip(
            fine_grained, segment_batch_indices, batch_size=waveforms.shape[0], max_steps=MAX_AUDIO_STEPS
        )
        tokens = tokens.to(device=pooled_audio.device, dtype=pooled_audio.dtype)
        lengths = lengths.to(device=pooled_audio.device)

        corrected, _token_seq = self.audio_token_module(tokens, lengths, pooled_audio)
        return corrected

    def forward(
        self,
        waveforms: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio_embeddings = self._corrected_audio_embeddings(waveforms, padding_mask)
        text_embeddings = self._text_embeddings(metadata, batch_size=waveforms.shape[0], device=waveforms.device)
        embeddings = torch.cat([audio_embeddings, text_embeddings], dim=-1).unsqueeze(1)
        padding = self._single_token_padding_mask(batch_size=waveforms.shape[0], device=waveforms.device)
        return embeddings, padding


class ArmCoAttentionEmbeddingModel:
    """Mixin providing M2/C2: builds M1's Mamba encoder to get an audio TOKEN
    SEQUENCE (not just a corrected pooled vector), builds templated (no-LLM)
    metadata-text tokens, fuses with co-attention (M2) or a parameter-matched
    deep MLP (C2), and returns the fused FEATURE vector (not logits -- the
    generic ``fusion_head`` classifies it) as a length-1 "embedding sequence".
    """

    def _init_coattention(self, arm: str, num_classes: int) -> None:
        self.arm = arm
        self.audio_encoder = BiMambaEncoder(token_dim=HTSAT_TOKEN_DIM, clap_audio_dim=self.audio_embedding_dim)
        text_token_dim = 768  # RoBERTa-base hidden size
        if arm == "m2":
            self.fusion = M2CoAttentionFusion(
                audio_token_dim=256, text_token_dim=text_token_dim, num_classes=num_classes
            )
        elif arm == "c2":
            self.fusion = C2DeepMLP(
                audio_token_dim=256, text_token_dim=text_token_dim, num_classes=num_classes
            )
        else:
            raise ValueError(f"{arm!r} is not a co-attention arm (expected m2/c2)")
        self.output_dim = self.fusion.output_dim

    def _audio_tokens(self, waveforms: torch.Tensor, padding_mask: Any) -> tuple[torch.Tensor, torch.Tensor]:
        from dcase2026_task1.models.audio_wrappers import split_waveforms_into_segments

        max_segment_samples = int(self.max_audio_seconds * self.sample_rate)
        segment_waveforms, _pad, segment_batch_indices = split_waveforms_into_segments(
            waveforms, padding_mask, max_segment_samples=max_segment_samples
        )
        if self.quantize_audio:
            from dcase2026_task1.models.lclap import int16_quantize_audio

            segment_waveforms = int16_quantize_audio(segment_waveforms.to(dtype=torch.float32))

        model_device = next(self.clap_module.model.parameters()).device
        fine_grained = extract_fine_grained_audio_tokens(
            self.clap_module, segment_waveforms, model_device=model_device
        )
        tokens, lengths = group_segment_sequences_by_clip(
            fine_grained, segment_batch_indices, batch_size=waveforms.shape[0], max_steps=MAX_AUDIO_STEPS
        )
        dtype = next(self.audio_encoder.parameters()).dtype
        return tokens.to(device=model_device, dtype=dtype), lengths.to(device=model_device)

    def forward(
        self,
        waveforms: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        metadata: list[dict[str, Any]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio_tokens, audio_lengths = self._audio_tokens(waveforms, padding_mask)
        audio_seq = self.audio_encoder.encode_sequence(audio_tokens, audio_lengths)

        text_tokens, text_lengths = extract_metadata_text_tokens(
            self.clap_module, metadata, batch_size=waveforms.shape[0], device=waveforms.device,
            max_tokens=MAX_TEXT_TOKENS,
        )
        text_tokens = text_tokens.to(dtype=audio_seq.dtype)

        if self.arm == "m2":
            fused = self.fusion(audio_seq, audio_lengths, text_tokens, text_lengths, return_features=True)
        else:
            fused = self.fusion(audio_seq, audio_lengths, text_tokens, text_lengths, return_features=True)

        embeddings = fused.unsqueeze(1)
        padding = self._single_token_padding_mask(batch_size=waveforms.shape[0], device=waveforms.device)
        return embeddings, padding


def _build_base(
    *, checkpoint_dir: str | Path, trust_checkpoint: bool, sample_rate: int, checkpoint_alias: str = "lclap"
):
    from dcase2026_task1.models.lclap import (
        DEFAULT_SAMPLE_RATE,
        LAIONCLAPEmbeddingModel,
        _build_laion_clap_module,
        resolve_checkpoint_path,
    )

    if sample_rate != DEFAULT_SAMPLE_RATE:
        raise ValueError(f"LAION-CLAP expects sample_rate={DEFAULT_SAMPLE_RATE}, got {sample_rate}.")
    clap_module = _build_laion_clap_module(enable_fusion=False, amodel=None)
    checkpoint_path = resolve_checkpoint_path(checkpoint_dir=checkpoint_dir, checkpoint_alias=checkpoint_alias)
    if not trust_checkpoint:
        raise ValueError("Re-run with --trust-checkpoint for the LAION-CLAP checkpoint.")
    if checkpoint_path is None:
        clap_module.load_ckpt()
    else:
        clap_module.load_ckpt(str(checkpoint_path))
    return clap_module, LAIONCLAPEmbeddingModel, checkpoint_path


def build_lclap_audio_arm_embedding_model(
    *,
    arm: str,
    checkpoint_dir: str | Path,
    trust_checkpoint: bool,
    sample_rate: int,
    checkpoint_alias: str = "lclap",
):
    """arm in {"m1", "c1a", "c1b", "c1c"}: audio-only correction, B0's GPT-summary
    text path untouched. Output: 1024-d (512 corrected-audio + 512 text), same as B0."""
    clap_module, base_cls, checkpoint_path = _build_base(
        checkpoint_dir=checkpoint_dir, trust_checkpoint=trust_checkpoint, sample_rate=sample_rate,
        checkpoint_alias=checkpoint_alias,
    )

    class _Model(ArmAudioCorrectedEmbeddingModel, base_cls):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            base_cls.__init__(self, clap_module, sample_rate=sample_rate)
            self._init_audio_correction(arm)

    model = _Model()
    model.checkpoint_cfg = {
        "arch": f"lclap_{arm}", "sample_rate": sample_rate, "checkpoint_path": str(checkpoint_path),
        "arm": arm, "no_llm": True, "no_gpt": True,
    }
    return model


def build_lclap_coattention_arm_embedding_model(
    *,
    arm: str,
    num_classes: int,
    checkpoint_dir: str | Path,
    trust_checkpoint: bool,
    sample_rate: int,
    checkpoint_alias: str = "lclap",
):
    """arm in {"m2", "c2"}: audio TOKEN sequence (via M1's Mamba) fused with
    templated (no-LLM) metadata-text tokens. Output: a fused feature vector,
    classified by the existing shared ``fusion_head`` built in training.py."""
    clap_module, base_cls, checkpoint_path = _build_base(
        checkpoint_dir=checkpoint_dir, trust_checkpoint=trust_checkpoint, sample_rate=sample_rate,
        checkpoint_alias=checkpoint_alias,
    )

    class _Model(ArmCoAttentionEmbeddingModel, base_cls):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            base_cls.__init__(self, clap_module, sample_rate=sample_rate)
            self._init_coattention(arm, num_classes)

    model = _Model()
    model.checkpoint_cfg = {
        "arch": f"lclap_{arm}", "sample_rate": sample_rate, "checkpoint_path": str(checkpoint_path),
        "arm": arm, "no_llm": True, "no_gpt": True,
    }
    return model
