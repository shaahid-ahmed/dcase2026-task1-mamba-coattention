"""Clip-level audio and metadata-text token extraction for Modifications 1/2.

Mirrors LAIONCLAPBaseEncoder's own segment-splitting pipeline
(``split_waveforms_into_segments`` / ``mean_segment_outputs``) but instead of
pooling each segment down to one vector, keeps the *sequence* of pre-pool
HTS-AT tokens (``model.encode_audio(...)["fine_grained_embedding"]``,
confirmed to sit in the same output dict as the already-used pooled
``"embedding"`` -- no extra forward pass) and concatenates segments for the
same clip along time, padding/truncating every clip to ``max_steps``.

This module intentionally does not import anything from
``dcase2026_task1.models.lclap`` at module scope beyond type hints, so it can
be unit-tested with synthetic tensors -- the integration module (``arm.py``)
is what wires it to a real ``clap_module``.
"""
from __future__ import annotations

from typing import Any

import torch


def group_segment_sequences_by_clip(
    segment_tokens: torch.Tensor,
    segment_batch_indices: torch.Tensor,
    *,
    batch_size: int,
    max_steps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """segment_tokens: (num_segments, steps_per_segment, channels), one entry
    per segment emitted by ``split_waveforms_into_segments``.
    segment_batch_indices: (num_segments,) which original clip each segment
    belongs to (same tensor ``mean_segment_outputs`` consumes).

    Returns (tokens, lengths): tokens padded/truncated to ``max_steps``,
    lengths clamped to >= 1 so there is always a valid "missing" slot even for
    a clip with zero usable steps.
    """
    num_segments, steps_per_segment, channels = segment_tokens.shape
    device = segment_tokens.device
    out = segment_tokens.new_zeros(batch_size, max_steps, channels)
    lengths = torch.zeros(batch_size, dtype=torch.long, device=device)

    # Segments for the same clip are contiguous and in time order, the same
    # assumption split_waveforms_into_segments/mean_segment_outputs rely on.
    for seg_idx in range(num_segments):
        clip_idx = int(segment_batch_indices[seg_idx].item())
        start = int(lengths[clip_idx].item())
        if start >= max_steps:
            continue
        take = min(steps_per_segment, max_steps - start)
        out[clip_idx, start : start + take] = segment_tokens[seg_idx, :take]
        lengths[clip_idx] = start + take

    lengths = lengths.clamp(min=1)
    return out, lengths


CHANNEL_DIMS = (768, 512, 1024)


def flatten_fine_grained_embedding(fine_grained: torch.Tensor) -> torch.Tensor:
    """HTS-AT's ``fine_grained_embedding`` is (B, C, T, F) or (B, T, F, C) in
    some laion_clap versions (a pre-pool 4D conv-feature map; this collapses
    the frequency axis by averaging) -- confirmed in the offline 1.1.7 wheel
    this project pins in requirements.txt. Other versions (confirmed on a real
    Kaggle run, transformers==5.20.2-era laion_clap) already return it
    time/freq-flattened as a 3D (B, T*F, C) sequence -- there, "T*F" is kept
    as-is (every one of its steps becomes one token; see
    ``extract_fine_grained_audio_tokens``'s subsampling, which keeps this
    affordable rather than trying to guess which axis of the flattened index is
    time vs. freq and risk silently averaging over the wrong one).

    Always returns (B, steps, C). ASSERTS rather than guessing when the shape
    doesn't look like one of the three known layouts, so a laion_clap version
    mismatch fails loudly instead of silently training on a garbled sequence.
    """
    if fine_grained.dim() == 3:
        _b, _steps, c = fine_grained.shape
        if c in CHANNEL_DIMS:
            return fine_grained  # already (B, steps, C); "steps" may be a flattened T*F
        _b, c2, _steps2 = fine_grained.shape
        if c2 in CHANNEL_DIMS:
            return fine_grained.transpose(1, 2)  # (B, C, steps) -> (B, steps, C)
        raise ValueError(
            f"Expected a 3D fine_grained_embedding with a channel axis in {CHANNEL_DIMS} "
            f"somewhere, got shape {tuple(fine_grained.shape)}. Re-check against the "
            f"installed laion_clap version's htsat.py forward_features()."
        )
    if fine_grained.dim() == 4:
        _b, dim1, _dim2, dim3 = fine_grained.shape
        # Channel dim is the HTS-AT embed_dim (768 for HTSAT-tiny) -- whichever axis
        # matches that is "C"; prefer dim1 (channels-first, (B, C, T, F)) since that's
        # laion_clap==1.1.7's actual layout per htsat.py, but fall back gracefully.
        if dim1 in CHANNEL_DIMS:
            x = fine_grained.mean(dim=3)  # (B, C, T) -- average over freq (last axis)
            return x.transpose(1, 2)  # (B, T, C)
        if dim3 in CHANNEL_DIMS:
            return fine_grained.mean(dim=2)  # (B, T, C), averaging the freq axis at dim 2
        raise ValueError(
            f"Could not identify the channel axis in fine_grained_embedding shape "
            f"{tuple(fine_grained.shape)} (expected one of {CHANNEL_DIMS} somewhere). "
            f"Re-check against the installed laion_clap version's htsat.py."
        )
    raise ValueError(
        f"Expected a 3D (B, steps, C) or 4D (B, C, T, F)/(B, T, F, C) fine_grained_embedding, "
        f"got a {fine_grained.dim()}D tensor of shape {tuple(fine_grained.shape)}. Re-check "
        f"against the installed laion_clap version's htsat.py forward_features() before "
        f"proceeding -- this is the one place that version's exact tensor layout matters."
    )


def subsample_time_steps(x: torch.Tensor, target_steps: int) -> torch.Tensor:
    """(B, T, C) -> (B, min(T, target_steps), C), uniformly spaced indices so
    the kept steps span the whole segment rather than just its start. A no-op
    if T <= target_steps already.

    Needed because some laion_clap versions' fine_grained_embedding is a much
    longer flattened time*freq sequence (seen: 1024 steps/segment) than the
    ~32 steps/segment the clip-level token budget (MAX_AUDIO_STEPS=96, ~3
    segments/clip) was sized for -- without this, group_segment_sequences_by_clip
    would fill up on the first ~1/10 of segment 1 alone and silently drop
    segments 2 and 3 of a 30s clip entirely.
    """
    t = x.shape[1]
    if t <= target_steps:
        return x
    idx = torch.linspace(0, t - 1, target_steps, device=x.device).round().long()
    return x[:, idx]


PER_SEGMENT_STEPS = 32  # matches HTSAT-tiny's own SF=ST=32 window grid; 3 segments/clip -> ~96 total


def extract_fine_grained_audio_tokens(
    clap_module: Any,
    segment_waveforms: torch.Tensor,
    *,
    model_device: torch.device,
    max_steps_per_segment: int = PER_SEGMENT_STEPS,
) -> torch.Tensor:
    """One forward pass per batch of segments; returns (num_segments, steps, channels),
    uniformly subsampled to at most ``max_steps_per_segment`` per segment (see
    ``subsample_time_steps``) so segments concatenate into a clip-level sequence
    that fits the ``MAX_AUDIO_STEPS`` token budget instead of one segment alone
    blowing through it. Mirrors LAIONCLAPBaseEncoder._audio_embeddings_without_l2's
    own feature-extraction setup (get_audio_features + model.encode_audio(...)) but
    reads ``["fine_grained_embedding"]`` instead of ``["embedding"]``, and skips the
    audio_projection (that projection is defined for the pooled 512-d space; the
    fine-grained tokens stay in HTS-AT's own 768-d embed_dim).
    """
    from laion_clap.training.data import get_audio_features

    model = clap_module.model
    model.eval()
    audio_feature_dicts = [
        get_audio_features(
            {},
            waveform,
            480000,
            data_truncating=("fusion" if clap_module.enable_fusion else "rand_trunc"),
            data_filling="repeatpad",
            audio_cfg=clap_module.model_cfg["audio_cfg"],
            require_grad=waveform.requires_grad,
        )
        for waveform in segment_waveforms
    ]
    audio_input = {
        key: torch.cat([d[key].unsqueeze(0) for d in audio_feature_dicts], dim=0).to(model_device)
        for key in audio_feature_dicts[0].keys()
    }
    output_dict = model.encode_audio(audio_input, device=model_device)
    if "fine_grained_embedding" not in output_dict:
        raise KeyError(
            "model.encode_audio(...) did not return 'fine_grained_embedding'. This was "
            "confirmed present in laion_clap==1.1.7 (the version pinned in requirements.txt) "
            "-- if the installed version differs, HTS-AT's forward_features() may have "
            "changed its output_dict keys."
        )
    tokens = flatten_fine_grained_embedding(output_dict["fine_grained_embedding"])
    return subsample_time_steps(tokens, max_steps_per_segment)


def extract_metadata_text_tokens(
    clap_module: Any,
    metadata: list[dict[str, Any]] | None,
    *,
    batch_size: int,
    device: torch.device,
    max_tokens: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Templated (no-LLM) metadata text -> per-token RoBERTa hidden states.

    Bypasses ``model.encode_text`` (which discards everything but the pooled
    "pooler_output") by calling ``model.text_branch(...)`` directly, the same
    module encode_text itself calls, just reading ``last_hidden_state``
    instead of ``pooler_output``.
    """
    try:
        from .metadata_text import metadata_to_templated_texts
    except ImportError:  # pragma: no cover
        from metadata_text import metadata_to_templated_texts

    texts = metadata_to_templated_texts(metadata, batch_size=batch_size)
    model = clap_module.model
    tokenizer = clap_module.tokenizer
    model.eval()
    text_input = tokenizer(texts)
    text_input = {k: v.to(device) for k, v in text_input.items()}

    if not hasattr(model, "text_branch"):
        raise AttributeError(
            "model.text_branch is required to read per-token RoBERTa hidden states "
            "(encode_text() discards them). Confirm the CLAP checkpoint's text_branch_type "
            "is 'roberta' -- a different text backbone needs a different last_hidden_state path."
        )
    output = model.text_branch(input_ids=text_input["input_ids"], attention_mask=text_input["attention_mask"])
    hidden = output["last_hidden_state"] if isinstance(output, dict) else output.last_hidden_state
    hidden = hidden[:, :max_tokens]
    lengths = text_input["attention_mask"][:, :max_tokens].sum(dim=1).clamp(min=1)
    return hidden, lengths
