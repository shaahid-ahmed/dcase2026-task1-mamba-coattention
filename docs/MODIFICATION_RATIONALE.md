# Why these two modifications

## Mamba encoder (clip-level, input/encoder path)
- HTS-AT encodes each 10 s window alone; multi-window clips are combined by an equal-weight mean, so a silent window counts as much as the event window.
- Per-window tokens are pooled away before the clip embedding exists, so temporal structure is discarded.
- Change: tap tokens before the pool (L = 32W), 4 bidirectional Mamba blocks, attention pooling, zero-initialised residual into the CLAP embedding.
- Mamba: different inductive bias from HTS-AT attention, linear cost for L up to ~96.
- Zero-init: untrained module equals the baseline, so any gain is learned.
- Falsifiable: gain on multi-window clips, about zero on single-window clips.

## Co-attention fusion (cross-modal fusion)
- Baseline concatenates three vectors into one MLP; streams collapse before interacting.
- 54% of test errors (217/399) follow a wrong GPT prior.
- Change: keep token sequences, two LXMERT-style co-attention layers, attention-pool each stream, concat, shared head.
- Deliberately no GPT prior, so gains are attributable to fusion, not prior handling.
- Modality dropout (p = 0.1 per stream) because a gate trained on clean inputs learns nothing (HATR gate AUC 0.49).

## Why the pair
- One per axis (encoder, fusion), independent, both need retraining, each has a parameter-matched control.
