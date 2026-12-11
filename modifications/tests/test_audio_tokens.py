from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from audio_tokens import (
    flatten_fine_grained_embedding,
    group_segment_sequences_by_clip,
    subsample_time_steps,
)


def test_flatten_channels_first():
    x = torch.randn(3, 768, 10, 4)  # (B, C, T, F)
    out = flatten_fine_grained_embedding(x)
    assert out.shape == (3, 10, 768)
    print("ok: flatten (B, C, T, F) -> (B, T, C)")


def test_flatten_channels_last():
    x = torch.randn(3, 10, 4, 768)  # (B, T, F, C)
    out = flatten_fine_grained_embedding(x)
    assert out.shape == (3, 10, 768)
    print("ok: flatten (B, T, F, C) -> (B, T, C)")


def test_flatten_bad_shape_raises():
    x = torch.randn(3, 10, 4)  # only 3D
    try:
        flatten_fine_grained_embedding(x)
        raise AssertionError("expected ValueError")
    except ValueError:
        print("ok: flatten raises loudly on an unexpected shape, instead of guessing")


def test_group_segments_single_segment_per_clip():
    # 2 clips, 1 segment each, steps=5, channels=3
    seg = torch.arange(2 * 5 * 3).reshape(2, 5, 3).float()
    batch_idx = torch.tensor([0, 1])
    tokens, lengths = group_segment_sequences_by_clip(seg, batch_idx, batch_size=2, max_steps=8)
    assert lengths.tolist() == [5, 5]
    assert torch.equal(tokens[0, :5], seg[0])
    assert torch.equal(tokens[1, :5], seg[1])
    assert torch.equal(tokens[0, 5:], torch.zeros(3, 3))
    print("ok: group_segments, one segment per clip, with padding")


def test_group_segments_multi_segment_per_clip():
    # clip 0 has 2 segments (long clip), clip 1 has 1 segment
    seg = torch.stack([torch.full((4, 2), float(i)) for i in range(3)])  # (3, 4, 2)
    batch_idx = torch.tensor([0, 0, 1])  # segments 0,1 -> clip 0; segment 2 -> clip 1
    tokens, lengths = group_segment_sequences_by_clip(seg, batch_idx, batch_size=2, max_steps=10)
    assert lengths.tolist() == [8, 4]
    assert torch.equal(tokens[0, :4], seg[0])
    assert torch.equal(tokens[0, 4:8], seg[1])
    assert torch.equal(tokens[1, :4], seg[2])
    print("ok: group_segments concatenates multiple segments per clip in order")


def test_group_segments_truncates_at_max_steps():
    seg = torch.full((2, 10, 2), 1.0)
    batch_idx = torch.tensor([0, 0])
    tokens, lengths = group_segment_sequences_by_clip(seg, batch_idx, batch_size=1, max_steps=12)
    assert lengths.item() == 12  # 20 available steps, clamped to max_steps
    print("ok: group_segments truncates a clip's tokens at max_steps")


def test_flatten_already_flattened_3d():
    # The exact shape a real Kaggle run hit: (num_segments=27, steps=1024, C=768),
    # already time*freq-flattened by this laion_clap version -- no 4D grid to split.
    x = torch.randn(27, 1024, 768)
    out = flatten_fine_grained_embedding(x)
    assert out.shape == (27, 1024, 768)
    assert torch.equal(out, x)  # pass-through, no reshape/average applied
    print("ok: flatten passes through an already-(B, steps, C) 3D tensor unchanged")


def test_flatten_3d_channels_first():
    x = torch.randn(5, 768, 40)  # (B, C, steps)
    out = flatten_fine_grained_embedding(x)
    assert out.shape == (5, 40, 768)
    print("ok: flatten (B, C, steps) -> (B, steps, C)")


def test_flatten_3d_bad_shape_raises():
    x = torch.randn(5, 10, 20)  # neither axis matches a known channel dim
    try:
        flatten_fine_grained_embedding(x)
        raise AssertionError("expected ValueError")
    except ValueError:
        print("ok: flatten raises on a 3D tensor with no recognizable channel axis")


def test_subsample_time_steps_noop_when_short_enough():
    x = torch.randn(2, 20, 4)
    out = subsample_time_steps(x, 32)
    assert out.shape == (2, 20, 4)
    assert torch.equal(out, x)
    print("ok: subsample_time_steps is a no-op when T <= target")


def test_subsample_time_steps_spans_whole_segment():
    # 1024 steps -> 32: first and last original steps must both survive, so a
    # clip-level concatenation of multiple segments still covers the whole clip
    # instead of only ever the start.
    x = torch.arange(1024).view(1, 1024, 1).float()
    out = subsample_time_steps(x, 32)
    assert out.shape == (1, 32, 1)
    assert out[0, 0, 0].item() == 0.0
    assert out[0, -1, 0].item() == 1023.0
    assert out[0, :, 0].tolist() == sorted(out[0, :, 0].tolist())  # monotonically increasing
    print("ok: subsample_time_steps spans the full segment, first-to-last")


def test_subsampled_segments_fit_the_clip_budget():
    # The actual bug this fixes: 3 segments x 1024 raw steps must not blow
    # through a 96-step clip budget and silently drop segments 2 and 3.
    PER_SEGMENT_STEPS = 32
    MAX_AUDIO_STEPS = 96
    raw_segments = torch.randn(3, 1024, 768)
    subsampled = subsample_time_steps(raw_segments, PER_SEGMENT_STEPS)
    assert subsampled.shape == (3, 32, 768)
    batch_idx = torch.tensor([0, 0, 0])  # all 3 segments belong to the same clip
    tokens, lengths = group_segment_sequences_by_clip(
        subsampled, batch_idx, batch_size=1, max_steps=MAX_AUDIO_STEPS
    )
    assert lengths.item() == 96, "all 3 segments should survive (32*3=96), none silently dropped"
    print("ok: 3 subsampled segments (32 steps each) exactly fill the 96-step clip budget")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
    print(f"\n{len(tests)} tests passed.")
