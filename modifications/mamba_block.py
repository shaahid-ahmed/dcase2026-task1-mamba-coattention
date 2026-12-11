"""Pure-PyTorch bidirectional selective state-space (Mamba) encoder.

Used by Modification 1: a clip-level encoder that runs over HTS-AT's
pre-pool token grid (up to 96 steps/clip) and lets windows interact for the
first time. No CUDA kernel (``mamba-ssm``) dependency -- this is the
"pure-PyTorch selective scan" the proposal pre-registers as the default on
NYU HPC T4s, where building custom kernels is a headache not worth having
for a ~96-step sequence.

Padding is handled the way the spec requires: the input is zeroed (at the
embedding level, by the caller, and again here after the depthwise conv) for
every padded step, and the backward direction reverses only the *valid*
prefix of each sequence -- never the whole padded tensor -- so the backward
scan's first step is the true last valid token, not a padding token.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def reverse_valid(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse each sequence's valid prefix in place; padding stays at the tail.

    x: (B, L, ...) ; lengths: (B,) long, 1 <= lengths[b] <= L.
    out[b, t] = x[b, lengths[b] - 1 - t] for t < lengths[b], else x[b, t] (padding, unused downstream).
    """
    b, l = x.shape[0], x.shape[1]
    device = x.device
    idx = torch.arange(l, device=device).unsqueeze(0).expand(b, l)  # (B, L)
    lengths = lengths.to(device=device).unsqueeze(1)  # (B, 1)
    valid = idx < lengths
    reversed_idx = (lengths - 1 - idx).clamp(min=0)
    gather_idx = torch.where(valid, reversed_idx, idx)
    extra_dims = x.dim() - 2
    gather_idx = gather_idx.view(b, l, *([1] * extra_dims)).expand_as(x)
    return torch.gather(x, 1, gather_idx)


def lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B,) lengths -> (B, L) bool mask, True at valid (non-padding) positions."""
    idx = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return idx < lengths.unsqueeze(1)


class SelectiveSSM(nn.Module):
    """One directional selective-scan block (the S6 recurrence), pure PyTorch.

    Sequential scan over time (O(L) python-level steps). At L <= 96 this is
    cheap; it trades the custom CUDA kernel's throughput for zero build
    dependencies, which is the point on a shared HPC node.
    """

    def __init__(self, d_inner: int, d_state: int = 16, dt_rank: int | None = None) -> None:
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank or max(1, d_inner // 16)

        # Per-channel log-spaced A (the "selective" S4D-real init), kept negative via -exp.
        a = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(d_inner))

        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)
        dt_init_std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        ).clamp(min=1e-4)
        inv_softplus_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_softplus_dt)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_inner); valid_mask: (B, L) bool, True = real (non-padding) step."""
        b, l, _ = x.shape
        a = -torch.exp(self.A_log.float())  # (d_inner, d_state), strictly negative

        x_dbl = self.x_proj(x)  # (B, L, dt_rank + 2*d_state)
        dt, bmat, cmat = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))  # (B, L, d_inner)

        mask = valid_mask.to(dtype=x.dtype).unsqueeze(-1)  # (B, L, 1)
        x = x * mask
        dt = dt * mask  # a padded step's dt=0 freezes the recurrence: h_t = h_{t-1} exactly.

        delta_a = torch.exp(dt.unsqueeze(-1) * a)  # (B, L, d_inner, d_state)
        delta_bx = dt.unsqueeze(-1) * bmat.unsqueeze(2) * x.unsqueeze(-1)  # (B, L, d_inner, d_state)

        h = x.new_zeros(b, self.d_inner, self.d_state)
        ys = []
        for t in range(l):
            h = delta_a[:, t] * h + delta_bx[:, t]
            y_t = torch.einsum("bdn,bn->bd", h, cmat[:, t])
            ys.append(y_t)
        y = torch.stack(ys, dim=1)  # (B, L, d_inner)
        y = y + x * self.D
        return y


class MambaBlock(nn.Module):
    """One Mamba block: in-proj -> depthwise causal conv -> SiLU -> SSM -> gated out-proj."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, conv_kernel: int = 4) -> None:
        super().__init__()
        d_inner = expand * d_model
        self.d_inner = d_inner
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=conv_kernel, groups=d_inner, padding=conv_kernel - 1, bias=True
        )
        self.ssm = SelectiveSSM(d_inner, d_state=d_state)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.conv_kernel = conv_kernel

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, L, d_model); valid_mask: (B, L) bool."""
        l = x.shape[1]
        xz = self.in_proj(x)
        x_in, z = xz.chunk(2, dim=-1)

        x_in = x_in * valid_mask.to(dtype=x_in.dtype).unsqueeze(-1)  # zero padding before the conv
        x_conv = self.conv1d(x_in.transpose(1, 2))[..., :l].transpose(1, 2)
        x_conv = x_conv * valid_mask.to(dtype=x_conv.dtype).unsqueeze(-1)  # and again after it
        x_conv = F.silu(x_conv)

        y = self.ssm(x_conv, valid_mask)
        y = y * F.silu(z)
        return self.out_proj(y)


class BiMambaBlock(nn.Module):
    """A forward + backward MambaBlock pair, summed. One of the ``mamba_layers`` in M1."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, conv_kernel: int = 4) -> None:
        super().__init__()
        self.fwd = MambaBlock(d_model, d_state=d_state, expand=expand, conv_kernel=conv_kernel)
        self.bwd = MambaBlock(d_model, d_state=d_state, expand=expand, conv_kernel=conv_kernel)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        fwd_out = self.fwd(x, valid_mask)

        x_rev = reverse_valid(x, lengths)
        mask_rev = reverse_valid(valid_mask.unsqueeze(-1), lengths).squeeze(-1)
        bwd_out_rev = self.bwd(x_rev, mask_rev)
        bwd_out = reverse_valid(bwd_out_rev, lengths)  # reversing a reversal restores order

        return residual + fwd_out + bwd_out


class BiMambaEncoder(nn.Module):
    """Modification 1's clip-level encoder: LayerNorm+Linear in-projection, then
    ``num_layers`` BiMambaBlocks over the HTS-AT token grid, masked, zero-initialized
    residual read-out into CLAP's own audio embedding space.
    """

    def __init__(
        self,
        token_dim: int,
        d_model: int = 256,
        num_layers: int = 4,
        d_state: int = 16,
        expand: int = 2,
        conv_kernel: int = 4,
        clap_audio_dim: int = 512,
    ) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(token_dim)
        self.in_proj = nn.Linear(token_dim, d_model)
        self.layers = nn.ModuleList(
            BiMambaBlock(d_model, d_state=d_state, expand=expand, conv_kernel=conv_kernel)
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Gated attention pooling: a learned query attends over the token sequence.
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_proj = nn.Linear(d_model, d_model)

        # Zero-initialized residual: at init, this contributes exactly 0, so the
        # untrained model reproduces B0 exactly (same property M1 promises in the spec).
        self.readout = nn.Linear(d_model, clap_audio_dim)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def encode_sequence(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Just the Mamba stack, before pooling/readout: (B, L, token_dim) ->
        (B, L, d_model). What Modification 2 reuses as its audio token stream."""
        l = tokens.shape[1]
        valid_mask = lengths_to_mask(lengths, l)
        x = self.in_proj(self.in_norm(tokens))
        for layer in self.layers:
            x = layer(x, valid_mask, lengths)
        return self.final_norm(x)

    def pool_and_readout(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """(B, L, d_model) -> (B, clap_audio_dim) correction, via attention pooling."""
        valid_mask = lengths_to_mask(lengths, x.shape[1])
        attn_logits = (x * self.pool_query).sum(-1)  # (B, L)
        attn_logits = attn_logits.masked_fill(~valid_mask, float("-inf"))
        attn_weights = torch.softmax(attn_logits, dim=-1).unsqueeze(-1)
        pooled = (attn_weights * self.pool_proj(x)).sum(dim=1)  # (B, d_model)
        return self.readout(pooled)

    def forward(
        self,
        tokens: torch.Tensor,
        lengths: torch.Tensor,
        clap_audio_embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """tokens: (B, L, token_dim) padded clip-level token grid (<=96 steps).
        lengths: (B,) valid step counts. clap_audio_embedding: (B, clap_audio_dim),
        CLAP's own pooled audio embedding for this clip (the thing we add a correction to).

        Returns (corrected_audio_embedding, token_sequence_after_mamba) -- the
        second output is what Modification 2 reuses as its audio token stream.
        """
        x = self.encode_sequence(tokens, lengths)
        correction = self.pool_and_readout(x, lengths)
        return clap_audio_embedding + correction, x
