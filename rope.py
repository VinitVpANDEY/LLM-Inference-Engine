from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from model import ModelArgs


def apply_rope_scaling(freqs: torch.Tensor, args: ModelArgs):
    wavelen = 2 * math.pi / freqs
    low_freq_wavelen = args.rope_original_max_position / args.rope_low_freq_factor
    high_freq_wavelen = args.rope_original_max_position / args.rope_high_freq_factor

    scaled = torch.where(wavelen > low_freq_wavelen, freqs / args.rope_scaling_factor, freqs)

    smooth = (args.rope_original_max_position / wavelen - args.rope_low_freq_factor) / (
        args.rope_high_freq_factor - args.rope_low_freq_factor
    )
    smoothed = (1 - smooth) * freqs / args.rope_scaling_factor + smooth * freqs
    is_medium = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
    return torch.where(is_medium, smoothed, scaled)


def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, device: str, args: ModelArgs):
    assert head_dim % 2 == 0, "Dimension must be divisible by 2"
    theta_numerator = torch.arange(0, head_dim, 2).float()
    theta = 1.0 / (args.rope_theta ** (theta_numerator / head_dim)).to(device)
    if args.use_scaled_rope:
        theta = apply_rope_scaling(theta, args)
    m = torch.arange(seq_len, device=device)
    freqs = torch.outer(m, theta).float()
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_complex


def apply_rotary_embeddings(x: torch.Tensor, freqs_complex: torch.Tensor, device: str):
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_complex = freqs_complex.unsqueeze(0).unsqueeze(2)
    x_rotated = x_complex * freqs_complex
    x_out = torch.view_as_real(x_rotated)
    x_out = x_out.reshape(*x.shape)
    return x_out.type_as(x).to(device)

