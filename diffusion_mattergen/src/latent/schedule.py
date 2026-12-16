"""Cosine variance-preserving schedule for the element latents, on continuous time t in [0, 1].

alpha_bar(t) = f(t) / f(0),  f(t) = cos^2(((t + s) / (1 + s)) * pi / 2)   (Nichol & Dhariwal; the
DiffCSP latent-type model uses the discrete version of the same curve). Training draws the
per-crystal t shared with coordinates and lattices; sampling evaluates it on the same t = k/K grid.
"""

import math

import torch
from torch import nn


class CosineLatentSchedule(nn.Module):
    def __init__(self, s=0.008, max_beta=0.999):
        super().__init__()
        if not (s > 0 and 0 < max_beta < 1):
            raise ValueError("Need s > 0 and 0 < max_beta < 1")
        self.register_buffer("s", torch.tensor(float(s)))
        self.register_buffer("max_beta", torch.tensor(float(max_beta)))

    def _f(self, t):
        s = self.s.to(t)
        return torch.cos((t + s) / (1 + s) * (math.pi / 2)).square()

    def alpha_bar(self, t):
        """t [B] -> alpha_bar [B] in [0, 1]; alpha_bar(0) = 1, alpha_bar(1) = 0 (up to rounding)."""
        return (self._f(t) / self._f(torch.zeros_like(t))).clamp(0.0, 1.0)
