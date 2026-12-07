"""PDER Reliability Ranking Constraint (L_rank), Section III-B Eq. (8)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_background_ring(target_mask: torch.Tensor, radius: int = 7) -> torch.Tensor:
    """Dilate target mask by `radius` pixels and exclude all target regions."""
    mask = target_mask.float()
    r = max(1, int(radius))
    expanded = F.max_pool2d(mask, kernel_size=2 * r + 1, stride=1, padding=r)
    ring = (expanded - mask).clamp(0.0, 1.0)
    fallback = (1.0 - mask).clamp(0.0, 1.0)
    ring_mass = ring.sum(dim=(-2, -1), keepdim=True)
    return torch.where(ring_mass > 1e-6, ring, fallback)


class ReliabilityRankingLoss(nn.Module):
    """Encourages average target-conditioned reliability weight within targets
    to exceed that of the surrounding background ring by at least `margin` (Eq. 8).
    """

    def __init__(self, margin: float = 0.1, ring_radius: int = 7) -> None:
        super().__init__()
        self.margin = float(margin)
        self.ring_radius = int(ring_radius)

    def forward(self, lambda_t: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        mask = target_mask.float()
        if mask.shape[-2:] != lambda_t.shape[-2:]:
            mask = F.interpolate(mask, size=lambda_t.shape[-2:], mode="nearest")
        ring = build_background_ring(mask, radius=self.ring_radius)

        target_mass = mask.sum(dim=(-2, -1))
        ring_mass = ring.sum(dim=(-2, -1))
        target_mean = (lambda_t * mask).sum(dim=(-2, -1)) / target_mass.clamp_min(1e-6)
        ring_mean = (lambda_t * ring).sum(dim=(-2, -1)) / ring_mass.clamp_min(1e-6)

        penalty = F.relu(self.margin - target_mean + ring_mean)
        valid = (target_mass > 1e-6).to(dtype=penalty.dtype)
        return (penalty * valid).sum() / valid.sum().clamp_min(1.0)
