"""Pixel-wise Dual-Estimate Reconstruction (PDER), Section III-B Eq. (5)-(7)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvNormAct, ResidualBlock


def pder_fuse(
    base_ir: torch.Tensor,
    target_mean: torch.Tensor,
    base_reliability: torch.Tensor,
    target_reliability: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reliability-weighted pixel-wise fusion of base and target-conditioned estimates (Eq. 7)."""
    denom = (base_reliability + target_reliability).clamp_min(eps)
    return (base_reliability * base_ir + target_reliability * target_mean) / denom


class PixelwiseDualEstimateReconstruction(nn.Module):
    """PDER: decouples global background synthesis from local target refinement."""

    def __init__(
        self,
        base_channels: int = 64,
        norm_mode: str = "instance",
        fixed_weights: bool = False,
        disable_target_mean: bool = False,
    ) -> None:
        super().__init__()
        self.fixed_weights = bool(fixed_weights)
        self.disable_target_mean = bool(disable_target_mean)

        self.base_ir_head = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(base_channels, 1, kernel_size=7),
            nn.Tanh(),
        )
        self.target_mean_head = nn.Sequential(
            ConvNormAct(base_channels + 1, base_channels, norm_mode=norm_mode),
            ResidualBlock(base_channels, norm_mode=norm_mode),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_channels, 1, kernel_size=3),
            nn.Tanh(),
        )
        self.target_reliability_head = nn.Sequential(
            ConvNormAct(base_channels + 1, base_channels, norm_mode=norm_mode),
            ResidualBlock(base_channels, norm_mode=norm_mode),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_channels, 1, kernel_size=3),
        )
        self.base_reliability_head = nn.Sequential(
            ConvNormAct(base_channels, base_channels, norm_mode=norm_mode),
            ResidualBlock(base_channels, norm_mode=norm_mode),
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_channels, 1, kernel_size=3),
        )
        nn.init.zeros_(self.target_reliability_head[-1].weight)
        nn.init.constant_(self.target_reliability_head[-1].bias, -4.0)
        nn.init.zeros_(self.base_reliability_head[-1].weight)
        nn.init.constant_(self.base_reliability_head[-1].bias, 1.0)

    def forward(self, decoded: torch.Tensor, return_aux: bool = False):
        base_ir = self.base_ir_head(decoded)
        cond_in = torch.cat([decoded, base_ir], dim=1)
        target_mean = base_ir if self.disable_target_mean else self.target_mean_head(cond_in)

        if self.fixed_weights:
            base_rel = torch.ones_like(base_ir)
            target_rel = torch.ones_like(base_ir)
        else:
            base_rel = F.softplus(self.base_reliability_head(decoded)).clamp(max=8.0) + 1e-6
            target_rel = F.softplus(self.target_reliability_head(cond_in)).clamp(max=8.0) + 1e-6

        fused = pder_fuse(base_ir, target_mean, base_rel, target_rel).clamp(-1.0, 1.0)
        if not return_aux:
            return fused

        lambda_t = target_rel / (base_rel + target_rel).clamp_min(1e-6)
        return fused, {
            "base_ir": base_ir,
            "target_mean": target_mean,
            "base_reliability": base_rel,
            "target_reliability": target_rel,
            "lambda_t": lambda_t,
        }
