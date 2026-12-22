"""Cross-Scale Detail Routing (CSDR) and Scale-Anchored Residual Update (SARU), Section III-A Eq. (2)-(4)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvNormAct, ResidualBlock, WindowAttentionBlock


class ScaleAnchoredResidualUpdate(nn.Module):
    """Single round of Scale-Anchored Residual Update (SARU) across four resolution branches."""

    def __init__(
        self,
        channels: list[int],
        window_size: int = 8,
        attention_branches: tuple[int, ...] = (1, 2),
        norm_mode: str = "instance",
    ) -> None:
        super().__init__()
        self.branch_blocks = nn.ModuleList(
            nn.Sequential(
                ResidualBlock(ch, norm_mode=norm_mode if idx == 0 else "instance"),
                WindowAttentionBlock(ch, window_size) if idx in attention_branches else nn.Identity(),
            )
            for idx, ch in enumerate(channels)
        )
        self.projections = nn.ModuleList(
            nn.ModuleList(
                nn.Identity() if src == dst else nn.Conv2d(channels[src], channels[dst], kernel_size=1)
                for src in range(len(channels))
            )
            for dst in range(len(channels))
        )
        self.gates = nn.ModuleList(
            nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(channels[dst] * 2, max(4, channels[dst] // 2), kernel_size=1),
                    nn.LeakyReLU(0.2, inplace=True),
                    nn.Conv2d(max(4, channels[dst] // 2), 1, kernel_size=1),
                    nn.Sigmoid(),
                )
                for _ in range(len(channels))
            )
            for dst in range(len(channels))
        )
        self.post = nn.ModuleList(
            ResidualBlock(ch, norm_mode=norm_mode if idx == 0 else "instance")
            for idx, ch in enumerate(channels)
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        refined = [block(feat) for block, feat in zip(self.branch_blocks, features)]
        updated: list[torch.Tensor] = []
        for dst, dst_feat in enumerate(refined):
            dst_size = dst_feat.shape[-2:]
            context_sum: torch.Tensor | None = None
            weight_sum: torch.Tensor | None = None
            for src, src_feat in enumerate(refined):
                if src == dst:
                    continue
                aligned = self.projections[dst][src](src_feat)
                if aligned.shape[-2:] != dst_size:
                    aligned = F.interpolate(aligned, size=dst_size, mode="bilinear", align_corners=False)
                gate = self.gates[dst][src](torch.cat([aligned, dst_feat], dim=1))
                weighted = aligned * gate
                context_sum = weighted if context_sum is None else context_sum + weighted
                weight_sum = gate if weight_sum is None else weight_sum + gate
            context_residual = context_sum / weight_sum.clamp_min(1e-6)
            updated.append(self.post[dst](dst_feat + self.residual_scale * context_residual))
        return updated


class CrossScaleDetailRouting(nn.Module):
    """CSDR: builds four parallel resolution branches (1x, 2x, 4x, 8x) and runs N SARU rounds."""

    def __init__(
        self,
        base_channels: int = 64,
        window_size: int = 8,
        num_rounds: int = 3,
        norm_mode: str = "instance",
    ) -> None:
        super().__init__()
        self.channels = [
            base_channels,
            base_channels * 3 // 2,
            base_channels * 2,
            base_channels * 3,
        ]
        self.to_scales = nn.ModuleList(
            nn.Identity()
            if idx == 0
            else nn.Sequential(
                nn.AvgPool2d(kernel_size=2**idx, stride=2**idx),
                ConvNormAct(base_channels, self.channels[idx]),
            )
            for idx in range(len(self.channels))
        )
        self.saru_rounds = nn.ModuleList(
            ScaleAnchoredResidualUpdate(self.channels, window_size=window_size, norm_mode=norm_mode)
            for _ in range(max(1, int(num_rounds)))
        )

    @property
    def out_channels(self) -> int:
        return sum(self.channels)

    def forward(self, high_res: torch.Tensor) -> torch.Tensor:
        features = [branch(high_res) for branch in self.to_scales]
        for saru in self.saru_rounds:
            features = saru(features)
        target_size = features[0].shape[-2:]
        aligned = [features[0]] + [
            F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            for feat in features[1:]
        ]
        return torch.cat(aligned, dim=1)
