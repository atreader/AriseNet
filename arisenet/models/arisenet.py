"""AriseNet: Adaptive Reliability and Inter-Scale Exchange Network."""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import ConvNormAct, ResidualBlock
from .csdr import CrossScaleDetailRouting
from .dfe import DualBranchFeatureExtraction
from .pder import PixelwiseDualEstimateReconstruction


class AriseNet(nn.Module):
    """Complete AriseNet generator: DFE -> CSDR (SARU x3) -> Decoder -> PDER."""

    def __init__(
        self,
        base_channels: int = 64,
        window_size: int = 8,
        saru_rounds: int = 3,
        norm_mode: str = "instance",
        fixed_pder_weights: bool = False,
        disable_target_mean: bool = False,
    ) -> None:
        super().__init__()
        self.dfe = DualBranchFeatureExtraction(base_channels=base_channels, norm_mode=norm_mode)
        self.csdr = CrossScaleDetailRouting(
            base_channels=base_channels,
            window_size=window_size,
            num_rounds=saru_rounds,
            norm_mode=norm_mode,
        )
        self.decoder = nn.Sequential(
            ConvNormAct(self.csdr.out_channels, base_channels * 2),
            ResidualBlock(base_channels * 2),
            ConvNormAct(base_channels * 2, base_channels),
            ResidualBlock(base_channels),
        )
        self.pder = PixelwiseDualEstimateReconstruction(
            base_channels=base_channels,
            norm_mode=norm_mode,
            fixed_weights=fixed_pder_weights,
            disable_target_mean=disable_target_mean,
        )

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        high_res = self.dfe(x)
        routed = self.csdr(high_res)
        decoded = self.decoder(routed)
        return self.pder(decoded, return_aux=return_aux)
