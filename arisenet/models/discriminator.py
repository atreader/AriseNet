"""Multi-scale PatchGAN conditional discriminator."""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiScalePatchDiscriminator(nn.Module):
    """Multi-scale PatchGAN discriminator conditioned on [visible; infrared]."""

    def __init__(self, in_channels: int = 4, features: int = 64, num_scales: int = 3) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            self._build_single(in_channels, features) for _ in range(max(1, int(num_scales)))
        )
        self.downsample = nn.AvgPool2d(kernel_size=3, stride=2, padding=1, count_include_pad=False)

    @staticmethod
    def _block(in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def _build_single(self, in_ch: int, features: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, features, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            self._block(features, features * 2, stride=2),
            self._block(features * 2, features * 4, stride=2),
            self._block(features * 4, features * 8, stride=1),
            nn.Conv2d(features * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        cur = x
        for idx, disc in enumerate(self.discriminators):
            outputs.append(disc(cur))
            if idx + 1 < len(self.discriminators):
                cur = self.downsample(cur)
        return outputs
