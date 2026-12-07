"""Dual-Branch Feature Extraction (DFE), Section III-A Eq. (1)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvNormAct, ResidualBlock, sobel_magnitude, stable_complex_phase


class StructureEncoder(nn.Module):
    """Extracts grayscale, Sobel edge, local contrast, and learned amplitude-phase cues."""

    def __init__(self, out_channels: int = 64, norm_mode: str = "instance") -> None:
        super().__init__()
        self.real_conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1)
        self.imag_conv = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1)
        self.project = nn.Sequential(
            ConvNormAct(8, out_channels, norm_mode=norm_mode),
            ResidualBlock(out_channels, norm_mode=norm_mode),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            gray = x_f.mean(dim=1, keepdim=True)
            edge = sobel_magnitude(gray)
            local_mean = F.avg_pool2d(gray, kernel_size=9, stride=1, padding=4)
            local_contrast = (gray - local_mean).abs()
            real = self.real_conv(x_f)
            imag = self.imag_conv(x_f)
            amplitude = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8).mean(dim=1, keepdim=True)
            phase = (stable_complex_phase(real, imag) / torch.pi).mean(dim=1, keepdim=True)
            psi = torch.cat([x_f, gray, edge, local_contrast, amplitude, phase], dim=1)
        return self.project(psi)


class DualBranchFeatureExtraction(nn.Module):
    """DFE: combines RGB appearance stem and StructureEncoder at full resolution (Eq. 1)."""

    def __init__(self, base_channels: int = 64, norm_mode: str = "instance") -> None:
        super().__init__()
        self.rgb_stem = nn.Sequential(
            ConvNormAct(3, base_channels, norm_mode=norm_mode),
            ResidualBlock(base_channels, norm_mode=norm_mode),
        )
        self.structure_encoder = StructureEncoder(base_channels, norm_mode=norm_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rgb_stem(x) + self.structure_encoder(x)
