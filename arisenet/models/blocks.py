"""Shared building blocks for AriseNet."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_norm(channels: int, mode: str = "instance") -> nn.Module:
    mode_key = str(mode).lower()
    if mode_key == "instance":
        return nn.InstanceNorm2d(channels)
    if mode_key == "group":
        groups = min(8, channels)
        while groups > 1 and channels % groups != 0:
            groups -= 1
        return nn.GroupNorm(groups, channels)
    if mode_key == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm mode: {mode}")


def sobel_magnitude(tensor: torch.Tensor) -> torch.Tensor:
    """Compute Sobel edge magnitude (matches original: zero padding, eps=1e-12)."""
    kx = tensor.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = tensor.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
    channels = tensor.shape[1]
    kx = kx.repeat(channels, 1, 1, 1)
    ky = ky.repeat(channels, 1, 1, 1)
    gx = F.conv2d(tensor, kx, padding=1, groups=channels)
    gy = F.conv2d(tensor, ky, padding=1, groups=channels)
    return torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-12)


def stable_complex_phase(real: torch.Tensor, imag: torch.Tensor, epsilon: float = 1e-4) -> torch.Tensor:
    """Numerically stable atan2 (matches original: shift real by +/- epsilon)."""
    eps = real.new_tensor(float(epsilon))
    safe_real = real + torch.where(real >= 0, eps, -eps)
    return torch.atan2(imag, safe_real)


class ConvNormAct(nn.Module):
    """Reflection-padded convolution + normalization + LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        norm_mode: str = "instance",
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.ReflectionPad2d(padding),
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False),
            make_norm(out_channels, norm_mode),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Two-layer reflection-padded residual refinement block."""

    def __init__(self, channels: int, norm_mode: str = "instance") -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=0, bias=False),
            make_norm(channels, norm_mode),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=0, bias=False),
            make_norm(channels, norm_mode),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class WindowAttentionBlock(nn.Module):
    """Local non-overlapping window self-attention (8x8 by default)."""

    def __init__(self, channels: int, window_size: int = 8) -> None:
        super().__init__()
        self.window = max(2, int(window_size))
        heads = max(1, min(8, channels // 16))
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.mlp_norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        pad_h = (self.window - height % self.window) % self.window
        pad_w = (self.window - width % self.window) % self.window
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        padded_h, padded_w = x.shape[-2:]
        windows = x.unfold(2, self.window, self.window).unfold(3, self.window, self.window)
        windows = windows.permute(0, 2, 3, 4, 5, 1).contiguous().view(-1, self.window * self.window, channels)
        normed = self.norm(windows)
        attended, _ = self.attention(normed, normed, normed, need_weights=False)
        windows = windows + attended
        windows = windows + self.mlp(self.mlp_norm(windows))
        windows = windows.view(
            batch,
            padded_h // self.window,
            padded_w // self.window,
            self.window,
            self.window,
            channels,
        )
        out = windows.permute(0, 5, 1, 3, 2, 4).contiguous().view(batch, channels, padded_h, padded_w)
        return out[:, :, :height, :width]
