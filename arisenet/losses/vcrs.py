"""Visibility-Conditioned Relative Structure (VCRS) Loss, Section III-C Eq. (9)-(12)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VCRSLoss(nn.Module):
    """Instance-level visibility-conditioned relative structural supervision (Eq. 9-12)."""

    def __init__(
        self,
        min_box_pixels: int = 9,
        erode_px: int = 1,
        dilate_px: int = 5,
        tau: float = 0.85,
        delta_b: float = 0.15,
        kappa: float = 6.0,
        kappa_b: float = 12.0,
        sigma_min: float = 0.05,
        eps_v: float = 1e-4,
        eps_w: float = 1e-6,
    ) -> None:
        super().__init__()
        self.min_box_pixels = int(min_box_pixels)
        self.erode_px = int(erode_px)
        self.dilate_px = int(dilate_px)
        self.tau = float(tau)
        self.delta_b = float(delta_b)
        self.kappa = float(kappa)
        self.kappa_b = float(kappa_b)
        self.sigma_min = float(sigma_min)
        self.eps_v = float(eps_v)
        self.eps_w = float(eps_w)

    def forward(
        self,
        pred_ir: torch.Tensor,
        real_ir: torch.Tensor,
        batch_boxes: list[list[tuple[int, int, int, int]]],
    ) -> torch.Tensor:
        """Compute VCRS loss over annotated target bounding boxes.

        Args:
            pred_ir: Generated infrared tensor [B, 1, H, W] in [-1, 1] or [0, 1].
            real_ir: Ground-truth infrared tensor [B, 1, H, W] in the same range.
            batch_boxes: Per-image list of pixel boxes (x1, y1, x2, y2).
        """
        device = pred_ir.device
        dtype = pred_ir.dtype
        _, _, height, width = pred_ir.shape

        # Map [-1, 1] -> [0, 1] if needed
        pred = (pred_ir.float() + 1.0) * 0.5 if pred_ir.min() < -0.05 else pred_ir.float()
        real = (real_ir.float() + 1.0) * 0.5 if real_ir.min() < -0.05 else real_ir.float()

        weighted_sum = pred.new_tensor(0.0)
        weight_total = pred.new_tensor(0.0)

        for b_idx, boxes in enumerate(batch_boxes):
            if not boxes:
                continue
            union_mask = torch.zeros((height, width), dtype=torch.bool, device=device)
            for (x1, y1, x2, y2) in boxes:
                union_mask[max(0, y1):min(height, y2), max(0, x1):min(width, x2)] = True

            p_img = pred[b_idx, 0]
            r_img = real[b_idx, 0]

            for (x1, y1, x2, y2) in boxes:
                x1c, y1c = max(0, x1), max(0, y1)
                x2c, y2c = min(width, x2), min(height, y2)
                if (x2c - x1c) * (y2c - y1c) <= self.min_box_pixels:
                    continue

                # 1-pixel eroded interior E_j
                ex1 = min(x2c - 1, x1c + self.erode_px)
                ey1 = min(y2c - 1, y1c + self.erode_px)
                ex2 = max(ex1 + 1, x2c - self.erode_px)
                ey2 = max(ey1 + 1, y2c - self.erode_px)

                # 5-pixel dilated surrounding background ring B_j excluding all targets
                rx1, ry1 = max(0, x1c - self.dilate_px), max(0, y1c - self.dilate_px)
                rx2, ry2 = min(width, x2c + self.dilate_px), min(height, y2c + self.dilate_px)
                ring_mask = ~union_mask[ry1:ry2, rx1:rx2]
                if not ring_mask.any():
                    continue

                p_ring = p_img[ry1:ry2, rx1:rx2][ring_mask]
                r_ring = r_img[ry1:ry2, rx1:rx2][ring_mask]

                # Local background statistics (detach generated background stats per Eq. 9)
                mu_p = p_ring.mean().detach()
                std_p = p_ring.std(unbiased=False).clamp_min(self.sigma_min).detach()
                mu_r = r_ring.mean().detach()
                std_r = r_ring.std(unbiased=False).clamp_min(self.sigma_min).detach()

                s_p = (p_img[ey1:ey2, ex1:ex2] - mu_p) / std_p
                s_r = (r_img[ey1:ey2, ex1:ex2] - mu_r) / std_r

                # Visibility ratio v_j and background deviation d_j (Eq. 10)
                with torch.no_grad():
                    c_p = s_p.mean().abs()
                    c_r = s_r.mean().abs()
                    v_j = (c_p + self.eps_v) / (c_r + self.eps_v)
                    d_j = (p_ring - r_ring).abs().mean()
                    # Adaptive instance weight a_j (Eq. 11, detached)
                    a_j = torch.sigmoid(self.kappa * (self.tau - v_j)) * torch.sigmoid(
                        self.kappa_b * (self.delta_b - d_j)
                    )

                ell_j = F.smooth_l1_loss(s_p, s_r, reduction="mean")
                weighted_sum = weighted_sum + a_j * ell_j
                weight_total = weight_total + a_j

        if weight_total.item() <= 0.0:
            return pred_ir.new_tensor(0.0, dtype=dtype)
        return (weighted_sum / weight_total.clamp_min(self.eps_w)).to(dtype=dtype)
