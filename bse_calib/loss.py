# loss.py - stage-separated losses of the BSE calibration
"""
Losses of the three training phases (SI Note S8):

Phase 1:
  - Stage-1 brightness mean loss
  - Stage-1.5 global contrast loss
  - Stage-1.5 morphology-bin contrast loss
  - Stage-1.5 morphology-bin mean-preservation loss
  - bounded-gain regularization
  (image statistics only)

Phase 2:
  - normalized L1 between Stage-2 image and measured BSE target
  LUT smoothness and physics regularization are added in train.py.

Phase 3:
  - normalized MSE between final output and measured BSE target
  - regularization of the Stage-3 residual
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _per_image_mean(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1).mean(dim=1)


def _per_image_std(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(x.flatten(1).var(dim=1, unbiased=False) + 1e-8)


def _weighted_bin_stat_loss(
    a: torch.Tensor,
    b: torch.Tensor,
    bin_ids: torch.Tensor,
    n_bins: int,
    target_scale: float,
    stat: str,
    min_pixels: int = 128,
) -> torch.Tensor:
    """Weighted absolute difference of bin-wise mean or std."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    B = a.shape[0]
    device, dtype = a.device, a.dtype
    total = torch.zeros((), device=device, dtype=dtype)
    total_w = torch.zeros((), device=device, dtype=dtype)

    af = a.view(B, -1)
    bf = b.view(B, -1)
    idsf = bin_ids.view(B, -1)
    ts = max(float(target_scale), 1e-8)

    for bi in range(B):
        ids = idsf[bi]
        av = af[bi]
        bv = bf[bi]
        ones = torch.ones_like(av)

        count = torch.zeros(n_bins, device=device, dtype=dtype)
        sum_a = torch.zeros(n_bins, device=device, dtype=dtype)
        sum_b = torch.zeros(n_bins, device=device, dtype=dtype)
        count.scatter_add_(0, ids, ones)
        sum_a.scatter_add_(0, ids, av)
        sum_b.scatter_add_(0, ids, bv)

        valid = count >= float(min_pixels)
        if not torch.any(valid):
            continue

        mean_a = sum_a / count.clamp_min(1.0)
        mean_b = sum_b / count.clamp_min(1.0)
        if stat == "mean":
            diff = torch.abs(mean_a - mean_b) / ts
        elif stat == "std":
            sumsq_a = torch.zeros(n_bins, device=device, dtype=dtype)
            sumsq_b = torch.zeros(n_bins, device=device, dtype=dtype)
            sumsq_a.scatter_add_(0, ids, av * av)
            sumsq_b.scatter_add_(0, ids, bv * bv)
            var_a = sumsq_a / count.clamp_min(1.0) - mean_a * mean_a
            var_b = sumsq_b / count.clamp_min(1.0) - mean_b * mean_b
            std_a = torch.sqrt(torch.clamp(var_a, min=0.0) + 1e-8)
            std_b = torch.sqrt(torch.clamp(var_b, min=0.0) + 1e-8)
            diff = torch.abs(std_a - std_b) / ts
        else:
            raise ValueError(f"Unknown bin stat: {stat}")

        w = count / count[valid].sum().clamp_min(1.0)
        total = total + (w[valid] * diff[valid]).sum()
        total_w = total_w + torch.ones((), device=device, dtype=dtype)

    if total_w.item() == 0:
        return torch.zeros((), device=device, dtype=dtype)
    return total / total_w


class BSECalibLoss(torch.nn.Module):
    def __init__(
        self,
        target_scale: float = 255.0,
        # Phase 1 weights
        lambda_bright: float = 1.0,
        lambda_contrast_global: float = 1.0,
        lambda_contrast_bin: float = 1.0,
        lambda_mean_pres_bin: float = 1.0,
        lambda_gamma: float = 0.05,
        bin_min_pixels: int = 128,
        # Phase 3 weight of the residual regularization
        lambda_residual: float = 0.0,
    ):
        super().__init__()
        self.target_scale = float(target_scale)
        self.lambda_bright = float(lambda_bright)
        self.lambda_contrast_global = float(lambda_contrast_global)
        self.lambda_contrast_bin = float(lambda_contrast_bin)
        self.lambda_mean_pres_bin = float(lambda_mean_pres_bin)
        self.lambda_gamma = float(lambda_gamma)
        self.bin_min_pixels = int(bin_min_pixels)
        self.lambda_residual = float(lambda_residual)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
        stage1_out: Optional[torch.Tensor] = None,
        stage1_5_out: Optional[torch.Tensor] = None,
        stage2_out: Optional[torch.Tensor] = None,
        stage3_out: Optional[torch.Tensor] = None,
        stage15_gamma: Optional[torch.Tensor] = None,
        stage15_bin_ids: Optional[torch.Tensor] = None,
        n_morph_bins: Optional[int] = None,
        phase: str = "p1",
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ts = max(float(self.target_scale), 1e-8)
        phase = str(phase).lower()

        if phase == "p1":
            if stage1_out is None or stage1_5_out is None:
                raise ValueError("Phase 1 requires stage1_out and stage1_5_out")
            if stage15_gamma is None:
                raise ValueError("Phase 1 requires stage15_gamma")
            if stage15_bin_ids is None or n_morph_bins is None:
                raise ValueError("Phase 1 requires morphology bin ids")

            bright = torch.abs(_per_image_mean(stage1_out) - _per_image_mean(target)).mean() / ts
            contrast_global = torch.abs(_per_image_std(stage1_5_out) - _per_image_std(target)).mean() / ts
            contrast_bin = _weighted_bin_stat_loss(
                stage1_5_out, target, stage15_bin_ids, int(n_morph_bins), ts,
                stat="std", min_pixels=self.bin_min_pixels,
            )
            mean_pres_bin = _weighted_bin_stat_loss(
                stage1_5_out, stage1_out, stage15_bin_ids, int(n_morph_bins), ts,
                stat="mean", min_pixels=self.bin_min_pixels,
            )
            gamma_reg = ((stage15_gamma - 1.0) ** 2).mean()

            total = (
                self.lambda_bright * bright
                + self.lambda_contrast_global * contrast_global
                + self.lambda_contrast_bin * contrast_bin
                + self.lambda_mean_pres_bin * mean_pres_bin
                + self.lambda_gamma * gamma_reg
            )
            ld = {
                "bright": bright.item(),
                "contrast_global": contrast_global.item(),
                "contrast_bin": contrast_bin.item(),
                "mean_pres_bin": mean_pres_bin.item(),
                "gamma_reg": gamma_reg.item(),
                "total": total.item(),
            }
            return total, ld

        if phase == "p2":
            if stage2_out is None:
                raise ValueError("Phase 2 requires stage2_out")
            s2 = F.l1_loss(stage2_out / ts, target / ts)
            ld = {"s2_l1": s2.item(), "total": s2.item()}
            return s2, ld

        if phase == "p3":
            main = F.mse_loss(pred / ts, target / ts)
            total = main
            ld: Dict[str, float] = {"main": main.item()}
            if residual is not None and self.lambda_residual > 0:
                res_loss = ((residual / ts) ** 2).mean()
                total = total + self.lambda_residual * res_loss
                ld["res_reg"] = res_loss.item()
            ld["total"] = total.item()
            return total, ld

        raise ValueError(f"Unknown training phase: {phase}")
