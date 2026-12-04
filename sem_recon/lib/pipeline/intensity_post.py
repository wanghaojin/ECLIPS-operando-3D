"""Clip the rendered intensity before the BSE calibration (per-map percentile winsorizing)."""
from __future__ import annotations

from typing import Any, Dict

import torch


def clip_intensity_outliers(
    intensity: torch.Tensor,
    vft_cfg: Dict[str, Any],
) -> torch.Tensor:
    """
    Winsorize intensity to [p_lo, p_hi] per map (per forward call), vft.intensity_outlier_clip.
    Bounds from detached stats so a few hot pixels do not dominate BSE / L_recon scale.
    Differentiable: clamp passes grad for interior values.
    """
    oc = vft_cfg["intensity_outlier_clip"]
    lo_p = float(oc["lo_percentile"])
    hi_p = float(oc["hi_percentile"])
    flat = intensity.detach().reshape(-1)
    if flat.numel() == 0:
        return intensity
    lo = torch.quantile(flat, lo_p / 100.0)
    hi = torch.quantile(flat, hi_p / 100.0)
    if not torch.isfinite(lo):
        lo = flat.min()
    if not torch.isfinite(hi):
        hi = flat.max()
    if hi <= lo:
        hi = lo + torch.tensor(1e-6, device=intensity.device, dtype=intensity.dtype)
    return intensity.clamp(lo, hi)
