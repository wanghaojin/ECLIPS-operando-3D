"""Plot of the Stage-2 look-up tables of a BSE calibration model (as in bse_calib/train.py)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


@torch.no_grad()
def save_lut_curves(
    model,
    save_path: str | Path,
    detector_azimuth_deg: float,
    histograms: dict | None = None,
) -> None:
    """
    Row 1: learned Stage-2 LUT curves (slope / dir_slope / curvature).
    Row 2 (only when histograms is given): per-x confidence from training histograms;
    a LUT without a histogram shows the text "no histogram" (as in bse_calib/train.py).
    """
    model.eval()
    curves = model.get_lut_curves()
    az = detector_azimuth_deg
    lut_names = [n for n in ("slope", "dir_slope", "curvature") if n in curves]
    n_luts = len(lut_names)
    if n_luts == 0:
        return

    n_rows = 2 if histograms is not None else 1
    fig, axes = plt.subplots(n_rows, n_luts, figsize=(7 * n_luts, 5.5 * n_rows))
    # Matplotlib returns 0d/1d axes for edge cases; normalize to [n_rows, n_luts].
    if n_rows == 1 and n_luts == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = np.asarray(axes).reshape(1, -1)
    elif n_luts == 1:
        axes = np.asarray(axes).reshape(-1, 1)
    else:
        axes = np.asarray(axes)

    for idx, name in enumerate(lut_names):
        ax = axes[0, idx]
        x, y = curves[name]
        kx, kv, _ks = curves[f"{name}_knots"]
        ax.plot(x, y, "b-", lw=2.5, label="learned LUT")
        ax.plot(kx, kv, "ro", ms=5, zorder=5, label="knot values")
        ax.axhline(0, color="gray", ls="-", alpha=0.3, lw=0.8)
        ax.set_title(f"{name} LUT (az={az:.0f}°)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

        if n_rows == 2:
            axc = axes[1, idx]
            if histograms is not None and name in histograms:
                bx, conf = histograms[name]
                axc.fill_between(bx, 0, conf, alpha=0.6, color="green", step="mid")
                axc.set_ylim(0, 1.05)
                axc.set_ylabel("confidence", fontsize=9)
            else:
                axc.text(
                    0.5,
                    0.5,
                    "no histogram",
                    ha="center",
                    va="center",
                    transform=axc.transAxes,
                )
            axc.grid(True, alpha=0.3)

    if n_rows == 2:
        fig.suptitle(
            f"Stage 2 LUTs (detector azimuth = {az:.0f}°)",
            fontsize=14,
            fontweight="bold",
            y=1.02,
        )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
