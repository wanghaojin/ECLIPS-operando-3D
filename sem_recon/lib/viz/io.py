"""Generic image I/O for viz."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_gray_u8(
    path: str | Path,
    arr: np.ndarray,
    vmin: float | None = None,
    vmax: float | None = None,
    title: str = "",
) -> None:
    x = np.squeeze(arr).astype(np.float32)
    if vmin is None:
        vmin = float(np.nanpercentile(x, 0.5))
    if vmax is None:
        vmax = float(np.nanpercentile(x, 99.5))
    if vmax <= vmin:
        vmax = vmin + 1.0
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    im = ax.imshow(x, cmap="gray", vmin=vmin, vmax=vmax, origin="upper")
    if title:
        ax.set_title(title)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def percentile_vmin_vmax(arr: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> tuple[float, float]:
    x = arr.astype(np.float64).ravel()
    return float(np.nanpercentile(x, lo)), float(np.nanpercentile(x, hi))
