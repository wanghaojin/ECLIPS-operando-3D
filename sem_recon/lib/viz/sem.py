"""SEM input visualization."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lib.pretrain.input_sem import ANGLES
from lib.viz.io import save_gray_u8


def save_sem_inputs(channels: Dict[int, np.ndarray], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ang in ANGLES:
        arr = channels[ang]
        title = f"SEM {ang}° min={arr.min():.1f} max={arr.max():.1f} mean={arr.mean():.1f}"
        save_gray_u8(out_dir / f"sem_{ang}.png", arr, vmin=0, vmax=255, title=title)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, ang in zip(axes.ravel(), ANGLES):
        arr = channels[ang]
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255, origin="upper")
        ax.set_title(f"{ang}°")
        ax.axis("off")
    fig.suptitle("Input SEM (0–255)")
    fig.tight_layout()
    fig.savefig(out_dir / "inputs_montage_2x2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
