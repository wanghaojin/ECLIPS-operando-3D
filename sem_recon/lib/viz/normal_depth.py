"""Normal and depth visualization."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def normal_to_rgb(normal_3hw: np.ndarray) -> np.ndarray:
    if normal_3hw.shape[0] != 3:
        raise ValueError(f"Expected [3,H,W], got {normal_3hw.shape}")
    vis = np.transpose((normal_3hw + 1.0) / 2.0, (1, 2, 0))
    return (np.clip(vis, 0, 1) * 255).astype(np.uint8)


def save_normal_rgb(path: str | Path, normal_3hw: np.ndarray) -> None:
    plt.imsave(path, normal_to_rgb(normal_3hw))


def depth_to_vis_u8(depth: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    z = depth.astype(np.float64)
    vmin, vmax = np.nanpercentile(z, lo), np.nanpercentile(z, hi)
    if vmax <= vmin:
        vmax = vmin + 1e-6
    z01 = np.clip((z - vmin) / (vmax - vmin), 0, 1)
    cmap = plt.get_cmap("viridis")
    rgba = cmap(z01)
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def save_depth_viridis(path: str | Path, depth: np.ndarray) -> None:
    plt.imsave(path, depth_to_vis_u8(depth))


def plot_loss_curve(history: list, out_path: str | Path, per_angle: dict | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    epochs = [h["epoch"] for h in history]
    ax.plot(epochs, [h["loss_total"] for h in history], label="L_recon total", lw=2)
    if per_angle and history and "per_angle" in history[0]:
        for ang in history[0]["per_angle"]:
            ax.plot(epochs, [h["per_angle"].get(str(ang), 0) for h in history], "--", label=f"angle {ang}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_normal_depth_montage(
    path: str | Path,
    sem_or_normal_rgb: np.ndarray,
    depth: np.ndarray,
    top_title: str = "normal",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(sem_or_normal_rgb)
    axes[0].set_title(top_title)
    axes[0].axis("off")
    axes[1].imshow(depth_to_vis_u8(depth))
    axes[1].set_title("depth (Poisson)")
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
