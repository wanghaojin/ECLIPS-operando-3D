"""BSE panel with 7 columns: rendered intensity, Stage 1.5, Stage 2, Final, Target and the two error maps."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lib.viz.io import percentile_vmin_vmax


def _align_hw(arr: np.ndarray, ref_hw: tuple[int, int]) -> np.ndarray:
    """Resize 2D array to (H, W) (bilinear) when the sizes differ."""
    rh, rw = ref_hw
    if arr.shape == (rh, rw):
        return arr.astype(np.float32, copy=False)
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    t = torch.nn.functional.interpolate(
        t, size=(rh, rw), mode="bilinear", align_corners=False
    )
    return t[0, 0].cpu().numpy()


@torch.no_grad()
def export_bse_panel(
    sim: np.ndarray,
    stage1_5: np.ndarray,
    stage2: np.ndarray,
    final: np.ndarray,
    target: np.ndarray,
    out_path: str | Path,
    metrics: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    ref_hw = final.shape
    target = _align_hw(target, ref_hw)
    sim = _align_hw(sim, ref_hw)
    stage1_5 = _align_hw(stage1_5, ref_hw)
    stage2 = _align_hw(stage2, ref_hw)
    imgs = [sim, stage1_5, stage2, final, target]
    diffs = [np.abs(stage2 - target), np.abs(final - target)]
    titles = [
        "Sim (rendered intensity)",
        "Stage1.5",
        "Stage2",
        "Final",
        "Target (input SEM)",
        "|S2 - Target|",
        "|Final - Target|",
    ]
    # The rendered intensity (~0.1) enters Stage 1 at its raw scale, while later stages and the SEM target are on
    # the 0-255 gray scale, so the intensity gets its own display range.
    sim_vmin, sim_vmax = percentile_vmin_vmax(sim)
    vmin, vmax = percentile_vmin_vmax(
        np.concatenate([a.ravel() for a in imgs[1:]])
    )

    fig, axes = plt.subplots(1, 7, figsize=(21, 3.5))
    for ax, img, title in zip(axes, imgs + diffs, titles):
        if "Sim" in title:
            ax.imshow(
                img,
                cmap="gray",
                vmin=sim_vmin,
                vmax=sim_vmax,
                origin="upper",
            )
        elif "Target" in title or "Stage" in title or "Final" in title:
            ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax, origin="upper")
        else:
            m = max(float(img.max()), 1e-3)
            ax.imshow(img, cmap="hot", vmin=0, vmax=m, origin="upper")
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    l1_s2 = float(np.mean(np.abs(stage2 - target)))
    l1_fin = float(np.mean(np.abs(final - target)))
    fig.suptitle(f"L1 S2={l1_s2:.4f}  L1 Final={l1_fin:.4f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    out_metrics = {"l1_stage2": l1_s2, "l1_final": l1_fin}
    if metrics:
        out_metrics.update(metrics)
    return out_metrics


def run_bse_forward_panel(
    model: torch.nn.Module,
    intensity: np.ndarray,
    normal_3hw: np.ndarray,
    target: np.ndarray,
    out_png: Path,
    out_npy: Path,
) -> Dict[str, Any]:
    device = next(model.parameters()).device
    sim = torch.from_numpy(intensity.astype(np.float32))[None, None].to(device)
    n = torch.from_numpy(normal_3hw.astype(np.float32))[None].to(device)
    tgt = target.astype(np.float32)
    inp = torch.cat([sim, n], dim=1)
    out, comp = model(inp, return_components=True)
    final = out[0, 0].cpu().numpy()
    np.save(out_npy, final.astype(np.float32))

    metrics = export_bse_panel(
        sim=intensity,
        stage1_5=comp["stage1_5_out"][0, 0].cpu().numpy(),
        stage2=comp["stage2_out"][0, 0].cpu().numpy(),
        final=final,
        target=tgt,
        out_path=out_png,
    )
    return metrics
