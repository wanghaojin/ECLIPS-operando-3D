"""Canvas expansion: the four channels are reflect-padded from output_size to compute_size before the network and the
forward model, and every result is centre-cropped back to output_size (vft.canvas_expand)."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# UNet_4 has 4× MaxPool2d(2); spatial size must stay even through 4 down/up stages.
UNET_SPATIAL_ALIGN = 16


def align_compute_size(
    compute_size: int,
    output_size: int,
    *,
    align: int = UNET_SPATIAL_ALIGN,
) -> int:
    """Round compute canvas up to a UNet-safe multiple of ``align`` (default 16)."""
    comp = max(int(compute_size), int(output_size) + 1)
    if comp % align != 0:
        comp = ((comp + align - 1) // align) * align
    return comp


def canvas_sizes(cfg: Dict[str, Any]) -> Tuple[int, int, str]:
    """(compute_size aligned to 16, output_size, pad_mode) of vft.canvas_expand."""
    ce = cfg["vft"]["canvas_expand"]
    out = int(ce["output_size"])
    comp = align_compute_size(int(ce["compute_size"]), out)
    return comp, out, str(ce.get("pad_mode", "reflect"))


def expand_bchw(
    x: torch.Tensor,
    compute_size: int,
    *,
    pad_mode: str = "reflect",
) -> torch.Tensor:
    """
    Symmetrically pad [B,C,H,W] to compute_size×compute_size (content centered).

    H,W must be <= compute_size; typically H=W=output_size (512).
    """
    _, _, h, w = x.shape
    comp = int(compute_size)
    if h > comp or w > comp:
        raise ValueError(f"expand_bchw: input {h}x{w} exceeds compute_size {comp}")
    if h == comp and w == comp:
        return x
    pad_h = comp - h
    pad_w = comp - w
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    mode = str(pad_mode).lower()
    if mode not in ("reflect", "replicate"):
        raise ValueError(f"expand_bchw: pad_mode must be reflect|replicate, got {mode!r}")
    return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode=mode)


def center_crop_bchw(x: torch.Tensor, output_size: int) -> torch.Tensor:
    """Center crop [B,C,H,W] to output_size×output_size."""
    _, _, h, w = x.shape
    out = int(output_size)
    if h == out and w == out:
        return x
    if h < out or w < out:
        raise ValueError(f"center_crop_bchw: {h}x{w} smaller than output_size {out}")
    m_y = (h - out) // 2
    m_x = (w - out) // 2
    return x[:, :, m_y : m_y + out, m_x : m_x + out]


def center_crop_chw_numpy(x: np.ndarray, output_size: int) -> np.ndarray:
    """Center crop [3,H,W] or [H,W] numpy array."""
    out = int(output_size)
    if x.ndim == 3:
        _, h, w = x.shape
        if h == out and w == out:
            return x
        m_y = (h - out) // 2
        m_x = (w - out) // 2
        return x[:, m_y : m_y + out, m_x : m_x + out]
    if x.ndim == 2:
        h, w = x.shape
        if h == out and w == out:
            return x
        m_y = (h - out) // 2
        m_x = (w - out) // 2
        return x[m_y : m_y + out, m_x : m_x + out]
    raise ValueError(f"center_crop_chw_numpy: expected 2D or 3D, got {x.ndim}D")


def crop_to_output_bchw(x: torch.Tensor, cfg: Dict[str, Any]) -> torch.Tensor:
    """Center crop tensor to vft.canvas_expand.output_size."""
    return center_crop_bchw(x, canvas_sizes(cfg)[1])


def canvas_expand_label(cfg: Dict[str, Any]) -> str:
    comp, out, mode = canvas_sizes(cfg)
    return f"compute={comp} output={out} margin={(comp - out) // 2} {mode}"
