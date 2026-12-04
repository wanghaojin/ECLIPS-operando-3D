"""Differentiable intensity forward model: VSA-only (intensity_mode vsa_only) or VFT with occlusion (vft).

vsa_only: intensity = n . v_a, with v_a the VSA-integrated direction vector of the quadrant at azimuth a.
vft: the VFT predicts the exposure angle (EA) of every emission direction once per pixel (its input is the normal
patch only); each azimuth's rotated VSA, angular weights and directions are folded into one (P*P, 3) matrix. The
network runs on chunks of ~chunk_pixels pixels, and under autograd each chunk is recomputed in the backward pass
(activation checkpointing), so that only the network activations of one chunk are held in memory. The normal map is
vacuum-padded once as a whole (as in the VFT training).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from VFT.utils import SolidAnglePrecompute
from VFT.vft_model import VFTransformer

# Pixels per VFT network call (memory per pixel with recomputation: ~2.4 MB at vf_size 65).
DEFAULT_CHUNK_PIXELS = 2048


def load_vft_model(
    ckpt_path: str | Path,
    phi_num: int = 100,
    device: torch.device | None = None,
) -> VFTransformer:
    """Frozen VFT of a train_vft.py checkpoint; model.train_cfg holds the training settings (vf_size, pad, ...)."""
    device = device or torch.device("cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["CFG"]
    model = VFTransformer(
        phi_num=phi_num,
        in_ch=3,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.train_cfg = dict(cfg)
    return model


def vsa_intensity_from_normal(normal_bchw: torch.Tensor, pre: SolidAnglePrecompute, phi_num: int = 100) -> torch.Tensor:
    """
    VSA as intersection: intensity = sum_{i,j} vsa(i,j) * dot(n, dir) * w_theta.
    Per-pixel center normal only. Output [1,1,H,W].

    The sum is linear in n (no clamping), so it equals n . v with the VSA-integrated direction vector
    v = sum_{i,j} vsa(i,j) * w_theta(i) * dir(i,j), computed once per call. The directions are already rotated to the
    azimuth of `pre` (build_precompute).
    """
    device = normal_bchw.device
    dtype = normal_bchw.dtype
    phi = int(phi_num)
    dirs_pp = pre.directions.to(device=device, dtype=dtype)
    wt = pre.w_theta.to(device=device, dtype=dtype).view(phi, 1)
    m = pre.vsa_mask.to(device=device, dtype=dtype)
    v = ((m * wt)[..., None] * dirs_pp).sum(dim=(0, 1))          # (3,)
    return torch.einsum("chw,c->hw", normal_bchw[0], v)[None, None]


def vsa_matrix(pre: SolidAnglePrecompute, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """(P*P, 3) matrix A of one azimuth such that intensity = sum_k EA_k * (A_k . n) for an EA in the EA frame.

    Row k sums vsa(c) * w_theta(c) * dir(c) over the detector-frame cells c with ea_index[c] = k, i.e. the VSA of this
    azimuth rotated into the EA frame (nearest-cell map of ea_index_for_azimuth), with the angular weights and the
    detector directions folded in. Algebraically identical to sum_c EA[ea_index[c]] * vsa(c) * w_theta(c) * (n . dir(c))
    (the dot product is not clamped). Built once per precompute in float64 on the CPU (deterministic) and cached.
    """
    key = (str(device), dtype)
    cache = pre.__dict__.setdefault("_vsa_matrix_cache", {})
    if key not in cache:
        p = int(pre.vsa_mask.shape[0])
        m = pre.vsa_mask.detach().double().cpu()
        wt = pre.w_theta.detach().double().cpu().view(p, 1)
        d = pre.directions.detach().double().cpu()
        a = ((m * wt)[..., None] * d).reshape(p * p, 3)
        idx = getattr(pre, "ea_index", None)
        if idx is not None:
            a = torch.zeros_like(a).index_add_(0, idx.detach().cpu().long(), a)
        cache[key] = a.to(device=device, dtype=dtype)
    return cache[key]


def _vft_band(band_pad: torch.Tensor, center_n: torch.Tensor, model, a_all: torch.Tensor, vf: int,
              n_az: int) -> torch.Tensor:
    """Intensities (B, n_az) of one row band. band_pad: the band's rows of the padded map plus vf - 1 halo rows."""
    b = center_n.shape[0]
    patches = F.unfold(band_pad.unsqueeze(0), kernel_size=vf).squeeze(0).transpose(0, 1).reshape(b, 3, vf, vf)
    prob = torch.sigmoid(model(patches)).reshape(b, -1)  # EA (EA frame), the same for every azimuth
    v = (prob @ a_all).view(b, n_az, 3)                   # per azimuth: sum_k EA_k A_k
    return (v * center_n.unsqueeze(1)).sum(dim=-1)


def vft_intensities_from_normal(
    normal_bchw: torch.Tensor,
    model,
    pres: Sequence[SolidAnglePrecompute],
    vacuum_pad_normal,
    vf_size: int = 65,
    pad: int = 32,
    chunk_pixels: int = DEFAULT_CHUNK_PIXELS,
    recompute: bool = True,
) -> torch.Tensor:
    """
    Full VFT path for several azimuths at once: VF patch -> VFT EA (predicted once, in the EA frame, 270 deg) ->
    for each azimuth the VSA rotated into that frame and intersected with the EA, angular sum. Returns [1, A, H, W].

    The whole map is vacuum-padded once ((0, 0, 1) outside), so every pixel's patch holds its real neighbours, as in
    VFT. Chunks of ~chunk_pixels pixels (whole rows) go through the network; the chunking does not change
    the values. With autograd on, each chunk is recomputed in the backward pass (memory ~ one chunk).
    """
    vf, p = int(vf_size), int(pad)
    if vf != 2 * p + 1:
        raise ValueError(f"vf_size must be 2 * pad + 1 (got vf_size={vf}, pad={p})")
    _, _, h, w = normal_bchw.shape
    normal_t = normal_bchw[0]
    n_az = len(pres)
    a_all = torch.cat([vsa_matrix(pr, normal_t.device, normal_t.dtype) for pr in pres], dim=1)  # (P*P, 3A)
    normal_pad = vacuum_pad_normal(normal_t, pad=p)  # (3, H + 2p, W + 2p)
    rows = max(1, min(h, int(chunk_pixels) // max(1, w)))
    use_ckpt = recompute and torch.is_grad_enabled() and normal_t.requires_grad
    parts: List[torch.Tensor] = []
    for y0 in range(0, h, rows):
        y1 = min(h, y0 + rows)
        band = normal_pad[:, y0:y1 + 2 * p, :]
        center = normal_t[:, y0:y1, :].permute(1, 2, 0).reshape(-1, 3)
        if use_ckpt:
            parts.append(checkpoint(_vft_band, band, center, model, a_all, vf, n_az, use_reentrant=False))
        else:
            parts.append(_vft_band(band, center, model, a_all, vf, n_az))
    return torch.cat(parts, dim=0).t().reshape(1, n_az, h, w)


def intensities_from_normal(
    normal_bchw: torch.Tensor,
    bundle,
    pres: Sequence[SolidAnglePrecompute],
    vft_cfg: Dict[str, Any],
) -> torch.Tensor:
    """Intensity maps [1, len(pres), H, W] for several azimuths (one precompute each), dispatched by
    vft_cfg['intensity_mode']: 'vsa_only' | 'vft'."""
    mode = str(vft_cfg["intensity_mode"]).lower()
    phi_num = int(vft_cfg["phi_num"])

    if mode == "vsa_only":
        return torch.cat([vsa_intensity_from_normal(normal_bchw, pre, phi_num=phi_num) for pre in pres], dim=1)

    if mode != "vft":
        raise ValueError(f"Unknown vft.intensity_mode: {mode!r} (use 'vft' or 'vsa_only')")

    return vft_intensities_from_normal(
        normal_bchw,
        bundle.model,
        pres,
        bundle.vacuum_pad_normal,
        vf_size=int(vft_cfg["vf_size"]),
        pad=int(vft_cfg["pad"]),
        chunk_pixels=int(vft_cfg.get("chunk_pixels", DEFAULT_CHUNK_PIXELS)),
    )
