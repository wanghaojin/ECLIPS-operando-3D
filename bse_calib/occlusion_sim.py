# -*- coding: utf-8 -*-
"""VSA simulation with explicit occlusion by the surface (steep surfaces, where part of the VSA is shadowed).

S(p) = sum_c vis(p, c) (n(p) . u_c) w_c over the VSA cells c of the quadrant. vis follows the ray test of the
explicit BSE simulator: march from the pixel along u_c in unit steps, the ray is blocked if its height falls below
the surface at the rounded (row, col) position, and it escapes when it leaves the image. Heights are in pixel
units, so the pixel size enters only through h / pixel_size.

Used by make_sem_simulation.py --occlusion.
"""
from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from utils import compute_normal_from_depth  # noqa: E402

AFM_DIR = None   # AFM height maps {n}.npy in metres, 512 x 512; set by configure()
VSA_NPY = None   # VSA mask (100 x 100); set by configure()


DEV = torch.device("cuda")


def configure(afm_dir, vsa_npy):
    """Set the folder of the AFM height maps and the VSA mask file used by simulate()."""
    global AFM_DIR, VSA_NPY
    AFM_DIR, VSA_NPY = afm_dir, vsa_npy


def quadrant_dirs(angle, phi_deg):
    """VSA unit vectors and weights in the normal-map frame (x = column, y = row, z = up) for one quadrant.
    phi_deg: detector direction (azimuth) of the quadrant in that frame."""
    om = np.load(VSA_NPY).astype(bool); P = om.shape[0]; d = math.pi / P
    th, ph = np.meshgrid(np.arange(P) * d, np.arange(P) * d, indexing="ij")
    u = np.stack([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)], -1)[om]   # detector toward +x
    w = (np.sin(th + 0.5 * d) * d * d)[om]
    a = math.radians(phi_deg)  # rotation of the VSA about the beam axis
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return u @ R.T, w


@torch.no_grad()
def visibility(h_px, U, T=200):
    """vis[c, r, col] for heights h_px (H, W) in pixel units and directions U (C, 3)."""
    H, W = h_px.shape
    h = torch.as_tensor(h_px, device=DEV, dtype=torch.float64)
    vis = torch.ones((U.shape[0], H, W), device=DEV, dtype=torch.bool)
    hmax = float(h.max())
    for c, (ux, uy, uz) in enumerate(U):
        blocked = torch.zeros((H, W), device=DEV, dtype=torch.bool)
        for t in range(1, T + 1):
            dx, dy = int(round(t * ux)), int(round(t * uy))
            if abs(dx) >= W or abs(dy) >= H:
                break
            z = h + t * uz
            if float(z.min()) > hmax:
                break
            # surface height at (row + dy, col + dx); outside the image -> never blocks (ray escapes)
            hs = torch.full((H, W), -math.inf, device=DEV, dtype=torch.float64)
            r0, r1 = max(0, -dy), min(H, H - dy); c0, c1 = max(0, -dx), min(W, W - dx)
            hs[r0:r1, c0:c1] = h[r0 + dy:r1 + dy, c0 + dx:c1 + dx]
            blocked |= z < hs
        vis[c] = ~blocked
    return vis


def simulate(idx, angle, mpp, phi_deg):
    assert AFM_DIR and VSA_NPY, "call configure(afm_dir, vsa_npy) first"
    depth = np.load(os.path.join(AFM_DIR, f"{idx}.npy")).astype(np.float32)
    n = compute_normal_from_depth(torch.from_numpy(depth / mpp)).numpy().astype(np.float64)
    U, w = quadrant_dirs(angle, phi_deg)
    vis = visibility(depth.astype(np.float64) / mpp, U)
    dots = torch.einsum("ck,khw->chw", torch.as_tensor(U, device=DEV), torch.as_tensor(n, device=DEV))
    S = (vis.double() * dots * torch.as_tensor(w, device=DEV)[:, None, None]).sum(0).cpu().numpy()
    S_lin = np.tensordot((U * w[:, None]).sum(0), n, axes=(0, 0))
    return S, S_lin, int((~vis).any(0).sum().item())
