"""Poisson depth reconstruction from a normal map [3, H, W].

Least-squares normal integration with the natural (homogeneous-Neumann) boundary condition:

    minimise  sum_horizontal (z[y, x+1] - z[y, x] - gx[y, x])^2
            + sum_vertical   (z[y+1, x] - z[y, x] - gy[y, x])^2,

where p = -nx / nz and q = -ny / nz are the normal-derived gradients (x = column index to the
right, y = row index downward) and gx, gy are their averages on the pixel edges. The normal
equations are the five-point discrete Poisson equation. Inside the image the right-hand side is
the central-difference divergence of (p, q). At the image border the stencil only uses in-domain
neighbours, so the solution depends only on the normals inside the image. The height gauge is fixed by
z[0, 0] = 0. Heights are in units of the lateral pixel size.
"""
from __future__ import annotations

import numpy as np
from scipy.fft import dctn, idctn


def normals_to_gradients(normal_map: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """p = dz/dx = -nx/nz, q = dz/dy = -ny/nz, with |nz| bounded below by eps (sign kept)."""
    nx = normal_map[0].astype(np.float64)
    ny = normal_map[1].astype(np.float64)
    nz = normal_map[2].astype(np.float64)
    nz = np.where(np.abs(nz) < eps, np.where(nz < 0, -eps, eps), nz)
    p = -nx / nz
    q = -ny / nz
    p[~np.isfinite(p)] = 0.0
    q[~np.isfinite(q)] = 0.0
    return p, q


def _normal_equation_rhs(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """b = D^T g of the least-squares problem (g = edge averages of p and q)."""
    h, w = p.shape
    gx = 0.5 * (p[:, :-1] + p[:, 1:])          # target for z[:, 1:] - z[:, :-1]
    gy = 0.5 * (q[:-1, :] + q[1:, :])          # target for z[1:, :] - z[:-1, :]
    b = np.zeros((h, w), dtype=np.float64)
    b[:, 1:] += gx
    b[:, :-1] -= gx
    b[1:, :] += gy
    b[:-1, :] -= gy
    return b


def integrate_gradients(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Least-squares integration of a gradient field (p = dz/dx, q = dz/dy) with z[0, 0] = 0.

    Solved exactly with the 2D DCT-II, which diagonalises the free-end (natural-boundary) grid Laplacian
    kron(I, L_w) + kron(L_h, I) (eigenvalues 2 - 2 cos(pi k / n)).
    """
    h, w = p.shape
    if h * w <= 1:
        return np.zeros((h, w), dtype=np.float64)
    b = _normal_equation_rhs(p, q)
    lam = (2.0 - 2.0 * np.cos(np.pi * np.arange(h) / h))[:, None] + (2.0 - 2.0 * np.cos(np.pi * np.arange(w) / w))[None, :]
    lam[0, 0] = 1.0                              # null space (constants); b has no constant component
    zc = dctn(b, type=2, norm="ortho") / lam
    zc[0, 0] = 0.0
    z = idctn(zc, type=2, norm="ortho")
    return z - z[0, 0]                           # gauge: z[0, 0] = 0


def poisson_reconstruct(normal_map: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Height (float32, pixel units, z[0, 0] = 0) of a unit-normal map [3, H, W]."""
    if normal_map.ndim != 3 or normal_map.shape[0] != 3:
        raise ValueError(f"Expected [3,H,W], got {normal_map.shape}")
    p, q = normals_to_gradients(normal_map, eps=eps)
    return integrate_gradients(p, q).astype(np.float32)
