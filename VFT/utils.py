# utils.py - normals, vision-field patches and the emission-direction grid of the VSA
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F


# =========================
# Repro / misc
# =========================
def set_seed(seed: int = 42) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_npy(path: str, mmap: bool = False):
    if mmap:
        return np.load(path, mmap_mode="r")
    return np.load(path)


# =========================
# Depth -> Normal (Scharr)
# =========================
def compute_normal_map_from_depth(depth_hw: torch.Tensor) -> torch.Tensor:
    """
    depth_hw: (H, W) float32
    return:   (3, H, W) float32  (nx, ny, nz)
    """
    device = depth_hw.device
    depth_hw = depth_hw.float()

    scharr_kernel_x = torch.tensor(
        [[[[ -3, 0, 3],
           [-10, 0,10],
           [ -3, 0, 3]]]], dtype=torch.float32, device=device
    ) / 32.0

    scharr_kernel_y = torch.tensor(
        [[[[ -3,-10, -3],
           [  0,  0,  0],
           [  3, 10,  3]]]], dtype=torch.float32, device=device
    ) / 32.0

    depth_4d = depth_hw.unsqueeze(0).unsqueeze(0)          # 1×1×H×W
    depth_4d = F.pad(depth_4d, (1, 1, 1, 1), mode='replicate')

    gx = F.conv2d(depth_4d, scharr_kernel_x).squeeze(0).squeeze(0)  # H×W
    gy = F.conv2d(depth_4d, scharr_kernel_y).squeeze(0).squeeze(0)  # H×W

    ones = torch.ones_like(gx)
    normal = torch.stack([-gx, -gy, ones], dim=0)          # 3×H×W
    normal = F.normalize(normal, p=2, dim=0)
    return normal


def depth_npy_to_normal(depth_npy: np.ndarray, pixel_size: float, device: str) -> torch.Tensor:
    """
    depth_npy: (H, W), meters
    pixel_size: meters / pixel
    return: (3, H, W) torch.float32
    """
    depth_t = torch.from_numpy(depth_npy.astype(np.float32)).to(device)
    depth_t = depth_t / float(pixel_size)  # essential: heights in units of pixels
    return compute_normal_map_from_depth(depth_t)


# =========================
# Vacuum padding for VF patches
# =========================
def vacuum_pad_normal(normal_3hw: torch.Tensor, pad: int) -> torch.Tensor:
    """
    normal_3hw: (3,H,W)
    vacuum padding: (0,0,1) outside
    return: (3, H+2p, W+2p)
    """
    _, H, W = normal_3hw.shape
    Hp, Wp = H + 2*pad, W + 2*pad
    out = torch.zeros((3, Hp, Wp), device=normal_3hw.device, dtype=normal_3hw.dtype)
    out[2, :, :] = 1.0
    out[:, pad:pad+H, pad:pad+W] = normal_3hw
    return out


def extract_vf_patch(normal_pad_3hw: torch.Tensor, x: int, y: int, vf_size: int = 65, pad: int = 32) -> torch.Tensor:
    """
    normal_pad_3hw: (3, H+2p, W+2p)
    x,y: coordinates in the original map (H,W)
    return: (3, vf_size, vf_size)
    """
    # coordinates in the padded map
    xp = x + pad
    yp = y + pad
    r = vf_size // 2
    patch = normal_pad_3hw[:, xp - r: xp + r + 1, yp - r: yp + r + 1]
    return patch


# =========================
# Directions + weights (exactly as in the explicit simulation, ea.py)
# =========================
@dataclass
class SolidAnglePrecompute:
    directions: torch.Tensor   # (P,P,3)
    w_theta: torch.Tensor      # (P,)
    vsa_mask: torch.Tensor     # (P,P) float32 0/1
    ea_index: Optional[torch.Tensor] = None   # (P*P,) long: detector-frame cell of this azimuth -> EA-grid cell


# Frame of the EA labels and of the VFT output (ea.py: azimuth_angle_degree = 270).
EA_AZIMUTH_DEGREE = 270.0


def ea_index_for_azimuth(
    phi_num: int,
    azimuth_angle_degree: float,
    ea_azimuth_degree: float = EA_AZIMUTH_DEGREE,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Occlusion depends only on the sample, so EA is predicted once, in the frame of ea_azimuth_degree:
    EA(i',j') is the visibility of direction R(ea) d(i',j').
    A detector quadrant at azimuth a collects direction R(a) d(i,j) in cell (i,j) of its VSA. The
    visibility of that direction is EA at the cell (i',j') with d(i',j') = R(a - ea) d(i,j); that is,
    the VSA is rotated first and then intersected with the EA (nearest cell on the theta/phi grid).
    Returns flat indices (P*P,) into the EA grid; identity at a == ea.
    """
    P = int(phi_num)
    b = math.radians(float(azimuth_angle_degree) - float(ea_azimuth_degree))
    if abs(math.remainder(b, 2.0 * math.pi)) < 1e-12:
        return torch.arange(P * P, dtype=torch.long, device=device)
    step = math.pi / P
    th = np.arange(P) * step
    x = np.repeat(np.cos(th)[:, None], P, axis=1)
    y = np.sin(th)[:, None] * np.cos(th)[None, :]
    z = np.sin(th)[:, None] * np.sin(th)[None, :]
    xr = x * math.cos(b) - y * math.sin(b)
    yr = x * math.sin(b) + y * math.cos(b)
    th_r = np.arccos(np.clip(xr, -1.0, 1.0))
    ph_r = np.arctan2(z, yr)                     # z >= 0 on the upper hemisphere -> [0, pi]
    i2 = np.clip(np.rint(th_r / step), 0, P - 1).astype(np.int64)
    j2 = np.clip(np.rint(ph_r / step), 0, P - 1).astype(np.int64)
    return torch.from_numpy((i2 * P + j2).reshape(-1)).to(device)


def precompute_directions_and_weights(
    phi_num: int = 100,
    azimuth_angle_degree: float = 0.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Same discretisation as the explicit simulation (ea.py):
      theta_i = i*pi/phi_num
      phi_j   = j*pi/phi_num
      x=cos(theta), y=sin(theta)*cos(phi), z=sin(theta)*sin(phi)
      then rotated by the azimuth in the xy plane
      weight: sin(theta + 0.5*pi/phi_num) /phi_num*pi/phi_num*pi
    """
    avg_pi = math.pi / phi_num
    theta = torch.arange(phi_num, device=device, dtype=dtype) * avg_pi
    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)

    # phi uses the same discretisation as theta (as in ea.py)
    sin_p = sin_t
    cos_p = cos_t

    x = cos_t[:, None].expand(phi_num, phi_num)                    # (i,1)
    y = sin_t[:, None] * cos_p[None, :]        # (i,j)
    z = sin_t[:, None] * sin_p[None, :]        # (i,j)
    dirs = torch.stack([x, y, z], dim=-1)      # (P,P,3)

    # rotation by the azimuth (as in ea.py)
    az = azimuth_angle_degree / 180.0 * math.pi
    cos_az = math.cos(az)
    sin_az = math.sin(az)
    rx = dirs[..., 0] * cos_az - dirs[..., 1] * sin_az
    ry = dirs[..., 0] * sin_az + dirs[..., 1] * cos_az
    rz = dirs[..., 2]
    dirs_rot = torch.stack([rx, ry, rz], dim=-1)

    w_theta = torch.sin(theta + 0.5 / phi_num * math.pi) / phi_num * math.pi / phi_num * math.pi  # (P,)
    return dirs_rot, w_theta


def load_vsa_mask(vsa_mask_path: str, phi_num: int = 100) -> np.ndarray:
    """
    vsa mask: (phi_num, phi_num) 0/1
    """
    m = np.load(vsa_mask_path)
    assert m.shape == (phi_num, phi_num), f"vsa_mask shape mismatch: {m.shape} vs {(phi_num, phi_num)}"
    return m.astype(np.float32)


def build_precompute(
    vsa_mask_path: str,
    phi_num: int,
    azimuth_angle_degree: float,
    device: str,
    dtype: torch.dtype = torch.float32,
    ea_azimuth_degree: float = EA_AZIMUTH_DEGREE,
) -> SolidAnglePrecompute:
    dirs, w_theta = precompute_directions_and_weights(
        phi_num=phi_num,
        azimuth_angle_degree=azimuth_angle_degree,
        device=device,
        dtype=dtype,
    )
    vsa = load_vsa_mask(vsa_mask_path, phi_num=phi_num)
    vsa_t = torch.from_numpy(vsa).to(device=device, dtype=dtype)
    ea_idx = ea_index_for_azimuth(phi_num, azimuth_angle_degree, ea_azimuth_degree, device=device)
    return SolidAnglePrecompute(directions=dirs, w_theta=w_theta, vsa_mask=vsa_t, ea_index=ea_idx)
