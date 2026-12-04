# data_and_ops.py - data set of (vision-field patch, EA label) pairs
from __future__ import annotations
import os
from typing import List, Tuple, Dict

import numpy as np
import torch
from torch.utils.data import Dataset

from utils import (
    load_npy,
    depth_npy_to_normal,
    vacuum_pad_normal,
    extract_vf_patch,
)


class VFExposedAngleDataset(Dataset):
    """
    One sample = one pixel (x, y):
      input:    VF patch       (3,65,65)
      label:    EA             (P,P) 0/1
      extra:    center normal  (3,)

    Uses every pixel of each map (e.g. 512×512).
    """

    def __init__(
        self,
        depth_paths: List[str],
        ea_paths: List[str],
        pixel_size: float = None,
        phi_num: int = 100,
        vf_size: int = 65,
        pad: int = 32,
        device_for_normal_cache: str = "cuda",
        use_memmap_label: bool = True,
    ):
        assert len(depth_paths) == len(ea_paths), "depth_paths and ea_paths must have the same length"

        self.depth_paths = depth_paths
        self.ea_paths = ea_paths

        assert pixel_size, "pixel_size (metres per pixel of the height maps) is required"
        self.pixel_size = float(pixel_size)
        self.phi_num = int(phi_num)
        self.vf_size = int(vf_size)
        self.pad = int(pad)
        self.device_for_normal_cache = device_for_normal_cache
        self.use_memmap_label = bool(use_memmap_label)

        # index list: (file_idx, x, y)
        self.index: List[Tuple[int, int, int]] = []
        for fi, dp in enumerate(self.depth_paths):
            depth = load_npy(dp, mmap=False)
            if depth.ndim != 2:
                raise ValueError(f"[Depth] expected 2-D (H,W), got: {depth.shape}  file: {dp}")
            H, W = depth.shape
            for x in range(H):
                for y in range(W):
                    self.index.append((fi, x, y))

        # caches (the normals are computed once per file)
        self._normal_cache: Dict[int, torch.Tensor] = {}
        self._normal_pad_cache: Dict[int, torch.Tensor] = {}
        self._depth_shape_cache: Dict[int, Tuple[int, int]] = {}

        # label memmap cache
        self._ea_memmap_cache: Dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.index)

    def _get_normal_pad(self, file_idx: int) -> torch.Tensor:
        if file_idx in self._normal_pad_cache:
            return self._normal_pad_cache[file_idx]

        depth = load_npy(self.depth_paths[file_idx], mmap=False).astype(np.float32)
        if depth.ndim != 2:
            raise ValueError(f"[Depth] expected 2-D (H,W), got: {depth.shape}  file: {self.depth_paths[file_idx]}")

        H, W = depth.shape
        self._depth_shape_cache[file_idx] = (H, W)

        normal_3hw = depth_npy_to_normal(depth, pixel_size=self.pixel_size, device=self.device_for_normal_cache)
        normal_pad = vacuum_pad_normal(normal_3hw, pad=self.pad)

        self._normal_cache[file_idx] = normal_3hw
        self._normal_pad_cache[file_idx] = normal_pad
        return normal_pad

    def _check_ea_shape(self, ea: np.ndarray, file_idx: int) -> None:
        """
        Strict check of the EA label shape:
          expected: (H,W,P,P)
        """
        ep = self.ea_paths[file_idx]

        if file_idx not in self._depth_shape_cache:
            depth = load_npy(self.depth_paths[file_idx], mmap=False)
            if depth.ndim != 2:
                raise ValueError(f"[Depth] expected 2-D (H,W), got: {depth.shape}  file: {self.depth_paths[file_idx]}")
            self._depth_shape_cache[file_idx] = depth.shape

        H, W = self._depth_shape_cache[file_idx]
        P = self.phi_num

        ok = True
        reasons = []

        if ea.ndim != 4:
            ok = False
            reasons.append(f"ndim={ea.ndim} (expected 4)")
        else:
            if ea.shape[0] != H or ea.shape[1] != W:
                ok = False
                reasons.append(f"H/W mismatch: ea[:2]={ea.shape[:2]} vs depth={(H, W)}")
            if ea.shape[2] != P or ea.shape[3] != P:
                ok = False
                reasons.append(f"P mismatch: ea[2:]=({ea.shape[2]},{ea.shape[3]}) vs phi_num={P}")

        if not ok:
            raise ValueError(
                "[EA Label Shape Error]\n"
                f"  file_idx: {file_idx}\n"
                f"  ea_path : {ep}\n"
                f"  depth   : {(H, W)}\n"
                f"  phi_num : {P}\n"
                f"  got     : {ea.shape}\n"
                f"  expect  : ({H},{W},{P},{P})\n"
                f"  reasons : {', '.join(reasons)}"
            )

    def _get_ea_memmap(self, file_idx: int) -> np.ndarray:
        if file_idx in self._ea_memmap_cache:
            return self._ea_memmap_cache[file_idx]

        ea = load_npy(self.ea_paths[file_idx], mmap=self.use_memmap_label)
        self._check_ea_shape(ea, file_idx)

        self._ea_memmap_cache[file_idx] = ea
        return ea

    def __getitem__(self, idx: int):
        file_idx, x, y = self.index[idx]

        # build the normal cache first (this also fills the depth shape cache)
        normal_pad = self._get_normal_pad(file_idx)  # (3, H+2p, W+2p)
        vf = extract_vf_patch(normal_pad, x=x, y=y, vf_size=self.vf_size, pad=self.pad)  # (3,65,65)

        normal_3hw = self._normal_cache[file_idx]
        center_n = normal_3hw[:, x, y]  # (3,)

        ea_map = self._get_ea_memmap(file_idx)
        ea_xy = ea_map[x, y]  # (P,P)
        ea_xy = torch.from_numpy(np.array(ea_xy, dtype=np.float32))  # contiguous float32

        out = {
            "vf": vf.float().cpu(),             # moved to the GPU after DataLoader pin_memory
            "ea": ea_xy.float(),
            "center_n": center_n.float().cpu(),
            "file_idx": file_idx,
            "x": x,
            "y": y,
        }
        return out


def list_pairs_by_basename(
    depth_dir: str,
    ea_dir: str,
    depth_suffix: str = ".npy",
    ea_suffix: str = ".npy",
) -> Tuple[List[str], List[str]]:
    """
    Convention: depth_dir / xxx.npy
                ea_dir    / xxx.npy   (same name)
    """
    depth_files = [f for f in os.listdir(depth_dir) if f.endswith(depth_suffix)]
    depth_files.sort()

    depth_paths, ea_paths = [], []
    for f in depth_files:
        base = f[:-len(depth_suffix)]
        dp = os.path.join(depth_dir, f)
        ep = os.path.join(ea_dir, base + ea_suffix)
        if not os.path.exists(ep):
            raise FileNotFoundError(f"EA label not found: {ep}")
        depth_paths.append(dp)
        ea_paths.append(ep)

    return depth_paths, ea_paths
