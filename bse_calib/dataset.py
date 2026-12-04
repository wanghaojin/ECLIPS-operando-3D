# dataset.py - BSE calibration dataset
"""
BSE calibration dataset

Inputs:
    - depth map (H, W), AFM data in metres
      -> divided by meter_per_pixel to convert to pixel units
      -> Scharr operator gives the normal map (3, H, W)
    - simulation image (H, W), size (512, 512), kept at its raw floating-point intensity
    - concatenated to 4 channels: (sim, nx, ny, nz)

Target:
    - measured BSE image (1024x1024), resized to (512, 512)
    - target is returned as float on a ~0-255 scale; sim enters Stage 1 directly at raw scale
"""

import os
from typing import List, Tuple, Dict, Any
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

try:
    from .utils import compute_normal_from_depth
except ImportError:
    from utils import compute_normal_from_depth


class BSECalibDataset(Dataset):
    """
    BSE calibration dataset

    Data layout:
        depth_dir/       (AFM)
            1.npy, 2.npy, ...          unit: metres
        sim_dir/         (simulated input, make_sem_simulation.py)
            1-0.npy, 1-90.npy, ...     shape (512,512)
        real_dir/        (measured BSE images)
            1-0.npy, 1-90.npy, ...     shape (1024,1024), resized automatically
    """

    def __init__(
        self,
        depth_dir: str,
        sim_dir: str,
        real_dir: str,
        angles: List[str] = None,
        meter_per_pixel: float = None,
        device: str = "cpu",
    ):
        """
        Args:
            depth_dir: folder of depth maps (AFM)
            sim_dir: folder of simulated images (make_sem_simulation.py)
            real_dir: folder of measured BSE images
            angles: list of channel angles to use, e.g. ['0', '90', '180', '270']
            meter_per_pixel: physical AFM pixel size (m/pixel); depth (m) / meter_per_pixel = depth (pixels)
            device: device used to compute normals
        """
        self.depth_dir = depth_dir
        self.sim_dir = sim_dir
        self.real_dir = real_dir
        assert meter_per_pixel, "meter_per_pixel (metres per pixel of the height maps) is required"
        self.meter_per_pixel = meter_per_pixel
        self.device = device

        if angles is None:
            angles = ['0', '90', '180', '270']
        self.angles = angles

        # Build the sample index
        self.samples: List[Dict[str, Any]] = []
        self._build_index()

        # Cache
        self._normal_cache: Dict[str, torch.Tensor] = {}

    def _build_index(self):
        """Build the sample index."""
        depth_files = [f for f in os.listdir(self.depth_dir) if f.endswith('.npy')]

        for depth_file in depth_files:
            sample_name = depth_file.replace('.npy', '')
            depth_path = os.path.join(self.depth_dir, depth_file)

            for angle in self.angles:
                sim_file = f"{sample_name}-{angle}.npy"
                real_file = f"{sample_name}-{angle}.npy"

                sim_path = os.path.join(self.sim_dir, sim_file)
                real_path = os.path.join(self.real_dir, real_file)

                if os.path.exists(sim_path) and os.path.exists(real_path):
                    self.samples.append({
                        'sample_name': sample_name,
                        'angle': angle,
                        'depth_path': depth_path,
                        'sim_path': sim_path,
                        'real_path': real_path,
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def _get_normal(
        self, depth_path: str, target_hw: Tuple[int, int] = None,
    ) -> torch.Tensor:
        """Return the normal map, computing it if not cached."""
        if depth_path in self._normal_cache:
            cached = self._normal_cache[depth_path]
            if target_hw is None or (
                cached.shape[-2] == target_hw[0] and cached.shape[-1] == target_hw[1]
            ):
                return cached

        # Load depth (unit: metres)
        depth = np.load(depth_path).astype(np.float32)

        # metres -> pixel units: depth_pixel = depth_meter / meter_per_pixel
        depth = depth / self.meter_per_pixel

        # Resize to the size of sim
        if target_hw and (
            depth.shape[0] != target_hw[0] or depth.shape[1] != target_hw[1]
        ):
            depth = cv2.resize(
                depth, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA,
            )

        # Compute normals (input is already in pixel units; Scharr only divides by 32 internally)
        depth_tensor = torch.from_numpy(depth).to(self.device)
        normal = compute_normal_from_depth(depth_tensor)  # pixel_size defaults to 1.0
        normal = normal.cpu()

        self._normal_cache[depth_path] = normal
        return normal

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # The simulated image keeps its raw floating-point intensity; Stage 1 receives raw I_sim.
        sim = np.load(sample['sim_path']).astype(np.float32)
        H, W = sim.shape
        sim_tensor = torch.from_numpy(sim).float().unsqueeze(0)  # (1, H, W)

        # Normal map, resized to the size of sim
        normal = self._get_normal(sample['depth_path'], target_hw=(H, W))

        # Measured BSE target, grey scale ~0-255.
        real = np.load(sample['real_path']).astype(np.float32)
        if real.shape[0] != H or real.shape[1] != W:
            real = cv2.resize(real, (W, H), interpolation=cv2.INTER_AREA)
        real_tensor = torch.from_numpy(real).float().unsqueeze(0)  # (1, H, W)

        # Concatenated input: (sim, nx, ny, nz); sim enters the model at raw scale.
        input_tensor = torch.cat([sim_tensor, normal], dim=0)

        return {
            'input': input_tensor,         # (4, H, W), raw sim + normal
            'target': real_tensor,         # (1, H, W), measured gray scale
            'sample_name': sample['sample_name'],
            'angle': sample['angle'],
        }
