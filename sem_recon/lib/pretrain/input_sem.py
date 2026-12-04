"""Input of the closed loop: the four BSE channels of one field as network input and as measured targets."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ANGLES = (0, 90, 180, 270)
SEM_EXTENSIONS = (".npy", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def load_sem_2d(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D SEM in {path}, got {arr.shape}")
        return arr.astype(np.float32)
    from PIL import Image

    img = Image.open(path)
    if img.mode != "L":
        img = img.convert("L")
    return np.asarray(img, dtype=np.float32)


def sem_path_for_angle(data_dir: str | Path, sample_id: int | str, angle: int) -> Path | None:
    """Return existing path for {sample_id}-{angle} with any supported extension."""
    data_dir = Path(data_dir)
    stem = f"{sample_id}-{angle}"
    for ext in SEM_EXTENSIONS:
        p = data_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def _register_sem_file(by_id: Dict[int, set], path: Path) -> None:
    stem = path.stem
    if "-" not in stem:
        return
    sid_s, ang_s = stem.rsplit("-", 1)
    try:
        sid, ang = int(sid_s), int(ang_s)
    except ValueError:
        return
    if ang in ANGLES:
        by_id.setdefault(sid, set()).add(ang)


def scale_sem_channel(arr: np.ndarray, clip_range: Tuple[float, float]) -> np.ndarray:
    """Network input of one channel: clipped to clip_range, then scaled to [0, 1] by its own minimum and maximum
    (as in the pretraining)."""
    x = np.clip(arr.astype(np.float32), clip_range[0], clip_range[1])
    mn, mx = float(x.min()), float(x.max())
    if mx > mn:
        return (x - mn) / (mx - mn)
    return np.zeros_like(x)


def parse_sample_indices(spec: str) -> List[int]:
    """
    Parse sample id list: "3" | "1,3,5" | "1-10" | "1:10" (inclusive).
    """
    spec = spec.strip()
    if not spec:
        raise ValueError("Empty sample index spec")
    if ":" in spec and "," not in spec:
        a, b = spec.split(":", 1)
        lo, hi = int(a.strip()), int(b.strip())
        if lo > hi:
            lo, hi = hi, lo
        return list(range(lo, hi + 1))
    parts: List[int] = []
    for chunk in spec.replace(";", ",").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk and chunk[0].isdigit():
            a, b = chunk.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            if lo > hi:
                lo, hi = hi, lo
            parts.extend(range(lo, hi + 1))
        else:
            parts.append(int(chunk))
    if not parts:
        raise ValueError(f"Could not parse sample indices: {spec!r}")
    return sorted(set(parts))


def discover_sample_ids(data_dir: str | Path) -> List[int]:
    """Find sample ids that have all four angles present under data_dir."""
    data_dir = Path(data_dir)
    by_id: Dict[int, set] = {}
    for ext in SEM_EXTENSIONS:
        for p in data_dir.glob(f"*-*{ext}"):
            _register_sem_file(by_id, p)
    complete = [sid for sid in sorted(by_id) if by_id[sid] == set(ANGLES)]
    return complete


def sem_paths_for_sample(data_dir: str | Path, sample_id: int | str) -> List[Path]:
    data_dir = Path(data_dir)
    paths: List[Path] = []
    for a in ANGLES:
        p = sem_path_for_angle(data_dir, sample_id, a)
        if p is None:
            paths.append(data_dir / f"{sample_id}-{a}.npy")
        else:
            paths.append(p)
    return paths


def load_sem_channels_raw(
    data_dir: str | Path,
    sample_id: int | str,
) -> Dict[int, np.ndarray]:
    paths = sem_paths_for_sample(data_dir, sample_id)
    out: Dict[int, np.ndarray] = {}
    for ang, p in zip(ANGLES, paths):
        if not p.is_file():
            raise FileNotFoundError(f"Missing SEM file: {p}")
        out[ang] = load_sem_2d(p)
    return out


def channel_stats(channels: Dict[int, np.ndarray]) -> Dict[str, Any]:
    stats = {}
    for ang, arr in channels.items():
        stats[str(ang)] = {
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "shape": list(arr.shape),
        }
    return stats


def resize_2d(arr: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    t = torch.from_numpy(arr)[None, None]
    t = F.interpolate(t, size=size_hw, mode="bilinear", align_corners=False)
    return t.squeeze().numpy().astype(np.float32)


def build_sem_4ch(
    data_dir: str | Path,
    sample_id: int | str,
    clip_sem: Tuple[float, float],
    image_size: int,
) -> Tuple[torch.Tensor, Dict[int, np.ndarray], Dict[str, Any]]:
    """
    Returns:
        sem_4ch: [1, 4, S, S] float32 on CPU, network input (each channel scaled to [0, 1]), S = image_size
        targets: per-angle grey levels (clipped to clip_sem) for L_recon, S x S
        meta: input statistics
    The channels are resized to image_size x image_size (bilinear; an identity for inputs of that size).
    """
    raw = load_sem_channels_raw(data_dir, sample_id)
    ref_h, ref_w = raw[ANGLES[0]].shape
    scaled = {}
    for ang in ANGLES:
        arr = raw[ang]
        if arr.shape != (ref_h, ref_w):
            arr = resize_2d(arr, (ref_h, ref_w))
        scaled[ang] = scale_sem_channel(arr, clip_sem)

    stacked = np.stack([scaled[a] for a in ANGLES], axis=0)
    t = torch.from_numpy(stacked).unsqueeze(0)

    targets: Dict[int, np.ndarray] = {}
    for ang in ANGLES:
        tgt = raw[ang]
        if tgt.shape != (ref_h, ref_w):
            tgt = resize_2d(tgt, (ref_h, ref_w))
        tgt = np.clip(tgt, clip_sem[0], clip_sem[1])
        targets[ang] = tgt.astype(np.float32)

    meta: Dict[str, Any] = {"channel_stats": channel_stats(raw)}

    th = tw = int(image_size)
    t = F.interpolate(t, size=(th, tw), mode="bilinear", align_corners=False)
    for ang in ANGLES:
        tg = torch.from_numpy(targets[ang])[None, None]
        tg = F.interpolate(tg, size=(th, tw), mode="bilinear", align_corners=False)
        targets[ang] = tg.squeeze().numpy().astype(np.float32)
    return t, targets, meta
