#!/usr/bin/env python3
"""Height from normal_pred.npy by Poisson integration (SI Note S10; natural boundary, exact DCT solution)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt

from lib.depth.poisson_reconstruct_nb import poisson_reconstruct
from lib.paths import ensure_dir
from lib.viz.normal_depth import normal_to_rgb, save_depth_viridis, save_normal_depth_montage, save_normal_rgb


def main() -> None:
    ap = argparse.ArgumentParser(description="Integrate the final normal map to height.")
    ap.add_argument("--sample_id", type=int, required=True)
    ap.add_argument("--run_dir", type=str, required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    depth_dir = ensure_dir(run_dir / "04_depth")
    adapt_dir = run_dir / "01_adapt"
    normal = np.load(adapt_dir / "normal_pred.npy").astype(np.float32)

    depth_poisson = poisson_reconstruct(normal)
    np.save(depth_dir / "depth_poisson.npy", depth_poisson)
    save_depth_viridis(depth_dir / "depth_poisson_viridis.png", depth_poisson)

    normal_rgb_path = adapt_dir / "normal_rgb.png"
    if normal_rgb_path.is_file():
        top = plt.imread(normal_rgb_path)
    else:
        top = normal_to_rgb(normal)
        save_normal_rgb(normal_rgb_path, normal)
    save_normal_depth_montage(depth_dir / "normal_depth_montage.png", top, depth_poisson, top_title="normal_rgb")
    print(f"[step02_depth] saved {depth_dir} (depth_poisson.npy, heights in pixel units)")


if __name__ == "__main__":
    main()
