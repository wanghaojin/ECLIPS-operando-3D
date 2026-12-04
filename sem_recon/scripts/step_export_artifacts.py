#!/usr/bin/env python3
"""Forward model of the final normal map (no gradient): rendered intensities (02_vft) and BSE calibration panels with
the Stage-2 look-up tables (03_bse_calib)."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lib.config_loader import load_pipeline_config
from lib.paths import ensure_dir
from lib.pipeline.canvas_expand import canvas_sizes, center_crop_bchw, expand_bchw
from lib.pipeline.intensity_post import clip_intensity_outliers
from lib.pipeline.loaders import _device_from_cfg, load_bse_models, load_vft, vsa_azimuth_for_channel
from lib.pretrain.input_sem import ANGLES, build_sem_4ch, load_sem_channels_raw
from lib.vft.forward_trainable import intensities_from_normal
from lib.viz.bse_lut import save_lut_curves
from lib.viz.bse_panel import run_bse_forward_panel
from lib.viz.io import save_gray_u8
from lib.viz.sem import save_sem_inputs


def main() -> None:
    ap = argparse.ArgumentParser(description="Render the final normal map through the forward model.")
    ap.add_argument("--sample_id", type=int, required=True)
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--data_dir", type=str, required=True, help="input folder with {id}-{0,90,180,270} images")
    ap.add_argument("--assets_dir", type=str, default=None, help="weight folder (default sem_recon/assets)")
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config, data_dir=args.data_dir, assets_dir=args.assets_dir)
    run_dir = Path(args.run_dir)
    vft_dir = ensure_dir(run_dir / "02_vft")
    bse_dir = ensure_dir(run_dir / "03_bse_calib")
    normal_path = run_dir / "01_adapt" / "normal_pred.npy"
    if not normal_path.is_file():
        raise FileNotFoundError(f"Missing {normal_path}; run step01_feedback_adapt.py first")

    device = _device_from_cfg(args.device or cfg["vft"]["device"])
    vft_cfg = cfg["vft"]
    normal = np.load(normal_path).astype(np.float32)
    comp, out_size, pad_mode = canvas_sizes(cfg)
    n_compute = expand_bchw(torch.from_numpy(normal)[None].to(device), comp, pad_mode=pad_mode)
    vft = load_vft(vft_cfg, device)
    bse_models = load_bse_models(cfg["bse_calib"]["ckpt_dir"], list(ANGLES), device)
    ckpt_map = {int(k): int(v) for k, v in cfg["bse_calib"]["ckpt_angle_map"].items()}
    sem_dir = Path(cfg["data"]["sem_real_dir"])
    if not (run_dir / "00_inputs" / "inputs_montage_2x2.png").is_file():  # step01 writes the same images
        save_sem_inputs(load_sem_channels_raw(sem_dir, args.sample_id), run_dir / "00_inputs")
    pt_cfg = cfg["pretrain"]
    _, targets, _ = build_sem_4ch(
        sem_dir,
        args.sample_id,
        clip_sem=tuple(pt_cfg["clip_sem"]),
        image_size=int(pt_cfg["image_size"]),
    )

    print(f"[step_export] intensity_mode={vft_cfg['intensity_mode']}")
    all_metrics = {}
    intensity_maps = {}
    export_az = [int(a) for a in vft_cfg["azimuths"]]
    with torch.no_grad():  # all quadrants from one pass (same values as one call per quadrant)
        inten_all = intensities_from_normal(
            n_compute, vft, [vft.precompute(vsa_azimuth_for_channel(vft_cfg, a)) for a in export_az], vft_cfg
        )
    for i_az, vft_az in enumerate(export_az):
        with torch.no_grad():
            inten_t = clip_intensity_outliers(inten_all[:, i_az:i_az + 1], vft_cfg)
            inten_t = center_crop_bchw(inten_t, out_size)
        intensity = inten_t[0, 0].detach().cpu().numpy().astype(np.float32)
        np.save(vft_dir / f"vft_intensity_{vft_az}.npy", intensity)
        save_gray_u8(vft_dir / f"vft_intensity_{vft_az}.png", intensity)
        intensity_maps[vft_az] = intensity

        bse = bse_models[ckpt_map[vft_az]]
        m = run_bse_forward_panel(
            bse,
            intensity,
            normal,
            targets[vft_az],
            bse_dir / f"bse_panel_vft{vft_az}.png",
            bse_dir / f"bse_calibrated_vft{vft_az}.npy",
        )
        all_metrics[f"vft{vft_az}"] = m
        save_lut_curves(bse, bse_dir / f"lut_curves_vft{vft_az}.png", math.degrees(bse.detector_azimuth_rad))

    # 2x2 intensity grid
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, ang in zip(axes.ravel(), ANGLES):
        if ang in intensity_maps:
            ax.imshow(intensity_maps[ang], cmap="gray", origin="upper")
        ax.set_title(f"intensity {ang}°")
        ax.axis("off")
    fig.savefig(vft_dir / "vft_intensity_grid_2x2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    with open(bse_dir / "bse_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"[step_export] done -> {vft_dir}, {bse_dir}")


if __name__ == "__main__":
    main()
