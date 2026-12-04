#!/usr/bin/env python3
"""Closed-loop adaptation (SI Note S9): the pretrained network is updated on one field of view through the frozen
forward model (VSA/VFT intensity + BSE calibration); the state with the lowest loss gives the normal map."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.config_loader import load_pipeline_config
from lib.paths import ensure_dir
from lib.pipeline.canvas_expand import canvas_expand_label, canvas_sizes, center_crop_chw_numpy, expand_bchw
from lib.pipeline.feedback import compute_l_recon, grad_check_bse, grad_check_vft
from lib.pipeline.loaders import _device_from_cfg, load_bse_model, load_pretrain, load_vft
from lib.pretrain.input_sem import build_sem_4ch, load_sem_channels_raw
from lib.viz.normal_depth import plot_loss_curve, save_normal_rgb
from lib.viz.sem import save_sem_inputs


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-loop adaptation of one field of view.")
    ap.add_argument("--sample_id", type=int, required=True)
    ap.add_argument("--run_dir", type=str, required=True)
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--data_dir", type=str, required=True, help="input folder with {id}-{0,90,180,270} images")
    ap.add_argument("--assets_dir", type=str, default=None, help="weight folder (default sem_recon/assets)")
    args = ap.parse_args()

    cfg = load_pipeline_config(args.config, data_dir=args.data_dir, assets_dir=args.assets_dir)
    run_dir = ensure_dir(Path(args.run_dir))
    adapt_dir = ensure_dir(run_dir / "01_adapt")

    device = _device_from_cfg(args.device or cfg["vft"]["device"])
    sem_dir = Path(cfg["data"]["sem_real_dir"])
    pt_cfg = cfg["pretrain"]
    adapt_cfg = pt_cfg["adapt"]
    vft_cfg = cfg["vft"]

    sem_4ch, targets, meta = build_sem_4ch(
        sem_dir,
        args.sample_id,
        clip_sem=tuple(pt_cfg["clip_sem"]),
        image_size=int(pt_cfg["image_size"]),
    )
    comp, out_size, pad_mode = canvas_sizes(cfg)
    sem_4ch = expand_bchw(sem_4ch.to(device), comp, pad_mode=pad_mode)
    print(f"[adapt] canvas_expand {canvas_expand_label(cfg)}")

    pretrain = load_pretrain(pt_cfg["init_ckpt"], trainable=True, device=device)
    vft = load_vft(vft_cfg, device)
    bse_ckpt_dir = cfg["bse_calib"]["ckpt_dir"]
    ckpt_map = {int(k): int(v) for k, v in cfg["bse_calib"]["ckpt_angle_map"].items()}
    vft_az = [int(a) for a in vft_cfg["azimuths"]]
    intensity_mode = str(vft_cfg["intensity_mode"])
    oc = vft_cfg["intensity_outlier_clip"]
    print(f"[adapt] intensity_outlier_clip p{oc['lo_percentile']}-p{oc['hi_percentile']}")
    print(f"[adapt] vft.intensity_mode={intensity_mode}")

    # Differentiability check of the frozen forward model
    probe_angle = int(next(iter(ckpt_map.values())))
    bse_probe = load_bse_model(bse_ckpt_dir, probe_angle, device, quiet=True)
    grad_check_bse(bse_probe, device)
    del bse_probe
    if device.type == "cuda":
        torch.cuda.empty_cache()
    grad_check_vft(vft, vft_cfg, device)
    print(f"[grad_check] BSE and intensity ({intensity_mode}) OK")

    # The frozen BSE models are loaded once and reused in every epoch.
    bse_models = {
        ckpt_az: load_bse_model(bse_ckpt_dir, ckpt_az, device, quiet=True)
        for ckpt_az in sorted(set(ckpt_map.values()))
    }

    with torch.no_grad():
        n0 = center_crop_chw_numpy(pretrain(sem_4ch)[0].cpu().numpy(), out_size)
        save_normal_rgb(adapt_dir / "normal_init_rgb.png", n0)

    opt = torch.optim.Adam(pretrain.parameters(), lr=float(adapt_cfg["lr"]))
    history = []
    best_loss = float("inf")
    best_epoch = -1
    best_state = None

    epochs = int(adapt_cfg["epochs"])
    for epoch in range(1, epochs + 1):
        pretrain.train()
        opt.zero_grad(set_to_none=True)
        if epoch == 1:
            _, _, h, w = sem_4ch.shape
            chunk = f"vft chunk_pixels={int(vft_cfg['chunk_pixels'])}, " if intensity_mode == "vft" else ""
            print(
                f"[adapt] tensor {h}x{w} ({h * w} px), mode={intensity_mode}, {chunk}"
                f"{len(bse_models)} BSE models preloaded, one backward pass per epoch"
            )
        loss, per_angle = compute_l_recon(
            pretrain,
            vft,
            sem_4ch,
            targets,
            vft_az,
            ckpt_map,
            bse_models,
            cfg,
        )
        opt.step()
        rec = {"epoch": epoch, "loss_total": float(loss.item()), "per_angle": per_angle}
        history.append(rec)
        print(f"epoch {epoch}/{epochs} L_recon={rec['loss_total']:.6f} {per_angle}")

        if rec["loss_total"] < best_loss:
            best_loss = rec["loss_total"]
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in pretrain.state_dict().items()}  # kept on the device

        k = int(adapt_cfg["save_every_k_epochs"])
        if k > 0 and epoch % k == 0:
            plot_loss_curve(history, adapt_dir / "loss_curve.png")

    plot_loss_curve(history, adapt_dir / "loss_curve.png")
    with open(adapt_dir / "adapt_loss.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if best_state is not None:
        pretrain.load_state_dict(best_state)
    pretrain.eval()
    with torch.no_grad():
        normal = center_crop_chw_numpy(pretrain(sem_4ch)[0].cpu().numpy(), out_size)

    np.save(adapt_dir / "normal_pred.npy", normal.astype(np.float32))
    save_normal_rgb(adapt_dir / "normal_rgb.png", normal)
    torch.save(
        {"epoch": best_epoch, "model_state_dict": pretrain.state_dict(), "loss": best_loss},
        adapt_dir / "pretrain_finetuned.pth",
    )

    summary = {
        "sample_id": args.sample_id,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "initial_loss": history[0]["loss_total"] if history else None,
        "final_loss": history[-1]["loss_total"] if history else None,
        "channel_stats": meta["channel_stats"],
    }
    with open(adapt_dir / "adapt_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    save_sem_inputs(load_sem_channels_raw(sem_dir, args.sample_id), run_dir / "00_inputs")
    print(f"[step01] done -> {adapt_dir}")


if __name__ == "__main__":
    main()
