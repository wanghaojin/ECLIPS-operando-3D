#!/usr/bin/env python3
"""Check the Python packages, the input folder and the model weights before run_pipeline.py."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.config_loader import load_pipeline_config
from lib.pretrain.input_sem import ANGLES, SEM_EXTENSIONS, discover_sample_ids


def _ok(msg: str) -> None:
    print(f"  [OK] {msg}")


def _miss(msg: str) -> None:
    print(f"  [MISSING] {msg}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Check weights, input folder and Python packages before run_pipeline.py.")
    ap.add_argument("--config", type=str, default=None, help="pipeline configuration (default config/pipeline.yaml)")
    ap.add_argument("--data_dir", type=str, default=None, help="input folder to check (optional)")
    ap.add_argument("--assets_dir", type=str, default=None, help="weight folder (default sem_recon/assets)")
    args = ap.parse_args()
    cfg = load_pipeline_config(args.config, data_dir=args.data_dir, assets_dir=args.assets_dir)

    print("=== Python ===")
    torch = None
    try:
        import torch  # type: ignore
        _ok(f"torch {torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    except ImportError:
        _miss("torch")
    for pkg in ("numpy", "scipy", "matplotlib", "yaml", "PIL"):
        try:
            __import__(pkg)
            _ok(pkg)
        except ImportError:
            _miss(pkg)

    print("=== Data ===")
    sem_dir = cfg["data"].get("sem_real_dir")
    if not sem_dir:
        print("  input folder not checked (give --data_dir)")
    else:
        ids = discover_sample_ids(Path(sem_dir))
        if ids:
            _ok(f"{sem_dir}: samples {ids[:10]}{'...' if len(ids) > 10 else ''}")
        else:
            exts = ", ".join(SEM_EXTENSIONS)
            _miss(f"no complete 4-channel samples under {sem_dir} (need {{id}}-{{0,90,180,270}} as {exts})")

    print("=== Weights ===")
    files = [("pretrain", cfg["pretrain"]["init_ckpt"]), ("VSA mask", cfg["vft"]["vsa"])]
    if str(cfg["vft"]["intensity_mode"]).lower() == "vft":
        files.append(("VFT", cfg["vft"]["ckpt"]))
    for label, path in files:
        if Path(path).is_file():
            _ok(f"{label}: {path}")
        else:
            _miss(f"{label}: {path} (see assets/README.md)")
    if torch is not None:
        from lib.pipeline.loaders import load_bse_model, load_pretrain

        if Path(cfg["pretrain"]["init_ckpt"]).is_file():
            try:
                load_pretrain(cfg["pretrain"]["init_ckpt"], trainable=False)
                _ok("pretrain weights load into UNet_4")
            except Exception as exc:
                _miss(f"pretrain weights do not load: {exc}")
        for ang in ANGLES:
            try:
                load_bse_model(cfg["bse_calib"]["ckpt_dir"], ang, torch.device("cpu"), quiet=True)
                _ok(f"BSE calibration of channel {ang}")
            except Exception as exc:
                _miss(f"BSE calibration of channel {ang}: {exc}")


if __name__ == "__main__":
    main()
