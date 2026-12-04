"""Load the networks of the closed loop: the trainable reconstruction network and the frozen forward model."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from bse_calib.model import InterpretableSim2Real
from pretrain.src.models.unet import UNet_4
from lib.vft.forward_trainable import load_vft_model
from VFT.utils import build_precompute, vacuum_pad_normal

# Model settings stored in the BSE calibration checkpoints (bse_calib/train.py) that rebuild the model
_BSE_CONFIG_KEYS = (
    "slope_lut_knots", "dir_slope_lut_knots", "curvature_lut_knots", "n_contrast_layers", "residual_hidden_ch",
    "stage15_gamma_max", "morph_slope_bins", "morph_dir_bins", "morph_curv_bins", "morph_curv_max",
    "stage3_residual_max", "stage3_highpass_sigma",
)


def _device_from_cfg(device_str: str) -> torch.device:
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_pretrain(
    ckpt_path: str | Path,
    trainable: bool = True,
    device: Optional[torch.device] = None,
) -> UNet_4:
    device = device or torch.device("cpu")
    model = UNet_4().to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    if trainable:
        model.train()
        for p in model.parameters():
            p.requires_grad_(True)
    else:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    return model


def _bse_model_kwargs(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    """Constructor arguments of InterpretableSim2Real saved in a BSE calibration checkpoint."""
    saved = ckpt["config"]
    kw: Dict[str, Any] = {k: saved[k] for k in _BSE_CONFIG_KEYS}
    kw["detector_azimuth_deg"] = float(ckpt["detector_azimuth_deg"])
    kw["lut_temperature"] = float(ckpt["lut_temperature"])
    kw["target_scale"] = float(ckpt["target_scale"])
    return kw


def vsa_azimuth_for_channel(vft_cfg: Dict[str, Any], channel: int | float) -> float:
    """VSA rotation (deg) used to render measured channel `channel`.

    vft.detector_azimuth_deg maps channel name -> detector azimuth (normal-map frame, x = column, y = row; the
    configs use 215.72 deg + channel name, see bse_calib/README.md)."""
    table = vft_cfg["detector_azimuth_deg"]
    for key in (channel, int(channel), str(int(channel)), float(channel)):
        if key in table:
            return float(table[key])
    raise KeyError(f"vft.detector_azimuth_deg has no entry for channel {channel}")


def load_bse_model(
    ckpt_dir: str | Path,
    angle: int,
    device: torch.device,
    *,
    quiet: bool = False,
) -> InterpretableSim2Real:
    """Frozen BSE calibration model of channel `angle` (<ckpt_dir>/best_model_{angle}.pth)."""
    path = Path(ckpt_dir) / f"best_model_{angle}.pth"
    if not path.is_file():
        raise FileNotFoundError(f"BSE checkpoint missing: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    kw = _bse_model_kwargs(ckpt)
    m = InterpretableSim2Real(**kw)
    m.load_state_dict(ckpt["model_state_dict"], strict=True)
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    if not quiet:
        print(
            f"[load_bse] angle={angle} detector_azimuth={kw['detector_azimuth_deg']:.2f} deg "
            f"residual_hidden_ch={kw['residual_hidden_ch']} lut_temperature={kw['lut_temperature']} from {path.name}"
        )
    return m


def load_bse_models(
    ckpt_dir: str | Path,
    angles: List[int],
    device: torch.device,
) -> Dict[int, InterpretableSim2Real]:
    return {ang: load_bse_model(ckpt_dir, ang, device) for ang in angles}


class VFTBundle:
    """Intensity forward model: VSA file, emission-direction grid and (intensity_mode vft) the frozen VFT."""

    def __init__(
        self,
        model,
        vsa_path: str,
        phi_num: int,
        device: torch.device,
        intensity_mode: str,
    ):
        self.model = model
        self.vacuum_pad_normal = vacuum_pad_normal
        self.vsa_path = vsa_path
        self.phi_num = phi_num
        self.device = device
        self.intensity_mode = intensity_mode
        self._pre_cache: Dict[float, Any] = {}

    def precompute(self, azimuth_angle_degree: float):
        """Directions, angular weights and VSA rotated to one detector azimuth (cached per azimuth)."""
        if azimuth_angle_degree not in self._pre_cache:
            self._pre_cache[azimuth_angle_degree] = build_precompute(
                vsa_mask_path=self.vsa_path,
                phi_num=self.phi_num,
                azimuth_angle_degree=float(azimuth_angle_degree),
                device=str(self.device),
                dtype=torch.float32,
            )
        return self._pre_cache[azimuth_angle_degree]


def load_vft(cfg: Dict[str, Any], device: torch.device) -> VFTBundle:
    mode = str(cfg["intensity_mode"]).lower()
    if mode not in ("vsa_only", "vft"):
        raise ValueError(f"Unknown vft.intensity_mode: {mode!r} (use 'vsa_only' or 'vft')")
    phi_num = int(cfg["phi_num"])
    vsa_path = str(cfg["vsa"])

    if mode == "vsa_only":
        print("[load_vft] intensity_mode=vsa_only (VSA-integrated intensity)")
        return VFTBundle(model=None, vsa_path=vsa_path, phi_num=phi_num, device=device, intensity_mode=mode)

    model = load_vft_model(cfg["ckpt"], phi_num=phi_num, device=device)
    trained = model.train_cfg
    for key in ("vf_size", "pad"):
        if key in trained and int(cfg[key]) != int(trained[key]):
            print(
                f"[load_vft] WARNING: vft.{key}={cfg[key]} in the config, but the VFT checkpoint was "
                f"trained with {key}={trained[key]} ({cfg['ckpt']})"
            )
    return VFTBundle(model=model, vsa_path=vsa_path, phi_num=phi_num, device=device, intensity_mode=mode)
