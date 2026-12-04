"""Closed-loop loss (SI Note S9): L_recon through the frozen forward model (VSA/VFT intensity + BSE calibration)."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from lib.pipeline.intensity_post import clip_intensity_outliers
from lib.pipeline.canvas_expand import crop_to_output_bchw
from lib.pipeline.loaders import VFTBundle, vsa_azimuth_for_channel
from lib.vft.forward_trainable import intensities_from_normal


def grad_check_bse(model, device: torch.device) -> None:
    """Verify that BSE is differentiable w.r.t. [sim, normal]."""
    h, w = 32, 32
    sim = torch.randn(1, 1, h, w, device=device)
    normal = F.normalize(
        torch.randn(1, 3, h, w, device=device), p=2, dim=1
    )
    inp = torch.cat([sim, normal], dim=1)
    # cat/normalize yield non-leaf tensors; use a single leaf input
    inp = inp.clone().detach().requires_grad_(True)
    out = model(inp)
    loss = out.mean()
    loss.backward()
    if inp.grad is None:
        raise RuntimeError("BSE grad check failed: inp.grad is None")
    grad_norm = float(inp.grad.norm().item())
    if grad_norm <= 0 or not torch.isfinite(inp.grad).all():
        raise RuntimeError(
            f"BSE grad check failed: grad norm={grad_norm:.4e} (need > 0 and finite)"
        )


def grad_check_vft(
    vft: VFTBundle,
    vft_cfg: Dict[str, Any],
    device: torch.device,
) -> None:
    """Verify that the rendered intensity is differentiable w.r.t. the normals."""
    h, w = 16, 16
    normal = F.normalize(
        torch.randn(1, 3, h, w, device=device, requires_grad=True), p=2, dim=1
    )
    normal.retain_grad()
    pre = vft.precompute(0.0)
    inten = clip_intensity_outliers(intensities_from_normal(normal, vft, [pre], vft_cfg), vft_cfg)
    inten.mean().backward()
    g = normal.grad
    if g is None or float(g.norm().item()) <= 0 or not torch.isfinite(g).all():
        label = vft_cfg["intensity_mode"]
        raise RuntimeError(f"Intensity grad check failed ({label}): normal.grad missing or zero")


def _gauss_lowpass_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian low-pass of a (B, C, H, W) tensor, reflect padding."""
    rad = int(np.ceil(3.0 * sigma))
    rad = min(rad, x.shape[-1] - 1, x.shape[-2] - 1)
    t = torch.arange(-rad, rad + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, 1, -1)
    b, c, h, w = x.shape
    y = x.reshape(b * c, 1, h, w)
    y = F.conv2d(F.pad(y, (rad, rad, 0, 0), mode="reflect"), k)
    y = F.conv2d(F.pad(y, (0, 0, rad, rad), mode="reflect"), k.transpose(-1, -2))
    return y.reshape(b, c, h, w)


def compute_l_recon(
    pretrain: torch.nn.Module,
    vft: VFTBundle,
    sem_4ch: torch.Tensor,
    targets: Dict[int, np.ndarray],
    vft_azimuths: List[int],
    ckpt_angle_map: Dict[int, int],
    bse_models: Dict[int, torch.nn.Module],
    pipeline_cfg: Dict[str, Any],
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    L_recon = sum over quadrants of the L1 loss; writes dL/d(Pretrain) into p.grad.
    Caller must opt.zero_grad() before and opt.step() after; do not call loss.backward().

    Channel-common offset (pretrain.adapt.common_offset_sigma_px): brightness that is the same in all four
    quadrants and smooth on the scale sigma_px (composition / crystal-orientation contrast, beam current) carries no
    direction-dependent topographic information and cannot be produced by a frozen forward model of the geometry.
    It is estimated in closed form from the measurement each step,
        c = G_sigma * mean_q (I_q - I_hat_q)     (no gradient; recomputed from the current prediction),
    and added to every predicted quadrant before the loss, so the geometry is fitted to the channel differences
    and the local contrast.

    sem_4ch is the expanded canvas (canvas_expand); the network output and the intensities are centre-cropped to the
    output size before the BSE models and the loss. The four intensity maps come from one pass (the VFT EA does not
    depend on the azimuth), and the gradient of the summed loss is taken once (equal to the sum of the per-quadrant
    gradients), with one backward pass through the pretrain network per call.
    """
    device = sem_4ch.device
    vft_cfg = pipeline_cfg["vft"]
    sigma_px = float(pipeline_cfg["pretrain"]["adapt"]["common_offset_sigma_px"])
    normal = pretrain(sem_4ch)

    trainable = [p for p in pretrain.parameters() if p.requires_grad]

    # Intensity of every quadrant from one pass, then the frozen BSE model of each quadrant.
    pres = [vft.precompute(vsa_azimuth_for_channel(vft_cfg, vft_az)) for vft_az in vft_azimuths]
    intensity_all = intensities_from_normal(normal, vft, pres, vft_cfg)  # (1, n_ang, h, w)
    normal_out = crop_to_output_bchw(normal, pipeline_cfg)
    preds: List[torch.Tensor] = []
    tgts: List[torch.Tensor] = []
    for i, vft_az in enumerate(vft_azimuths):
        bse = bse_models[int(ckpt_angle_map[vft_az])]
        intensity = clip_intensity_outliers(intensity_all[:, i:i + 1], vft_cfg)
        intensity = crop_to_output_bchw(intensity, pipeline_cfg)
        preds.append(bse(torch.cat([intensity, normal_out], dim=1)))
        tgt = torch.from_numpy(targets[vft_az]).to(device=device, dtype=intensity.dtype)
        tgts.append(tgt.unsqueeze(0).unsqueeze(0))

    with torch.no_grad():
        res_sum = None
        for pred, tgt in zip(preds, tgts):
            r = tgt - pred.detach()
            res_sum = r if res_sum is None else res_sum + r
        offset = _gauss_lowpass_2d(res_sum / float(len(vft_azimuths)), sigma_px).detach()
        del res_sum
    preds = [pred + offset for pred in preds]

    losses: List[torch.Tensor] = [F.l1_loss(pred, tgt) for pred, tgt in zip(preds, tgts)]

    grads = torch.autograd.grad(torch.stack(losses).sum(), trainable, allow_unused=True)
    for p, g in zip(trainable, grads):
        if g is None:
            continue
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad = p.grad + g

    values = torch.stack([la.detach() for la in losses]).tolist()  # one device sync per call
    per_angle: Dict[str, float] = {}
    loss_sum = 0.0
    for vft_az, val in zip(vft_azimuths, values):
        per_angle[str(vft_az)] = float(val)
        loss_sum += per_angle[str(vft_az)]
    total = torch.tensor(loss_sum, device=device, dtype=normal.dtype)
    return total, per_angle
