# model.py - hierarchical BSE calibration model
"""
Staged interpretable calibration model (SI Note S8):

Stage 1: multi-layer sigmoid contrast
Stage 1.5: bounded normal-conditioned contrast modulation, re-centered in
    coarse morphology bins so that the bin means stay unchanged
Stage 2: physics correction
    - slope LUT: f(|sin theta|)
    - directional slope LUT: f(nx*cos(az) + ny*sin(az))
      -> "toward vs away from the detector" asymmetry
    - curvature LUT: f(curvature)
Stage 3: U-Net refinement with a global branch, applied as a bounded, high-passed
    residual on top of Stage 2 (local corrections only)

The same class is used for training (train.py) and as the frozen calibration stage of the
closed-loop reconstruction (sem_recon).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .utils import compute_slope_from_normal, compute_curvature_from_normal
except ImportError:
    from utils import compute_slope_from_normal, compute_curvature_from_normal


class SigmoidLayer(nn.Module):
    """Learnable sigmoid: scale * sigmoid(gain * x + bias) + offset"""
    def __init__(self, init_gain=1.0, init_bias=0.0,
                 init_scale=1.0, init_offset=0.0):
        super().__init__()
        self.gain   = nn.Parameter(torch.tensor(float(init_gain)))
        self.bias   = nn.Parameter(torch.tensor(float(init_bias)))
        self.scale  = nn.Parameter(torch.tensor(float(init_scale)))
        self.offset = nn.Parameter(torch.tensor(float(init_offset)))

    def forward(self, x):
        return self.scale * torch.sigmoid(self.gain * x + self.bias) + self.offset

    def describe(self):
        return (f"{self.scale.item():.4f} * sigmoid("
                f"{self.gain.item():.4f} * x + {self.bias.item():.4f})"
                f" + {self.offset.item():.4f}")


class LocallyLinearLUT(nn.Module):
    """
    Piecewise locally-linear LUT with RBF soft-weighting.
    f_k(x) = value_k + slope_k * (x - pos_k)
    output(x) = sum_k w_k(x) * f_k(x)
    Params per knot: 2 (value + slope).
    """
    def __init__(self, n_knots=16, input_range=(0., 1.), temperature=0.5):
        super().__init__()
        self.n_knots = n_knots
        self.input_min, self.input_max = input_range
        self.temperature = temperature
        kp = torch.linspace(input_range[0], input_range[1], n_knots)
        self.register_buffer('knot_positions', kp)
        self.knot_values = nn.Parameter(torch.zeros(n_knots))
        self.knot_slopes = nn.Parameter(torch.zeros(n_knots))

    def forward(self, x):
        shape = x.shape
        xf = x.flatten().unsqueeze(1)
        kp = self.knot_positions.unsqueeze(0)
        dist_sq = (xf - kp) ** 2
        spacing = (self.input_max - self.input_min) / (self.n_knots - 1)
        sigma = spacing * self.temperature
        log_w = -dist_sq / (2 * sigma ** 2 + 1e-8)
        w = F.softmax(log_w, dim=1)
        dx = xf - kp
        local_out = self.knot_values.unsqueeze(0) + self.knot_slopes.unsqueeze(0) * dx
        return (w * local_out).sum(dim=1).view(shape)

    def get_curve(self, n_points=200):
        x = torch.linspace(self.input_min, self.input_max, n_points,
                           device=self.knot_positions.device)
        with torch.no_grad():
            y = self.forward(x)
        return x.cpu().numpy(), y.cpu().numpy()

    def get_knots(self):
        return (self.knot_positions.cpu().numpy(),
                self.knot_values.detach().cpu().numpy(),
                self.knot_slopes.detach().cpu().numpy())


class BoundedContrastModulation(nn.Module):
    """Stage 1.5 gain predictor.

    The module predicts a bounded gain
        gamma = 1 + gamma_max * tanh(w · [I1/255, nx, ny, nz] + b)
    rather than an additive gray-level residual. It is initialized to
    gamma=1 and is re-centered per morphology bin in InterpretableSim2Real.
    """
    def __init__(self, in_ch=4, gamma_max=0.35):
        super().__init__()
        self.gamma_max = float(gamma_max)
        self.linear = nn.Conv2d(in_ch, 1, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        a = self.linear(x)
        return 1.0 + self.gamma_max * torch.tanh(a), a


def _conv_block(in_c, out_c, n_layers=2):
    layers = []
    for i in range(n_layers):
        layers += [
            nn.Conv2d(in_c if i == 0 else out_c, out_c, 3, padding=1),
            nn.GELU(),
        ]
    return nn.Sequential(*layers)


class UNetResidual(nn.Module):
    """
    U-Net for the Stage-3 residual.
    Encoder-decoder with skip connections + global brightness branch; the decoder upsamples bilinearly and
    applies a 3x3 convolution. The output is zero-initialized, so the residual starts at zero.
    """
    def __init__(self, in_ch=4, base_ch=12):
        super().__init__()
        # Encoder: in_ch -> base -> 2 base -> 4 base
        self.enc1 = _conv_block(in_ch, base_ch)       # 1/1
        self.enc2 = _conv_block(base_ch, base_ch * 2) # 1/2
        self.enc3 = _conv_block(base_ch * 2, base_ch * 4)  # 1/4
        self.pool = nn.MaxPool2d(2, 2)
        # Bottleneck
        self.bottleneck = _conv_block(base_ch * 4, base_ch * 8)

        # Decoder: bilinear upsampling followed by a 3x3 convolution
        def up(cin, cout):
            return nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 nn.Conv2d(cin, cout, 3, padding=1))
        self.up3 = up(base_ch * 8, base_ch * 4)
        self.dec3 = _conv_block(base_ch * 8, base_ch * 4)  # concat enc3
        self.up2 = up(base_ch * 4, base_ch * 2)
        self.dec2 = _conv_block(base_ch * 4, base_ch * 2)   # concat enc2
        self.up1 = up(base_ch * 2, base_ch)
        self.dec1 = _conv_block(base_ch * 2, base_ch)      # concat enc1
        self.out_conv = nn.Conv2d(base_ch, 1, 1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        # Global branch
        self.global_fc = nn.Sequential(
            nn.Linear(in_ch, base_ch * 2),
            nn.GELU(),
            nn.Linear(base_ch * 2, 1),
        )
        nn.init.zeros_(self.global_fc[-1].weight)
        nn.init.zeros_(self.global_fc[-1].bias)

    def forward(self, x):
        e1 = self.enc1(x)           # B, C, H, W
        e2 = self.enc2(self.pool(e1))   # B, 2C, H/2, W/2
        e3 = self.enc3(self.pool(e2))   # B, 4C, H/4, W/4
        b = self.bottleneck(self.pool(e3))  # B, 8C, H/8, W/8
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))  # B, 4C, H/4, W/4
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))  # B, 2C, H/2, W/2
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))  # B, C, H, W
        local = self.out_conv(d1)
        g = x.mean(dim=[2, 3])
        offset = self.global_fc(g).unsqueeze(-1).unsqueeze(-1)
        return local + offset


class InterpretableSim2Real(nn.Module):
    """
    Hierarchical Sim2Real calibration (gradient-continuous).
    Stage 1: sigmoid contrast
    Stage 1.5: bounded, mean-preserving contrast modulation
    Stage 2: slope + directional slope + curvature LUT
    Stage 3: bounded, high-passed U-Net residual

    The default arguments are the settings of the trained models (train.py).
    """
    def __init__(self, slope_lut_knots=16, dir_slope_lut_knots=16, curvature_lut_knots=16,
                 n_contrast_layers=2, residual_hidden_ch=12,
                 detector_azimuth_deg=0.0, lut_temperature=1.0, target_scale=255.0,
                 stage15_gamma_max=0.35,
                 morph_slope_bins=4, morph_dir_bins=5,
                 morph_curv_bins=4, morph_curv_max=0.5,
                 stage3_residual_max=0.2, stage3_highpass_sigma=8.0):
        super().__init__()
        # Stage 3: output = clamp(stage2 + HP[target_scale * stage3_residual_max * tanh(UNet)]), starting exactly at
        # Stage 2. HP is the high-pass r - G_sigma * r (Gaussian, sigma = stage3_highpass_sigma px, reflect padding),
        # so Stage 3 makes LOCAL corrections and keeps the regional brightness of Stage 2.
        self.stage3_residual_max = float(stage3_residual_max)
        self.stage3_highpass_sigma = float(stage3_highpass_sigma)
        if self.stage3_highpass_sigma > 0:
            rad = int(math.ceil(3.0 * self.stage3_highpass_sigma))
            g = torch.exp(-0.5 * (torch.arange(-rad, rad + 1, dtype=torch.float32) / self.stage3_highpass_sigma) ** 2)
            self.register_buffer("stage3_hp_kernel", (g / g.sum()).view(1, 1, 1, -1), persistent=False)
        self.slope_lut_knots = slope_lut_knots
        self.dir_slope_lut_knots = dir_slope_lut_knots
        self.curvature_lut_knots = curvature_lut_knots
        self.n_contrast_layers = n_contrast_layers
        self.lut_temperature = lut_temperature
        self.target_scale = target_scale
        self.detector_azimuth_rad = detector_azimuth_deg * math.pi / 180.0
        self.stage15_gamma_max = float(stage15_gamma_max)
        self.morph_slope_bins = int(morph_slope_bins)
        self.morph_dir_bins = int(morph_dir_bins)
        self.morph_curv_bins = int(morph_curv_bins)
        self.morph_curv_max = float(morph_curv_max)
        self.n_morph_bins = self.morph_slope_bins * self.morph_dir_bins * self.morph_curv_bins

        # Stage 1: contrast layers, last layer maps to target range [0, target_scale]
        self.contrast_layers = nn.ModuleList()
        if n_contrast_layers == 1:
            self.contrast_layers.append(SigmoidLayer(
                init_gain=10.0, init_bias=-1.5,
                init_scale=target_scale, init_offset=0.0))
        else:
            self.contrast_layers.append(SigmoidLayer(
                init_gain=10.0, init_bias=-1.5, init_scale=1.0, init_offset=0.0))
            for i in range(n_contrast_layers - 1):
                is_last = (i == n_contrast_layers - 2)
                self.contrast_layers.append(SigmoidLayer(
                    init_gain=6.0, init_bias=-3.0,
                    init_scale=target_scale if is_last else 1.1,
                    init_offset=0.0 if is_last else -0.05))

        # Stage 1.5: bounded contrast gain; no additive normal-dependent residual.
        self.stage15_gain_net = BoundedContrastModulation(in_ch=4, gamma_max=stage15_gamma_max)

        # Stage 2
        self.slope_lut = LocallyLinearLUT(
            n_knots=slope_lut_knots, input_range=(0., 1.), temperature=lut_temperature)
        self.dir_slope_lut = LocallyLinearLUT(
            n_knots=dir_slope_lut_knots, input_range=(-1., 1.), temperature=lut_temperature)
        self.curvature_lut = LocallyLinearLUT(
            n_knots=curvature_lut_knots, input_range=(0., 0.5),
            temperature=lut_temperature)
        # Physics prior of the directional slope LUT (init_physics_prior, physics_regularization_loss)
        self.register_buffer(
            "dir_slope_lut_prior_values",
            -0.03 * self.dir_slope_lut.knot_positions.detach().clone(),
        )

        # Stage 3: U-Net. Input: 4 channels (stage2_norm, nx, ny, nz)
        self.residual_net = UNetResidual(in_ch=4, base_ch=residual_hidden_ch)

    def _gauss_lowpass(self, x):
        """Separable Gaussian low-pass (sigma = stage3_highpass_sigma px) with reflect padding."""
        k = self.stage3_hp_kernel.to(dtype=x.dtype)
        rad = k.shape[-1] // 2
        B, C, H, W = x.shape
        y = x.reshape(B * C, 1, H, W)
        y = F.conv2d(F.pad(y, (rad, rad, 0, 0), mode="reflect"), k)
        y = F.conv2d(F.pad(y, (0, 0, rad, rad), mode="reflect"), k.transpose(-1, -2))
        return y.reshape(B, C, H, W)

    def _morphology_bins(self, slope, dir_slope, curvature):
        """Return fixed morphology-bin ids from slope, directional slope, curvature."""
        eps = 1e-6
        s = torch.clamp(slope, 0.0, 1.0 - eps)
        d = torch.clamp((dir_slope + 1.0) * 0.5, 0.0, 1.0 - eps)
        c = torch.clamp(curvature / max(self.morph_curv_max, eps), 0.0, 1.0 - eps)

        sb = torch.floor(s * self.morph_slope_bins).long()
        db = torch.floor(d * self.morph_dir_bins).long()
        cb = torch.floor(c * self.morph_curv_bins).long()
        return (sb * self.morph_dir_bins + db) * self.morph_curv_bins + cb

    def _bin_mean_like(self, value, bin_ids):
        """Per-image per-bin mean broadcast back to image shape.

        Computed for the whole batch at once (same result as a per-image loop). The means are read back with
        torch.gather, whose backward is a scatter_add; indexing with means[ids] would give the same values but
        its backward (index_put_ with accumulate) dominates the GPU time of a Phase-1 step.
        """
        B, _, H, W = value.shape
        nb = self.n_morph_bins
        flat_v = value.reshape(-1)
        ids = (bin_ids.reshape(B, -1) + nb * torch.arange(B, device=value.device)[:, None]).reshape(-1)
        sums = torch.zeros(B * nb, device=value.device, dtype=value.dtype).scatter_add(0, ids, flat_v)
        counts = torch.zeros(B * nb, device=value.device, dtype=value.dtype).scatter_add(
            0, ids, torch.ones_like(flat_v))
        means = sums / counts.clamp_min(1.0)
        return torch.gather(means, 0, ids).view(B, 1, H, W)

    def forward(self, x, return_components=False):
        sim = x[:, 0:1, :, :]
        normal = x[:, 1:4, :, :]
        ts = self.target_scale + 1e-8

        # Geometry descriptors are shared by Stage 1.5 bins and Stage 2 LUTs.
        slope = compute_slope_from_normal(normal)
        nx = normal[:, 0:1, :, :]
        ny = normal[:, 1:2, :, :]
        dir_slope = (nx * math.cos(self.detector_azimuth_rad)
                     + ny * math.sin(self.detector_azimuth_rad))
        curvature = compute_curvature_from_normal(normal)
        bin_ids = self._morphology_bins(slope, dir_slope, curvature)

        # Stage 1: feed I_sim directly. The simulated intensity is numerically small,
        # so it enters Stage 1 at its raw scale.
        stage1_out = sim
        for layer in self.contrast_layers:
            stage1_out = layer(stage1_out)

        # Stage 1.5: bounded contrast modulation around morphology-bin means.
        stage1_norm = stage1_out / ts
        gain_in = torch.cat([stage1_norm, normal], dim=1)
        gamma_15, gamma_raw = self.stage15_gain_net(gain_in)
        mean_stage1 = self._bin_mean_like(stage1_out, bin_ids)
        delta1 = stage1_out - mean_stage1
        a15 = gamma_15 * delta1
        mean_a15 = self._bin_mean_like(a15, bin_ids)
        stage1_5_unclipped = mean_stage1 + a15 - mean_a15
        stage1_5_out = torch.clamp(stage1_5_unclipped, 0.0, float(self.target_scale))

        # Stage 2
        slope_corr = self.slope_lut(slope)
        dir_slope_corr = self.dir_slope_lut(dir_slope)
        curv_corr = self.curvature_lut(curvature)

        # LUT outputs are normalized; multiplying by target_scale gives a correction on the scale of the target
        stage2_out = stage1_5_out + self.target_scale * (slope_corr + dir_slope_corr + curv_corr)
        stage2_out = torch.clamp(stage2_out, 0.0, float(self.target_scale))

        # Stage 3: U-Net input = normalized stage2 + normal
        s2_for_res = stage2_out / ts
        res_in = torch.cat([s2_for_res, normal], dim=1)   # (B, 4, H, W)

        if getattr(self, "skip_stage3", False):
            # Phase 1/2 losses never use Stage 3; skipping it only saves memory and time (same gradients).
            stage3_out = stage2_out
            output = stage3_out
            residual = None
            stage3_raw = None
        else:
            # Bounded residual: output = clamp(stage2 + target_scale * r_max * tanh(UNet)), starting at Stage 2
            stage3_raw = self.residual_net(res_in)
            r = self.target_scale * self.stage3_residual_max * torch.tanh(stage3_raw)
            if self.stage3_highpass_sigma > 0:
                r = r - self._gauss_lowpass(r)          # local corrections only (no regional brightness)
            stage3_out = torch.clamp(stage2_out + r, 0.0, float(self.target_scale))
            residual = stage3_out - stage2_out
            output = stage3_out

        if return_components:
            comp = {
                'stage1_out': stage1_out,
                'stage15_gamma': gamma_15,
                'stage15_gamma_raw': gamma_raw,
                'stage15_bin_ids': bin_ids,
                'stage15_mean_stage1': mean_stage1,
                'stage15_unclipped': stage1_5_unclipped,
                'stage1_5_out': stage1_5_out,
                'slope': slope,
                'slope_correction': slope_corr,
                'dir_slope': dir_slope,
                'dir_slope_correction': dir_slope_corr,
                'curvature': curvature,
                'curvature_correction': curv_corr,
                'stage2_out': stage2_out,
                'stage3_out': stage3_out,
            }
            if residual is not None:
                comp['residual'] = residual
            if stage3_raw is not None:
                comp['stage3_raw'] = stage3_raw
            return output, comp
        return output

    def lut_smoothness_loss(self):
        """
        LUT smoothness regularization: mean squared second difference of each LUT evaluated at its knots.
        This keeps the curves smooth in data-sparse regions (e.g., extreme slope angles).
        """
        device = next(self.parameters()).device
        total = torch.tensor(0.0, device=device)
        for lut in (self.slope_lut, self.dir_slope_lut, self.curvature_lut):
            x = lut.knot_positions
            y = lut(x)
            if y.numel() >= 3:
                ddy = y[2:] - 2 * y[1:-1] + y[:-2]
                total = total + (ddy ** 2).mean()
        return total

    def init_physics_prior(self):
        """Initialize LUT knots with physics-motivated priors.

        dir_slope_lut: negative linear slope y = -k*x.
            Rationale: the sim already contains Lambert cosine (n·d) weighting,
            so Stage 2 corrections tend to REDUCE the directional effect
            (anti-phase relative to Lambert cosine).

        slope_lut: small positive ramp y = k*x.
            Rationale: higher surface tilt generally needs a positive brightness
            correction because the sim's simple n·d may underestimate the
            tilt-dependent BSE yield increase (see Reimer Fig 4.1).
        """
        with torch.no_grad():
            # dir_slope_lut: y ≈ -k*x (anti-phase Lambert correction)
            k_dir = 0.03
            kp = self.dir_slope_lut.knot_positions
            self.dir_slope_lut.knot_values.copy_(-k_dir * kp)
            self.dir_slope_lut.knot_slopes.fill_(-k_dir)
            self.dir_slope_lut_prior_values.copy_(-k_dir * kp.detach().clone())

            # slope_lut: y ≈ +k*x (higher tilt = brighter)
            k_slope = 0.02
            kp_s = self.slope_lut.knot_positions
            self.slope_lut.knot_values.copy_(k_slope * kp_s)
            self.slope_lut.knot_slopes.fill_(k_slope)

    def physics_regularization_loss(self):
        """Penalize deviations of dir_slope_lut from its physics prior.

        The directional slope LUT should stay close to linear because
        the directional component of Lambert cosine (cos modulation) maps
        linearly through the projection nx*cos(az)+ny*sin(az).

        Computes: MSE( dir_slope_lut(x) - prior(x) ) at the knots.

        This keeps the LUT smooth and physically interpretable while still
        allowing data-driven refinement of the exact shape.
        """
        dev = self.dir_slope_lut.knot_positions.device
        x = self.dir_slope_lut.knot_positions
        y = self.dir_slope_lut(x)
        prior = self.dir_slope_lut_prior_values
        return ((y - prior.to(device=dev, dtype=y.dtype)) ** 2).mean()

    def get_stage1_curve(self, sim_range=(0., 0.5), n_points=300):
        dev = next(self.parameters()).device
        lo, hi = sim_range
        m = (hi - lo) * 0.2
        xv = torch.linspace(lo - m, hi + m, n_points, device=dev)
        with torch.no_grad():
            yv = xv.clone()
            for layer in self.contrast_layers:
                yv = layer(yv)
        return xv.cpu().numpy(), yv.cpu().numpy()

    def get_interpretable_params(self):
        p = {}
        for i, layer in enumerate(self.contrast_layers):
            p[f'contrast_{i}_gain']   = layer.gain.item()
            p[f'contrast_{i}_bias']   = layer.bias.item()
            p[f'contrast_{i}_scale']  = layer.scale.item()
            p[f'contrast_{i}_offset'] = layer.offset.item()
        for name, lut in [('slope', self.slope_lut),
                          ('dir_slope', self.dir_slope_lut),
                          ('curvature', self.curvature_lut)]:
            k = lut.get_knots()
            p[f'{name}_lut_values'] = k[1].tolist()
            p[f'{name}_lut_slopes'] = k[2].tolist()
        return p

    def get_lut_curves(self):
        c = {}
        for name, lut in [('slope', self.slope_lut),
                          ('dir_slope', self.dir_slope_lut),
                          ('curvature', self.curvature_lut)]:
            c[name] = lut.get_curve()
            c[f'{name}_knots'] = lut.get_knots()
        return c

    def describe_transform(self):
        az = self.detector_azimuth_rad * 180.0 / math.pi
        d = ("\nBSE calibration transform:\n"
             + "=" * 50 + "\n"
             + f"Stage 1 - Contrast ({self.n_contrast_layers}-layer sigmoid):\n")
        for i, layer in enumerate(self.contrast_layers):
            d += f"    Layer {i+1}: {layer.describe()}\n"
        s15 = sum(p.numel() for p in self.stage15_gain_net.parameters())
        d += (f"\nStage 1.5 - Mean-Preserving Contrast Modulation ({s15} params):\n"
              f"    gamma = 1 + gamma_max * tanh(a), gamma_max={self.stage15_gamma_max:.3f}\n"
              f"    morphology bins = {self.n_morph_bins}\n")
        d += (f"\nStage 2 - Physics Correction:\n"
              f"    Slope LUT: {self.slope_lut_knots} knots x 2 params\n"
              f"    Dir Slope LUT: {self.dir_slope_lut_knots} knots x 2 params "
              f"(azimuth={az:.0f} deg)\n"
              f"    Curvature LUT: {self.curvature_lut_knots} knots x 2 params\n")
        s3 = sum(p.numel() for p in self.residual_net.parameters())
        d += (f"\nStage 3 - U-Net ({s3} params):\n"
              f"    input = [stage2_norm, nx, ny, nz]\n"
              f"    output = clamp(stage2 + HP[{float(self.target_scale):.0f} * {self.stage3_residual_max:.2f}"
              f" * tanh(UNet(input))]), high-pass sigma = {self.stage3_highpass_sigma:.1f} px\n")
        d += "=" * 50 + "\n"
        return d

    def count_parameters(self):
        s1 = 4 * self.n_contrast_layers
        s1_5 = sum(p.numel() for p in self.stage15_gain_net.parameters())
        s2 = 2 * (self.slope_lut_knots + self.dir_slope_lut_knots + self.curvature_lut_knots)
        s3 = sum(p.numel() for p in self.residual_net.parameters())
        return {'stage1': s1, 'stage1_5': s1_5, 'stage2': s2,
                'stage3_residual': s3,
                'total': s1 + s1_5 + s2 + s3}
