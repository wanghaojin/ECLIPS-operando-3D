# train.py - BSE calibration training (SI Note S8)
"""
Usage (all folders are command-line arguments, see --help):
    python train.py --depth-dir ... --sim-dir ... --real-dir ... --pixel-size ... --save-dir ... --stop-after-phase2
    python train.py --depth-dir ... --sim-dir ... --real-dir ... --pixel-size ... --save-dir ... \
        --phase3-from <phase-2 run>/checkpoints/phase2_end_{angle}.pth

Each channel (0/90/180/270) trains a SEPARATE model because
the directional slope LUT depends on the detector-sample geometry.

Phase 1: Stage 1 + bounded mean-preserving Stage 1.5; image-statistics losses.
Phase 2: Stage 2 LUTs; pixel-wise normalized L1 on Stage 2.
Phase 3: Stage 3 only (bounded, high-passed residual); normalized MSE on the final output, with blurred and
         perturbed input normals.

Visualization includes physics-labeled LUT curves:
  - slope_lut:     x = sin(theta), theta = surface tilt angle
  - dir_slope_lut: x = nx*cos(az)+ny*sin(az), toward/away from detector
  - curvature_lut: x = |dn/dx|+|dn/dy|, edge brightness effect
"""

import argparse
import os, random, math, json
from datetime import datetime
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from .model import InterpretableSim2Real
    from .dataset import BSECalibDataset
    from .loss import BSECalibLoss
    from .utils import compute_slope_from_normal, compute_curvature_from_normal
except ImportError:
    from model import InterpretableSim2Real
    from dataset import BSECalibDataset
    from loss import BSECalibLoss
    from utils import compute_slope_from_normal, compute_curvature_from_normal

# =========================================================================
# CONFIG
# =========================================================================
# Data and output folders: command line (--depth-dir, --sim-dir, --real-dir, --save-dir, --cache-dir)
DEPTH_DIR = None   # height maps (m), e.g. AFM maps registered to the BSE images
SIM_DIR   = None   # simulated BSE input at the pixel size of the height maps (make_sem_simulation.py)
REAL_DIR  = None   # measured BSE images
# The four channels (each gets its own model)
ANGLES    = ["0", "90", "180", "270"]
METER_PER_PIXEL = None   # --pixel-size: metres per pixel of the height maps (slopes are computed at this size)
TEST_FRACTION = 0.1     # --test-fraction: share of the samples held out for testing (random, by sample)
CACHE_DIR = None   # preloaded inputs/targets (memory-mapped), built on first use; default <save-dir>/cache
# Stage 3: output = clamp(Stage 2 + HP[255 * STAGE3_RESIDUAL_MAX * tanh(UNet)]), starting at Stage 2;
# HP high-passes the residual (Gaussian sigma STAGE3_HP_SIGMA px), so Stage 3 makes local corrections only.
# Phase-3 loss: MSE + LAMBDA_RESIDUAL * mean((residual/255)^2)
STAGE3_RESIDUAL_MAX = 0.2
STAGE3_HP_SIGMA = 8.0
LAMBDA_RESIDUAL = 0.05
STOP_AFTER_PHASE2 = False                 # --stop-after-phase2: save phase2_end_{angle}.pth and stop
PHASE3_FROM = None                        # --phase3-from: path pattern with {angle}; Phase 3 starts from it

SLOPE_LUT_KNOTS     = 16
DIR_SLOPE_LUT_KNOTS = 16
CURVATURE_LUT_KNOTS = 16
N_CONTRAST_LAYERS   = 2
RESIDUAL_HIDDEN_CH  = 12    # U-Net base channels (Stage-3 input: 4 channels)
LUT_TEMPERATURE     = 1.0    # RBF blending width of the LUTs (in knot spacings)
TARGET_SCALE        = 255.0  # measured BSE gray scale; raw small I_sim enters Stage 1 directly
STAGE15_GAMMA_MAX   = 0.35
MORPH_SLOPE_BINS    = 4
MORPH_DIR_BINS      = 5
MORPH_CURV_BINS     = 4
MORPH_CURV_MAX      = 0.5
BIN_MIN_PIXELS      = 128

LAMBDA_BRIGHT        = 1.0
LAMBDA_CONTRAST_GLOBAL = 1.0
LAMBDA_CONTRAST_BIN  = 1.0
LAMBDA_MEAN_PRES_BIN = 1.0
LAMBDA_GAMMA         = 0.05
LAMBDA_LUT_SMOOTH    = 0.05   # LUT outputs are already normalized; moderate smoothing suffices
LAMBDA_LUT_PHYSICS   = 0.2    # weakly keep dir_slope LUT near physical initialization

# Three-phase training:
#   Stage 2 is initialized to theory (init_physics_prior) at model creation.
#   Phase 1: Stage 1 + 1.5 only (Stage 2 frozen at theory, Stage 3 frozen)
#   Phase 2: Stage 2 LUTs only (Stage 1+1.5 frozen, Stage 3 frozen)
#   Phase 3: Stage 3 only (everything else frozen)
PHASE1_EPOCHS  = 300   # Stage 1 + bounded Stage 1.5
PHASE2_EPOCHS  = 600   # end of Phase 2 (Stage 2 LUTs)
EPOCHS         = 1400  
BATCH_SIZE     = 32
LR             = 3e-4
LUT_LR_MULT    = 3.0
STAGE3_LR      = 1e-4   # Phase-3 learning rate
MAX_GRAD_NORM  = 1.0
NUM_WORKERS    = 0
SEED           = 42

SAVE_DIR       = None   # --save-dir
LOG_INTERVAL   = 10
VIZ_INTERVAL   = 50
SAVE_INTERVAL  = 400
# =========================================================================


def atomic_torch_save(obj, path):
    """Write checkpoint via a temp file, then atomically replace the target."""
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def apply_cli_overrides():
    """Command line: data and output folders (required) and training options. Returns the parsed arguments."""
    global EPOCHS, PHASE1_EPOCHS, PHASE2_EPOCHS
    global SAVE_DIR
    global STOP_AFTER_PHASE2, PHASE3_FROM
    global DEPTH_DIR, SIM_DIR, REAL_DIR, CACHE_DIR, METER_PER_PIXEL, TEST_FRACTION
    ap = argparse.ArgumentParser(description="Train the hierarchical BSE calibration, one model per channel.")
    ap.add_argument("--depth-dir", required=True,
                    help="height maps {name}.npy in metres")
    ap.add_argument("--sim-dir", required=True,
                    help="simulated BSE input {name}-{a}.npy and _v_q.json (make_sem_simulation.py)")
    ap.add_argument("--real-dir", required=True,
                    help="measured BSE images {name}-{a}.npy of the same areas as the height maps")
    ap.add_argument("--pixel-size", type=float, required=True, help="metres per pixel of the height maps")
    ap.add_argument("--save-dir", required=True, help="output folder: checkpoints/, runs/ (TensorBoard), images/")
    ap.add_argument("--cache-dir", default=None,
                    help="cache of the preprocessed inputs and targets (default: <save-dir>/cache)")
    ap.add_argument("--test-fraction", type=float, default=TEST_FRACTION,
                    help=f"share of the samples held out for testing (random, by sample; default {TEST_FRACTION})")
    ap.add_argument("--angles", nargs="+", choices=ANGLES, default=ANGLES, help="channels to train (default: all four)")
    ap.add_argument("--epochs", type=int, default=None, help=f"total epochs (default {EPOCHS})")
    ap.add_argument("--phase1", type=int, default=None, help=f"last epoch of phase 1 (default {PHASE1_EPOCHS})")
    ap.add_argument("--phase2", type=int, default=None, help=f"last epoch of phase 2 (default {PHASE2_EPOCHS})")
    ap.add_argument("--stop-after-phase2", action="store_true", help="save phase2_end_{angle}.pth and stop")
    ap.add_argument("--phase3-from", default=None,
                    help="start phase 3 from these phase-2 checkpoints (path containing {angle})")
    a = ap.parse_args()
    DEPTH_DIR, SIM_DIR, REAL_DIR, SAVE_DIR = a.depth_dir, a.sim_dir, a.real_dir, a.save_dir
    CACHE_DIR = a.cache_dir or os.path.join(a.save_dir, "cache")
    METER_PER_PIXEL = a.pixel_size
    TEST_FRACTION = a.test_fraction
    STOP_AFTER_PHASE2 = a.stop_after_phase2
    PHASE3_FROM = a.phase3_from
    if a.epochs is not None:
        EPOCHS = a.epochs
    if a.phase1 is not None:
        PHASE1_EPOCHS = a.phase1
    if a.phase2 is not None:
        PHASE2_EPOCHS = a.phase2
    return a


def augment_normals(inp, p=0.5, sigma=(0.5, 2.0), noise=0.01):
    """Randomly blur (Gaussian, sigma in px) and add noise to the normal channels of a batch, then renormalise.
    Mimics reconstructed normals, which are smoother and carry small defects compared with AFM normals."""
    out = inp.clone()
    for b in range(inp.shape[0]):
        if random.random() >= p:
            continue
        s = random.uniform(*sigma)
        r = int(math.ceil(3 * s))
        x = torch.arange(-r, r + 1, device=inp.device, dtype=inp.dtype)
        k = torch.exp(-0.5 * (x / s) ** 2); k = k / k.sum()
        n = out[b:b + 1, 1:4].reshape(3, 1, *inp.shape[-2:])
        n = torch.nn.functional.conv2d(torch.nn.functional.pad(n, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1))
        n = torch.nn.functional.conv2d(torch.nn.functional.pad(n, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1))
        n = n.reshape(1, 3, *inp.shape[-2:]) + noise * torch.randn_like(out[b:b + 1, 1:4])
        n[:, 2:3] = n[:, 2:3].clamp_min(0.05)
        out[b:b + 1, 1:4] = n / n.norm(dim=1, keepdim=True)
    return out


class CachedBSEDataset(torch.utils.data.Dataset):
    """Same samples and preprocessing as BSECalibDataset, computed once and memory-mapped from CACHE_DIR."""

    def __init__(self, base, angle):
        self.samples = base.samples
        os.makedirs(CACHE_DIR, exist_ok=True)
        tag = f"angle{angle}_mpp{base.meter_per_pixel:.4e}_{os.path.basename(os.path.normpath(base.sim_dir))}"
        f_in, f_tg = (os.path.join(CACHE_DIR, f"{tag}_{k}.npy") for k in ("input", "target"))
        if not (os.path.exists(f_in) and os.path.exists(f_tg)):
            first = base[0]
            X = np.lib.format.open_memmap(f_in + ".tmp.npy", mode="w+", dtype=np.float32,
                                          shape=(len(base),) + tuple(first['input'].shape))
            Y = np.lib.format.open_memmap(f_tg + ".tmp.npy", mode="w+", dtype=np.float32,
                                          shape=(len(base),) + tuple(first['target'].shape))
            for i in range(len(base)):
                it = base[i]
                X[i] = it['input'].numpy(); Y[i] = it['target'].numpy()
            X.flush(); Y.flush(); del X, Y
            os.replace(f_in + ".tmp.npy", f_in); os.replace(f_tg + ".tmp.npy", f_tg)
        # Load fully into RAM (~5 GB): reading the memory-mapped file from disk every epoch is slower than
        # keeping the normals in RAM.
        self.X = np.load(f_in); self.Y = np.load(f_tg)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        return {'input': torch.from_numpy(self.X[i]), 'target': torch.from_numpy(self.Y[i]),
                'sample_name': s['sample_name'], 'angle': s['angle']}


def split_dataset_by_sample(dataset, test_ratio=0.1, seed=42):
    sample_names = sorted(set(s['sample_name'] for s in dataset.samples))
    rng = random.Random(seed)
    rng.shuffle(sample_names)
    n_test = max(1, int(len(sample_names) * test_ratio))
    test_names = set(sample_names[:n_test])
    train_idx = [i for i, s in enumerate(dataset.samples)
                 if s['sample_name'] not in test_names]
    test_idx  = [i for i, s in enumerate(dataset.samples)
                 if s['sample_name'] in test_names]
    return Subset(dataset, train_idx), Subset(dataset, test_idx)


@torch.no_grad()
def compute_lut_input_histograms(dataloader, detector_azimuth_rad, device, n_bins=100, max_batches=80):
    """Distribution of the LUT inputs over the training set, normalized and used as the confidence at each x
    (high where data exist)."""
    ranges = {"slope": (0.0, 1.0), "dir_slope": (-1.0, 1.0), "curvature": (0.0, 0.5)}
    counts = {k: np.zeros(n_bins, dtype=np.float64) for k in ranges}
    bin_edges = {k: np.linspace(r[0], r[1], n_bins + 1) for k, r in ranges.items()}
    az = detector_azimuth_rad
    for bi, batch in enumerate(dataloader):
        if max_batches is not None and bi >= max_batches:
            break
        inp = batch["input"].to(device)
        normal = inp[:, 1:4, :, :]
        slope = compute_slope_from_normal(normal).flatten().cpu().numpy()
        nx = normal[:, 0:1].flatten().cpu().numpy()
        ny = normal[:, 1:2].flatten().cpu().numpy()
        dir_slope = nx * math.cos(az) + ny * math.sin(az)
        curv = compute_curvature_from_normal(normal).flatten().cpu().numpy()
        for name, vals in [("slope", slope), ("dir_slope", dir_slope), ("curvature", curv)]:
            c, _ = np.histogram(vals, bins=bin_edges[name])
            counts[name] += c
    out = {}
    for k in ranges:
        c = np.array(counts[k], dtype=np.float64)
        c = c / (c.max() + 1e-12)
        out[k] = (0.5 * (bin_edges[k][:-1] + bin_edges[k][1:]), c)
    return out


@torch.no_grad()
def save_comparison(model, batch, device, save_path, n=4):
    """Sim | Normal | Stage1 | Stage1.5 | Stage2 | Final | Target."""
    model.eval()
    inp = batch['input'][:n].to(device)
    tgt = batch['target'][:n].to(device)
    out, comp = model(inp, return_components=True)

    n_actual = min(n, inp.size(0))
    titles = ['Sim Input', 'Normal Input', 'Stage1 Output', 'Stage1.5 Output',
              'Stage2 Output', 'Final Output', 'Real Target']
    n_cols = len(titles)
    fig, axes = plt.subplots(n_actual, n_cols, figsize=(4.0 * n_cols, 4.2 * n_actual))
    if n_actual == 1:
        axes = axes[np.newaxis, :]

    tmax = tgt.max().item()
    if tmax > 1.5:
        vmin_t, vmax_t = 0.0, 255.0
    else:
        vmin_t = max(0.0, tgt.min().item())
        vmax_t = min(1.0, tgt.max().item())
        if vmax_t <= 1.0 and vmin_t >= 0.0:
            vmin_t, vmax_t = 0.0, 1.0

    for i in range(n_actual):
        sim_img = inp[i, 0].detach().cpu().numpy()
        normal_rgb = inp[i, 1:4].detach().cpu().numpy().transpose(1, 2, 0)
        normal_rgb = np.clip((normal_rgb + 1.0) * 0.5, 0.0, 1.0)
        images = [
            sim_img,
            normal_rgb,
            comp['stage1_out'][i, 0].cpu().numpy(),
            comp['stage1_5_out'][i, 0].cpu().numpy(),
            comp['stage2_out'][i, 0].cpu().numpy(),
            out[i, 0].cpu().numpy(),
            tgt[i, 0].cpu().numpy(),
        ]
        for j, (img, title) in enumerate(zip(images, titles)):
            if title == 'Normal Input':
                axes[i, j].imshow(img)
            elif title == 'Sim Input':
                lo, hi = np.percentile(img, [1, 99])
                if hi <= lo:
                    hi = lo + 1e-6
                axes[i, j].imshow(img, cmap='gray', vmin=lo, vmax=hi)
            else:
                axes[i, j].imshow(img, cmap='gray', vmin=vmin_t, vmax=vmax_t)
            if i == 0:
                axes[i, j].set_title(title, fontsize=12, fontweight='bold')
            axes[i, j].axis('off')
    fig.suptitle('[TEST SET] ' + os.path.basename(save_path),
                 fontsize=10, color='gray')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


@torch.no_grad()
def save_lut_curves(model, save_path, detector_azimuth_deg, histograms=None):
    """
    Save all 3 LUT curves with physics labels.

    slope_lut:
        x = sin(theta), theta = surface tilt angle
        Physical meaning: BSE total yield increases with tilt angle
        Connection to Reimer Fig 4.1: area under angular distribution
        increases from phi=0 to phi=60.

    dir_slope_lut:
        x = nx*cos(az) + ny*sin(az), signed projection onto detector direction
        Physical meaning: surface tilted TOWARD detector -> more BSE detected
                         surface tilted AWAY -> fewer BSE detected
        Connection to Reimer Fig 4.1 (phi=60): the angular distribution shifts
        toward forward scattering; integrating over detector solid angle gives
        asymmetric detection efficiency.

    curvature_lut:
        x = |dn/dx| + |dn/dy|, rate of change of surface normal
        Physical meaning: edges/ridges have less self-shadowing,
        more BSE escape -> bright edges (edge effect in SEM).
    """
    model.eval()
    curves = model.get_lut_curves()
    az = detector_azimuth_deg

    lut_names = []
    for name in ['slope', 'dir_slope', 'curvature']:
        if name in curves:
            lut_names.append(name)
    n_luts = len(lut_names)
    fig, axes = plt.subplots(2, n_luts, figsize=(7 * n_luts, 5.5 * 2))
    if n_luts == 1:
        axes = axes[:, np.newaxis]
    axes_curve, axes_conf = axes[0], axes[1]

    for idx, name in enumerate(lut_names):
        ax = axes_curve[idx]
        x, y = curves[name]
        knots = curves[f'{name}_knots']
        kx, kv, ks = knots

        ax.plot(x, y, 'b-', lw=2.5, label='learned LUT')
        ax.plot(kx, kv, 'ro', ms=5, zorder=5, label='knot values')
        ax.axhline(0, color='gray', ls='-', alpha=0.3, lw=0.8)

        if name == 'slope':
            ax.set_xlabel('slope = sin(theta)\ntheta = surface tilt angle',
                          fontsize=10)
            ax.set_ylabel('brightness correction (a.u.)', fontsize=10)
            ax.set_title('Slope LUT (BSE yield vs tilt)',
                         fontsize=12, fontweight='bold')
            # secondary axis: tilt angle in degrees
            ax2 = ax.twiny()
            ax2.set_xlim(ax.get_xlim())
            degs = [0, 15, 30, 45, 60, 75]
            ticks = [math.sin(math.radians(d)) for d in degs]
            ax2.set_xticks(ticks)
            ax2.set_xticklabels([f'{d}' for d in degs], fontsize=8)
            ax2.set_xlabel('tilt angle (deg)', fontsize=9)

        elif name == 'dir_slope':
            ax.set_xlabel(
                f'directional slope = nx*cos({az:.0f}) + ny*sin({az:.0f})\n'
                'negative = away from detector,  positive = toward detector',
                fontsize=9)
            ax.set_ylabel('brightness correction (a.u.)', fontsize=10)
            ax.set_title(f'Directional Slope LUT (azimuth={az:.0f})',
                         fontsize=12, fontweight='bold')
            # annotate physics
            ax.annotate('away from\ndetector\n(darker)',
                        xy=(-0.8, 0), fontsize=8, color='blue', ha='center',
                        bbox=dict(fc='lightyellow', alpha=0.7, ec='gray'))
            ax.annotate('toward\ndetector\n(brighter)',
                        xy=(0.8, 0), fontsize=8, color='red', ha='center',
                        bbox=dict(fc='lightyellow', alpha=0.7, ec='gray'))

        elif name == 'curvature':
            ax.set_xlabel('curvature = |dn/dx| + |dn/dy|\n'
                          '(rate of normal change, edges/ridges)',
                          fontsize=9)
            ax.set_ylabel('brightness correction (a.u.)', fontsize=10)
            ax.set_title('Curvature LUT (edge effect)',
                         fontsize=12, fontweight='bold')

        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3)

        # Row 2: confidence (data density at each x)
        axc = axes_conf[idx]
        if histograms is not None and name in histograms:
            bx, conf = histograms[name]
            axc.fill_between(bx, 0, conf, alpha=0.6, color='green', step='mid')
            axc.set_ylim(0, 1.05)
            axc.set_ylabel('confidence', fontsize=9)
        else:
            axc.text(0.5, 0.5, 'no histogram', ha='center', va='center', transform=axc.transAxes)
        axc.set_xlabel(ax.get_xlabel() if name == 'curvature' else '')
        axc.grid(True, alpha=0.3)

    fig.suptitle(f'Stage 2: Physics Correction LUTs  '
                 f'(detector azimuth = {az:.0f})',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def _to_display(x):
    x = x.detach()
    b = x.shape[0]
    xf = x.view(b, -1)
    lo = xf.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    hi = xf.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    return (x - lo) / (hi - lo + 1e-8)


def _gray_window(tgt):
    """Per-sample display window from the measured image (1st-99th percentile), shared by every stage, so that
    brightness differences between stages and regions stay visible (no per-panel stretching)."""
    b = tgt.shape[0]
    flat = tgt.reshape(b, -1).float()
    lo = torch.quantile(flat, 0.01, dim=1).view(b, 1, 1, 1)
    hi = torch.quantile(flat, 0.99, dim=1).view(b, 1, 1, 1)
    return lo, hi


def _to_window(x, lo, hi):
    return ((x.detach().float() - lo) / (hi - lo + 1e-8)).clamp(0, 1)


def _diverging(d, vmax):
    """Signed gray-level map -> RGB: blue = negative, white = 0, red = positive; |d| >= vmax saturates."""
    t = (d.detach().float() / vmax).clamp(-1, 1)
    r = torch.where(t > 0, torch.ones_like(t), 1 + t)
    b = torch.where(t < 0, torch.ones_like(t), 1 - t)
    return torch.cat([r, 1 - t.abs(), b], dim=1)


def _gauss_lp(x, sigma):
    """Separable Gaussian low-pass (sigma px, reflect padding) of a (B, 1, H, W) tensor."""
    rad = int(math.ceil(3 * sigma))
    t = torch.arange(-rad, rad + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, 1, -1)
    y = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (rad, rad, 0, 0), mode='reflect'), k)
    return torch.nn.functional.conv2d(torch.nn.functional.pad(y, (0, 0, rad, rad), mode='reflect'),
                                      k.transpose(-1, -2))


@torch.no_grad()
def log_details_to_tb(writer, model, batch, device, step, n=4):
    """Test samples on one gray window per sample (from the measured image) and signed error maps."""
    model.eval()
    inp = batch['input'][:n].to(device)
    out, comp = model(inp, return_components=True)
    tgt = batch['target'][:n].to(device)
    lo, hi = _gray_window(tgt)
    writer.add_images('test_images/1_stage1', _to_window(comp['stage1_out'], lo, hi), step)
    writer.add_images('test_images/2_stage1_5', _to_window(comp['stage1_5_out'], lo, hi), step)
    writer.add_images('test_images/3_stage2', _to_window(comp['stage2_out'], lo, hi), step)
    writer.add_images('test_images/4_final', _to_window(out, lo, hi), step)
    writer.add_images('test_images/5_measured', _to_window(tgt, lo, hi), step)
    writer.add_images('test_errors/final_minus_measured_pm30gray', _diverging(out - tgt, 30.0), step)
    writer.add_images('test_errors/stage2_minus_measured_pm30gray', _diverging(comp['stage2_out'] - tgt, 30.0), step)
    writer.add_images('test_errors/stage3_change_pm20gray', _diverging(out - comp['stage2_out'], 20.0), step)
    writer.add_images('test_errors/stage3_regional_change_sigma16_pm10gray',
                      _diverging(_gauss_lp((out - comp['stage2_out']).float(), 16.0), 10.0), step)


@torch.no_grad()
def test_band_metrics(model, loader, device, sigma=16.0):
    """Whole test set, gray levels: RMS of the regional (Gaussian low-pass, sigma px) and local (rest) error of
    Stage 2 and of the final output, and RMS of the regional change made by Stage 3."""
    model.eval()
    acc = {k: 0.0 for k in ('stage2_regional', 'stage2_local', 'final_regional', 'final_local',
                            'stage3_regional_change')}
    n = 0
    for batch in loader:
        inp = batch['input'].to(device)
        tgt = batch['target'].to(device).float()
        out, comp = model(inp, return_components=True)
        s2 = comp['stage2_out'].float(); out = out.float()
        for name, pred in (('stage2', s2), ('final', out)):
            e = pred - tgt
            lo = _gauss_lp(e, sigma)
            acc[f'{name}_regional'] += float((lo ** 2).mean(dim=(1, 2, 3)).sum())
            acc[f'{name}_local'] += float(((e - lo) ** 2).mean(dim=(1, 2, 3)).sum())
        c = _gauss_lp(out - s2, sigma)
        acc['stage3_regional_change'] += float((c ** 2).mean(dim=(1, 2, 3)).sum())
        n += tgt.shape[0]
    return {k: math.sqrt(v / max(n, 1)) for k, v in acc.items()}


@torch.no_grad()
def log_curves_to_tb(writer, model, step, sim_range=(0., 0.5),
                     detector_azimuth_deg=0.0):
    model.eval()
    # Stage 1 contrast curve
    xv, yv = model.get_stage1_curve(sim_range=sim_range)
    lo, hi = sim_range
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(xv, yv, 'r-', lw=2)
    ax.axvline(lo, color='gray', ls='--', alpha=.5)
    ax.axvline(hi, color='gray', ls='--', alpha=.5)
    ax.set_xlabel('sim input'); ax.set_ylabel('stage1 output'); ax.grid(True, alpha=.3)
    ax.set_title('Stage 1: Contrast Mapping')
    fig.tight_layout(); writer.add_figure('curves/stage1', fig, step); plt.close(fig)

    # LUT curves
    curves = model.get_lut_curves()
    labels = {
        'slope': ('sin(theta)', 'correction', 'Slope LUT'),
        'dir_slope': (f'nx*cos({detector_azimuth_deg:.0f})+ny*sin({detector_azimuth_deg:.0f})',
                      'correction', f'Dir Slope LUT (az={detector_azimuth_deg:.0f})'),
        'curvature': ('curvature', 'correction', 'Curvature LUT'),
    }
    for name in ['slope', 'dir_slope', 'curvature']:
        if name not in curves:
            continue
        x, y = curves[name]
        knots = curves[f'{name}_knots']
        kx, kv, ks = knots
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(x, y, lw=2, label='LUT curve')
        ax.plot(kx, kv, 'ro', ms=5, label='knot values')
        ax.axhline(0, color='gray', ls='-', alpha=0.3)
        xl, yl, tl = labels[name]
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(tl)
        ax.legend(fontsize=8); ax.grid(True, alpha=.3)
        fig.tight_layout()
        writer.add_figure(f'curves/{name}_lut', fig, step)
        plt.close(fig)


def train_one_epoch(model, loader, optimizer, criterion, device, phase: str):
    model.train()
    sums = {}; nb = 0
    for batch in loader:
        inp = batch['input'].to(device)
        tgt = batch['target'].to(device)
        if phase == "p3":
            inp = augment_normals(inp)   # Stage 3 sees imperfect normals, as in the closed loop
        out, comp = model(inp, return_components=True)
        loss, ld = criterion(
            out, tgt, comp.get('residual'),
            stage1_out=comp['stage1_out'],
            stage1_5_out=comp['stage1_5_out'],
            stage2_out=comp['stage2_out'],
            stage3_out=comp['stage3_out'],
            stage15_gamma=comp['stage15_gamma'],
            stage15_bin_ids=comp['stage15_bin_ids'],
            n_morph_bins=model.n_morph_bins,
            phase=phase,
        )

        if phase == "p2" and LAMBDA_LUT_SMOOTH > 0:
            lut_smooth = model.lut_smoothness_loss()
            loss = loss + LAMBDA_LUT_SMOOTH * lut_smooth
            ld['lut_smooth'] = lut_smooth.item()
        if phase == "p2" and LAMBDA_LUT_PHYSICS > 0:
            phys_reg = model.physics_regularization_loss()
            loss = loss + LAMBDA_LUT_PHYSICS * phys_reg
            ld['lut_physics'] = phys_reg.item()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        optimizer.step()
        for k, v in ld.items():
            sums[k] = sums.get(k, 0) + v
        nb += 1
    return {k: v / nb for k, v in sums.items()}


@torch.no_grad()
def validate(model, loader, criterion, device, phase: str):
    model.eval()
    sums = {}; nb = 0
    for batch in loader:
        inp = batch['input'].to(device)
        tgt = batch['target'].to(device)
        out, comp = model(inp, return_components=True)
        _, ld = criterion(
            out, tgt, comp.get('residual'),
            stage1_out=comp['stage1_out'],
            stage1_5_out=comp['stage1_5_out'],
            stage2_out=comp['stage2_out'],
            stage3_out=comp['stage3_out'],
            stage15_gamma=comp['stage15_gamma'],
            stage15_bin_ids=comp['stage15_bin_ids'],
            n_morph_bins=model.n_morph_bins,
            phase=phase,
        )
        for k, v in ld.items():
            sums[k] = sums.get(k, 0) + v
        nb += 1
    return {k: v / nb for k, v in sums.items()}


def train_single_angle(angle: str, device):
    """
    Train one model for a specific detector azimuth angle.

    The detector azimuth determines:
    - Which real BSE images to load (filenames like '1-0.npy', '1-90.npy')
    - The directional slope projection direction in the model

    Each angle gets:
    - Its own model (separate Stage 1, 2, 3 parameters)
    - Its own checkpoint: best_model_{angle}.pth
    - Its own visualization folder: images/angle_{angle}/
    - Its own TensorBoard run: runs/angle_{angle}_{timestamp}/
    """
    # Model azimuth of the directional slope (channel azimuth + 180 deg), written by make_sem_simulation.py
    _vq_path = os.path.join(SIM_DIR, "_v_q.json")
    with open(_vq_path, encoding="utf-8") as fh:
        detector_azimuth_deg = float(json.load(fh)["_model_detector_azimuth_deg"][str(angle)])
    print(f"\n{'=' * 60}")
    print(f"  Training: channel {angle}, detector azimuth = {detector_azimuth_deg:.2f} deg (sim_dir {SIM_DIR})")
    print(f"  dir_slope = nx*cos({detector_azimuth_deg:.2f}) + ny*sin({detector_azimuth_deg:.2f})")
    print(f"{'=' * 60}")

    dataset = BSECalibDataset(
        depth_dir=DEPTH_DIR, sim_dir=SIM_DIR, real_dir=REAL_DIR,
        angles=[angle], meter_per_pixel=METER_PER_PIXEL)
    print(f"  Samples: {len(dataset)}  (meter_per_pixel={METER_PER_PIXEL:.4e}, sim_dir={SIM_DIR})")
    if len(dataset) == 0:
        print(f"  WARNING: No data for angle {angle}, skipping.")
        return
    dataset = CachedBSEDataset(dataset, angle)

    train_set, test_set = split_dataset_by_sample(dataset, TEST_FRACTION, SEED)
    print(f"  Split: random by sample, test fraction {TEST_FRACTION}, seed {SEED}; Stage-3 high-pass sigma: {STAGE3_HP_SIGMA}")
    print(f"  Train: {len(train_set)}  Test: {len(test_set)}")
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    sim_lo, sim_hi = float('inf'), float('-inf')
    for i, b in enumerate(train_loader):
        sv = b['input'][:, 0]
        sim_lo = min(sim_lo, sv.min().item())
        sim_hi = max(sim_hi, sv.max().item())
        if i >= 9:
            break
    print(f"  Sim range: [{sim_lo:.4f}, {sim_hi:.4f}]")

    model_config = {
        'slope_lut_knots': SLOPE_LUT_KNOTS,
        'dir_slope_lut_knots': DIR_SLOPE_LUT_KNOTS,
        'curvature_lut_knots': CURVATURE_LUT_KNOTS,
        'n_contrast_layers': N_CONTRAST_LAYERS,
        'residual_hidden_ch': RESIDUAL_HIDDEN_CH,
        'stage15_gamma_max': STAGE15_GAMMA_MAX,
        'morph_slope_bins': MORPH_SLOPE_BINS,
        'morph_dir_bins': MORPH_DIR_BINS,
        'morph_curv_bins': MORPH_CURV_BINS,
        'morph_curv_max': MORPH_CURV_MAX,
        'stage3_residual_max': STAGE3_RESIDUAL_MAX,
        'stage3_highpass_sigma': STAGE3_HP_SIGMA,
    }
    model = InterpretableSim2Real(
        detector_azimuth_deg=detector_azimuth_deg,
        lut_temperature=LUT_TEMPERATURE,
        target_scale=TARGET_SCALE,
        **model_config,
    ).to(device)
    model.init_physics_prior()
    print(f"  Parameters: {model.count_parameters()}")
    print(f"  Target scale: {TARGET_SCALE}, LUT temperature: {LUT_TEMPERATURE}")
    print("  Stage 1 receives the raw simulated intensity.")
    print(f"  Stage 1.5: bounded gain gamma_max={STAGE15_GAMMA_MAX}, bins={model.n_morph_bins}, bin_min={BIN_MIN_PIXELS}")
    print(f"  Stage 2 initialized to theory (dir_slope_lut=-0.03*x, slope_lut=+0.02*x); lambda_physics={LAMBDA_LUT_PHYSICS}")

    criterion = BSECalibLoss(
        target_scale=TARGET_SCALE,
        lambda_bright=LAMBDA_BRIGHT,
        lambda_contrast_global=LAMBDA_CONTRAST_GLOBAL,
        lambda_contrast_bin=LAMBDA_CONTRAST_BIN,
        lambda_mean_pres_bin=LAMBDA_MEAN_PRES_BIN,
        lambda_gamma=LAMBDA_GAMMA,
        bin_min_pixels=BIN_MIN_PIXELS,
        lambda_residual=LAMBDA_RESIDUAL)
    # Separate param groups: LUT params get higher LR for faster physics convergence
    # Stage 1.5 params get base LR (same as contrast layers)
    lut_params = (list(model.slope_lut.parameters())
                  + list(model.dir_slope_lut.parameters())
                  + list(model.curvature_lut.parameters()))
    lut_ids = {id(p) for p in lut_params}
    other_params = [p for p in model.parameters() if id(p) not in lut_ids]
    optimizer = optim.Adam([
        {'params': other_params, 'lr': LR},
        {'params': lut_params, 'lr': LR * LUT_LR_MULT},
    ])
    print(f"  Optimizer: base_lr={LR}, lut_lr={LR * LUT_LR_MULT}")
    # Cosine annealing within each phase
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=PHASE1_EPOCHS, eta_min=1e-6)

    # Epochs config summary
    print(f'  Phase 1: epochs 1-{PHASE1_EPOCHS} (S1+bounded S1.5; statistics losses), '
          f'Phase 2: {PHASE1_EPOCHS+1}-{PHASE2_EPOCHS} (S2 LUT; pixel L1), '
          f'Phase 3: {PHASE2_EPOCHS+1}-{EPOCHS} (S3; final MSE)')

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(SAVE_DIR, 'runs', f'angle_{angle}_{run_name}')
    ckpt_dir = os.path.join(SAVE_DIR, 'checkpoints')
    img_dir = os.path.join(SAVE_DIR, 'images', f'angle_{angle}')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir, flush_secs=20)   # near real-time TensorBoard
    viz_batch = next(iter(test_loader))

    # ===== Three-phase training =====
    # Phase 1: Stage 1 + bounded Stage 1.5 only (Stage 2 frozen at theory, Stage 3 frozen)
    # Phase 2: Stage 2 LUTs only (Stage 1+1.5 frozen)
    # Phase 3: Stage 3 UNet only
    # Freeze Stage 2 LUTs
    for p in model.slope_lut.parameters():
        p.requires_grad_(False)
    for p in model.dir_slope_lut.parameters():
        p.requires_grad_(False)
    for p in model.curvature_lut.parameters():
        p.requires_grad_(False)
    # Freeze Stage 3
    for p in model.residual_net.parameters():
        p.requires_grad_(False)
    print(f"  Phase 1 (epochs 1-{PHASE1_EPOCHS}): Stage 1 + bounded Stage 1.5 only")

    best_loss = float('inf')
    start_epoch = 1
    if PHASE3_FROM:
        src = PHASE3_FROM.format(angle=angle)
        state = torch.load(src, map_location='cpu')['model_state_dict']
        keep = {k: v for k, v in state.items() if not k.startswith('residual_net.')}
        missing, unexpected = model.load_state_dict(keep, strict=False)
        assert not unexpected and all(k.startswith('residual_net.') for k in missing), (missing, unexpected)
        start_epoch = PHASE2_EPOCHS + 1
        print(f"  Loaded Stage 1/1.5/2 from {src}; starting at Phase 3 (epoch {start_epoch})")
    for epoch in range(start_epoch, EPOCHS + 1):
        model.skip_stage3 = epoch <= PHASE2_EPOCHS   # the Phase 1/2 losses use Stages 1-2 only
        # Phase transition
        if epoch == PHASE1_EPOCHS + 1:
            print(f"\n  >>> Phase 2 (epochs {PHASE1_EPOCHS+1}-{PHASE2_EPOCHS}): "
                  f"Freeze Stage1+1.5, train Stage 2 LUTs only")
            # Freeze Stage 1
            for layer in model.contrast_layers:
                for p in layer.parameters():
                    p.requires_grad_(False)
            # Freeze Stage 1.5
            for p in model.stage15_gain_net.parameters():
                p.requires_grad_(False)
            # Unfreeze Stage 2 LUTs (already theory-initialized at creation)
            for p in model.slope_lut.parameters():
                p.requires_grad_(True)
            for p in model.dir_slope_lut.parameters():
                p.requires_grad_(True)
            for p in model.curvature_lut.parameters():
                p.requires_grad_(True)
            # Stage 3 stays frozen
            # Reset optimizer LR
            optimizer.param_groups[0]['lr'] = LR
            optimizer.param_groups[1]['lr'] = LR * LUT_LR_MULT
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=PHASE2_EPOCHS - PHASE1_EPOCHS, eta_min=1e-6)

        if epoch == PHASE2_EPOCHS + 1:
            print(f"\n  >>> Phase 3 (epochs {PHASE2_EPOCHS+1}-{EPOCHS}): "
                  f"Freeze all except Stage 3, train Stage 3 only (lr={STAGE3_LR}, loss=L2 only)")
            # Freeze Stage 1
            for layer in model.contrast_layers:
                for p in layer.parameters():
                    p.requires_grad_(False)
            # Freeze Stage 1.5
            for p in model.stage15_gain_net.parameters():
                p.requires_grad_(False)
            # Freeze Stage 2 LUTs
            for p in model.slope_lut.parameters():
                p.requires_grad_(False)
            for p in model.dir_slope_lut.parameters():
                p.requires_grad_(False)
            for p in model.curvature_lut.parameters():
                p.requires_grad_(False)
            # Unfreeze Stage 3 only
            for p in model.residual_net.parameters():
                p.requires_grad_(True)
            optimizer.param_groups[0]['lr'] = STAGE3_LR
            optimizer.param_groups[1]['lr'] = STAGE3_LR * LUT_LR_MULT
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=EPOCHS - PHASE2_EPOCHS, eta_min=1e-6)

        if epoch <= PHASE1_EPOCHS:
            phase = "p1"
        elif epoch <= PHASE2_EPOCHS:
            phase = "p2"
        else:
            phase = "p3"

        tr = train_one_epoch(model, train_loader, optimizer, criterion, device, phase=phase)
        te = validate(model, test_loader, criterion, device, phase=phase)
        lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        for k, v in tr.items():
            writer.add_scalar(f'train/{k}', v, epoch)
        for k, v in te.items():
            writer.add_scalar(f'test/{k}', v, epoch)
        writer.add_scalar('lr', lr, epoch)
        params = model.get_interpretable_params()
        for k, v in params.items():
            if isinstance(v, (int, float)):
                writer.add_scalar(f'params/{k}', v, epoch)

        if epoch % LOG_INTERVAL == 0 or epoch == 1:
            def _fmt(details):
                keys = [k for k in details.keys() if k != 'total']
                return " ".join(f"{k}={details[k]:.4f}" for k in keys[:6])

            print(f"  E{epoch:04d} | "
                  f"phase={phase} tr={tr['total']:.5f} {_fmt(tr)} | "
                  f"te={te['total']:.5f} {_fmt(te)} | lr={lr:.1e}")

        if epoch % VIZ_INTERVAL == 0 or epoch == 1:
            save_comparison(model, viz_batch, device,
                            os.path.join(img_dir, f'epoch_{epoch:04d}.png'))
            log_details_to_tb(writer, model, viz_batch, device, epoch)
            for _k, _v in test_band_metrics(model, test_loader, device).items():
                writer.add_scalar(f'test_bands_sigma16/{_k}', _v, epoch)
            log_curves_to_tb(writer, model, epoch,
                             sim_range=(sim_lo, sim_hi),
                             detector_azimuth_deg=detector_azimuth_deg)
            # Save physics-labeled LUT curves (row2 = data density confidence)
            _h = compute_lut_input_histograms(train_loader, model.detector_azimuth_rad, device, max_batches=80)
            save_lut_curves(model,
                            os.path.join(img_dir, f'lut_epoch_{epoch:04d}.png'),
                            detector_azimuth_deg, histograms=_h)

        if te['total'] < best_loss:
            best_loss = te['total']
            # Model weights and the settings that rebuild the model (loaded by sem_recon/lib/pipeline/loaders.py)
            atomic_torch_save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                               'loss': best_loss, 'params': params,
                               'detector_azimuth_deg': detector_azimuth_deg,
                               'target_scale': TARGET_SCALE,
                               'lut_temperature': LUT_TEMPERATURE,
                               'config': dict(model_config, meter_per_pixel=METER_PER_PIXEL)},
                              os.path.join(ckpt_dir, f'best_model_{angle}.pth'))
        if epoch % SAVE_INTERVAL == 0:
            atomic_torch_save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                               'loss': te['total'],
                               'detector_azimuth_deg': detector_azimuth_deg},
                              os.path.join(ckpt_dir,
                                           f'epoch_{epoch:04d}_angle_{angle}.pth'))
        if STOP_AFTER_PHASE2 and epoch == PHASE2_EPOCHS:
            atomic_torch_save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                               'loss': te['total'], 'params': params,
                               'detector_azimuth_deg': detector_azimuth_deg,
                               'target_scale': TARGET_SCALE, 'lut_temperature': LUT_TEMPERATURE,
                               'meter_per_pixel': METER_PER_PIXEL},
                              os.path.join(ckpt_dir, f'phase2_end_{angle}.pth'))
            print(f"  Saved end of Phase 2 -> phase2_end_{angle}.pth; stopping (--stop-after-phase2).")
            break

    writer.close()
    save_comparison(model, viz_batch, device,
                    os.path.join(img_dir, 'final.png'))
    _h_final = compute_lut_input_histograms(train_loader, model.detector_azimuth_rad, device, max_batches=80)
    save_lut_curves(model,
                    os.path.join(img_dir, 'lut_final.png'),
                    detector_azimuth_deg, histograms=_h_final)
    print(f"\n  Done angle={angle}! Best loss = {best_loss:.6f}")
    print(model.describe_transform())


def main():
    args = apply_cli_overrides()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    angles = list(args.angles)
    print(f"Training angles: {angles}")
    print("Each channel gets its own model; the azimuth of its directional slope is read from "
          f"{os.path.join(SIM_DIR, '_v_q.json')}.")

    for angle in angles:
        train_single_angle(angle, device)

    print(f"\nAll done! Trained {len(angles)} angle(s): {angles}")

if __name__ == "__main__":
    main()
