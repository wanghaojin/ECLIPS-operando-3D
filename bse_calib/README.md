# bse_calib — hierarchical BSE calibration

Learned mapping from the simulated BSE intensity of one detector quadrant to the measured grey level (SI Note S8).
One model is trained per channel; the trained models are the frozen calibration stage of the closed loop in
[`sem_recon`](../sem_recon), which imports `model.py` from this folder.

## Data

Every script takes its input and output folders as command-line arguments (`python <script> --help`).

| Input | Format |
|---|---|
| height maps (`--depth-dir`, `--afm-dir`) | `{name}.npy`, heights in metres, for example AFM maps registered to the BSE images; `--pixel-size` gives the metres per pixel |
| measured BSE images (`--real-dir`) | `{name}-{a}.npy`, a = 0, 90, 180, 270, the same areas as the height maps, grey levels 0–255; resized to the size of the simulated input with area interpolation |
| simulated BSE input (`--sim-dir`) | `{name}-{a}.npy` and `_v_q.json`, written by `make_sem_simulation.py` |
| VSA mask (`--vsa`) | `.npy`, 0/1 over the emission-direction grid (the file used by the forward model, `sem_recon/assets/vft/vsa.npy`) |

Training writes checkpoints, TensorBoard runs and images below `--save-dir`; the preprocessed inputs and targets are
cached in `--cache-dir` (default `<save-dir>/cache`).

## Conventions

- Channel label `a` (file `{name}-{a}.npy`, a = 0, 90, 180, 270) is the detector quadrant at azimuth
  **azimuth0 + a** in the normal-map frame (x = column to the right, y = row downward; azimuth = direction toward
  which the brightest facets face); azimuth0 = 215.72° for the detector used in this work (`--azimuth0`).
- Simulated input of channel `a`: S = n · v_a, where v_a is the VSA-integrated direction vector of the quadrant
  (the VSA rotated to azimuth0 + a). With `--occlusion`, every emission direction of every pixel is tested for
  occlusion by the surface itself (`occlusion_sim.py`).
- The model azimuth `detector_azimuth_deg` is azimuth0 + a + 180°; `train.py` reads it from `_v_q.json` of the
  simulation folder. The directional slope is d = n_x cos α + n_y sin α (α = model azimuth), so facets tilted toward
  the detector have d < 0.
- In the closed loop, checkpoint `best_model_{a}.pth` calibrates channel `a`: `bse_calib.ckpt_angle_map` in
  `sem_recon/config/*.yaml` is the identity, and `vft.detector_azimuth_deg` renders channel `a` with the VSA at
  azimuth0 + a, as in the simulation the checkpoints were trained on.

## Model (`model.py`)

Input: simulated intensity S and normal map (n_x, n_y, n_z); output: grey level 0–255.

| Stage | Function |
|---|---|
| Stage 1 | two learnable sigmoid layers map the simulated intensity to grey levels |
| Stage 1.5 | bounded contrast gain γ = 1 + 0.35 tanh(w · [I₁/255, n] + b), re-centred in 80 morphology bins (slope × orientation × normal variation), so that the bin means stay unchanged |
| Stage 2 | I₂ = I₁.₅ + 255 · [F_s(s) + F_d(d) + F_κ(κ)]: three 16-knot look-up tables of the slope s, the directional slope d and the normal variation κ |
| Stage 3 | bounded local residual I = clamp(I₂ + HP_σ[255 · 0.2 · tanh(U-Net)]), σ = 8 px: the high-pass keeps the regional brightness of Stage 2 |

## Training (`train.py`; three phases, 1400 epochs)

| Phase | Epochs | Trained | Loss |
|---|---|---|---|
| 1 | 1–300 | Stages 1 and 1.5 | image statistics: brightness, global contrast, contrast per morphology bin, bin-mean preservation, gain regularisation |
| 2 | 301–600 | Stage-2 look-up tables | pixel-wise L1 + smoothness (0.05) + physics prior of the directional table (0.2) |
| 3 | 601–1400 | Stage 3 (all other stages frozen) | pixel-wise MSE + residual regularisation (0.05); the input normals are blurred and perturbed |

- Adam, batch 32, learning rate 3 × 10⁻⁴ (look-up tables × 3; Stage 3: 10⁻⁴), gradient clipping 1, cosine
  annealing within each phase.
- A random share of the samples (`--test-fraction`, default 0.1, seed 42) is held out for testing; the checkpoint
  with the lowest held-out loss is kept (`best_model_{a}.pth`).

```bash
cd bse_calib
# Phases 1-2 for all four channels (--angles 0 90 restricts the run to some channels)
python train.py --depth-dir <height maps> --sim-dir <simulated input> --real-dir <measured BSE images> \
    --pixel-size <metres per pixel> --save-dir <runs>/phase12 --stop-after-phase2
# Phase 3, starting from the Phase-2 checkpoints
python train.py --depth-dir <height maps> --sim-dir <simulated input> --real-dir <measured BSE images> \
    --pixel-size <metres per pixel> --save-dir <runs>/phase3 \
    --phase3-from <runs>/phase12/checkpoints/phase2_end_{angle}.pth
```

Copy `<runs>/phase3/checkpoints/best_model_{0,90,180,270}.pth` to `sem_recon/assets/bse_calib/`. Further options:
`--epochs`, `--phase1`, `--phase2` (phase boundaries).

## Simulated input

```bash
python make_sem_simulation.py --afm-dir <height maps> --vsa <vsa.npy> --pixel-size <metres per pixel> \
    --out <simulated input> [--occlusion] [--azimuth0 215.72] [--samples name1 name2 ...]
```

writes `{name}-{a}.npy` for every height map and channel, and `_v_q.json` with the vectors v_a and the model
azimuths. By default the linear form S = n · v_a is used, which holds when all emission directions inside the VSA
are exposed (moderate slopes); `--occlusion` adds the per-pixel ray test (CUDA).

## Files

| File | Content |
|---|---|
| `model.py` | calibration model `InterpretableSim2Real` (Stages 1–3) and the locally linear look-up table |
| `dataset.py` | data set: height → normals (Scharr), simulated input, measured target |
| `loss.py` | stage-separated losses of the three phases |
| `utils.py` | normals from height, slope and normal-variation descriptors |
| `train.py` | training of one model per channel |
| `make_sem_simulation.py`, `occlusion_sim.py` | simulated BSE input (linear form or with occlusion) |
