# Training the components and running the reconstruction

This guide trains every component that the reconstruction uses, in the order in which they depend on each other,
and then runs the reconstruction. To reconstruct with the trained models of the article, download the weights
([README.md](README.md), "Model weights") and go to step 5.

All `<...>` are folders or values of your choice; every script lists its arguments with `--help`. The data formats
are described in [README.md](README.md) ("Data", "Detector channels"). The components were trained on an NVIDIA
RTX 5090 (32 GB).

```
 height maps ──► explicit simulation (ea.py) ──► VSA, exposure labels ──► VFT (occlusion model) ──────────┐
      │                                                                                                      │
      ├──► simulated BSE S = n·v_a ──► BSE calibration (4 channels) ───────────────────────────────────────┤
      │                                                                                                      ▼
 BSE images + height maps ──► pretraining of UNet_4 ──────────────────────────────────────► closed-loop reconstruction
```

## Units of the height maps

| Step | Height maps | Lateral scale |
|---|---|---|
| 1a `VFT/ea.py` | metres | `--pixel_size` (metres per pixel) |
| 1b `VFT/train_vft.py` | metres | `--pixel_size`, the value used for the exposure labels in 1a |
| 2 `bse_calib/make_sem_simulation.py` | metres | `--pixel-size` |
| 3 `bse_calib/train.py` | metres | `--pixel-size`, the value used in step 2 |
| 4 `pretrain/train.py` | pixel units (height in metres divided by the pixel size) | none |
| 5 reconstruction output `depth_poisson.npy` | pixel units | multiply by the pixel size of the input images |

Steps 1b–4 compute the surface normals from the heights in pixel units, n ∝ (−∂z/∂x, −∂z/∂y, 1) with Scharr
derivatives; `ea.py` marches its rays over the heights in metres with the lateral step `--pixel_size`.

## Commands for the published data set

The data set ([https://doi.org/10.5281/zenodo.24827678](https://doi.org/10.5281/zenodo.24827678), folders in
[README.md](README.md), "Data") is used as follows, with `<data>` its local copy:

| Step | Arguments |
|---|---|
| 1a `ea.py` | `--specimen <data>/VFT/depth/5_m.npy --pixel_size 2.734375e-08` (the data set contains its results, `VFT/vsa/vsa.npy` and `VFT/ea/5_m.npy`) |
| 1b `train_vft.py` | `--depth_dir <data>/VFT/depth --ea_dir <data>/VFT/ea --pixel_size 2.734375e-08` |
| 2 `make_sem_simulation.py` | `--afm-dir <data>/3DLabel/512px_metres --vsa <data>/VFT/vsa/vsa.npy --pixel-size 5.46875e-08` |
| 3 `bse_calib/train.py` | `--depth-dir <data>/3DLabel/512px_metres --sim-dir <simulated input> --real-dir <data>/4QBSE --pixel-size 5.46875e-08` |
| 4 `pretrain/train.py` | `--image_dir <data>/4QBSE --depth_dir <data>/3DLabel/1024px_pixel_units` |

The BSE images of `4QBSE` (1024 × 1024) are resized to the 512 × 512 simulated input by the calibration data set and
cropped to random 512 × 512 windows by the pretraining.

## 1. VSA, exposure labels and VFT (`VFT/`)

**1a. Explicit simulation.** `ea.py` solves the electrostatic potential of the chamber, traces electrons from the
specimen to obtain the valid solid angle (VSA) of the detector quadrant, and tests every emission direction of every
pixel of a height map for occlusion by the surface itself (exposure labels). The instrument parameters (beam energy,
working distance, detector geometry) are constants at the top of the file.

```bash
cd VFT
python ea.py --specimen <height map .npy, metres> --pixel_size <metres per pixel> --cache_dir <cache folder> [--workers 15]
```

The results are written to the cache folder:

| File | Content |
|---|---|
| `Cache_Potential/potential_5000iter_1V_39de_20mmwd.npy` | electrostatic potential (201³ grid) |
| `Cache_ValidSolidAngle/5000ev_5000iter_1V_39de_20mmwd.npy` | VSA mask, 100 × 100 emission directions |
| `Cache_Image/occlusion_{H}x{W}_100x100.npy` | exposure labels of the height map, (H, W, 100, 100) |

The potential (about 20 s) and the VSA (about 25 min on one CPU core) are computed once and read from the cache in
later runs; the exposure labels take longest (ray tests of every pixel and direction, in `--workers` processes). Copy
the VSA mask to `sem_recon/assets/vft/vsa.npy` (the forward model uses it in both modes) and the exposure labels to
`<exposure labels>/{name}.npy`, with the name of the height map.

**1b. Train the VFT.** The VFT is the occlusion model of `config/pipeline_vft.yaml`.

```bash
python train_vft.py --depth_dir <height maps> --ea_dir <exposure labels> --pixel_size <metres per pixel> \
    --out_dir <vft checkpoints> --log_dir <tensorboard logs>
```

Copy `<vft checkpoints>/best_model.pth` to `sem_recon/assets/vft/transformer.pth`.

## 2. Simulated BSE input (`bse_calib/`)

The simulated intensity of channel `a` is S = n · v_a, where v_a is the VSA-integrated direction vector of the
quadrant at azimuth 215.72° + a. This linear form holds when every emission direction inside the VSA is exposed;
`--occlusion` adds a per-pixel ray test for steeper surfaces (CUDA).

```bash
cd bse_calib
python make_sem_simulation.py --afm-dir <height maps> --vsa <vsa.npy> --pixel-size <metres per pixel> \
    --out <simulated input> [--occlusion] [--samples name1 name2 ...]
```

## 3. BSE calibration (`bse_calib/`)

One model per channel, trained with the simulated input and the measured BSE images of the same areas; a random
share of the samples is held out for testing (`--test-fraction`, default 0.1). Phases 1–2 train the global mapping,
the bounded contrast modulation and the look-up tables; phase 3 trains the bounded, high-passed local residual
(Stage 3) with perturbed input normals.

```bash
python train.py --depth-dir <height maps> --sim-dir <simulated input> --real-dir <measured BSE images> \
    --pixel-size <metres per pixel> --save-dir <calib runs>/phase12 --stop-after-phase2
python train.py --depth-dir <height maps> --sim-dir <simulated input> --real-dir <measured BSE images> \
    --pixel-size <metres per pixel> --save-dir <calib runs>/phase3 \
    --phase3-from <calib runs>/phase12/checkpoints/phase2_end_{angle}.pth
```

`--angles 0 90` restricts a run to some channels. Copy `<calib runs>/phase3/checkpoints/best_model_{0,90,180,270}.pth`
to `sem_recon/assets/bse_calib/`.

## 4. Pretraining of the reconstruction network (`pretrain/`)

UNet_4 is trained with the sum of an L1 loss and the angular term 1 − cos θ between predicted normals and the
normals of the height maps. Each BSE image is scaled by its own minimum and maximum; every step uses random
512 × 512 crops. Training settings are in `config.yaml`; the heights are in units of the lateral pixel size.

```bash
cd pretrain
python train.py --config config.yaml --image_dir <BSE images> --depth_dir <height maps, pixel units> \
    --save_dir <pretrain checkpoints> --log_dir <pretrain logs>
```

Copy the checkpoint with the lowest held-out loss (`<pretrain checkpoints>/<time>_checkpoint/best_model.pth`) to
`sem_recon/assets/pretrain/best_model.pth`.

## 5. Reconstruction (`sem_recon/`)

```bash
cd sem_recon
python scripts/check_ready.py --data_dir <input folder>
python scripts/run_pipeline.py --data_dir <input folder> --output_dir <output folder> --all_samples
```

| Option | Meaning |
|---|---|
| `--data_dir` | input folder with `{id}-{0,90,180,270}` images |
| `--output_dir` | output folder; every field gets `{id}_{timestamp}/` |
| `--config` | `config/pipeline.yaml` (default, VSA-only rendering) or `config/pipeline_vft.yaml` (full VFT with occlusion) |
| `--assets_dir` | weight folder (default `sem_recon/assets`) |
| `--sample_id`, `--sample_indices`, `--all_samples` | fields to reconstruct |

Prepare the input as follows: rename the files to the channel convention (README, "Detector channels"), resample to
512 × 512 with area interpolation, and map the grey levels of each channel to the range of the same channel of the
images the BSE calibration was trained on, with one linear map per data set (for example by matching the mean and the
within-image standard deviation).

For every field of view the closed loop runs 50 full-field Adam updates (learning rate 10⁻⁵), keeps the state with
the lowest loss, and integrates its normal map to height (`04_depth/depth_poisson.npy`, pixel units).
