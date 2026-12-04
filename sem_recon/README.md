# sem_recon — closed-loop reconstruction

Reconstructs the surface of one field of view from its four BSE channels (SI Note S9). The pretrained network
(UNet_4) predicts a normal map; the frozen forward model renders the four channels from it (VSA-only or VFT
intensity, followed by the BSE calibration of each channel); the network is adapted until the rendering reproduces
the measured channels. The final normal map is integrated to height (SI Note S10).

```
4 BSE channels ──► UNet_4 ──► normal map ──► VSA / VFT intensity ──► BSE calibration ──► L_recon vs. measurement
                     ▲                                                                          │
                     └─────────────────────────── Adam update ◄─────────────────────────────────┘
final normal map ──► height (Poisson integration, exact DCT solver)
```

The networks are defined in the training folders of the repository and imported from there: UNet_4 from
`pretrain/src/models/unet.py`, the BSE calibration from `bse_calib/model.py`, the VFT and the emission-direction grid
from `VFT/vft_model.py` and `VFT/utils.py`.

## Layout

```
sem_recon/
├── config/          pipeline configurations (YAML)
├── assets/          model weights (see assets/README.md)
├── lib/
│   ├── pretrain/    loading and scaling of the four input channels
│   ├── vft/         forward model: VSA-only and VFT intensity
│   ├── pipeline/    closed-loop loss (feedback.py), model loading, canvas expansion, intensity clipping
│   ├── depth/       Poisson integration
│   └── viz/         images and panels written by the steps
└── scripts/         run_pipeline.py, the individual steps and check_ready.py
```

The input folder (`--data_dir`) and the output folder (`--output_dir`) are given on the command line. Paths in the
configurations that start with `assets/` refer to the weight folder, `sem_recon/assets` by default or the folder
given with `--assets_dir` (`lib/paths.py`).

## Running

```bash
cd sem_recon
python scripts/check_ready.py --data_dir <input folder>     # weights, input folder, Python packages
python scripts/run_pipeline.py --data_dir <input folder> --output_dir <output folder> --sample_id 1
python scripts/run_pipeline.py --data_dir <input folder> --output_dir <output folder> --all_samples --continue_on_error
```

Options of `run_pipeline.py`:

| Option | Meaning |
|---|---|
| `--sample_id N`, `--sample_indices "1,3,5"` / `"1-10"` / `"1:10"`, `--all_samples` | fields to reconstruct (`--all_samples`: every id with all four channels in the input folder) |
| `--data_dir` (required) | input folder with `{id}-{0,90,180,270}` images |
| `--output_dir` (required) | output folder; every field gets `{id}_{timestamp}/` |
| `--assets_dir` | weight folder (default `sem_recon/assets`) |
| `--config` | configuration (default `config/pipeline.yaml`) |
| `--continue_on_error` | batches: log a failed field and continue |

Batch runs also write `batch_{timestamp}.json` with the run folders into the output folder. The steps can be called
one by one (the run folder must exist):

```bash
python scripts/step01_feedback_adapt.py    --sample_id 1 --run_dir <run> --data_dir <input folder>   # closed loop
python scripts/step_export_artifacts.py    --sample_id 1 --run_dir <run> --data_dir <input folder>   # rendered and calibrated images
python scripts/step02_depth_from_normal.py --sample_id 1 --run_dir <run>                          # height
```

A CUDA GPU is recommended. On an RTX 5090 one field takes about 30 s with the default VSA-only forward model (about
4 GB of GPU memory) and about 15 min with the full VFT forward model; `vft.chunk_pixels` sets the memory of the
VFT mode (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` also helps).

## Input data

Four grey-level images per field in the input folder (`--data_dir`): `{id}-0`, `{id}-90`, `{id}-180`, `{id}-270` (`.npy`,
`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff` or `.bmp`), 512 × 512 pixels, grey levels 0–255 matched to the range of
the measured images the BSE calibration was trained on. To prepare new data:

1. rename the files to the channel convention below (instrument exports may label the quadrants differently; facets
   facing azimuth 215.72° + a appear brightest in channel a);
2. resize to 512 × 512 with area interpolation (`cv2.INTER_AREA`);
3. map the grey levels of each channel to those of the same channel of the calibration training images with one
   linear map per data set, for example by matching the mean and the within-image standard deviation.

The network receives each channel scaled by its own minimum and maximum, as in the pretraining; the reconstruction
loss compares the rendered channels with the 0–255 grey levels.

## Channel convention

Channel label `a` is the detector quadrant at azimuth **215.72° + a** in the normal-map frame (x = column to the
right, y = row downward; azimuth = direction toward which the brightest facets face):

| Channel | 0 | 90 | 180 | 270 |
|---|---|---|---|---|
| Detector azimuth (`vft.detector_azimuth_deg`) | 215.72° | 305.72° | 35.72° | 125.72° |

The VSA of channel `a` is rotated to `vft.detector_azimuth_deg[a]`, and `bse_calib.ckpt_angle_map` is the identity:
`best_model_{a}.pth` was trained on channel `a` of the measured images with the simulated input at the same azimuth
(see `bse_calib/README.md`).

## Configurations (`config/`)

| File | Forward model |
|---|---|
| `pipeline.yaml` (default) | VSA-only intensity |
| `pipeline_vft.yaml` | full VFT with occlusion |

| Key | Meaning |
|---|---|
| `pretrain.init_ckpt` | initial network (`assets/pretrain/best_model.pth`) |
| `pretrain.clip_sem`, `pretrain.image_size` | input grey levels clipped to 0–255; channels resized to 512 × 512 |
| `pretrain.adapt.epochs`, `lr` | 50 full-field Adam updates, learning rate 10⁻⁵, L1 loss; the state with the lowest loss is kept |
| `pretrain.adapt.common_offset_sigma_px` | low-frequency brightness shared by the four channels (Gaussian σ = 16 px) taken from the measurement in every step |
| `vft.intensity_mode` | `vsa_only`: intensity = Σ VSA · (n · u) · w over the emission directions u; `vft`: VFT exposure with occlusion (`assets/vft/transformer.pth`; `vf_size`/`pad` as in the VFT training, 65/32) |
| `vft.detector_azimuth_deg` | detector azimuth of each channel (215.72° + a) |
| `vft.intensity_outlier_clip` | each rendered intensity map is clipped to its p1–p99 range before the calibration |
| `vft.canvas_expand` | the input is reflect-padded from 512 to 608 px for the network and the forward model and cropped back to 512 px, so border effects stay outside the field |
| `bse_calib.ckpt_dir`, `bse_calib.ckpt_angle_map` | calibration checkpoints and channel → checkpoint map (identity) |

## Grey levels

| Quantity | Scale |
|---|---|
| input channels, targets of L_recon | 0–255 |
| network input | min–max per channel |
| rendered intensity (input of BSE Stage 1) | raw VSA/VFT intensity (about 0.1) |
| calibrated BSE image | 0–255 |

## Outputs

`<output folder>/{id}_{timestamp}/`:

| Folder / file | Content |
|---|---|
| `00_inputs/` | previews of the four input channels |
| `01_adapt/` | adapted normal map `normal_pred.npy` (3 × H × W) and `normal_rgb.png`, initial normals `normal_init_rgb.png`, `adapt_loss.json`, `loss_curve.png`, `adapt_summary.json`, adapted network `pretrain_finetuned.pth` |
| `02_vft/` | rendered intensity `vft_intensity_{a}.npy` / `.png` of the final state, 2 × 2 overview |
| `03_bse_calib/` | calibrated images `bse_calibrated_vft{a}.npy`, panels `bse_panel_vft{a}.png`, look-up-table curves, `bse_metrics.json` |
| `04_depth/` | height `depth_poisson.npy`, previews |
| `run_manifest.json` | sample, configuration and folders of the run |

Heights are in pixel units with z[0, 0] = 0; multiply by the pixel size to obtain physical units.

## Height (SI Note S10)

`lib/depth/poisson_reconstruct_nb.py` integrates the gradients p = −n_x/n_z, q = −n_y/n_z by least squares with
natural (free) boundaries; the five-point Poisson system is solved exactly with the 2-D DCT.

## Dependencies

See the repository README (installation and tested versions).
