# ECLIPS: operando 3D imaging of surface dynamics

Code for the article *Physics-embedded deep learning enables operando three-dimensional imaging of surface dynamics*
(H.-J. Wang, L. Shen, H. Zhao, X.-N. Tian, L. Lei, G. Moldovan, M.-G. Willinger, Z.-J. Wang). ECLIPS reconstructs the
three-dimensional surface from a single four-quadrant backscattered-electron (BSE) scan in a scanning electron
microscope.

![ECLIPS reconstruction of benchmark field 39 compared with AFM](docs/images/field39_benchmark.png)

*Benchmark field of the article (Fig. 4): graphene grown on Cu, with step–terrace crystal regions crossed by curved
non-crystalline bands. Top: AFM reference and ECLIPS reconstruction of the same area on one colour scale, and the
four BSE channels that are the input of the reconstruction. Bottom: height profiles along the marked lines I–III
(I and II across the steps of the crystalline region, III in a non-crystalline band); the ECLIPS profiles keep their
reconstructed heights and are shifted to the mean of the AFM profile.*

## Method

ECLIPS treats the reconstruction as a closed loop between a learned inverse model and the physics of image formation:

1. **Reconstruction network.** A U-Net predicts a surface-normal map from the four BSE channels. It is initialised by
   supervised pretraining on BSE images registered to AFM height maps.
2. **Electron-optical forward model.** The four channels are rendered from the normal map. The valid solid angle (VSA)
   of each detector quadrant comes from electron-trajectory simulation in the chamber field. The default configuration
   renders with the VSA alone; the full forward model adds local occlusion, predicted by the Vision Field Transformer
   (VFT), which maps a patch of surface normals to the exposure of every emission direction.
3. **BSE calibration.** A hierarchical, per-quadrant model maps the simulated intensity to measured grey levels:
   global mapping, bounded contrast modulation, geometry-dependent look-up tables, and a bounded local residual.
4. **Closed loop.** For each field of view the network is adapted so that the calibrated rendering reproduces the
   measured images, with the forward model and the calibration fixed. The low-frequency brightness shared by the four
   quadrants (composition or orientation contrast) is taken from the measurement.
5. **Height.** The final normal map is integrated to height by a least-squares Poisson solution with natural
   boundaries (exact DCT solver).

## Intermediate results

**Pretraining.** The pretrained network turns the four BSE channels into a normal map, integrated here to height.
Three regions held out from pretraining are shown (28 µm field of view, 1024 × 1024 px); each profile follows the red
line across the steps.

![Height from the pretrained network on three held-out regions](docs/images/pretraining_examples.png)

**Vision Field Transformer.** For every pixel the VFT predicts which emission directions leave the surface without
being blocked by the surrounding topography (exposure). The figure shows test pixels of its training height map. For
each pixel it gives the 65 × 65 px vision field of surface normals and the exposure of the 100 × 100 emission
directions of the upper hemisphere, once from the explicit electron-optics simulation (`VFT/ea.py`) and once from the
VFT.

![Exposure of the emission directions from the explicit simulation and from the VFT](docs/images/vft_exposure.png)

**BSE calibration.** The calibration is shown stage by stage for channel 0 of a test sample (28 µm field of view,
512 × 512 px). From left: the simulated intensity S = n · v_a from the AFM normals, the outputs of Stages 1–3, and the
measured BSE image. The bottom row enlarges the boxed area. Stages 1–3 and the measured image share one grey scale.

![Stages of the BSE calibration on a test sample](docs/images/bse_calibration_stages.png)

## Repository layout

| Folder | Content |
|---|---|
| [`sem_recon/`](sem_recon) | Closed-loop reconstruction: input loading, forward model, adaptation, height integration (`scripts/run_pipeline.py`) |
| [`pretrain/`](pretrain) | Supervised pretraining of the reconstruction network (UNet_4) on registered BSE images and height maps |
| [`bse_calib/`](bse_calib) | Hierarchical BSE calibration (model and training); simulated BSE inputs |
| [`VFT/`](VFT) | Explicit electron-optics simulation of the VSA and exposure labels (`ea.py`); the Vision Field Transformer and its training |

The closed loop imports the networks from the training folders (`pretrain/src/models/unet.py`, `bse_calib/model.py`,
`VFT/vft_model.py`, `VFT/utils.py`). Each folder has its own README. [REPRODUCE.md](REPRODUCE.md) describes how to
train every component and run the reconstruction.

## Installation

Tested with Windows 11, an NVIDIA RTX 5090 (32 GB), Python 3.12.12, PyTorch 2.9.1 (CUDA 12.8), torchvision 0.24.1,
NumPy 2.3.5, SciPy 1.16.3, OpenCV 4.13.0, Numba 0.63.1, Matplotlib 3.10.8, Pillow 12.1.0, PyYAML 6.0.3, tqdm and
TensorBoard 2.20.0.

```bash
conda env create -f environment.yml        # Python 3.12 + pip
conda activate eclips
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8 build
pip install -r requirements.txt
```

On Windows, set `KMP_DUPLICATE_LIB_OK=TRUE` if several OpenMP runtimes are loaded.

## Model weights

The trained models of the article are attached to the
[v1.0.0 release](https://github.com/wanghaojin/ECLIPS-operando-3D/releases/tag/v1.0.0) as `ECLIPS_weights.zip`
(125 MB). Extract it into `sem_recon/assets/`:

| File | Model |
|---|---|
| `pretrain/best_model.pth` | reconstruction network UNet_4 (initial state of the closed loop) |
| `bse_calib/best_model_{0,90,180,270}.pth` | BSE calibration, one model per channel |
| `vft/vsa.npy` | VSA mask (100 × 100 emission directions) |
| `vft/transformer.pth` | VFT (used by `config/pipeline_vft.yaml`) |

## Data

The training data are on Zenodo: [https://doi.org/10.5281/zenodo.24827678](https://doi.org/10.5281/zenodo.24827678)

| Folder | Content | Used by |
|---|---|---|
| `3DLabel/1024px_pixel_units/{n}.npy` | 1000 AFM height maps, 1024 × 1024, heights in pixel units (1 px = 27.34375 nm) | pretraining (`--depth_dir`) |
| `3DLabel/512px_metres/{n}.npy` | the same maps at 512 × 512 (54.6875 nm per pixel), heights in metres | simulated input (`--afm-dir`), BSE calibration (`--depth-dir`) |
| `4QBSE/{n}-{a}.npy` | 4000 measured four-quadrant BSE images of the same areas, registered to the height maps, 1024 × 1024 | pretraining (`--image_dir`), BSE calibration (`--real-dir`) |
| `VFT/ea/5_m.npy` | exposure labels of map 5, 512 × 512 × 100 × 100 | VFT training (`--ea_dir`) |
| `VFT/depth/5_m.npy` | height map 5, 512 × 512, metres | VFT training (`--depth_dir`) |
| `VFT/vsa/vsa.npy` | VSA mask, 100 × 100 | forward model, simulated input (`--vsa`) |

n = 1…1000, a = 0, 90, 180, 270. Example fields for the reconstruction will be added to the data record.
[REPRODUCE.md](REPRODUCE.md) gives the commands for these folders.

The scripts read NumPy arrays (`.npy`; the reconstruction also reads `.png`, `.jpg`, `.tif` and `.bmp`), and every
script takes its input and output folders as command-line arguments (`python <script> --help`):

| Data | Files | Used by |
|---|---|---|
| four-quadrant BSE images | `{name}-0.npy`, `{name}-90.npy`, `{name}-180.npy`, `{name}-270.npy` (channel convention below) | all steps |
| height maps of the same areas | `{name}.npy`, registered to the BSE images | pretraining (heights in units of the lateral pixel size), BSE calibration and VFT (heights in metres, with the pixel size as argument) |
| VSA mask | `.npy`, 0/1 over a 100 × 100 emission-direction grid (`VFT/ea.py`) | forward model, simulated BSE input |
| exposure labels | `{name}.npy`, shape (H, W, 100, 100), 0/1 (`VFT/ea.py`) | VFT training |

## Detector channels

Channel label `a` (file suffix `-0`, `-90`, `-180`, `-270`) belongs to the quadrant with detector azimuth
**215.72° + a** in the normal-map frame (x = column to the right, y = row downward; azimuth = direction toward which
the brightest facets face):

| Channel | 0 | 90 | 180 | 270 |
|---|---|---|---|---|
| Detector azimuth | 215.72° | 305.72° | 35.72° | 125.72° |

The same convention is used by the simulated input of the BSE calibration (`--azimuth0`), the calibration
checkpoints and `vft.detector_azimuth_deg` in the reconstruction configuration. Instrument exports may label the
quadrants differently: rename the files to this convention (facets facing azimuth 215.72° + a appear brightest in
channel a). For another detector, set the azimuths in these places.

## Quick start: reconstruct a field of view

```bash
cd sem_recon
python scripts/check_ready.py --data_dir <input folder>
python scripts/run_pipeline.py --data_dir <input folder> --output_dir <output folder> --sample_id 1
```

The input folder holds four images per field, `{id}-{0,90,180,270}`, 512 × 512 pixels, as 0–255 grey levels matched
to the grey-level range of the images the BSE calibration was trained on (see `sem_recon/README.md`). The run writes
`<output folder>/{id}_{timestamp}/`:

| Subfolder | Content |
|---|---|
| `00_inputs` | previews of the four input channels |
| `01_adapt` | adapted normal map `normal_pred.npy`, loss history `adapt_loss.json`, adapted network `pretrain_finetuned.pth` |
| `02_vft`, `03_bse_calib` | rendered intensity `vft_intensity_{a}.npy` and calibrated BSE images `bse_calibrated_vft{a}.npy` of the final state |
| `04_depth` | height map `depth_poisson.npy`, in pixel units |
| `run_manifest.json` | the record of the run |

Multiply heights by the pixel size to obtain physical units. Batches: `--sample_indices 1-10`, `--all_samples`,
`--continue_on_error`. The default `config/pipeline.yaml` renders with the VSA; `--config config/pipeline_vft.yaml`
renders with the full VFT forward model, including occlusion.

## Citation

If you use this code, please cite the article:

```bibtex
@article{wang2026eclips,
  title  = {Physics-embedded deep learning enables operando three-dimensional imaging of surface dynamics},
  author = {Wang, Hao-Jin and Shen, Liqun and Zhao, Honglong and Tian, Xin-Ning and Lei, Lei and
            Moldovan, Grigore and Willinger, Marc-Georg and Wang, Zhu-Jun},
  year   = {2026}
}
```

The same information is in [CITATION.cff](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE).
