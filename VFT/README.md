# VFT: exposure labels and the Vision Field Transformer

The forward model renders a BSE channel as the sum, over the emission directions inside the valid solid angle (VSA)
of the detector quadrant, of the exposure of each direction times the angular weight and the cosine with the
surface normal. This folder holds the explicit simulation that produces the VSA and the exposure labels, and the
Vision Field Transformer (VFT) that predicts the exposure of every direction from a patch of surface normals
(SI Notes S3–S7).

## Files

| File | Purpose |
|---|---|
| `ea.py` | Explicit electron-optics simulation: electrostatic potential of the chamber, electron trajectories that define the VSA, and per-pixel ray marching that tests every emission direction for occlusion by the surface (exposure-angle labels, EA). Parameters are constants at the top of the file. |
| `path_tools.py` | Cache folders of `ea.py` (potential, VSA, exposure labels), set from `--cache_dir` |
| `utils.py` | Normals from height (Scharr), vacuum padding with (0, 0, 1), vision-field patches, emission-direction grid and angular weights, VSA rotation to a quadrant azimuth (`build_precompute`) |
| `data_and_ops.py` | Data set of (vision-field patch, EA label) pairs |
| `vft_model.py` | Vision Field Transformer `VFTransformer` |
| `train_vft.py` | Training (settings in the `CFG` dictionary at the top) |

`utils.py` and `vft_model.py` are also the forward model of the closed-loop reconstruction
([`sem_recon`](../sem_recon)).

## Data

`train_vft.py` pairs the files of `--depth_dir` (height maps `{name}.npy` in metres) and `--ea_dir` (EA labels
`{name}.npy` of the same height maps, shape (H, W, 100, 100), 0/1, written by `ea.py`) by name. `--pixel_size` is
the value used for the EA labels.

## Conventions

- Emission directions: a 100 × 100 grid over the upper hemisphere; the VSA is a 0/1 mask on this grid
  (computed by `ea.py`; the forward model reads it from `sem_recon/assets/vft/vsa.npy`).
- Vision field: 65 × 65 normals around the pixel (`vf_size` 65, `pad` 32); outside the image the surface is padded
  with the vacuum normal (0, 0, 1).
- The EA is predicted once per pixel in a fixed reference frame; the VSA of each quadrant is rotated into that frame
  before the two are intersected, so the same EA serves all four quadrants.
- Normal-map frame: x = column to the right, y = row downward.

## Training

- Every pixel of every map is one sample (vision field → EA); random 80/20 split by pixel.
- Loss: binary cross-entropy on the EA, weight 1 on the central 50 × 50 directions and 0.5 outside.
- AdamW, learning rate 10⁻⁴ (weight decay 10⁻⁴, cosine annealing), batch 128, 200 epochs; the checkpoint with the
  lowest held-out loss is kept (`best_model.pth`).

## Run

```bash
# potential, VSA and EA labels of one height map (long CPU run)
python ea.py --specimen <height map .npy, metres> --pixel_size <metres per pixel> --cache_dir <folder>
# VFT training
python train_vft.py --depth_dir <height maps> --ea_dir <EA labels> --pixel_size <metres per pixel> \
    --out_dir <checkpoints> --log_dir <TensorBoard logs>
```
