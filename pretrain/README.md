# pretrain: supervised pretraining of the reconstruction network

UNet_4 maps the four BSE channels of a field of view to a surface-normal map (SI Note S2). Before the closed loop
adapts it to a single field, it is trained on BSE images registered to AFM height maps; the result is the initial
state of the closed loop (`sem_recon/assets/pretrain/best_model.pth`). The closed loop imports the network from
`src/models/unet.py`.

## Data

- `--image_dir`: BSE images `{n}-{a}.npy`, `a` = 0, 90, 180, 270 (channel convention: repository README), at least
  512 × 512 pixels;
- `--depth_dir`: height maps `{n}.npy` of the same areas and size, registered to the BSE images, with heights in
  units of the lateral pixel size (height in metres divided by the pixel size);
- the regions are split at random (`train_ratio` in `config.yaml`, seed 42) into training and held-out sets.

## Training

- Input: each BSE image is scaled to [0, 1] by its own minimum and maximum; channels in the order 0, 90, 180, 270.
- Label: unit normal (−∂z/∂x, −∂z/∂y, 1) of the height map, with Scharr derivatives (`src/utils/normal_map.py`).
- Augmentation: random 512 × 512 crops, four per region and epoch.
- Loss: L1 plus the angular term 1 − cos θ between predicted and AFM normals; Adam, learning rate 10⁻⁵, batch 12;
  the checkpoint with the lowest held-out loss is kept.

```bash
python train.py --config config.yaml --image_dir <BSE images> --depth_dir <height maps, pixel units> \
    --save_dir <checkpoints> --log_dir <logs>
# checkpoints in <checkpoints>/<time>_checkpoint/, logs and TensorBoard files in <logs>/<time>_log/
```
