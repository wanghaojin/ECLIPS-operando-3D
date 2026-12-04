# Model weights

The closed loop reads its weights from this folder (or from the folder given with `--assets_dir`). The trained models
of the article are attached to the
[v1.0.0 release](https://github.com/wanghaojin/ECLIPS-operando-3D/releases/tag/v1.0.0) as `ECLIPS_weights.zip`;
extract the archive into this folder:

```
assets/
├── pretrain/best_model.pth              reconstruction network UNet_4 (pretrain/train.py)
├── bse_calib/best_model_0.pth           BSE calibration of channel 0 (bse_calib/train.py)
├── bse_calib/best_model_90.pth          ... channel 90
├── bse_calib/best_model_180.pth         ... channel 180
├── bse_calib/best_model_270.pth         ... channel 270
├── vft/vsa.npy                          VSA mask, 100 x 100 emission directions (VFT/ea.py)
└── vft/transformer.pth                  VFT (VFT/train_vft.py); used by vft.intensity_mode: vft
```

Paths starting with `assets/` in `sem_recon/config/*.yaml` are resolved against the weight folder.
`python scripts/check_ready.py` (run from `sem_recon/`) checks that the files are present and load.
