# ExVEM training tutorial

ExVEM training is unpaired: the ExM and EM volumes do not need corresponding
fields of view. Both domains are supplied as 3-D Zarr arrays in `[Z,Y,X]`
order, normally with `uint8` intensities.

## 1. Training data

Training requires two unpaired 3-D Zarr arrays: one ExM volume and one EM
volume. The public Google Drive folder contains `ExM_input.tif` for inference
and does not include an EM training volume, so it cannot by itself reproduce
training. Use your own unpaired pair or download the full release from the
[BioStudies dataset](https://doi.org/10.6019/S-BSST3252).

## 2. Smoke training

Training currently requires a CUDA GPU.

```bash
python -m src.train \
  --ExM_data_path /path/to/small_exm_demo.zarr \
  --EM_data_path /path/to/small_em_demo.zarr \
  --exp_name ExVEM_demo_train \
  --results_dir outputs \
  --patch_size 16 256 256 \
  --patch_overlap 8 128 128 \
  --batch_size 1 \
  --n_epochs 1 \
  --logging_interval_batch 1 \
  --image_save_interval_batch 10 \
  --checkpoint_interval_batch 10
```

Expected outputs are written under:

```text
outputs/images/ExVEM_demo_train/
outputs/logs/
outputs/saved_models/ExVEM_demo_train/
outputs/tsboard/ExVEM_demo_train/
```

The smoke run should take a few minutes on a 24-GB RTX-class GPU, depending on
the number of patches in the selected volumes.

## 3. Train on the full dataset

Download the full release from the
[BioStudies dataset (10.6019/S-BSST3252)](https://doi.org/10.6019/S-BSST3252).

After downloading the unpaired ExM and EM Zarr volumes:

```bash
python -m src.train \
  --ExM_data_path /data/exvem/train/exm \
  --EM_data_path /data/exvem/train/em \
  --exp_name ExVEM_full \
  --results_dir outputs \
  --patch_size 16 256 256 \
  --patch_overlap 8 128 128 \
  --batch_size 1 \
  --lr 0.0003 \
  --lambda_cyc 10 \
  --lambda_content 50 \
  --n_epochs 500 \
  --checkpoint_interval_batch 6000
```

A directory passed to `--ExM_data_path` or `--EM_data_path` is searched for
`.zarr` entries. Multiple explicit Zarr paths may also be provided. The legacy
name `--LM_data_path` remains accepted for compatibility with earlier scripts.

## 4. Released weights and resume behavior

The public pretrained asset contains only `G_AB` and is intended for
inference. Full training optimizes `G_AB`, `G_BA`, `D_A`, and `D_B`; therefore,
resuming training at `--effective_iter N` additionally requires all model,
optimizer, and optional scheduler checkpoint files produced by a training run.
The public `G_AB` file alone cannot resume the complete adversarial training
state.

## 5. Monitoring

```bash
tensorboard --logdir outputs/tsboard --port 6006
```

Checkpoints are ordinary PyTorch state dictionaries. The file
`G_AB_<iteration>.pth` is the artifact used for ExM-to-virtual-EM inference.
