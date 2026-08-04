<div align="center">
  <img src="assets/exvem_logo.png" width="300" alt="ExVEM logo">
  <h1>ExVEM</h1>
  <p><strong>Expansion Microscopy to Virtual Electron Microscopy</strong></p>
</div>

ExVEM is a self-supervised 3-D image-translation framework that converts
expansion microscopy (ExM) volumes into virtual electron microscopy (EM)
volumes. It learns from unpaired ExM and EM data and uses an anisotropic 3-D
U-Net generator, multi-scale discriminators, cycle consistency, and
intensity-group consistency.

This repository contains only ExM-to-virtual-EM training and inference code.
EM segmentation software and post-processing packages are not required.

## ExM to virtual EM

![Representative ExM input and ExVEM output](assets/exvem_translation_preview.png)

Bottom-right field of view from slice `z=8` of the public `ExM_input.tif`
demo, translated with the released `G_AB_Mouse_pretrained.pth` generator. The
input and output show identical coordinates. For visualization, the ExVEM
panel uses the display range produced by pressing ImageJ **Auto** five times;
this display-only adjustment does not alter the released model or raw output.

## Downloads

The inference demo and pretrained generator are available in one public Google
Drive folder. The full dataset will be released separately through the
BioImage Archive.

| Asset | Hosting | Link or accession |
|---|---|---|
| Pretrained ExM-to-EM generator (`G_AB_Mouse_pretrained.pth`; `G_AB` only) | Google Drive | [ExVEM demo and model](https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing) |
| Demo volume (`ExM_input.tif`) | Google Drive | [ExVEM demo and model](https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing) |
| Full ExM/EM dataset | BioImage Archive | `BIOIMAGE_ARCHIVE_ACCESSION_OR_URL` |

The released `G_AB` file is sufficient for inference. `G_BA`, discriminators,
optimizers, and scheduler states are not needed unless resuming full training.

## 1. System requirements

### Tested configuration

- Ubuntu 22.04 LTS
- Python 3.11.15
- PyTorch 2.6.0 with CUDA 12.4
- NVIDIA driver 550.144.03
- NVIDIA GeForce RTX 3090 with 24 GB VRAM
- Package versions are specified in [`requirements.yml`](requirements.yml).

Linux is the tested operating system. Inference also supports CPU execution,
but training currently requires an NVIDIA CUDA GPU. For the default
`16 x 256 x 256` patch, a GPU with at least 12 GB VRAM is recommended; 24 GB
is recommended for comfortable operation and larger batches.

## 2. Installation guide

Clone the repository and create the Conda environment:

```bash
git clone git@github.com:NICALab/ExVEM.git
cd ExVEM
conda env create -f requirements.yml
conda activate ExVEM
```

Typical installation time is 10–20 minutes on a desktop with a broadband
connection. No compilation of custom CUDA extensions is required.

Check the installation:

```bash
python -m src.inference --help
python -m src.train --help
```

## 3. Demo

1. Download `ExM_input.tif` and `G_AB_Mouse_pretrained.pth` from the
   [ExVEM Google Drive folder](https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing).
2. Arrange the files as described in [`demo_data/README.md`](demo_data/README.md).
3. Run:

```bash
python -m src.inference \
  --input demo_data/ExM_input.tif \
  --checkpoint checkpoints/G_AB_Mouse_pretrained.pth \
  --output outputs/demo_virtual_em_uint8.tif \
  --roi 0 16 0 256 0 256 \
  --patch-size 16 256 256 \
  --overlap 8 128 128 \
  --batch-size 1 \
  --input-scale uint8 \
  --output-dtype uint8 \
  --device auto
```

Expected output is a `uint8` TIFF stack with shape `[16,256,256]`. The command
prints the output shape, device, and patch count. This one-patch demo takes a
few seconds on an RTX 3090 and approximately 1–5 minutes on a typical CPU-only
desktop. Runtime depends on storage and hardware.

The complete demo input is a `uint8` stack with shape `[64,1024,1024]`. Remove
the `--roi` line to translate the entire volume.

See the complete [inference tutorial](docs/INFERENCE.md).

## 4. Instructions for use

### Inference on your data

Inputs may be 3-D TIFF stacks or Zarr arrays in `[Z,Y,X]` order. The default
pretrained model expects `uint8` ExM intensity values. Overlapping predictions
are combined using a positive Gaussian blending window.

```bash
python -m src.inference \
  --input /path/to/exm_volume.tif \
  --checkpoint /path/to/ExVEM_G_AB.pth \
  --output /path/to/virtual_em.tif \
  --patch-size 16 256 256 \
  --overlap 8 128 128 \
  --batch-size 1 \
  --device cuda:0
```

Use `--output-dtype float32` to preserve the raw generator output. The default
`uint8` output applies `round(clip(output, 0, 1) * 255)`.

### Training

Training uses unpaired ExM and EM Zarr arrays. A minimal command is:

```bash
python -m src.train \
  --ExM_data_path /path/to/exm.zarr \
  --EM_data_path /path/to/em.zarr \
  --exp_name ExVEM_training \
  --patch_size 16 256 256 \
  --patch_overlap 8 128 128 \
  --batch_size 1 \
  --n_epochs 500
```

See the complete [training tutorial](docs/TRAINING.md). Training requires
unpaired ExM and EM volumes; the Google Drive TIFF is an inference demo. The
full training dataset will be released through the BioImage Archive at
`BIOIMAGE_ARCHIVE_ACCESSION_OR_URL`.

## Input and output conventions

- Volumes use `[Z,Y,X]` axis order.
- Default training and inference assume intensities in `[0,255]` and divide by
  255 before the network.
- `--input-scale unit` accepts floating-point inputs already scaled to `[0,1]`.
- The public weight is a `G_AB.state_dict()` and may optionally have a
  `module.` prefix from distributed training; the inference loader accepts both.
- TIFF and Zarr are supported for inference input and output.

## Model architecture

The generator is an anisotropic 3-D U-Net with group normalization. It begins
with a `1 x 5 x 5` convolution, performs four in-plane downsampling stages,
uses 3-D residual convolution blocks, and reconstructs the output with skip
connections. The training system uses a reverse generator and multi-scale
discriminators, while public inference requires only `G_AB`.

## Repository layout

```text
model/                   generator and discriminator definitions
src/inference.py         G_AB-only TIFF/Zarr inference CLI
src/train.py             unpaired ExM/EM training
src/utils/               datasets and training utilities
docs/INFERENCE.md        detailed inference tutorial
docs/TRAINING.md         detailed training tutorial
demo_data/README.md      demo bundle layout
checkpoints/README.md    pretrained-weight layout
requirements.yml         tested Conda environment
```

## Citation

Publication and citation details will be added here when available.

## License

ExVEM is released under the [MIT License](LICENSE).
