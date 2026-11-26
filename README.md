<div align="center">
  <img src="assets/exvem_logo_v2.png" width="260" alt="ExVEM logo">
  <h1>ExVEM</h1>
  <p><strong>Expansion Microscopy → Virtual Electron Microscopy</strong></p>
  <p>Self-supervised 3-D image translation for EM-style visualization of expansion microscopy volumes.</p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11">
    <img src="https://img.shields.io/badge/PyTorch-2.6-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.6">
    <img src="https://img.shields.io/badge/CUDA-12.4-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA 12.4">
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-7A5AF8?style=flat-square" alt="MIT License"></a>
    <a href="https://doi.org/10.6019/S-BSST3252"><img src="https://img.shields.io/badge/Dataset-10.6019%2FS--BSST3252-0A7B83?style=flat-square" alt="Dataset DOI"></a>
  </p>

  <p>
    <a href="#quick-start">Quick start</a> ·
    <a href="docs/INFERENCE.md">Inference guide</a> ·
    <a href="docs/TRAINING.md">Training guide</a> ·
    <a href="https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing">Model &amp; demo data</a> ·
    <a href="https://doi.org/10.6019/S-BSST3252">Full dataset</a>
  </p>
</div>

---

ExVEM converts expansion microscopy (ExM) volumes into virtual electron
microscopy (EM) volumes. It learns from unpaired ExM and EM data using an
anisotropic 3-D U-Net, multi-scale discriminators, cycle consistency, and
intensity-group consistency.

| **Native 3-D translation** | **Unpaired learning** | **Seamless large-volume inference** |
|:---:|:---:|:---:|
| Preserves context across adjacent z-slices | Does not require matched ExM–EM fields of view | Blends overlapping patches to suppress tile boundaries |

This repository focuses on ExM-to-virtual-EM training and inference. EM
segmentation and post-processing packages are not required.

## ExM → virtual EM

| ExM input | ExVEM output |
|:---:|:---:|
| <img src="assets/exm_input_z8_bottom_right.png" width="480" alt="ExM input"> | <img src="assets/exvem_output_z8_bottom_right.png" width="480" alt="ExVEM output"> |

## Downloads

| Resource | Contents | Access |
|---|---|:---:|
| **Pretrained generator** | `G_AB_Mouse_pretrained.pth` · ExM → virtual EM | [Download ↗](https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing) |
| **Demo volume** | `ExM_input.tif` · `uint8` · `[64,1024,1024]` | [Download ↗](https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing) |
| **Full ExM/ExVEM dataset** | Large-scale source and translated volumes | [BioStudies dataset ↗](https://doi.org/10.6019/S-BSST3252) |

> [!NOTE]
> The released `G_AB` checkpoint is all that is required for inference.
> Resuming adversarial training additionally requires `G_BA`, discriminators,
> optimizers, and scheduler states.

## Quick start

### System requirements

| Component | Tested configuration | Notes |
|---|---|---|
| Operating system | Ubuntu 22.04 LTS | Linux is the tested platform; installation instructions are given for Linux, macOS, and Windows |
| Python | 3.11.15 | Python 3.11 recommended |
| PyTorch | 2.6.0 | Installed from `requirements.txt` |
| CUDA / driver | CUDA 12.4 / NVIDIA 550.144.03 | Required for training |
| GPU | NVIDIA RTX 3090, 24 GB | ≥12 GB VRAM recommended; 24 GB preferred |

Inference supports CPU execution. Training currently requires an NVIDIA CUDA
GPU. The default patch size is `16 × 256 × 256` in `Z × Y × X` order.

### Installation

Clone the repository over HTTPS (no SSH key is required):

```bash
git clone https://github.com/NICALab/ExVEM.git
cd ExVEM
```

If Git is not installed, download the repository as a ZIP file from the GitHub
page (**Code → Download ZIP**), extract it, and open a terminal in the
extracted `ExVEM` folder.

Then create a Python 3.11 environment using **either** conda (option A) or
`venv` (option B).

#### Option A: conda (Linux, macOS, and Windows)

Install [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install)
or Anaconda, then run the following commands in a terminal (on Windows, use the
*Anaconda Prompt*):

```bash
conda create -n exvem python=3.11 -y
conda activate exvem
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

#### Option B: venv

Linux and macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows (Command Prompt):

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

#### Computers without an NVIDIA GPU (including macOS)

`requirements.txt` installs the CUDA 12.4 build of PyTorch, which is available
for Linux and Windows. On macOS, or on any computer without an NVIDIA GPU,
install the CPU build instead by replacing the last command in either option
with:

```bash
python -m pip install -r requirements-cpu.txt
```

The CPU build supports inference, including the demo below; training requires
an NVIDIA CUDA GPU.

Typical installation time is **10–20 minutes** on a desktop computer with a
broadband connection. No custom CUDA extensions need to be compiled.

Verify the installation:

```bash
python -m src.inference --help
python -m src.train --help
```

### Run the demo

1. Download `ExM_input.tif` and `G_AB_Mouse_pretrained.pth` from the
   [ExVEM Google Drive folder](https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing).
2. Place them under `demo_data/` and `checkpoints/` as shown in
   [the demo layout](demo_data/README.md).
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
  --device auto
```

The multi-line commands in this README use `\` line continuations, which work
in Linux and macOS shells. On Windows, replace `\` with `^` in Command Prompt
or with a backtick (`` ` ``) in PowerShell, or write the command on one line.

<details>
<summary><strong>Expected output and runtime</strong></summary>

The demo writes a `uint8` TIFF with shape `[16,256,256]` and prints the output
shape, selected device, and patch count. The one-patch ROI takes a few seconds
on an RTX 3090 and approximately 1–5 minutes on a typical CPU-only desktop.

Remove the `--roi` option to translate the complete `[64,1024,1024]` demo
volume. Runtime depends on hardware and storage throughput.

</details>

For all options, see the complete [inference tutorial](docs/INFERENCE.md).

## Use ExVEM on your data

### Inference

ExVEM accepts 3-D TIFF stacks and Zarr arrays in `[Z,Y,X]` order. The released
model expects `uint8` ExM intensities by default.

```bash
python -m src.inference \
  --input /path/to/exm_volume.tif \
  --checkpoint /path/to/G_AB_Mouse_pretrained.pth \
  --output /path/to/virtual_em.tif \
  --patch-size 16 256 256 \
  --overlap 8 128 128 \
  --batch-size 1 \
  --device cuda:0
```

Use `--output-dtype float32` to preserve raw generator values. The default
`uint8` writer applies `round(clip(output, 0, 1) × 255)`.

### Training

Training uses unpaired ExM and EM Zarr volumes:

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

See the complete [training tutorial](docs/TRAINING.md). The Google Drive TIFF
is an inference demo. The large-scale ExM inputs and translated ExVEM outputs
are available from the [BioStudies dataset](https://doi.org/10.6019/S-BSST3252).

## Data and model conventions

| Item | Convention |
|---|---|
| Volume axes | `[Z,Y,X]` |
| Default input | `uint8`, scaled internally by `1/255` |
| Unit-range input | Use `--input-scale unit` for floating point data in `[0,1]` |
| Output formats | TIFF or Zarr |
| Public checkpoint | `G_AB.state_dict()`; optional distributed `module.` prefix is accepted |
| Default patch / overlap | `[16,256,256]` / `[8,128,128]` |

## Architecture

```text
ExM volume → overlapping 3-D patches → anisotropic 3-D U-Net → blended virtual EM volume
```

The generator begins with a `1 × 5 × 5` convolution, uses four in-plane
downsampling stages and 3-D residual convolution blocks, and reconstructs the
output through skip connections. Training adds a reverse generator and
multi-scale discriminators; inference requires only `G_AB`.

## Project structure

```text
ExVEM/
├── assets/                  README visuals
├── checkpoints/             pretrained-weight instructions
├── demo_data/               demo-data instructions
├── docs/                    inference and training tutorials
├── model/                   generators and discriminators
├── src/                     training and inference code
├── tests/                   inference smoke test
├── requirements.txt         pinned pip dependencies (CUDA 12.4 PyTorch)
├── requirements-cpu.txt     pinned pip dependencies (CPU-only PyTorch)
└── LICENSE                  MIT License
```

## Citation

Publication and citation details will be added here when available.

## License

ExVEM is available under the [MIT License](LICENSE).
