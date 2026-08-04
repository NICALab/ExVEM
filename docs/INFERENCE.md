# ExVEM inference tutorial

This tutorial converts a 3-D ExM volume into virtual EM using the released
ExM-to-EM generator (`G_AB`). No discriminator, reverse generator, optimizer,
segmentation model, or post-processing package is required.

## 1. Download the demo assets

Download both files from the
[ExVEM Google Drive folder](https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing):

- `ExM_input.tif`: demo ExM volume;
- `G_AB_Mouse_pretrained.pth`: pretrained ExM-to-virtual-EM generator.

Place them at:

```text
demo_data/ExM_input.tif
checkpoints/G_AB_Mouse_pretrained.pth
```

The demo TIFF is a grayscale `uint8` stack with shape `[64,1024,1024]` in
`[Z,Y,X]` order. The checkpoint is the result of
`torch.save(G_AB.state_dict(), ...)`.

## 2. Run the demo

```bash
mkdir -p outputs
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

The demo processes the first `16 x 256 x 256` ROI and writes a `uint8` TIFF of
that shape. `auto` selects CUDA when available and otherwise uses CPU. The
one-patch demo takes a few seconds on an RTX 3090 and approximately 1–5 minutes
on a typical CPU-only desktop.

Remove the `--roi` line to translate the complete `[64,1024,1024]` demo stack.

## 3. Translate your own TIFF

```bash
python -m src.inference \
  --input /data/sample_exm.tif \
  --checkpoint checkpoints/G_AB_Mouse_pretrained.pth \
  --output /data/sample_virtual_em.tif \
  --patch-size 16 256 256 \
  --overlap 8 128 128 \
  --batch-size 1 \
  --device cuda:0
```

Use a patch size divisible by 16 in Y and X because the generator performs four
in-plane downsampling stages. Reduce `--batch-size` if GPU memory is exhausted.

## 4. Translate a Zarr array

```bash
python -m src.inference \
  --input /data/sample_exm.zarr \
  --checkpoint checkpoints/ExVEM_G_AB.pth \
  --output /data/sample_virtual_em.zarr \
  --patch-size 16 256 256 \
  --overlap 8 128 128
```

If the Zarr path is a group containing multiple arrays, select one with
`--input-dataset ARRAY_NAME`.

## 5. Process an ROI

`--roi` uses half-open coordinates in `Z0 Z1 Y0 Y1 X0 X1` order:

```bash
python -m src.inference \
  --input /data/sample_exm.tif \
  --checkpoint checkpoints/ExVEM_G_AB.pth \
  --output outputs/roi_virtual_em.tif \
  --roi 0 64 256 768 256 768
```

The saved output contains only the selected ROI.

## 6. Preserve raw model values

The default `uint8` writer clips generator values to `[0,1]`. To preserve
negative values and values above one, use:

```bash
python -m src.inference ... --output outputs/virtual_em_float32.tif --output-dtype float32
```

For input arrays already represented as floating point in `[0,1]`, add
`--input-scale unit` so the code does not divide the input by 255.

## 7. Checkpoint compatibility

The loader accepts:

- a raw `G_AB.state_dict()`;
- a state dict whose keys start with `module.`;
- a dictionary containing the state dict under `G_AB`, `state_dict`, or
  `generator`.

The public release will contain only `G_AB`, because it is the only model
required for ExM-to-virtual-EM inference.
