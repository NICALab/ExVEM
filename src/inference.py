"""Patch-based ExM-to-virtual-EM inference using a released G_AB checkpoint."""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Sequence

import numpy as np
import tifffile
import torch
import zarr
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model.generator_3d_groupnorm import AnisotropicUNet3D


def _triplet(values: Sequence[int], name: str) -> tuple[int, int, int]:
    if len(values) != 3:
        raise ValueError(f"{name} must contain exactly three integers in Z Y X order")
    result = tuple(int(value) for value in values)
    if any(value <= 0 for value in result):
        raise ValueError(f"{name} values must be positive: {result}")
    return result


def _starts(length: int, patch: int, overlap: int) -> list[int]:
    if patch > length:
        raise ValueError(f"Patch size {patch} exceeds input size {length}")
    if overlap < 0 or overlap >= patch:
        raise ValueError(f"Overlap must satisfy 0 <= overlap < patch, got {overlap} and {patch}")
    stride = patch - overlap
    starts = list(range(0, length - patch + 1, stride))
    final = length - patch
    if not starts or starts[-1] != final:
        starts.append(final)
    return starts


def create_blending_window(size: Sequence[int], sigma: float = 0.5) -> np.ndarray:
    """Create a strictly positive 3-D Gaussian blending window."""
    if sigma <= 0:
        raise ValueError("blend sigma must be positive")
    z, y, x = _triplet(size, "patch size")
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, z, dtype=np.float32),
        np.linspace(-1.0, 1.0, y, dtype=np.float32),
        np.linspace(-1.0, 1.0, x, dtype=np.float32),
        indexing="ij",
    )
    return np.exp(-(zz * zz + yy * yy + xx * xx) / np.float32(2.0 * sigma * sigma))


def open_volume(path: Path, dataset: str | None = None):
    """Open a 3-D TIFF or Zarr array without loading the full volume."""
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        volume = tifffile.memmap(path, mode="r")
    elif suffix == ".zarr" or path.is_dir():
        root = zarr.open(str(path), mode="r")
        if hasattr(root, "shape"):
            volume = root
        elif dataset is not None:
            volume = root[dataset]
        else:
            arrays = list(root.array_keys())
            if len(arrays) != 1:
                raise ValueError(
                    f"Zarr group contains {len(arrays)} arrays; select one with --input-dataset"
                )
            volume = root[arrays[0]]
    else:
        raise ValueError(f"Unsupported input format: {path}. Use TIFF or Zarr.")
    if len(volume.shape) != 3:
        raise ValueError(f"Input must have shape [Z,Y,X], got {volume.shape}")
    return volume


class PatchDataset(Dataset):
    def __init__(
        self,
        volume,
        patch_size: Sequence[int],
        overlap: Sequence[int],
        roi: Sequence[int] | None = None,
    ) -> None:
        self.volume = volume
        self.patch_size = _triplet(patch_size, "patch size")
        self.overlap = tuple(int(value) for value in overlap)
        if len(self.overlap) != 3:
            raise ValueError("overlap must contain exactly three integers in Z Y X order")
        if roi is None:
            self.origin = (0, 0, 0)
            self.shape = tuple(int(value) for value in volume.shape)
        else:
            if len(roi) != 6:
                raise ValueError("ROI must be Z0 Z1 Y0 Y1 X0 X1")
            z0, z1, y0, y1, x0, x1 = (int(value) for value in roi)
            if not (0 <= z0 < z1 <= volume.shape[0] and 0 <= y0 < y1 <= volume.shape[1] and 0 <= x0 < x1 <= volume.shape[2]):
                raise ValueError(f"ROI {roi} is outside input shape {volume.shape}")
            self.origin = (z0, y0, x0)
            self.shape = (z1 - z0, y1 - y0, x1 - x0)
        z_starts = _starts(self.shape[0], self.patch_size[0], self.overlap[0])
        y_starts = _starts(self.shape[1], self.patch_size[1], self.overlap[1])
        x_starts = _starts(self.shape[2], self.patch_size[2], self.overlap[2])
        self.starts = [(z, y, x) for z in z_starts for y in y_starts for x in x_starts]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, object]:
        z, y, x = self.starts[index]
        oz, oy, ox = self.origin
        pz, py, px = self.patch_size
        patch = np.asarray(
            self.volume[oz + z:oz + z + pz, oy + y:oy + y + py, ox + x:ox + x + px],
            dtype=np.float32,
        )
        return {"image": torch.from_numpy(np.ascontiguousarray(patch)), "start": np.asarray((z, y, x), dtype=np.int64)}


def load_g_ab_checkpoint(model: torch.nn.Module, path: Path, device: torch.device) -> None:
    """Load a raw G_AB state_dict or a common state_dict wrapper."""
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch < 2.0
        payload = torch.load(path, map_location=device)
    if isinstance(payload, dict):
        for key in ("G_AB", "state_dict", "generator"):
            if key in payload and isinstance(payload[key], dict):
                payload = payload[key]
                break
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"Checkpoint does not contain a G_AB state_dict: {path}")
    cleaned = OrderedDict()
    for key, value in payload.items():
        name = key[7:] if key.startswith("module.") else key
        cleaned[name] = value
    model.load_state_dict(cleaned, strict=True)


def translate_volume(
    model: torch.nn.Module,
    dataset: PatchDataset,
    device: torch.device,
    batch_size: int = 1,
    num_workers: int = 0,
    input_scale: str = "uint8",
    blend_sigma: float = 0.5,
    amp: bool = False,
) -> np.ndarray:
    """Translate one ROI and blend overlapping predictions into a float32 volume."""
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_kwargs)
    result = np.zeros(dataset.shape, dtype=np.float32)
    weight = np.zeros(dataset.shape, dtype=np.float32)
    window = create_blending_window(dataset.patch_size, blend_sigma)
    pz, py, px = dataset.patch_size
    model.eval()
    with torch.inference_mode():
        for batch in tqdm(loader, desc="ExVEM inference", unit="batch"):
            images = batch["image"].unsqueeze(1).to(device, non_blocking=True)
            if input_scale == "uint8":
                images = images / 255.0
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                predictions = model(images)
            predictions = predictions[:, 0].float().cpu().numpy()
            starts = batch["start"].cpu().numpy()
            for prediction, (z, y, x) in zip(predictions, starts):
                result[z:z + pz, y:y + py, x:x + px] += prediction * window
                weight[z:z + pz, y:y + py, x:x + px] += window
    np.divide(result, weight, out=result, where=weight > 0)
    return result


def save_volume(path: Path, volume: np.ndarray, output_dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if output_dtype == "uint8":
        output = np.rint(np.clip(volume, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        output = volume.astype(np.float32, copy=False)
    if path.suffix.lower() in {".tif", ".tiff"}:
        tifffile.imwrite(path, output, bigtiff=True, photometric="minisblack", metadata={"axes": "ZYX"})
    elif path.suffix.lower() == ".zarr":
        destination = zarr.open(
            str(path), mode="w", shape=output.shape, dtype=output.dtype,
            chunks=tuple(min(size, chunk) for size, chunk in zip(output.shape, (16, 256, 256))),
        )
        destination[:] = output
    else:
        raise ValueError("Output must end in .tif, .tiff, or .zarr")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Translate a 3-D ExM volume into virtual EM with ExVEM")
    parser.add_argument("--input", type=Path, required=True, help="Input ExM TIFF or Zarr volume [Z,Y,X]")
    parser.add_argument("--input-dataset", help="Array name when --input is a Zarr group")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Released G_AB checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="Output virtual-EM TIFF or Zarr volume")
    parser.add_argument("--patch-size", type=int, nargs=3, default=(16, 256, 256), metavar=("Z", "Y", "X"))
    parser.add_argument("--overlap", type=int, nargs=3, default=(8, 128, 128), metavar=("Z", "Y", "X"))
    parser.add_argument("--roi", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--generator-channels", type=int, nargs=5, default=(32, 64, 128, 256, 512))
    parser.add_argument("--input-scale", choices=("uint8", "unit"), default="uint8", help="uint8 divides input by 255; unit expects float data in [0,1]")
    parser.add_argument("--output-dtype", choices=("uint8", "float32"), default="uint8")
    parser.add_argument("--blend-sigma", type=float, default=0.5)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.input.exists():
        raise FileNotFoundError(args.input)
    if not args.checkpoint.exists():
        raise FileNotFoundError(args.checkpoint)
    patch_size = _triplet(args.patch_size, "patch size")
    if patch_size[1] % 16 or patch_size[2] % 16:
        raise ValueError(
            "Patch Y and X sizes must be divisible by 16 because the generator "
            "has four in-plane downsampling stages"
        )
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    if args.num_workers < 0:
        raise ValueError("num workers cannot be negative")
    if len(args.generator_channels) != 5:
        raise ValueError("generator channels must contain exactly five integers")
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    volume = open_volume(args.input, args.input_dataset)
    dataset = PatchDataset(volume, patch_size, args.overlap, args.roi)
    model = AnisotropicUNet3D(1, 1, num_channels=list(args.generator_channels)).to(device)
    load_g_ab_checkpoint(model, args.checkpoint, device)
    translated = translate_volume(
        model, dataset, device, args.batch_size, args.num_workers,
        args.input_scale, args.blend_sigma, args.amp,
    )
    save_volume(args.output, translated, args.output_dtype)
    summary = {
        "input": str(args.input), "checkpoint": str(args.checkpoint), "output": str(args.output),
        "shape_zyx": list(translated.shape), "output_dtype": args.output_dtype,
        "patch_size_zyx": list(args.patch_size), "overlap_zyx": list(args.overlap),
        "device": str(device), "patch_count": len(dataset),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
