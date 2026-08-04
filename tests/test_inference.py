from pathlib import Path

import numpy as np
import tifffile
import torch

from model.generator_3d_groupnorm import AnisotropicUNet3D
from src.inference import main


def test_tiff_inference_with_raw_g_ab_checkpoint(tmp_path: Path) -> None:
    input_path = tmp_path / "demo_exm.tif"
    checkpoint_path = tmp_path / "G_AB.pth"
    output_path = tmp_path / "demo_virtual_em.tif"

    input_volume = np.arange(2 * 16 * 16, dtype=np.uint16).reshape(2, 16, 16)
    input_volume = (input_volume % 256).astype(np.uint8)
    tifffile.imwrite(input_path, input_volume, metadata={"axes": "ZYX"})

    channels = [1, 2, 4, 8, 16]
    model = AnisotropicUNet3D(1, 1, num_channels=channels)
    torch.save(model.state_dict(), checkpoint_path)

    return_code = main(
        [
            "--input",
            str(input_path),
            "--checkpoint",
            str(checkpoint_path),
            "--output",
            str(output_path),
            "--patch-size",
            "2",
            "16",
            "16",
            "--overlap",
            "1",
            "8",
            "8",
            "--generator-channels",
            *(str(value) for value in channels),
            "--device",
            "cpu",
        ]
    )

    output_volume = tifffile.imread(output_path)
    assert return_code == 0
    assert output_volume.shape == input_volume.shape
    assert output_volume.dtype == np.uint8
