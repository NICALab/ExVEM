# Demo data

Download `ExM_input.tif` from the
[ExVEM Google Drive folder](https://drive.google.com/drive/folders/1EemQRpL5038rY5ymVBZx3voreOk8t0qy?usp=sharing).

After extraction, the expected layout is:

```text
demo_data/
└── ExM_input.tif
```

The inference TIFF uses `[Z,Y,X]` order and `uint8` intensities. It is provided
to demonstrate pretrained inference. Training additionally requires an
unpaired EM volume; the full training dataset will be hosted by the BioImage
Archive at
`BIOIMAGE_ARCHIVE_ACCESSION_OR_URL`.
