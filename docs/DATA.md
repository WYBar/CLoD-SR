# Data preparation

CLoD-SR uses the camera formats supported by the original 3DGS codebase:
COLMAP scenes with `sparse/0`, and NeRF Synthetic scenes with transform JSON
files. The release includes the paper's `4x` fixed-scale and `8x`
scale-adaptive protocols.

## COLMAP scene

```text
scene/
|-- sparse/0/
|-- images/       # original-resolution images, used for evaluation
|-- images_2x/    # 2x-downsampled evaluation references
|-- images_4x/    # LR observations for the 4x protocol
`-- images_8x/    # LR observations for the 8x protocol
```

The image stem and extension must remain consistent with the COLMAP camera
records.

## NeRF Synthetic scene

```text
scene/
|-- transforms_train.json
|-- transforms_test.json
|-- train_4x/     # LR training observations for the 4x protocol
|-- train_8x/     # LR training observations for the 8x protocol
|-- test_rgb_4x/  # LR test observations for the 4x protocol
|-- test_rgb_8x/  # LR test observations for the 8x protocol
`-- ...
```

The loader automatically selects the synthetic naming templates when transform
JSON files are present and no COLMAP directory exists.

## Preprocessing and evaluation

Crop the bottom and right edges to dimensions divisible by 4 for 4x inputs,
or by 8 for 8x inputs and Mip-NeRF 360. Generate LR observations and
integer-scale evaluation references with MATLAB-compatible bicubic
downsampling and antialiasing.

Keep the original-resolution test views and their downsampled pyramids for
evaluation. For non-integer scales, bicubically resize the highest-resolution
reference of the protocol to the rendered dimensions. Scales are relative to
the LR input: a 4x Mip-NeRF 360 render is half the original image width and
height because its LR input is downsampled 8x.

## Offline pseudo-SR anchors

Pseudo images are generated once by a frozen SR model. They are not generated
or updated during Gaussian optimization.

```text
pseudo/
|-- images_x2/
|   |-- view_000.png
|   `-- ...
|-- images_x4/
|   |-- view_000.png
|   `-- ...
`-- images_x8/        # required only by the 8x protocol
    |-- view_000.png
    `-- ...
```

Every training camera must have one image at each configured anchor. Matching
is performed by filename stem. Anchor images must have the corresponding
multiple of the LR raster dimensions.

The repository includes two aligned GSASR examples per anchor under
`docs/pseudo/`. They illustrate the directory and naming convention only and
are not a complete training scene.

The paper uses the frozen HAT-L/SA1B model from GSASR. This repository consumes
the resulting images and does not redistribute third-party model weights.
