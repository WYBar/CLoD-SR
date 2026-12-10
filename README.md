<div align="center">

<h1>CLoD-SR: Continuous Level-of-Detail via Residual Hierarchy Construction for Arbitrary-Scale 3DGS Super-Resolution</h1>

<h2>AAAI 2027</h2>

<p><strong>Yanbin Wang</strong><sup>1</sup> · <strong>Dachun Kai</strong><sup>2</sup> · <strong>Xiaoyan Sun</strong><sup>1</sup></p>
<p><sup>1</sup> University of Science and Technology of China, Hefei, China<br>
<sup>2</sup> Nanyang Technological University, Singapore</p>

</div>

## ✨ Overview

CLoD-SR organizes super-resolved details into a scale-aware Gaussian hierarchy.
Each Gaussian learns a continuous frequency level, and the requested output
scale queries these levels through a scale-conditioned opacity gate. A
normalized scheduler, pseudo-HR gradient routing, and level regularization build
the hierarchy in one continuous Gaussian optimization run.

At the highest pseudo-SR anchor, the x4 configuration derives the SH-gradient
routing boundary from the preceding anchor's gate probability. The x8
configuration uses a fixed threshold.

<p align="center"><img src="assets/teaser.png" width="900" alt="CLoD-SR residual detail hierarchy and scale-conditioned rendering overview"></p>

## ⚙️ Installation

The reference environment uses Python 3.10, PyTorch 2.2.0, CUDA 11.8, and a
24 GB NVIDIA GPU.

```bash
cd CLoD-SR

mkdir -p submodules
git clone -b dr_aa \
  https://github.com/graphdeco-inria/diff-gaussian-rasterization.git \
  submodules/diff-gaussian-rasterization
git clone \
  https://gitlab.inria.fr/bkerbl/simple-knn.git \
  submodules/simple-knn
git clone \
  https://github.com/rahul-goel/fused-ssim.git \
  submodules/fused-ssim

pip install -r requirements.txt
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
pip install submodules/fused-ssim
```

The CUDA extensions must be rebuilt after changing machines or CUDA/PyTorch
versions.

## 📂 Data

We follow the train/test splits of the original
[3DGS benchmark setup](https://github.com/graphdeco-inria/gaussian-splatting).
The paper uses four datasets:

| Dataset | 4x protocol: LR input | 8x protocol: LR input |
| --- | --- | --- |
| [Deep Blending and Tanks & Temples](https://github.com/graphdeco-inria/gaussian-splatting#datasets) | `images_4x/` | `images_8x/` |
| [NeRF Synthetic](https://github.com/bmild/nerf) | `train_4x/` | `train_8x/` |
| [Mip-NeRF 360](https://github.com/google-research/multinerf) | `images_8x/` | Not evaluated |

Before training, generate pseudo-SR images for each LR training view with the
pretrained **HAT-L/SA1B** variant of [GSASR](https://github.com/ChrisDud0257/GSASR).
The frozen SR model runs once, offline; it is not used during Gaussian
training or rendering. Store aligned outputs in `images_x2/` and `images_x4/`
for the 4x protocol, adding `images_x8/` for the 8x protocol. Each anchor
must match the LR view's filename stem and have exactly the anchor's multiple
of its raster dimensions. See [docs/DATA.md](docs/DATA.md) for scene layouts
and pseudo-image examples. GSASR weights and full datasets are not distributed
with this repository.

## 🚀 Training

The launchers accept a scene directory, its offline pseudo-SR directory, an
output directory, and an optional GPU ID (default `0`).

```bash
# 8x protocol
bash scripts/train_x8.sh \
  /path/to/scene \
  /path/to/pseudo/scene \
  output/scene_x8 \
  0

# 4x protocol
bash scripts/train_x4.sh \
  /path/to/scene \
  /path/to/pseudo/scene \
  output/scene_x4 \
  0
```

The launchers use `configs/clod_x8.yaml` and `configs/clod_x4.yaml`,
respectively. To change a setting, call `train.py` with a strict dotted
override:

```bash
python train.py \
  --config configs/clod_x4.yaml \
  --source /path/to/scene \
  --pseudo /path/to/pseudo/scene \
  --output output/scene \
  --set hierarchy.sampling_exponent=1
```

In this command:

| Line | Meaning |
| --- | --- |
| `python train.py` | Start the training entry point. |
| `--config configs/clod_x4.yaml` | Load the 4x configuration. |
| `--source /path/to/scene` | Read LR observations and camera data from this scene. |
| `--pseudo /path/to/pseudo/scene` | Read the offline pseudo-SR anchors. |
| `--output output/scene` | Write the checkpoint and logs here. |
| `--set hierarchy.sampling_exponent=1` | Override the anchor-sampling exponent for this run. |

## 🖼️ Rendering and evaluation

```bash
bash scripts/render_x8.sh \
  /path/to/scene \
  output/scene_x8 \
  0

bash scripts/render_x4.sh \
  /path/to/scene \
  output/scene_x4 \
  0 \
  1,2,3,4
```

In these commands:

| Line | Meaning |
| --- | --- |
| `bash scripts/render_x8.sh` / `bash scripts/render_x4.sh` | Render and evaluate the 8x or 4x model at iteration 30k on the test views. |
| `/path/to/scene` | Scene directory containing camera data and evaluation reference images. |
| `output/scene_x8` / `output/scene_x4` | Directory containing the corresponding trained checkpoint. |
| `0` | GPU ID; optional, with `0` as the default. |
| `1,2,3,4` | Comma-separated evaluation scales for the 4x example; optional. |

Predictions and metrics are written under each model's `metrics/` directory.
The x8 renderer evaluates `2,3.5,4,5.7,8` by default. The x4 default is
`1,2,3,4`; both scripts accept non-integer scales through their final argument.

## 🗂️ Repository layout

```text
CLoD-SR/
|-- train.py                 # training entry point
|-- render.py                # rendering and evaluation
|-- configs/                 # reproducible YAML configurations
|-- clod/                    # scheduler, routing, config, and training engine
|-- gaussian_renderer/       # scale-conditioned 3DGS renderer
|-- scene/                   # Gaussian model and dataset loaders
|-- utils/                   # shared 3DGS math, camera, and loss utilities
|-- scripts/                 # reproducible commands
|-- docs/                    # data preparation
|-- assets/                  # README figure
`-- submodules/              # CUDA rasterizer, KNN, and fused SSIM
```

## 🙏 Acknowledgements

This implementation is built on
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
and retains its differentiable CUDA rasterizer. We also use the upstream
`simple-knn` and `fused-ssim` extensions. Please follow the licenses and citation
requirements of the corresponding projects and SR priors.

## 📜 License

This code inherits the non-commercial research and evaluation terms of the
original 3DGS implementation. See [LICENSE.md](LICENSE.md).
