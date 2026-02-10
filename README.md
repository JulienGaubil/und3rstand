<h1 align="center">Understanding Multi-View Transformers</h1>

<div align="center">
  <img src="./assets/overview_figure.png" alt="und3rstand" />
  <br><br>
  <strong>Official implementation of "Understanding Multi-View Transformers"</strong><br>
  ICCV 2025 E2E3D Workshop
  <br><br>
  <a href="https://michal-stary.github.io/">Michal Starý</a>* · 
  <a href="https://www.jgaubil.com/">Julien Gaubil</a>* · 
  <a href="https://ayushtewari.com/">Ayush Tewari</a> · 
  <a href="https://www.vincentsitzmann.com/">Vincent Sitzmann</a>
  <br>
  <sub>*Equal contribution</sub>
  <br><br>
  <a href="https://www.arxiv.org/abs/2510.24907"><img src="https://img.shields.io/badge/arXiv-2510.24907-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/jgaubil/und3rstand-dust3r-224-linear"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Models-yellow" alt="HuggingFace"></a>
</div>

---

## 📖 Overview

This repository provides tools for **probing and understanding the internal representations** of multi-view transformers like [DUSt3R](https://github.com/naver/dust3r) and [MASt3R](https://github.com/naver/mast3r). We train lightweight probes at different layers of pretrained multi-view transformers to decode 3D pointmaps, revealing how these models build geometric understanding across their depth.

**Key Features:**
- 🎯 **Probing** of multi-view transformers (DUSt3R, MASt3R)
- 🔍 **Layer-wise 3D geometry extraction** to understand internal representations
- 🚀 **Pretrained probes** available on HuggingFace Hub for immediate use

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Quick Start](#-quick-start)
- [Inference](#-inference)
- [Dataset Preparation](#-dataset-preparation)
- [Training](#️-training)
- [Acknowledgements](#-acknowledgements)
- [Citation](#-citation)

---

## 🚀 Quick Start

**1. Clone the repository and submodules**
```bash
git clone --recursive https://github.com/JulienGaubil/und3rstand.git
cd und3rstand
```

**2. Build a conda environment and install dependencies**
```bash
# Create env
conda create -n und python=3.10
conda activate und

# Install dependencies
pip install -r requirements.txt
pip install -r thirdp/mast3r/dust3r/requirements.txt
pip install -r thirdp/mast3r/requirements.txt
```


**3. Optional: Connect to Weights & Biases**

We use Weights & Biases for experiment logging. If you have an account, indicate your username in the `wandb.entity` field of the config. Otherwise, run the code with `wandb.mode=offline`.


## 🔮 Inference

### Basic Inference

Load pretrained probes from HuggingFace Hub and run inference on a pair of images:

```python
import torch
from PIL import Image
import torchvision.transforms as T
from src.models.probes import PointmapProbes

# Load backbone and probes.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, probes = PointmapProbes.load_backbone_and_probe("jgaubil/und3rstand-dust3r-224-linear")
model.eval()
probes.eval()
model.to(device)
probes.to(device)

# Prepare input images (B, 3, H, W), normalized to [-1, 1].
view1_path = "assets/samples/example_view1.jpg"  # replace with your image path
view2_path = "assets/samples/example_view2.jpg"  # replace with your image path

transform = T.Compose([
    T.Resize(224),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
view1_images = transform(Image.open(view1_path).convert("RGB")).unsqueeze(0).to(device)
view2_images = transform(Image.open(view2_path).convert("RGB")).unsqueeze(0).to(device)

# Run inference.
with torch.no_grad():
    feat_list = model(view1_images, view2_images)
    outputs = probes(feat_list)

# outputs is a list of (pred1, pred2) tuples, one per probed layer
# Each pred is a dict with "pts3d" (B, H, W, 3) and "conf" (B, H, W)
for layer_id, (pred1, pred2) in zip(model.probed_layers.layer_ids, outputs):
    print(f"{layer_id}: pts3d={pred1['pts3d'].shape}, conf={pred1['conf'].shape}")
```

### Available Pretrained Probes

| Backbone | Resolution | HuggingFace Repo |
|----------|------------|------------------|
| DUSt3R | 224 | [`jgaubil/und3rstand-dust3r-224-linear`](https://huggingface.co/jgaubil/und3rstand-dust3r-224-linear) |
| DUSt3R | 512 | [`jgaubil/und3rstand-dust3r-512-dpt`](https://huggingface.co/jgaubil/und3rstand-dust3r-512-dpt) |


## 📦 Dataset Preparation

Follow the [instructions](https://github.com/naver/dust3r/tree/main/datasets_preprocess/habitat) from DUSt3R's codebase to render the Habitat dataset using habitat-sim. Place it in `data/habitat/` with the following structure:

```
data/habitat/
├── hm3d/
│   ├── train/
│   │   └── <scene_id>/
│   │       └── <scene_name>.basis/
│   │           ├── <key>.jpeg
│   │           ├── <key>_depth.exr
│   │           ├── <key>_camera_params.json
│   │           └── ...
│   └── val/
│       └── ...
├── Habitat_100000_scenes_train.txt
├── Habitat_1000_scenes_val.txt
└── ...
```

## 🏋️ Training

### Basic Training

To reproduce the paper's results using the DUSt3R checkpoint at 224 resolution:

```bash
python -m main
```

### Higher Resolution (512)

For the DUSt3R 512 resolution checkpoint, we recommend distributed training:

```bash
# Single GPU
python -m main dataset.resolution=512 backbone.checkpoint=naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt

# Multi-GPU (recommended)
python -m main system.num_gpus=4 batch_size=4 \
  dataset.resolution=512 \
  backbone.checkpoint=naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt
```

### Compatible backbones

| Model | Resolution | Checkpoint |
|-------|------------|------------|
| DUSt3R | 224 | [`naver/DUSt3R_ViTLarge_BaseDecoder_224_linear`](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_224_linear) |
| DUSt3R | 512 | [`naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt`](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt) |
| MASt3R | 512 | [`naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric) |

### Evaluation

To reproduce the paper plots:

```bash
python -m paper_plots --checkpoint <path-to-ckpt-dir> --resolution <res>
```

### Training Outputs

<details>
<summary><strong>Output Files and Locations</strong></summary>

| Output | Path |
|--------|------|
| Training logs | `pointmap_exps/<experiment_name>/training.log` |
| Checkpoints | `pointmap_exps/<experiment_name>/ckpt.pth` |
| Results summary | `pointmap_results_HabitatPointmap.log` |

</details>


## 📝 Acknowledgements

This codebase builds upon [Probe3D](https://github.com/mbanani/probe3d) and [DUSt3R](https://github.com/naver/dust3r). We thank the authors for open-sourcing their great work.

This work was supported by the National Science Foundation under Grant No. 2211259, by
the Singapore DSTA under DST00OECI20300823 (New
Representations for Vision, 3D Self-Supervised Learning for Label-Efficient Vision), by the Intelligence Advanced Research Projects Activity (IARPA) via Department of Interior/ Interior Business Center (DOI/IBC) under
140D0423C0075, by the Amazon Science Hub, and by the
MIT-Google Program for Computing Innovation.


## 📌 Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{stary2025understanding,
  title={{Understanding Multi-View Transformers}},
  author={Star{\'y}, Michal and Gaubil, Julien and Tewari, Ayush and Sitzmann, Vincent},
  booktitle={ICCV 2025 E2E3D Workshop},
  year={2025}
}
```
