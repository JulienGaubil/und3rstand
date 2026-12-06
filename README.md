<h1 align="center">Understanding Multi-View Transformers</h1>

<div align="center">
  <img src="./assets/teaser.webp" alt="Layer-wise reconstructions of a multi-view transformer" />
  <br><br>
  <strong>Official implementation of "Understanding Multi-View Transformers"</strong><br>
  NeurIPS 2026
  <br><br>
  <a href="https://www.jgaubil.com/">Julien Gaubil</a>* ·
  <a href="https://michal-stary.github.io/">Michal Starý</a>* ·
  <a href="https://lmartinez2001.github.io/">Louis Martinez</a> ·
  <a href="https://www.cvlibs.net/">Andreas Geiger</a> ·
  <a href="https://www.lix.polytechnique.fr/~maks/">Maks Ovsjanikov</a><sup>†</sup> ·
  <a href="https://ayushtewari.com/">Ayush Tewari</a><sup>†</sup> ·
  <a href="https://www.vincentsitzmann.com/">Vincent Sitzmann</a><sup>†</sup>
  <br>
  <sub>*Equal contribution · <sup>†</sup>Equal supervision</sub>
  <br><br>
  <a href="https://www.jgaubil.com/research/understanding-mvt"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
  <a href="https://www.arxiv.org/abs/2510.24907"><img src="https://img.shields.io/badge/arXiv-2510.24907-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/collections/jgaubil/und3rstand"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Models-yellow" alt="HuggingFace"></a>
</div>

---

## 📖 Overview

This repository provides tools for **probing and understanding the internal representations** of multi-view transformers like [DUSt3R](https://github.com/naver/dust3r), [VGGT](https://github.com/facebookresearch/vggt) and [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3). We train lightweight probes at different layers of pretrained multi-view transformers to decode 3D pointmaps, revealing how these models build geometric understanding across their depth.

**Key Features:**
- 🎯 **Probing** of multi-view transformers (DUSt3R, VGGT, DA3)
- 🔍 **Layer-wise 3D geometry extraction** to understand internal representations
- 🚀 **Pretrained probes** available on HuggingFace Hub for immediate use

---

## 📑 Table of Contents

- [Quick Start](#-quick-start)
- [Inference](#-inference)
- [Dataset Preparation](#-dataset-preparation)
- [Training Probes](#️-training-probes)
- [Evaluation](#-evaluation)
- [MVT Ablations](#️-mvt-ablations)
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
conda create -n und python=3.10
conda activate und

pip install -r requirements.txt
```

**3. Optional: Connect to Weights & Biases**

We use Weights & Biases for experiment logging. Set your username in the `wandb.entity` field of [configs/config.yaml](configs/config.yaml), or run with `wandb.mode=offline`.

All commands below are run from the repository root.


## 🔮 Inference

Load pretrained probes from the HuggingFace Hub and decode a pointmap at every probed layer:

```python
import torch
from PIL import Image
import torchvision.transforms as T
from src.probes.probes import PointmapProbes

# Load backbone and probes.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, probes = PointmapProbes.load_backbone_and_probe("jgaubil/und-dust3r")
model = model.to(device).eval()
probes = probes.to(device).eval()

# Prepare input images (B, 3, H, W), normalized to [-1, 1].
transform = T.Compose([
    T.Resize(512),
    T.CenterCrop((384, 512)),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
view1_images = transform(Image.open("assets/samples/example_view1.jpg").convert("RGB"))[None].to(device)
view2_images = transform(Image.open("assets/samples/example_view2.jpg").convert("RGB"))[None].to(device)

# Run inference.
with torch.no_grad():
    feat_list = model(view1_images, view2_images)
    outputs = probes(feat_list)

# outputs holds one (pred1, pred2) tuple per probed layer.
# Each pred is a dict with "pts3d" (B, H, W, 3) and "conf" (B, H, W).
for layer_id, (pred1, pred2) in zip(model.probed_layers.layer_ids, outputs):
    print(f"{layer_id}: pts3d={pred1['pts3d'].shape}, conf={pred1['conf'].shape}")
```

### Available Pretrained Probes

Probes trained on HM3D, as in the paper (all in the [und3rstand collection](https://huggingface.co/collections/jgaubil/und3rstand)):

| Backbone | Resolution | HuggingFace Repo |
|----------|------------|------------------|
| DUSt3R | 512 | [`jgaubil/und-dust3r`](https://huggingface.co/jgaubil/und-dust3r) |
| VGGT | 518 | [`jgaubil/und-vggt`](https://huggingface.co/jgaubil/und-vggt) |
| DA3-Giant | 504 | [`jgaubil/und-da3`](https://huggingface.co/jgaubil/und-da3) |

### Interactive Viewers

Explore layer-wise pointmap reconstructions and per-head attention maps with our interactive viewers. See the [viewer guide](viewer/README.md) for command-line usage and Python examples.


## 📦 Dataset Preparation

All datasets are expected under `data/`.

**HM3D.** Follow the [instructions](https://github.com/naver/dust3r/tree/main/datasets_preprocess/habitat) from DUSt3R's codebase to render the Habitat dataset with habitat-sim:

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

**BlendedMVS.** Follow DUSt3R's [BlendedMVS preprocessing](https://github.com/naver/dust3r/tree/main/datasets_preprocess), which produces `blendedmvs_pairs.npy`.

**GSO / DTC.** Objects are rendered with BlenderProc as described in the appendix of the paper.

**MapAnything benchmark.** Follow the [MapAnything benchmarking instructions](https://github.com/facebookresearch/map-anything) to download the dataset and its metadata.


## 🏋️ Training Probes

### Basic Training
Training is configured with Hydra, see config files under [configs/](https://vscode-remote+ssh-002dremote-002bsaturn.vscode-resource.vscode-cdn.net/home/jgaubil/projects/und3rstand/code/und3rstand_release/configs/). To train probes on HM3D with the DUSt3R checkpoint:

```bash
python -m main backbone=dust3r dataset.resolution=512
```

### Compatible Backbones

| Model | Resolution | Backbone option |
|-------|------------|-----------------|
| DUSt3R | 512 | `backbone=dust3r` (default) |
| VGGT | 518 | `backbone=vggt` |
| DA3-Giant | 504 | `backbone=da3` |

### Training Options

```bash
# Multi-GPU training (batch size per GPU).
python -m main system.num_gpus=4 batch_size=4

# Four-view probing with VGGT.
python -m main backbone=vggt dataset.resolution=518 dataset.num_views=4

# DUSt3R probes on BlendedMVS.
python -m main dataset=blendedmvs_pointmap
```



## 📏 Evaluation

Pointmap evaluation scripts take a probe checkpoint (a local directory or a HuggingFace repo). Run any script with `--help` for all options.

**Layer-wise pointmap errors and layer roles**:
```bash
python -m scripts.evaluate_pointmaps --checkpoint <ckpt> --save-path <output-path>
```

**Convergence on easy / difficult samples**:
```bash
python -m scripts.evaluate_pointmaps_subsets --checkpoint <ckpt> --save-path <output-path>
```

**Calibrated CKA** between MVT blocks:
```bash
python -m scripts.evaluate_cka --backbone dust3r --save-path <output-path>
```

**Zero-shot correspondences** from cross-view attention:
```bash
python -m scripts.evaluate_corresp --backbone dust3r --save-path <output-path>
```

**Other options:** `--dataset` (default `habitat`), `--resolution` (default `512`), `--batch-size` (default `8`), `--device` (default `cuda`).


## 🏗️ MVT Ablations

The MVTs of the ablations (encoder, cross-view attention, weight sharing, output head, MLP-free variants) are trained from scratch with [mvt](https://github.com/JulienGaubil/mvt), included as the [thirdp/mvt](thirdp/mvt) submodule. See its README for installation and training, e.g.:
```bash
cd thirdp/mvt
python train.py model.encoder_init=crocov2 model.cva_param=cross_attn model.view_weight_sharing=false
```

Trained MVTs are probed like pretrained models with the `mvt` backbone config, pointing `backbone.checkpoint` to the MVT run directory:
```bash
python -m main backbone=mvt backbone.checkpoint=thirdp/mvt/mvt_exps/<mvt_run> dataset.resolution=224
```


## 📝 Acknowledgements

This codebase builds upon [Probe3D](https://github.com/mbanani/probe3d), [DUSt3R](https://github.com/naver/dust3r), [VGGT](https://github.com/facebookresearch/vggt), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) and [MapAnything](https://github.com/facebookresearch/map-anything). We thank the authors for open-sourcing their great work.

VS was supported by the National Science Foundation under Grant No. 2211259, by the Singapore DSTA under DST00OECI20300823 (New Representations for Vision, 3D Self-Supervised Learning for Label-Efficient Vision), by the Intelligence Advanced Research Projects Activity (IARPA) via Department of Interior/ Interior Business Center (DOI/IBC) under 140D0423C0075, by the Amazon Science Hub, and by the MIT-Google Program for Computing Innovation. AT acknowledges the NVIDIA Academic Grant Program. MO was supported by the ERC Consolidator Grant 101087347 (VEGA), as well as gifts from Ansys Inc., and Adobe Research. This work was granted access to the HPC resources of IDRIS under the allocation 2025-AD011017075 made by GENCI.


## 📌 Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{gaubil2026mvt,
  title = {{Understanding Multi-View Transformers}},
  author = {Gaubil, Julien and Star{\'y}, Michal and Martinez, Louis and Geiger, Andreas and Ovsjanikov, Maks and Tewari, Ayush and Sitzmann, Vincent},
  year = {2026},
  booktitle = {NeurIPS},
}
```
