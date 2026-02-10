"""Probe heads for pointmap prediction from intermediate features."""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from jaxtyping import Float
from omegaconf import OmegaConf
from hydra.utils import instantiate
from typing import Dict, List, Sequence, Tuple, Iterator
from huggingface_hub import hf_hub_download, PyTorchModelHubMixin

from src.utils.eval import load_from_ckpt


class PointmapPrediction(nn.Module):
    """Postprocessing module for pointmap and confidence predictions.

    Converts raw network outputs to 3D point coordinates using exponential
    depth parameterization and confidence scores.
    """

    def __init__(self) -> None:
        """Initialize the postprocessing module."""
        super().__init__()

    def forward(
        self,
        pred: Float[torch.Tensor, "batch channel height width"],
    ) -> Dict[str, torch.Tensor]:
        """Postprocess raw predictions to pointmaps and confidence weights.

        Args:
            pred: Raw predictions of shape (B, 4, H, W) where channels are (x, y, z, conf).

        Returns:
            Dictionary with keys:
                - "pts3d": 3D points of shape (B, H, W, 3).
                - "conf": Confidence weights of shape (B, H, W).
        """

        fmap = pred.permute(0, 2, 3, 1)  # B,H,W,3

        # Postprocess pointmaps.
        pts3d = fmap[:, :, :, 0:3]
        d = pts3d.norm(dim=-1, keepdim=True)
        pts3d = pts3d / d.clip(min=1e-8)
        pts3d = pts3d * torch.expm1(d)

        # Postprocess confidence.
        conf = 1 + fmap[:, :, :, 3].exp()

        return dict(pts3d=pts3d, conf=conf)


class PixelMLP(nn.Module):
    """MLP for dense pixel prediction from patch tokens."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        patch_size: int = 16,
        num_layers: int = 5,
    ) -> None:
        """Initialize the MLP probe.

        Args:
            input_dim: Input feature dimension from backbone.
            hidden_dim: Hidden layer dimension.
            output_dim: Output dimension (before pixel shuffle).
            patch_size: Backbone patch size, used for pixel shuffle upsampling.
            num_layers: Number of layers in the MLP.
        """
        super().__init__()
        self.patch_size = patch_size

        if num_layers == 1:
            proj = [nn.Linear(input_dim, output_dim)]
        else:
            proj = [nn.Linear(input_dim, hidden_dim), nn.ReLU()]
            for _ in range(num_layers - 2):
                proj.append(nn.Linear(hidden_dim, hidden_dim))
                proj.append(nn.ReLU())
            proj.append(nn.Linear(hidden_dim, output_dim))

        self.proj = nn.Sequential(*proj)
        self.norm = nn.LayerNorm(input_dim)

    def forward(
        self,
        input_tokens: Float[torch.Tensor, "batch channel grid_height grid_width"],
    ) -> Float[torch.Tensor, "batch channel height width"]:
        """Forward pass through MLP with pixel shuffle upsampling.

        Args:
            input_tokens: Patch-level features of shape (B, C, H_grid, W_grid).

        Returns:
            Pixel-level predictions of shape (B, C_out, H, W).
        """
        input_tokens = input_tokens.permute(0, 2, 3, 1)
        feats = self.norm(input_tokens)
        feats = self.proj(feats)
        feats = feats.permute(0, 3, 1, 2)
        feats = F.pixel_shuffle(feats, self.patch_size)  # (B, C, H, W)

        return feats


class PointmapHead(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="und3rstand",
    repo_url="https://github.com/jgaubil/und3rstand",
    tags=["pointmap", "3d-vision", "probing"],
):
    """Pointmap probing head.

    Predicts dense 3D pointmaps and optional confidence weights from backbone features.
    """

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int = 768,
        patch_size: int = 16,
        has_conf: bool = True,
    ) -> None:
        """Initialize the pointmap head.

        Args:
            feat_dim: Input feature dimension from backbone.
            hidden_dim: Hidden layer dimension for MLP.
            patch_size: Backbone patch size for upsampling.
            has_conf: Whether to predict confidence weights (adds 1 output channel).
        """
        super().__init__()

        # Store config for HuggingFace Hub serialization.
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.has_conf = has_conf

        # Set probe head.
        output_dim = (3 + has_conf) * (patch_size**2)
        self.head = PixelMLP(feat_dim, hidden_dim, output_dim, patch_size)

        # Set output prediction postprocessor.
        self.predict = PointmapPrediction()

    def forward(
        self,
        feats: Float[torch.Tensor, "batch channel grid_height grid_width"],
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through head and postprocessing.

        Args:
            feats: Backbone features of shape (B, C, H_grid, W_grid).

        Returns:
            Dictionary with "pts3d" (B, H, W, 3) and "conf" (B, H, W) tensors.
        """
        feats = self.head(feats)
        return self.predict(feats)


class PointmapProbes(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="und3rstand",
    repo_url="https://github.com/jgaubil/und3rstand",
    tags=["pointmap", "3d-vision", "probing"],
):
    """Collection of pointmap probes for multiple layers.

    This class wraps multiple PointmapHead probes (one pair per layer) and provides
    HuggingFace Hub integration for easy sharing and loading.

    Structure: probes[layer_idx][view_idx] where view_idx is 0 or 1.
    """

    def __init__(
        self,
        num_layers: int,
        feat_dims: Sequence[int],
        hidden_dim: int = 768,
        patch_size: int = 16,
        has_conf: bool = True,
    ) -> None:
        """Initialize the probe collection.

        Args:
            num_layers: Number of layers to probe.
            feat_dims: Sequence of feature dimensions for each layer.
            hidden_dim: Hidden layer dimension for MLPs.
            patch_size: Backbone patch size for upsampling.
            has_conf: Whether to predict confidence weights.
        """
        super().__init__()

        # Explicitly set config for HuggingFace Hub (required when using Hydra instantiate).
        self._hub_mixin_config = {
            "num_layers": num_layers,
            "feat_dims": list(feat_dims),
            "hidden_dim": hidden_dim,
            "patch_size": patch_size,
            "has_conf": has_conf,
        }

        # Create probes for each layer (2 probes per layer for view1 and view2).
        layers = []
        for i in range(num_layers):
            layer_probes = nn.ModuleList(
                [
                    PointmapHead(
                        feat_dim=feat_dims[i],
                        hidden_dim=hidden_dim,
                        patch_size=patch_size,
                        has_conf=has_conf,
                    )
                    for _ in range(2)
                ]
            )
            layers.append(layer_probes)
        self.layers = nn.ModuleList(layers)

    def __len__(self) -> int:
        """Return number of layers."""
        return len(self.layers)

    def __getitem__(self, idx: int) -> nn.ModuleList:
        """Get probes for a specific layer."""
        return self.layers[idx]

    def __iter__(self) -> Iterator[nn.ModuleList]:
        """Iterate over layer probes."""
        return iter(self.layers)

    @classmethod
    def load_backbone_and_probe(
        cls, repo_id_or_path: str
    ) -> Tuple[nn.Module, nn.Module]:
        """Load the backbone and probe from a HuggingFace repository.

        Args:
            repo_id_or_path: HuggingFace repository ID or local path.

        Returns:
            Tuple of (backbone, probe).
        """
        if os.path.isdir(repo_id_or_path):
            return load_from_ckpt(repo_id_or_path)

        backbone_cfg_path = hf_hub_download(
            repo_id_or_path, filename="config_backbone.yaml"
        )
        backbone_cfg = OmegaConf.load(backbone_cfg_path)
        backbone = instantiate(backbone_cfg)

        probe = PointmapProbes.from_pretrained(repo_id_or_path)

        return backbone, probe

    def forward(
        self,
        feat_list: List[
            Tuple[
                Float[torch.Tensor, "batch channel grid_height grid_width"],
                Float[torch.Tensor, "batch channel grid_height grid_width"],
            ]
        ],
    ) -> List[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]]:
        """Forward pass through all probes.

        Args:
            feat_list: List of (view1_features, view2_features) tuples from the backbone,
                one tuple per layer being probed.

        Returns:
            List of (pred1, pred2) tuples, where each pred is a dict with
            "pts3d" (B, H, W, 3) and "conf" (B, H, W) tensors.
        """
        outputs = []
        for layer_probes, layer_feats in zip(self.layers, feat_list):
            pred1 = layer_probes[0](layer_feats[0])
            pred2 = layer_probes[1](layer_feats[1])
            outputs.append((pred1, pred2))
        return outputs


if __name__ == "__main__":
    patch_size = 16
    img_shape = 224
    feat_dim = 1024
    hidden_dim = 768
    has_conf = True

    feats = torch.randn(8, feat_dim, img_shape // patch_size, img_shape // patch_size)
    head = PointmapHead(
        feat_dim=feat_dim,
        hidden_dim=hidden_dim,
        patch_size=patch_size,
        has_conf=has_conf,
    )
    out_dict = head(feats)

    for k, v in out_dict.items():
        print(k, v.shape)
