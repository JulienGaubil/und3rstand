"""Pointmap probes operating on intermediate backbone features."""

import os
import torch
import torch.nn as nn

from pathlib import Path
from loguru import logger
from jaxtyping import Float
from omegaconf import OmegaConf
from hydra.utils import instantiate
from huggingface_hub import hf_hub_download, PyTorchModelHubMixin
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Iterator

from src.probes.heads import MLPHead


def load_from_ckpt(
    ckpt_dir: str,
    device: str | torch.device = "cpu",
    backbone_overrides: Mapping[str, Any] | None = None,
) -> Tuple[nn.Module, nn.Module]:
    """Load a trained model and probes from an experiment directory.

    Args:
        ckpt_dir: Experiment directory with ``config.yaml`` and ``ckpt.pth``.
        device: Device to load the model onto.
        backbone_overrides: Values applied to the saved backbone config before
            instantiation.

    Returns:
        Tuple of (model, probes) where:
            - model: The backbone model wrapper.
            - probes: Module containing probe heads for each layer.
    """
    ckpt_dir = Path(ckpt_dir)
    if isinstance(device, str):
        device = torch.device(device)

    assert ckpt_dir.exists(), f"Checkpoint directory not found: {ckpt_dir}"
    cfg_path = ckpt_dir / "config.yaml"
    ckpt_path = ckpt_dir / "ckpt.pth"

    # Initialize model and probe.
    cfg = OmegaConf.load(cfg_path)
    if backbone_overrides:
        cfg.backbone = OmegaConf.merge(cfg.backbone, backbone_overrides)
    model = instantiate(cfg.backbone)
    probes = instantiate(
        cfg.probe,
        num_layers=len(model.probed_layers),
        feat_dims=model.probed_layers.feat_dims,
        patch_size=model.patch_size,
    )

    # Load the probe weights.
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    probe_ckpt = checkpoint["probes"]
    incompatible_keys_probe = probes.load_state_dict(probe_ckpt, strict=False)
    logger.info(f"Probe checkpoint loaded: {incompatible_keys_probe}")

    model.eval()
    probes.eval()
    model.to(device)
    probes.to(device)

    return model, probes


class PointmapPrediction(nn.Module):
    """Postprocessing module for pointmap and confidence predictions.

    Converts raw network outputs to 3D point coordinates, using an exponential
    parameterization of the distance to the camera, and to confidence scores.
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

        fmap = pred.permute(0, 2, 3, 1)  # B,H,W,C

        # Postprocess pointmaps.
        pts3d = fmap[:, :, :, 0:3]
        d = pts3d.norm(dim=-1, keepdim=True)
        pts3d = pts3d / d.clip(min=1e-8)
        pts3d = pts3d * torch.expm1(d)

        output = dict(pts3d=pts3d)
        if fmap.shape[-1] > 3:
            output["conf"] = 1 + fmap[:, :, :, 3].exp()

        return output


class PointmapHead(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="und3rstand",
    repo_url="https://github.com/JulienGaubil/und3rstand",
    tags=["pointmap", "3d-vision", "probing"],
):
    """Pointmap probing head.

    Predicts dense 3D pointmaps and optional confidence weights from backbone features.
    """

    def __init__(
        self,
        feat_dim: int | Sequence[int],
        hidden_dim: int = 768,
        patch_size: int = 16,
        has_conf: bool = True,
        num_layers: int = 5,
    ) -> None:
        """Initialize the pointmap head.

        Args:
            feat_dim: Input feature dimension from backbone.
            hidden_dim: Hidden layer dimension for MLP.
            patch_size: Backbone patch size for upsampling.
            has_conf: Whether to predict confidence weights (adds 1 output channel).
            num_layers: Number of linear layers of the MLP head.
        """
        super().__init__()

        # Store config for HuggingFace Hub serialization.
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.has_conf = has_conf

        # Set probe head.
        self.head = MLPHead(
            feat_dim,
            hidden_dim,
            3 + has_conf,
            patch_size=patch_size,
            num_layers=num_layers,
        )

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
        return self.predict(self.head([feats]))


class PointmapProbes(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="und3rstand",
    repo_url="https://github.com/JulienGaubil/und3rstand",
    tags=["pointmap", "3d-vision", "probing"],
):
    """Collection of pointmap probes for multiple layers.

    This class wraps multiple PointmapHead probes (one pair per layer) and provides
    HuggingFace Hub integration for easy sharing and loading.

    Structure: probes[layer_idx][probe_idx] where probe_idx is:
        - 0 for the reference view
        - 1 for all non-reference views
    """

    def __init__(
        self,
        num_layers: int,
        feat_dims: Sequence[int],
        hidden_dim: int = 768,
        patch_size: int = 16,
        has_conf: bool = True,
        num_layers_probe: int = 5,
    ) -> None:
        """Initialize the probe collection.

        Args:
            num_layers: Number of layers to probe.
            feat_dims: Sequence of feature dimensions for each layer.
            hidden_dim: Hidden layer dimension for MLPs.
            patch_size: Backbone patch size for upsampling.
            has_conf: Whether to predict confidence weights.
            num_layers_probe: Number of linear layers of each probe MLP.
        """
        super().__init__()

        # Explicitly set config for HuggingFace Hub (required when using Hydra instantiate).
        self._hub_mixin_config = {
            "num_layers": num_layers,
            "feat_dims": list(feat_dims),
            "hidden_dim": hidden_dim,
            "patch_size": patch_size,
            "has_conf": has_conf,
            "num_layers_probe": num_layers_probe,
        }

        # Keep 2 heads per layer: one for view 0, one shared by views 1..N-1.
        layers = []
        for i in range(num_layers):
            layer_probes = nn.ModuleList(
                [
                    PointmapHead(
                        feat_dim=feat_dims[i],
                        hidden_dim=hidden_dim,
                        patch_size=patch_size,
                        has_conf=has_conf,
                        num_layers=num_layers_probe,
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
        cls,
        repo_id_or_path: str,
        backbone_overrides: Mapping[str, Any] | None = None,
    ) -> Tuple[nn.Module, nn.Module]:
        """Load a backbone and its trained probes.

        Args:
            repo_id_or_path: HuggingFace repository ID (e.g.
                "jgaubil/und-dust3r"), or local experiment
                directory containing ``config.yaml`` and ``ckpt.pth``.
            backbone_overrides: Values applied to the backbone config before
                instantiation.

        Returns:
            Tuple of (backbone, probe).
        """
        if os.path.isdir(repo_id_or_path):
            return load_from_ckpt(
                repo_id_or_path,
                backbone_overrides=backbone_overrides,
            )

        # Load backbone.
        backbone_cfg_path = hf_hub_download(
            repo_id_or_path, filename="config_backbone.yaml"
        )
        backbone_cfg = OmegaConf.load(backbone_cfg_path)
        if backbone_overrides:
            backbone_cfg = OmegaConf.merge(backbone_cfg, backbone_overrides)
        backbone = instantiate(backbone_cfg)

        # Load probe.
        probe = PointmapProbes.from_pretrained(repo_id_or_path)

        return backbone, probe

    def forward(
        self,
        feat_list: List[
            Sequence[Float[torch.Tensor, "batch channel grid_height grid_width"]]
        ],
        layer_indices: Sequence[int] | None = None,
    ) -> List[List[Dict[str, torch.Tensor]]]:
        """Forward pass through all probes.

        Args:
            feat_list: List of per-view features from the backbone, one entry per layer.
            layer_indices: Original layer indices to evaluate. By default, all
                probe heads are evaluated.

        Returns:
            List of per-view predictions for each probed layer.
        """
        if layer_indices is None:
            layer_indices = range(len(self.layers))

        outputs = []
        for layer_idx in layer_indices:
            layer_probes = self.layers[layer_idx]
            layer_feats = feat_list[layer_idx]
            layer_preds = [layer_probes[0](layer_feats[0])]
            for view_idx in range(1, len(layer_feats)):
                layer_preds.append(layer_probes[1](layer_feats[view_idx]))
            outputs.append(layer_preds)
        
        return outputs
