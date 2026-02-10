"""Evaluation utilities for loading and running trained models."""

import torch
import torch.nn as nn

from typing import Tuple
from pathlib import Path
from omegaconf import OmegaConf
from hydra.utils import instantiate


def load_from_ckpt(
    ckpt_dir: str,
    device: str | torch.device = "cpu",
) -> Tuple[nn.Module, nn.Module]:
    """Load a trained model and probes from a checkpoint file.

    Args:
        ckpt_dir: Path to the checkpoint directory.
        device: Device to load the model onto.

    Returns:
        Tuple of (model, probes) where:
            - model: The backbone model (MASt3R/DUSt3R).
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
    model = instantiate(cfg.backbone)
    probes = instantiate(
        cfg.probe,
        num_layers=len(model.probed_layers),
        feat_dims=model.probed_layers.feat_dims,
        patch_size=model.patch_size,
    )

    # Load checkpoint weights.
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    probe_ckpt = checkpoint["probes"]

    if "model" in checkpoint:
        backbone_ckpt = checkpoint["model"]
        incompatible_keys_model = model.load_state_dict(backbone_ckpt, strict=False)
        print(incompatible_keys_model)
    incompatible_keys_probe = probes.load_state_dict(probe_ckpt, strict=False)
    print(incompatible_keys_probe)

    model.eval()
    probes.eval()
    model.to(device)
    probes.to(device)

    return model, probes
