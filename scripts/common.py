"""Backbone loading and dataloader builders shared by the evaluation scripts."""

import sys
import torch
import argparse

from pathlib import Path
from typing import Any, Callable
from omegaconf import OmegaConf
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Subset

from src.datasets.blendedmvs import blendedmvs_builder
from src.datasets.dtc import dtc_builder
from src.datasets.gso import gso_builder
from src.datasets.habitat import habitat_builder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Backbone names mapped to their config in configs/backbone/.
BACKBONE_CONFIGS = {
    "dust3r": "dust3r.yaml",
    "vggt": "vggt.yaml",
    "da3": "da3.yaml",
    "mvt": "mvt.yaml",
}


def get_backbone(
    backbone_name: str,
    device: str | torch.device,
    checkpoint: str | None = None,
) -> tuple[torch.nn.Module, Any]:
    """Instantiate a backbone from its repository config.

    Args:
        backbone_name: Key of `BACKBONE_CONFIGS`.
        device: Device to move the backbone to.
        checkpoint: Optional override of the config checkpoint.

    Returns:
        The backbone in eval mode and its config.
    """
    if backbone_name not in BACKBONE_CONFIGS:
        valid = ", ".join(sorted(BACKBONE_CONFIGS))
        raise ValueError(
            f"Unknown backbone '{backbone_name}'. Expected one of: {valid}"
        )

    backbone_cfg = OmegaConf.load(
        PROJECT_ROOT / "configs/backbone" / BACKBONE_CONFIGS[backbone_name]
    )
    if checkpoint is not None:
        backbone_cfg.checkpoint = checkpoint
    if backbone_cfg.get("checkpoint") is None:
        raise ValueError(
            f"Backbone '{backbone_name}' requires a checkpoint. "
            "Pass --checkpoint or set checkpoint in the backbone config."
        )
    backbone = instantiate(backbone_cfg).eval().to(device)
    return backbone, backbone_cfg


def _local_dataloader(
    args: argparse.Namespace,
    name: str,
    builder: Callable[..., Any],
    data_root: str,
) -> dict[str, DataLoader]:
    """Build the test-split dataloader of one local dataset."""
    dataset_test = builder(
        ROOT=data_root,
        split="test",
        resolution=args.resolution,
        num_views=getattr(args, "num_views", 2),
    )
    return {
        name: DataLoader(
            dataset_test,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=getattr(args, "num_workers", 8),
        )
    }


def build_mapanything_dataloaders(args: argparse.Namespace) -> dict[str, DataLoader]:
    """Build the official MapAnything benchmark dataloaders (ETH3D, ScanNet++, TAv2).

    Args:
        args: Namespace with `batch_size` and `resolution`, and optionally
            `num_workers` and `num_views`.

    Returns:
        A dict mapping benchmark dataset names to dataloaders.
    """
    mapanything_root = PROJECT_ROOT / "thirdp" / "MapAnything"
    if str(mapanything_root) not in sys.path:
        sys.path.insert(0, str(mapanything_root))

    from src.datasets.mapanything import mapanything_benchmark_loaders

    return mapanything_benchmark_loaders(
        data_root="data/mapanything/benchmark",
        metadata_root="data/mapanything/metadata",
        batch_size=args.batch_size,
        num_workers=getattr(args, "num_workers", 8),
        resolution=args.resolution,
        num_views=getattr(args, "num_views", 2),
        model="dust3r",
    )


def build_habitat_dataloaders(args: argparse.Namespace) -> dict[str, DataLoader]:
    """Build the Habitat (HM3D) test dataloader, from `data/habitat`."""
    return _local_dataloader(args, "Habitat", habitat_builder, "data/habitat")


def build_blendedmvs_dataloaders(args: argparse.Namespace) -> dict[str, DataLoader]:
    """Build the BlendedMVS test dataloader, from `data/blendedMVS`."""
    return _local_dataloader(args, "BlendedMVS", blendedmvs_builder, "data/blendedMVS")


def build_dtc_dataloaders(args: argparse.Namespace) -> dict[str, DataLoader]:
    """Build the DTC test dataloader, from `data/dtc`."""
    return _local_dataloader(args, "DTC", dtc_builder, "data/dtc")


def build_gso_dataloaders(args: argparse.Namespace) -> dict[str, DataLoader]:
    """Build the GSO test dataloader, from `data/gso`."""
    return _local_dataloader(args, "GSO", gso_builder, "data/gso")


LOCAL_EVALUATION_DATASETS = {
    "habitat": build_habitat_dataloaders,
    "blendedmvs": build_blendedmvs_dataloaders,
    "dtc": build_dtc_dataloaders,
    "gso": build_gso_dataloaders,
}
# The MapAnything benchmark yields one dataloader per benchmark dataset.
EVALUATION_DATASETS = {
    **LOCAL_EVALUATION_DATASETS,
    "mapanything": build_mapanything_dataloaders,
}


def build_single_evaluation_dataloader(
    args: argparse.Namespace,
    evaluation_datasets: dict[str, Callable] = LOCAL_EVALUATION_DATASETS,
) -> DataLoader:
    """Build the local dataloader selected by `args.dataset`.

    Args:
        args: Parsed CLI arguments with `dataset`, `batch_size` and `resolution`,
            and optionally `num_views`, `num_workers` and
            `max_samples` (keep only the first samples, in dataset order).
        evaluation_datasets: Registry of dataset keys to dataloader builders.

    Returns:
        The dataloader of the selected dataset.
    """
    dataset_name = getattr(args, "dataset", None)
    if dataset_name not in evaluation_datasets:
        available = ", ".join(evaluation_datasets)
        raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
    data_loaders = evaluation_datasets[dataset_name](args)
    data_loader = next(iter(data_loaders.values()))
    max_samples = getattr(args, "max_samples", None)
    if max_samples is None:
        return data_loader
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}")
    dataset = Subset(
        data_loader.dataset, range(min(max_samples, len(data_loader.dataset)))
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=getattr(args, "num_workers", 8),
    )
