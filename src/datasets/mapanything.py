"""Dataloaders for the MapAnything dense n-view benchmark (ETH3D, ScanNet++, TAv2)."""

import sys

from typing import Dict
from pathlib import Path
from omegaconf import DictConfig
from collections.abc import Sequence
from hydra.core.global_hydra import GlobalHydra
from hydra import compose, initialize_config_dir


def _set_benchmark_resolution(
    cfg: DictConfig, resolution: int | str | Sequence[int]
) -> None:
    """Override the test resolution of every benchmark dataset in place."""
    if isinstance(resolution, int):
        value = resolution
    elif isinstance(resolution, str):
        value = f"${{dataset.resolution_options.{resolution}}}"
    elif isinstance(resolution, Sequence):
        if len(resolution) != 2:
            raise ValueError(f"Expected a 2-item resolution, got: {resolution}")
        width, height = resolution
        value = f"({int(width)}, {int(height)})"
    else:
        raise ValueError(f"Unsupported resolution: {resolution}")

    cfg.dataset.resolution_test_eth3d = value
    cfg.dataset.resolution_test_scannetpp = value
    cfg.dataset.resolution_test_tav2_wb = value


def mapanything_benchmark_loaders(
    data_root: str,
    metadata_root: str,
    batch_size: int,
    benchmark_config: str | None = None,
    resolution: int | str | Sequence[int] = 518,
    num_workers: int = 8,
    num_views: int = 2,
    model: str = "dust3r",
) -> Dict[str, object]:
    """Build the official MapAnything dense benchmark dataloaders.

    Args:
        data_root: Root directory of the benchmark datasets.
        metadata_root: Directory of the MapAnything dataset metadata.
        batch_size: Batch size of every dataloader.
        benchmark_config: MapAnything dataset config name. Defaults to
            "benchmark_518_eth3d_snpp_tav2".
        resolution: Test resolution, as an int, a (width, height) pair or the
            name of one of the config's resolution options.
        num_workers: Number of dataloader workers.
        num_views: Number of views per sample.
        model: Only controls the image normalization requested by the MapAnything
            config. Use "dust3r" for this repo's wrappers, and "vggt" when running
            the upstream MapAnything VGGT wrapper.

    Returns:
        Dict mapping each benchmark dataset name to its dataloader.
    """
    root = Path(__file__).resolve().parents[2]
    mapanything_root = root / "thirdp" / "MapAnything"
    sys.path.insert(0, str(mapanything_root))
    sys.path.insert(0, str(root))

    from thirdp.MapAnything.benchmarking.dense_n_view.benchmark import build_dataset

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    if benchmark_config is None:
        benchmark_config = "benchmark_518_eth3d_snpp_tav2"

    with initialize_config_dir(
        config_dir=str(mapanything_root / "configs"),
        version_base=None,
    ):
        cfg = compose(
            config_name="dense_n_view_benchmark",
            overrides=[
                f"dataset={benchmark_config}",
                f"dataset.num_views={num_views}",
                f"model={model}",
                f"machine.root_data_dir={data_root}",
                f"machine.mapanything_dataset_metadata_dir={metadata_root}",
            ],
        )
        _set_benchmark_resolution(cfg, resolution)

    return {
        dataset.split("(")[0].strip(): build_dataset(
            dataset.strip(),
            batch_size=batch_size,
            num_workers=num_workers,
        )
        for dataset in cfg.dataset.test_dataset.split("+")
        if "(" in dataset
    }
