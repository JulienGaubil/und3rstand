"""Seeding, DDP setup and experiment directory helpers for the training scripts."""

from __future__ import annotations

import torch
import random
import numpy as np

from pathlib import Path
from torch.distributed import init_process_group


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for one run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rank_device(rank: int) -> torch.device:
    """Return this rank's torch device."""
    if torch.cuda.is_available():
        return torch.device("cuda", rank)
    return torch.device("cpu")


def ddp_setup(rank: int, world_size: int, rendezvous_file: Path) -> None:
    """Initialize distributed data parallel (DDP) training environment.

    Args:
        rank: Unique identifier of each process.
        world_size: Total number of processes.
        rendezvous_file: Shared file used by all ranks to initialize DDP.
    """
    init_process_group(
        backend="nccl",
        init_method=f"file://{rendezvous_file}",
        rank=rank,
        world_size=world_size,
    )
    torch.cuda.set_device(rank)


def sanitize_exp_name(exp_name: str) -> str:
    """Normalize experiment names so they are safe as one directory name."""
    return exp_name.replace(" ", "").replace("/", "_")


def resolve_experiment_path(output_root: str | Path, exp_name: str) -> Path:
    """Create and return a fresh experiment directory under output_root.

    Raises:
        FileExistsError: If the path exists and is a file or a non-empty directory.
    """
    exp_path = Path(output_root).expanduser().resolve() / exp_name
    if exp_path.exists():
        if not exp_path.is_dir():
            raise FileExistsError(
                f"Output path exists and is not a directory: {exp_path}"
            )
        if any(exp_path.iterdir()):
            raise FileExistsError(
                f"Output directory already exists and is non-empty: {exp_path}. "
                "Refusing to start to avoid mixing artifacts."
            )
    exp_path.mkdir(parents=True, exist_ok=True)
    return exp_path
