"""Google Scanned Objects (GSO) multi-view pointmap dataset."""

from __future__ import annotations

import json
import numpy as np

from pathlib import Path
from typing import Any, Literal

from src.datasets.object_multiview import ObjectMultiviewPointmapDataset

GSO_SPLIT_TYPES = Literal["train", "val", "test"]


def gso_builder(split: GSO_SPLIT_TYPES, **kwargs: Any) -> "GSO":
    """Build a GSO pointmap dataset for a training/validation/test split.

    Args:
        split: Dataset split to load ("train", "val", or "test").
        **kwargs: Additional arguments passed to GSO (e.g., ROOT, resolution).

    Returns:
        GSO dataset instance. Training samples enumerate all view combinations of
        each sequence.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split: {split}")
    kwargs["augment_combinations"] = split == "train"
    return GSO(split=split, **kwargs)


class GSO(ObjectMultiviewPointmapDataset):
    """GSO object sequences in the same per-view format as HabitatPointmap.

    Objects are shuffled and split in 5 folds: fold ``fold_idx`` is the test set,
    and the remaining objects are split 90/10 into train and val.
    """

    dataset_name = "GSO"

    def __init__(
        self,
        *,
        ROOT: str | Path,
        split: GSO_SPLIT_TYPES = "train",
        resolution: int | tuple[int, int] = 512,
        num_views: int = 2,
        augment_combinations: bool = False,
        fold_idx: int = 0,
        seed: int | None = 777,
        dataset_size: Literal["tiny", "small", "full"] = "full",
        aug_crop: int = 0,
    ) -> None:
        """Initialize the dataset.

        Args:
            ROOT: Root directory of the preprocessed GSO renders.
            split: Dataset split ("train", "val", or "test").
            resolution: Target image resolution.
            num_views: Number of views per sample.
            augment_combinations: Whether to enumerate all view combinations of each
                sequence instead of sampling views around the first frame.
            fold_idx: Index of the test fold, in [0, 5).
            seed: Seed for the object split and the dataset RNG.
            dataset_size: Subsampling of the train and val sequences (stride 10, 5
                or 1).
            aug_crop: DUSt3R crop augmentation size.
        """
        root = Path(ROOT)
        if not 0 <= fold_idx < 5:
            raise ValueError(f"fold_idx must be in [0, 5), got {fold_idx}")
        if dataset_size not in {"tiny", "small", "full"}:
            raise ValueError(f"Unknown dataset_size: {dataset_size}")

        data_dict = self._parse_dataset(root)
        split_rng = np.random.default_rng(seed)
        object_ids = self._select_objects(data_dict, split, fold_idx, split_rng)
        sequences = self._build_sequences(data_dict, object_ids, dataset_size, split)
        self.objects = {
            object_id: object_idx
            for object_idx, object_id in enumerate(sorted(object_ids))
        }

        super().__init__(
            ROOT=root,
            split=split,
            resolution=resolution,
            sequences=sequences,
            num_views=num_views,
            augment_combinations=augment_combinations,
            aug_crop=aug_crop,
            seed=seed,
        )

    @staticmethod
    def _parse_dataset(root: Path) -> dict[str, dict[str, list[str]]]:
        """Map each valid object to its sequences and their sorted frame ids."""
        invalid_path = root / "invalid_meshes.json"
        if invalid_path.exists():
            with invalid_path.open() as handle:
                invalid_meshes = set(json.load(handle))
        else:
            invalid_meshes = set()

        data_dict: dict[str, dict[str, list[str]]] = {}
        for sequence_path in sorted(root.glob("*/multiview_*")):
            object_id = sequence_path.parent.name
            if object_id in invalid_meshes:
                continue
            frame_ids = sorted(
                path.stem for path in (sequence_path / "images").glob("*.jpg")
            )
            if frame_ids:
                data_dict.setdefault(object_id, {})[sequence_path.name] = frame_ids
        return data_dict

    @staticmethod
    def _select_objects(
        data_dict: dict[str, dict[str, list[str]]],
        split: GSO_SPLIT_TYPES,
        fold_idx: int,
        rng: np.random.Generator,
    ) -> list[str]:
        """Return the object ids of a split."""
        all_object_ids = sorted(data_dict)
        rng.shuffle(all_object_ids)
        folds = [fold.tolist() for fold in np.array_split(all_object_ids, 5)]
        trainval_objects = [
            object_id
            for current_fold, fold in enumerate(folds)
            if current_fold != fold_idx
            for object_id in fold
        ]
        train_end = int(0.9 * len(trainval_objects))
        split_objects = {
            "train": trainval_objects[:train_end],
            "val": trainval_objects[train_end:],
            "test": folds[fold_idx],
        }
        return split_objects[split]

    @staticmethod
    def _build_sequences(
        data_dict: dict[str, dict[str, list[str]]],
        object_ids: list[str],
        dataset_size: Literal["tiny", "small", "full"],
        split: GSO_SPLIT_TYPES,
    ) -> list[tuple[str, str, list[str]]]:
        """List the sequences of the selected objects, subsampled outside test."""
        stride = 1
        if split != "test":
            stride = {"tiny": 10, "small": 5, "full": 1}[dataset_size]
        sequences = [
            (object_id, sequence_id, frame_ids)
            for object_id in object_ids
            for sequence_id, frame_ids in sorted(data_dict[object_id].items())
        ]
        return sequences[::stride]
