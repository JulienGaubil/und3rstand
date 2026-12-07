"""Digital Twin Catalog (DTC) multi-view pointmap dataset."""

from __future__ import annotations

import json
import numpy as np

from pathlib import Path
from typing import Any, Literal

from src.datasets.object_multiview import ObjectMultiviewPointmapDataset

DTC_SPLIT_TYPES = Literal["train", "val", "test"]


def dtc_builder(split: DTC_SPLIT_TYPES, **kwargs: Any) -> "DTC":
    """Build a DTC pointmap dataset for a training/validation/test split.

    Args:
        split: Dataset split to load ("train", "val", or "test").
        **kwargs: Additional arguments passed to DTC (e.g., ROOT, resolution).

    Returns:
        DTC dataset instance. Training samples enumerate all view combinations of
        each sequence.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split: {split}")
    kwargs["augment_combinations"] = split == "train"
    return DTC(split=split, **kwargs)


class DTC(ObjectMultiviewPointmapDataset):
    """DTC object sequences in the same per-view format as HabitatPointmap.

    Splits are category-disjoint: categories are distributed over 5 folds, fold
    ``fold_idx`` is the test set, and the remaining categories are split 90/10
    into train and val.
    """

    dataset_name = "DTC"

    def __init__(
        self,
        *,
        ROOT: str | Path,
        split: DTC_SPLIT_TYPES = "train",
        resolution: int | tuple[int, int] = 512,
        num_views: int = 2,
        augment_combinations: bool = False,
        fold_idx: int = 0,
        seed: int | None = 777,
        aug_crop: int = 0,
    ) -> None:
        """Initialize the dataset.

        Args:
            ROOT: Root directory of the preprocessed DTC renders.
            split: Dataset split ("train", "val", or "test").
            resolution: Target image resolution.
            num_views: Number of views per sample.
            augment_combinations: Whether to enumerate all view combinations of each
                sequence instead of sampling views around the first frame.
            fold_idx: Index of the test fold, in [0, 5).
            seed: Seed for the category split and the dataset RNG.
            aug_crop: DUSt3R crop augmentation size.
        """
        root = Path(ROOT)
        if not 0 <= fold_idx < 5:
            raise ValueError(f"fold_idx must be in [0, 5), got {fold_idx}")

        data_dict, categories = self._parse_dataset(root)
        split_rng = np.random.default_rng(seed)
        object_ids = self._select_objects(
            data_dict,
            categories,
            split,
            fold_idx,
            split_rng,
        )
        sequences = [
            (object_id, sequence_id, data_dict[object_id][sequence_id])
            for object_id in object_ids
            for sequence_id in sorted(data_dict[object_id])
        ]
        self.objects = {
            object_id: object_idx
            for object_idx, object_id in enumerate(sorted(object_ids))
        }
        self.categories = {
            category: [object_id for object_id in objects if object_id in self.objects]
            for category, objects in categories.items()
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
    def _parse_dataset(
        root: Path,
    ) -> tuple[dict[str, dict[str, list[str]]], dict[str, list[str]]]:
        """Map valid objects to their sequences, and categories to their objects."""
        with (root / "invalid_meshes.json").open() as handle:
            invalid_meshes = set(json.load(handle))
        with (root / "categories.json").open() as handle:
            categories = {
                category: sorted(
                    object_id
                    for object_id in object_ids
                    if object_id not in invalid_meshes
                )
                for category, object_ids in json.load(handle).items()
            }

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
        return data_dict, categories

    @staticmethod
    def _select_objects(
        data_dict: dict[str, dict[str, list[str]]],
        categories: dict[str, list[str]],
        split: DTC_SPLIT_TYPES,
        fold_idx: int,
        rng: np.random.Generator,
    ) -> list[str]:
        """Return the sorted object ids of a split."""
        category_names = sorted(
            (
                category
                for category, object_ids in categories.items()
                if any(object_id in data_dict for object_id in object_ids)
            ),
            key=lambda category: (-len(categories[category]), category),
        )
        folds: list[list[str]] = [[] for _ in range(5)]
        sampled_categories: dict[str, list[str]] = {}
        for chunk_idx, start in enumerate(range(0, len(category_names), 5)):
            chunk = category_names[start : start + 5]
            fold_order = list(range(5))
            rotation = chunk_idx % 5
            fold_order = fold_order[rotation:] + fold_order[:rotation]
            for category, target_fold in zip(chunk, fold_order):
                folds[target_fold].append(category)
                object_ids = [
                    object_id
                    for object_id in categories[category]
                    if object_id in data_dict
                ]
                # The shuffle only advances the RNG so that splits stay reproducible.
                rng.shuffle(object_ids)
                sampled_categories[category] = object_ids

        trainval_categories = [
            category
            for current_fold, fold in enumerate(folds)
            if current_fold != fold_idx
            for category in fold
        ]
        rng.shuffle(trainval_categories)
        train_end = int(0.9 * len(trainval_categories))
        split_categories = {
            "train": trainval_categories[:train_end],
            "val": trainval_categories[train_end:],
            "test": folds[fold_idx],
        }
        return sorted(
            {
                object_id
                for category in split_categories[split]
                for object_id in sampled_categories[category]
            }
        )
