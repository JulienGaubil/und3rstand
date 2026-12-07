"""Shared loader for preprocessed object-centric multi-view sequences."""

from __future__ import annotations

import sys
import numpy as np

from PIL import Image
from pathlib import Path
from typing import Any, Sequence
from itertools import combinations

sys.path.insert(0, "thirdp/mast3r")
sys.path.insert(0, "thirdp/mast3r/dust3r")

from thirdp.mast3r.dust3r.dust3r.datasets.base.base_stereo_view_dataset import (
    BaseStereoViewDataset,
)


class ObjectMultiviewPointmapDataset(BaseStereoViewDataset):
    """Habitat-style pointmap dataset backed by object render sequences.

    Subclasses provide ``sequences`` as ``(object_id, sequence_id, frame_ids)``
    tuples. The inherited ``__getitem__`` converts each depth map to an
    absolute 3D pointmap after the views have been loaded and resized.
    """

    dataset_name = "ObjectMultiview"

    def __init__(
        self,
        *,
        ROOT: str | Path,
        split: str | None,
        resolution: int | tuple[int, int],
        sequences: Sequence[tuple[str, str, Sequence[str]]],
        num_views: int = 2,
        augment_combinations: bool = True,
        aug_crop: int = 0,
        seed: int | None = None,
    ) -> None:
        """Initialize the dataset.

        Args:
            ROOT: Root directory of the preprocessed renders.
            split: Dataset split name, used by the DUSt3R base dataset.
            resolution: Target image resolution.
            sequences: ``(object_id, sequence_id, frame_ids)`` tuples.
            num_views: Number of views per sample.
            augment_combinations: Whether to enumerate all view combinations of each
                sequence. Otherwise one sample per sequence pairs its first frame
                with randomly sampled frames.
            aug_crop: DUSt3R crop augmentation size.
            seed: Seed of the DUSt3R base dataset RNG.
        """
        if num_views < 2:
            raise ValueError(f"Expected num_views >= 2, got {num_views}")

        self.ROOT = str(ROOT)
        self.data_root = Path(ROOT)
        self.sequences = [
            (object_id, sequence_id, tuple(frame_ids))
            for object_id, sequence_id, frame_ids in sequences
        ]
        if not self.sequences:
            raise ValueError(
                f"{self.dataset_name} split={split!r} contains no multi-view sequences"
            )
        shortest_sequence = min(len(frame_ids) for _, _, frame_ids in self.sequences)
        if num_views > shortest_sequence:
            raise ValueError(
                f"Requested {num_views} views, but the shortest sequence contains "
                f"only {shortest_sequence}"
            )

        # BaseStereoViewDataset uses ``scenes`` for __len__.
        self.scenes = (
            [
                (object_id, sequence_id, frame_ids, view_indices)
                for object_id, sequence_id, frame_ids in self.sequences
                for view_indices in combinations(range(len(frame_ids)), num_views)
            ]
            if augment_combinations
            else self.sequences
        )
        self.augment_combinations = augment_combinations
        super().__init__(
            split=split,
            resolution=resolution,
            aug_crop=aug_crop,
            seed=seed,
        )
        self.num_views = num_views

    def _load_one_view(
        self,
        object_id: str,
        sequence_id: str,
        frame_id: str,
        resolution: tuple[int, int],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Load and Habitat-resize one RGB/depth/camera frame."""
        sequence_path = self.data_root / object_id / sequence_id
        image_path = sequence_path / "images" / f"{frame_id}.jpg"
        mask_path = sequence_path / "scene" / f"mask_{frame_id}.png"
        depth_path = sequence_path / "depths" / f"{frame_id}.npy"
        camera_path = sequence_path / "cameras" / f"{frame_id}.npz"

        image = Image.open(image_path).convert("RGB")
        object_mask = np.asarray(Image.open(mask_path)) > 0
        depth_values = np.asarray(np.load(depth_path), dtype=np.float32).reshape(-1)
        if depth_values.size != int(object_mask.sum()):
            raise ValueError(
                f"Depth/mask size mismatch for {depth_path}: "
                f"{depth_values.size} values for {int(object_mask.sum())} pixels"
            )

        # Scatter the stored foreground depths to the mask pixels (zero is invalid).
        depthmap = np.zeros(object_mask.shape, dtype=np.float32)
        depthmap[object_mask] = depth_values

        with np.load(camera_path) as camera:
            intrinsics = np.asarray(camera["K"], dtype=np.float32).copy()
            camera_pose = np.asarray(camera["cam2world"], dtype=np.float32).copy()

        image, depthmap, intrinsics = self._crop_resize_if_necessary(
            image,
            depthmap,
            intrinsics,
            resolution,
            rng,
            info=str(image_path),
        )

        view = {
            "img": image,
            "depthmap": np.asarray(depthmap, dtype=np.float32),
            "camera_pose": camera_pose,
            "camera_intrinsics": np.asarray(intrinsics, dtype=np.float32),
            "dataset": self.dataset_name,
            "is_metric_scale": True,
            "is_synthetic": True,
            "label": f"{object_id}/{sequence_id}",
            "instance": frame_id,
        }
        return view

    def _get_views(
        self,
        idx: int,
        resolution: tuple[int, int],
        rng: np.random.Generator,
    ) -> list[dict[str, Any]]:
        """Load one set of frames from a sequence."""
        if self.augment_combinations:
            object_id, sequence_id, frame_ids, view_indices = self.scenes[idx]
        else:
            object_id, sequence_id, frame_ids = self.scenes[idx]
            companion_indices = rng.choice(
                np.arange(1, len(frame_ids)),
                size=self.num_views - 1,
                replace=False,
            )
            view_indices = [0, *companion_indices.tolist()]
        return [
            self._load_one_view(
                object_id,
                sequence_id,
                frame_ids[view_index],
                resolution,
                rng,
            )
            for view_index in view_indices
        ]
