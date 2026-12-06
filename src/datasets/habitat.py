"""Habitat (HM3D) dataset with 2 to 5 views per sample for pointmap probing."""

import sys
import numpy as np
import os.path as osp

from typing import Any, Dict, List, Literal

sys.path.insert(0, "thirdp/mast3r")
sys.path.insert(0, "thirdp/mast3r/dust3r")

from thirdp.mast3r.dust3r.dust3r.datasets.habitat import Habitat


def habitat_builder(
    split: Literal["train", "val", "test"], num_views: int = 2, **kwargs: Any
) -> "HabitatPointmap":
    """Build a HabitatPointmap dataset for the specified split.

    The validation and test splits are the two halves of the DUSt3R Habitat
    validation scenes.

    Args:
        split: Dataset split to load ("train", "val", or "test").
        num_views: Number of views per sample, between 2 and 5.
        **kwargs: Additional arguments passed to HabitatPointmap (e.g., ROOT,
            resolution).

    Returns:
        HabitatPointmap dataset instance.

    Raises:
        ValueError: If split is not one of "train", "val", or "test".
    """
    if split == "train":
        size = 100000
        aug_crop = 0
        dataset = HabitatPointmap(
            split="train",
            size=size,
            aug_crop=aug_crop,
            num_views=num_views,
            **kwargs,
        )

    elif split in ["val", "test"]:
        size = 1000
        seed = 777
        dataset = HabitatPointmap(
            split="val",
            size=size,
            seed=seed,
            num_views=num_views,
            **kwargs,
        )
        if split == "val":
            dataset.scenes = dataset.scenes[: len(dataset.scenes) // 2]
        elif split == "test":
            dataset.scenes = dataset.scenes[len(dataset.scenes) // 2 :]

    else:
        raise ValueError(f"Invalid split: {split}")

    return dataset


class HabitatPointmap(Habitat):
    """DUSt3R Habitat dataset returning 2 to 5 views per scene."""

    def __init__(
        self,
        *args: Any,
        num_views: int = 2,
        **kwargs: Any,
    ) -> None:
        """Initialize the dataset.

        Args:
            *args: Positional arguments passed to DUSt3R's Habitat dataset.
            num_views: Number of views per sample, between 2 and 5.
            **kwargs: Keyword arguments passed to DUSt3R's Habitat dataset.
        """
        super().__init__(*args, **kwargs)
        self.num_views = num_views

    def _get_views(
        self,
        idx: int,
        resolution: int | tuple[int, int],
        rng: np.random.Generator,
    ) -> List[Dict[str, Any]]:
        """Load views from a scene with fallback for missing instances.

        View 0 is always the first frame of the scene and the other views are
        sampled without replacement from the 4 remaining frames.

        Args:
            idx: Scene index.
            resolution: Target image resolution.
            rng: Random number generator for view selection.

        Returns:
            List of view dictionaries containing image, depthmap, camera pose, etc.
        """
        if self.num_views < 2:
            raise ValueError(f"Expected num_views >= 2, got {self.num_views}")
        if self.num_views > 5:
            raise ValueError(
                f"HabitatPointmap only supports up to 5 views, got {self.num_views}"
            )

        scene = self.scenes[idx]
        data_path, key = osp.split(osp.join(self.ROOT, scene))
        views = []
        other_indices = rng.choice(
            np.arange(1, 5),
            size=self.num_views - 1,
            replace=False,
        )
        view_indices = [0, *other_indices.tolist()]

        for view_index in view_indices:
            # Load the view, and use the next one if this one is broken.
            for ii in range(view_index, view_index + 5):
                try:
                    image, depthmap, intrinsics, camera_pose = self._load_one_view(
                        data_path, key, ii % 5, resolution, rng
                    )
                except Exception:
                    pass
                if np.isfinite(camera_pose).all():
                    break

            view = dict(
                img=image,
                depthmap=depthmap,
                camera_pose=camera_pose,  # cam2world
                camera_intrinsics=intrinsics,
                dataset="Habitat",
                is_metric_scale=False,
                is_synthetic=True,
                label=osp.relpath(data_path, self.ROOT),
                instance=f"{key}_{view_index}",
            )
            views.append(view)
        return views
