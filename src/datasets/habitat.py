"""Habitat dataset for pointmap probing experiments."""

import sys
import numpy as np
import os.path as osp

from typing import Any, Dict, List, Literal

sys.path.insert(0, "thirdp/mast3r")
sys.path.insert(0, "thirdp/mast3r/dust3r")

from thirdp.mast3r.dust3r.dust3r.datasets.habitat import Habitat


def habitat_builder(
    split: Literal["train", "val", "test"], **kwargs: Any
) -> "HabitatPointmap":
    """Build a HabitatPointmap dataset for the specified split.

    Args:
        split: Dataset split to load ("train", "val", or "test").
        **kwargs: Additional arguments passed to HabitatPointmap (e.g., ROOT, resolution).

    Returns:
        HabitatPointmap dataset instance.

    Raises:
        ValueError: If split is not one of "train", "val", or "test".
    """
    if split == "train":
        size = 100000
        aug_crop = 0
        dataset = HabitatPointmap(split="train", size=size, aug_crop=aug_crop, **kwargs)

    elif split in ["val", "test"]:
        size = 1000
        seed = 777
        dataset = HabitatPointmap(split="val", size=size, seed=seed, **kwargs)
        if split == "val":
            dataset.scenes = dataset.scenes[: len(dataset.scenes) // 2]
        elif split == "test":
            dataset.scenes = dataset.scenes[len(dataset.scenes) // 2 :]

    else:
        raise ValueError(f"Invalid split: {split}")

    return dataset


class HabitatPointmap(Habitat):
    """Habitat dataset variant for pointmap probing with improved error handling."""

    def _get_views(
        self,
        idx: int,
        resolution: int | tuple[int, int],
        rng: np.random.Generator,
    ) -> List[Dict[str, Any]]:
        """Load two views from a scene with fallback for missing instances.

        Args:
            idx: Scene index.
            resolution: Target image resolution.
            rng: Random number generator for view selection.

        Returns:
            List of two view dictionaries containing image, depthmap, camera pose, etc.
        """
        scene = self.scenes[idx]
        data_path, key = osp.split(osp.join(self.ROOT, scene))
        views = []
        two_random_views = [
            0,
            rng.choice(self.instances),
        ]  # view 0 is connected with all other views

        for view_index in two_random_views:
            # load the view (and use the next one if this one's broken)
            for ii in range(view_index, view_index + 5):
                try:
                    image, depthmap, intrinsics, camera_pose = self._load_one_view(
                        data_path, key, ii % 5, resolution, rng
                    )
                except Exception as e:
                    pass
                    # print(f"Error loading {data_path} {key} {ii % 5}: {e}")
                if np.isfinite(camera_pose).all():
                    break

            views.append(
                dict(
                    img=image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,  # cam2world
                    camera_intrinsics=intrinsics,
                    dataset="Habitat",
                    label=osp.relpath(data_path, self.ROOT),
                    instance=f"{key}_{view_index}",
                )
            )
        return views


if __name__ == "__main__":
    from tqdm import tqdm
    from torch.utils.data import DataLoader

    dataset = habitat_builder(split="test", ROOT="data/habitat", resolution=512)
    print(len(dataset))
    view_1, view_2 = dataset[0]
    print(view_1.keys())

    dataloader = DataLoader(dataset, batch_size=16, shuffle=False)
    for batch in tqdm(dataloader):
        view1, view2 = batch
