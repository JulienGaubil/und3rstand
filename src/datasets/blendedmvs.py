"""BlendedMVS image-pair dataset for pointmap probing."""

import sys
import numpy as np
import os.path as osp

from typing import Any, Dict, List, Literal

sys.path.insert(0, "thirdp/mast3r")
sys.path.insert(0, "thirdp/mast3r/dust3r")

from thirdp.mast3r.dust3r.dust3r.datasets.blendedmvs import BlendedMVS


def blendedmvs_builder(
    split: Literal["train", "val", "test"], num_views: int = 2, **kwargs: Any
) -> "BlendedMVSPointmap":
    """Build a BlendedMVSPointmap dataset for the specified split.

    Args:
        split: Dataset split to load ("train", "val", or "test").
        num_views: Number of views per sample. Only 2 views are supported.
        **kwargs: Additional arguments passed to BlendedMVSPointmap (e.g., ROOT,
            resolution).

    Returns:
        BlendedMVSPointmap dataset instance.

    Raises:
        ValueError: If split is not one of "train", "val", or "test", or if
            num_views is not 2.
    """
    if num_views != 2:
        raise ValueError("BlendedMVSPointmap only supports num_views=2")

    if split == "train":
        dataset = BlendedMVSPointmap(split="train", aug_crop=0, **kwargs)
    elif split in ["val", "test"]:
        dataset = BlendedMVSPointmap(split=split, seed=777, **kwargs)
    else:
        raise ValueError(f"Invalid split: {split}")

    return dataset


class BlendedMVSPointmap(BlendedMVS):
    """DUSt3R BlendedMVS dataset with scene-disjoint train, val and test splits."""

    def _get_views(
        self,
        pair_idx: int,
        resolution: int | tuple[int, int],
        rng: np.random.Generator,
    ) -> List[Dict[str, Any]]:
        """Load an image pair and add the per-view metadata fields."""
        views = super()._get_views(pair_idx, resolution, rng)
        for view in views:
            view["is_metric_scale"] = False
            view["is_synthetic"] = True
        return views

    def _load_data(self, split: str) -> None:
        """Select the image pairs of a split.

        Scenes with ``seq_low % 10 > 0`` (90%) are used for training. The other
        scenes are split in two halves for validation and test. Pairs are then
        subsampled to about 100k training and 1k val/test pairs.
        """
        pairs = np.load(osp.join(self.ROOT, "blendedmvs_pairs.npy"))
        if split == "train":
            selection = (pairs["seq_low"] % 10) > 0
            pairs = pairs[selection]
            self.pairs = pairs[:: len(pairs) // 100_000]
        elif split in ["val", "test"]:
            selection = (pairs["seq_low"] % 10) == 0
            pairs = pairs[selection]
            scenes = np.unique(pairs["seq_low"])
            sel_scenes = (
                scenes[: len(scenes) // 2]
                if split == "val"
                else scenes[len(scenes) // 2 :]
            )
            sel_pairs_mask = np.isin(pairs["seq_low"], sel_scenes)

            pairs = pairs[sel_pairs_mask]
            self.pairs = pairs[:: len(pairs) // 1000]
        else:
            raise ValueError(f"Split not recognised {split}")

        # List of all scenes, ``seq_low`` is unique enough.
        self.scenes = np.unique(self.pairs["seq_low"])
