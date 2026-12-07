"""Evaluate zero-shot correspondences from the cross-view attention of an MVT.

For every decoder block, attention head and direction, a query patch counts as
correctly matched when one of its top-k attended keys is a valid GT target patch
("any-valid" mode): a target patch receiving at least ``--min-votes`` pixel votes
from symmetric mutual reprojections within ``--tolerance-px``. For DUSt3R, the
first key is ignored when it is the most attended one.

    python -m scripts.evaluate_corresp --backbone dust3r --dataset habitat \
        --save-path metrics/corresp/habitat/corresp_dust3r.pkl
"""

import torch
import pickle
import argparse
import numpy as np

from tqdm import tqdm
from pathlib import Path
from omegaconf import OmegaConf
from typing import Literal, Sequence
from jaxtyping import Bool, Float, Int
from torch.utils.data import DataLoader

from scripts.common import (
    BACKBONE_CONFIGS,
    LOCAL_EVALUATION_DATASETS,
    build_single_evaluation_dataloader,
    get_backbone,
)
from src.backbones.layers import CrossViewAttnLayer
from src.backbones.dust3r import DUSt3R
from src.utils.geometry import (
    symmetric_mutual_correspondence_masks_from_maps,
    warp_pc_to_pixel,
)
from src.utils.util import prepare_batch

PatchVotes = tuple[
    Int[torch.Tensor, "batch patches1 patches2"],
    Int[torch.Tensor, "batch patches2 patches1"],
]


def _xy_to_patch_idx(
    x: Int[torch.Tensor, "..."],
    y: Int[torch.Tensor, "..."],
    patch_size: int,
    token_width: int,
) -> Int[torch.Tensor, "..."]:
    """Convert pixel coordinates to flattened patch indices."""
    return torch.div(y, patch_size, rounding_mode="floor") * token_width + torch.div(
        x, patch_size, rounding_mode="floor"
    )


def patch_correspondence_votes(
    src_to_tgt_map: Int[torch.Tensor, "batch src_height src_width row_col=2"],
    src_stereo_mask: Bool[torch.Tensor, "batch src_height src_width"],
    tgt_stereo_mask: Bool[torch.Tensor, "batch tgt_height tgt_width"],
    src_token_hw: tuple[int, int],
    tgt_token_hw: tuple[int, int],
    patch_size: int,
) -> Int[torch.Tensor, "batch source_patches target_patches"]:
    """Count pixel-correspondence votes for each patch pair.

    Args:
        src_to_tgt_map: Target pixel coordinates for every source pixel.
        src_stereo_mask: Valid source correspondence pixels.
        tgt_stereo_mask: Valid target correspondence pixels.
        src_token_hw: Source patch-grid height and width.
        tgt_token_hw: Target patch-grid height and width.
        patch_size: Patch side length in pixels.

    Returns:
        Pixel-vote counts for every source-target patch pair.
    """
    batch_size = src_stereo_mask.shape[0]
    tgt_height, tgt_width = tgt_stereo_mask.shape[1:]
    num_source_patches = src_token_hw[0] * src_token_hw[1]
    num_target_patches = tgt_token_hw[0] * tgt_token_hw[1]

    # Keep source pixels whose projection lands on a valid target pixel.
    batch_idx, src_y, src_x = src_stereo_mask.nonzero(as_tuple=True)
    tgt_y = src_to_tgt_map[batch_idx, src_y, src_x, 0]
    tgt_x = src_to_tgt_map[batch_idx, src_y, src_x, 1]
    in_bounds = (tgt_y >= 0) & (tgt_y < tgt_height) & (tgt_x >= 0) & (tgt_x < tgt_width)
    target_valid = torch.zeros_like(in_bounds)
    if in_bounds.any():
        target_valid[in_bounds] = tgt_stereo_mask[
            batch_idx[in_bounds], tgt_y[in_bounds], tgt_x[in_bounds]
        ]
    valid = in_bounds & target_valid

    # Convert valid pixel matches to flattened patch-pair indices.
    batch_idx = batch_idx[valid]
    src_y = src_y[valid]
    src_x = src_x[valid]
    tgt_y = tgt_y[valid]
    tgt_x = tgt_x[valid]
    source_patch = _xy_to_patch_idx(src_x, src_y, patch_size, src_token_hw[1])
    target_patch = _xy_to_patch_idx(tgt_x, tgt_y, patch_size, tgt_token_hw[1])

    vote_ids = (
        batch_idx * num_source_patches * num_target_patches
        + source_patch * num_target_patches
        + target_patch
    )
    return torch.bincount(
        vote_ids,
        minlength=batch_size * num_source_patches * num_target_patches,
    ).reshape(batch_size, num_source_patches, num_target_patches)


def reprojection_patch_votes(
    view1: dict[str, torch.Tensor],
    view2: dict[str, torch.Tensor],
    image_hw1: tuple[int, int],
    image_hw2: tuple[int, int],
    token_hw1: tuple[int, int],
    token_hw2: tuple[int, int],
    patch_size: int,
    tolerance_px: int = 5,
) -> PatchVotes | None:
    """Build bidirectional patch votes from symmetric mutual reprojections.

    Camera poses are camera-to-world and ``pts3d`` are in world coordinates.

    Args:
        view1: Batch dict for the first view.
        view2: Batch dict for the second view.
        image_hw1: First image height and width.
        image_hw2: Second image height and width.
        token_hw1: First patch-grid height and width.
        token_hw2: Second patch-grid height and width.
        patch_size: Patch side length in pixels.
        tolerance_px: Maximum round-trip pixel error.

    Returns:
        Vote tensors for both directions, or ``None`` without camera geometry.
    """
    required = ("pts3d", "valid_mask", "camera_intrinsics", "camera_pose")
    if any(key not in view1 or key not in view2 for key in required):
        return None
    if tuple(view1["pts3d"].shape[1:3]) != image_hw1:
        raise ValueError("view1 pointmap shape does not match image_hw1")
    if tuple(view2["pts3d"].shape[1:3]) != image_hw2:
        raise ValueError("view2 pointmap shape does not match image_hw2")

    # Project both pointmaps and find mutual pixels from both directions.
    map12 = warp_pc_to_pixel(
        view1["pts3d"], view2["camera_pose"], view2["camera_intrinsics"]
    )
    map21 = warp_pc_to_pixel(
        view2["pts3d"], view1["camera_pose"], view1["camera_intrinsics"]
    )
    valid1 = view1["valid_mask"].bool()
    valid2 = view2["valid_mask"].bool()
    stereo1, stereo2 = symmetric_mutual_correspondence_masks_from_maps(
        view1_map=map12,
        view2_map=map21,
        valid_mask1=valid1,
        valid_mask2=valid2,
        tolerance_px=tolerance_px,
        filter_out_of_bounds=True,
    )

    # Use the same mutual pixels to aggregate votes in both directions.
    votes12 = patch_correspondence_votes(
        map12, stereo1, stereo2, token_hw1, token_hw2, patch_size
    )
    votes21 = patch_correspondence_votes(
        map21, stereo2, stereo1, token_hw2, token_hw1, patch_size
    )
    return votes12, votes21


def extract_cross_attention_maps(
    model: torch.nn.Module,
    attention_by_layer: dict[str, object],
    attn_key: Literal["cross_attn1", "cross_attn2"],
) -> list[Float[torch.Tensor, "batch head query key"]]:
    """Extract non-residual decoder cross-view attention maps for one direction.

    Args:
        model: Probed backbone that produced the attention maps.
        attention_by_layer: Attention maps returned by the backbone, by layer id.
        attn_key: ``cross_attn1`` for view 1 -> view 2, ``cross_attn2`` for the
            reverse direction.

    Returns:
        Patch-to-patch attention maps of every probed cross-view attention layer.
    """
    if attn_key == "cross_attn1":
        src_view, tgt_view = 0, 1
    elif attn_key == "cross_attn2":
        src_view, tgt_view = 1, 0
    else:
        raise ValueError(
            f"attn_key must be 'cross_attn1' or 'cross_attn2', got {attn_key!r}"
        )

    layers_dec = [layer for layer in model.probed_layers if layer.isin_decoder]
    ga_layers = [
        layer
        for layer in layers_dec
        if isinstance(layer, CrossViewAttnLayer)
        and (not layer.is_residual)
        and (layer.layer_id in attention_by_layer)
    ]

    layer_maps = []
    for layer in ga_layers:
        layer_attn = attention_by_layer[layer.layer_id]
        if src_view not in layer_attn:
            continue
        src_maps = layer_attn[src_view]
        if tgt_view >= len(src_maps) or src_maps[tgt_view] is None:
            continue
        layer_maps.append(src_maps[tgt_view])  # [B, H, Q, K]

    return layer_maps


@torch.no_grad()
def evaluate_correspondence_heads(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    n_top: int | Sequence[int] = (1, 3, 5),
    min_votes: int = 3,
    tolerance_px: int = 5,
    zero_first_if_first_is_max: bool = False,
) -> dict[str, dict[int, Float[np.ndarray, "layer head"]] | dict]:
    """Compute the correspondence accuracy of every cross-view attention head.

    For each batch, patch-level GT correspondences are derived in both
    directions, and a valid query patch counts as correct for a head when any of
    its top-k attended keys is a valid GT target patch. Hits are accumulated over
    the whole dataset.

    Args:
        model: Probed backbone exposing ``patch_size``, ``probed_layers`` and
            decoder cross-view attention maps with ``return_attention=True``.
        dataloader: Dataloader yielding two-view batches with images and geometry.
        device: Inference device.
        n_top: Top-k cutoff or cutoffs used to count a query as correctly matched.
        min_votes: Minimum pixel votes for a target patch to be a valid match.
        tolerance_px: Round-trip pixel tolerance of symmetric mutual
            correspondences.
        zero_first_if_first_is_max: Suppress key 0 when it is the argmax, so
            that a dominant first token does not hide the matching key.

    Returns:
        ``acc_12`` and ``acc_21``, mapping each top-k to a ``[layer, head]``
        accuracy matrix for view 1 -> view 2 and view 2 -> view 1 attention, and
        the evaluation ``metadata``.

    Raises:
        RuntimeError: If no batch could be evaluated.
        ValueError: If some layer or head has no valid correspondence.
    """
    topk_values = [int(n_top)] if isinstance(n_top, int) else [int(k) for k in n_top]
    topk_values = sorted(set(topk_values))
    if len(topk_values) == 0:
        raise ValueError("n_top must contain at least one threshold")
    if any(k <= 0 for k in topk_values):
        raise ValueError("All n_top values must be positive")
    correct_12_by_topk, correct_21_by_topk = {}, {}
    total_12_by_topk, total_21_by_topk = {}, {}

    for batch in tqdm(dataloader, desc="Correspondence evaluation"):
        view1, view2 = prepare_batch(batch, device, make_symmetric=True)
        img1 = view1["img"]
        img2 = view2["img"]

        # Run inference and extract cross-view attention maps.
        _, attention_outputs = model(img1, img2, return_attention=True)
        attention_by_layer = attention_outputs["layers"]
        layer_maps_12 = extract_cross_attention_maps(
            model, attention_by_layer, "cross_attn1"
        )
        layer_maps_21 = extract_cross_attention_maps(
            model, attention_by_layer, "cross_attn2"
        )
        if len(layer_maps_12) == 0 or len(layer_maps_21) == 0:
            continue

        # Allocate accumulators once the number of layers and heads is known.
        if not correct_12_by_topk:
            n_layers = len(layer_maps_12)
            n_heads = layer_maps_12[0].shape[1]
            for topk in topk_values:
                correct_12_by_topk[topk] = np.zeros(
                    (n_layers, n_heads), dtype=np.float64
                )
                total_12_by_topk[topk] = np.zeros((n_layers, n_heads), dtype=np.float64)
                correct_21_by_topk[topk] = np.zeros(
                    (n_layers, n_heads), dtype=np.float64
                )
                total_21_by_topk[topk] = np.zeros((n_layers, n_heads), dtype=np.float64)

        # Build GT patch votes with the same reprojection used for GT injection.
        patch_size = int(model.patch_size)
        image_hw1 = tuple(img1.shape[-2:])
        image_hw2 = tuple(img2.shape[-2:])
        votes = reprojection_patch_votes(
            view1,
            view2,
            image_hw1=image_hw1,
            image_hw2=image_hw2,
            token_hw1=(image_hw1[0] // patch_size, image_hw1[1] // patch_size),
            token_hw2=(image_hw2[0] // patch_size, image_hw2[1] // patch_size),
            patch_size=patch_size,
            tolerance_px=tolerance_px,
        )
        if votes is None:
            continue
        votes12, votes21 = votes
        targets12 = votes12 >= min_votes
        targets21 = votes21 >= min_votes
        valid12 = targets12.any(dim=-1)
        valid21 = targets21.any(dim=-1)

        if not torch.any(valid12) and not torch.any(valid21):
            continue

        # Iterate layer-by-layer to avoid stacking all attention maps in memory.
        for layer_idx, (attn_12, attn_21) in enumerate(
            zip(layer_maps_12, layer_maps_21)
        ):
            for attn, targets, q_valid, correct_by_topk, total_by_topk in (
                (attn_12, targets12, valid12, correct_12_by_topk, total_12_by_topk),
                (attn_21, targets21, valid21, correct_21_by_topk, total_21_by_topk),
            ):
                _, _, Q, K = attn.shape
                if Q != targets.shape[1]:
                    raise ValueError(
                        f"Attention query count {Q} does not match GT patch "
                        f"count {targets.shape[1]}"
                    )

                if K != targets.shape[2]:
                    raise ValueError(
                        f"Attention key count {K} does not match GT target "
                        f"patch count {targets.shape[2]}"
                    )
                valid_count = q_valid.sum()
                if valid_count.item() == 0:
                    continue

                # Suppress key 0 only for queries where it dominates the ranking.
                if zero_first_if_first_is_max:
                    first_is_max = attn.argmax(dim=-1) == 0
                    attn = attn.clone()
                    attn[..., 0] = torch.where(
                        first_is_max,
                        torch.zeros_like(attn[..., 0]),
                        attn[..., 0],
                    )

                # Get top attention value indices for each query.
                max_topk = min(max(topk_values), K)
                topk_idx = torch.topk(attn, k=max_topk, dim=-1).indices

                # Compute and accumulate correct matches for this layer.
                for topk in topk_values:
                    k = min(topk, K)
                    valid_targets = targets[:, None].expand(-1, attn.shape[1], -1, -1)
                    is_correct = valid_targets.gather(
                        dim=-1,
                        index=topk_idx[..., :k],
                    ).any(dim=-1)
                    is_correct = is_correct & q_valid[:, None, :]

                    correct_by_topk[topk][layer_idx] += (
                        is_correct.sum(dim=(0, 2)).cpu().numpy()
                    )
                    total_by_topk[topk][layer_idx] += valid_count.item()

    if not correct_12_by_topk:
        raise RuntimeError("No valid sample processed.")

    # Compute final accuracy.
    if any(
        np.any(total_12_by_topk[topk] == 0) or np.any(total_21_by_topk[topk] == 0)
        for topk in topk_values
    ):
        raise ValueError("No correspondences found for at least one direction.")

    acc_12 = {
        topk: correct_12_by_topk[topk] / total_12_by_topk[topk] for topk in topk_values
    }
    acc_21 = {
        topk: correct_21_by_topk[topk] / total_21_by_topk[topk] for topk in topk_values
    }
    evaluation_dict = {"acc_12": acc_12, "acc_21": acc_21}

    evaluation_dict["metadata"] = {
        "tolerance_px": tolerance_px,
        "min_votes": min_votes,
        "zero_first_if_first_is_max": zero_first_if_first_is_max,
        "correspondence_mode": "any-valid",
    }

    return evaluation_dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute the correspondence accuracy of cross-view attention."
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="dust3r",
        choices=tuple(BACKBONE_CONFIGS.keys()),
        help="Backbone configuration to evaluate.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint override for the selected backbone config.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for inference (e.g. cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for inference.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Dataset resolution.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="habitat",
        choices=tuple(LOCAL_EVALUATION_DATASETS.keys()),
        help="Pair dataset to evaluate (default roots in scripts/common.py).",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        required=True,
        help="Where to save computed correspondence files.",
    )
    parser.add_argument(
        "--n-top",
        type=int,
        nargs="+",
        default=[1, 3, 5],
        help="One or more top-k thresholds to evaluate.",
    )
    parser.add_argument(
        "--tolerance-px",
        type=int,
        default=5,
        help="Round-trip pixel tolerance for symmetric mutual correspondences.",
    )
    parser.add_argument(
        "--min-votes",
        type=int,
        default=3,
        help="Minimum pixel votes for a target patch to be a valid match.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_path = Path(args.save_path).with_suffix(".pkl")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Instantiate the selected backbone config, optionally overriding its checkpoint.
    backbone, backbone_cfg = get_backbone(
        args.backbone,
        args.device,
        checkpoint=args.checkpoint,
    )

    # Load the selected pair dataset from its default location.
    dataloader = build_single_evaluation_dataloader(args)

    # Evaluate correspondences.
    corresp_results_dict = evaluate_correspondence_heads(
        model=backbone,
        dataloader=dataloader,
        device=args.device,
        n_top=args.n_top,
        min_votes=args.min_votes,
        tolerance_px=args.tolerance_px,
        zero_first_if_first_is_max=isinstance(backbone, DUSt3R),
    )
    corresp_results_dict["metadata"]["dataset"] = args.dataset
    corresp_results_dict["metadata"]["backbone_name"] = args.backbone
    corresp_results_dict["metadata"]["backbone_config"] = OmegaConf.to_container(
        backbone_cfg,
        resolve=True,
    )

    # Save results.
    with open(save_path, "wb") as f:
        pickle.dump(corresp_results_dict, f)
    print(f"Saved correspondence metrics to: {save_path}")


if __name__ == "__main__":
    main()
