"""Pointmap metrics: AbsRel error, inlier ratio and multi-view consistency."""

import sys
import torch

from jaxtyping import Bool, Float
from typing import Any, Dict, List, Sequence

sys.path.append(str("thirdp/mast3r"))
sys.path.append(str("thirdp/mast3r/dust3r"))

from src.utils.geometry import (
    symmetric_mutual_correspondence_masks_from_maps,
    warp_field,
    warp_pc_to_pixel,
)
from src.utils.normalization import per_view_procrustes_align, pointmap_alignment
from src.utils.util import masked_mean


def pointmap_absrel_errors(
    gt_pts_views: Sequence[Float[torch.Tensor, "batch height width xyz=3"]],
    pred_pts_views: Sequence[Float[torch.Tensor, "batch height width xyz=3"]],
    valid_masks: Sequence[Bool[torch.Tensor, "batch height width"]],
    eps: float = 1e-8,
) -> List[Float[torch.Tensor, "batch"]]:
    """Compute the per-sample AbsRel pointmap error of each view.

    The AbsRel error of a pixel is ``||pred - gt|| / ||gt||``, averaged over the
    valid pixels with a nonzero GT point.

    Args:
        gt_pts_views: Per-view GT pointmaps.
        pred_pts_views: Per-view predicted pointmaps, in the same frame and scale
            as the GT.
        valid_masks: Per-view valid pixels.
        eps: Minimum GT point norm, to avoid dividing by zero.

    Returns:
        Per-view per-sample errors on CPU, NaN for samples without valid pixels.
    """
    errors = []
    for gt_pts, pred_pts, valid_mask in zip(gt_pts_views, pred_pts_views, valid_masks):
        gt_norm = gt_pts.norm(dim=-1)  # (B, H, W)
        rel_error = (pred_pts - gt_pts).norm(dim=-1) / gt_norm.clip(min=eps)
        valid = valid_mask & (gt_norm > eps)
        error = masked_mean(
            rel_error,
            valid,
            dim=(1, 2),
            keepdim=False,
            ignore_nonfinite=True,
            empty_value=float("nan"),
        )
        errors.append(error.cpu())
    return errors


def pointmap_absrel_inlier_ratios(
    gt_pts_views: Sequence[Float[torch.Tensor, "batch height width xyz=3"]],
    pred_pts_views: Sequence[Float[torch.Tensor, "batch height width xyz=3"]],
    valid_masks: Sequence[Bool[torch.Tensor, "batch height width"]],
    threshold: float = 0.03,
    eps: float = 1e-8,
) -> List[Float[torch.Tensor, "batch"]]:
    """Compute the per-sample ratio of AbsRel inliers of each view.

    Args:
        gt_pts_views: Per-view GT pointmaps.
        pred_pts_views: Per-view predicted pointmaps, in the same frame and scale
            as the GT.
        valid_masks: Per-view valid pixels.
        threshold: AbsRel error below which a pixel is an inlier.
        eps: Minimum GT point norm, to avoid dividing by zero.

    Returns:
        Per-view per-sample inlier ratios on CPU, NaN for samples without valid
        pixels.
    """
    ratios = []
    for gt_pts, pred_pts, valid_mask in zip(gt_pts_views, pred_pts_views, valid_masks):
        gt_norm = gt_pts.norm(dim=-1)
        rel_error = (pred_pts - gt_pts).norm(dim=-1) / gt_norm.clip(min=eps)
        valid = valid_mask & (gt_norm > eps)
        inliers = (rel_error < threshold).to(dtype=gt_pts.dtype)
        ratio = masked_mean(
            inliers,
            valid,
            dim=(1, 2),
            keepdim=False,
            ignore_nonfinite=True,
            empty_value=float("nan"),
        )
        ratios.append(ratio.cpu())
    return ratios


def pointmap_multiview_errors(
    views: Sequence[Dict[str, Any]],
    preds: Sequence[Dict[str, torch.Tensor]],
    tolerance_px: int = 5,
) -> List[Float[torch.Tensor, "batch"]]:
    """Compute multi-view consistency errors (e_mv) on co-visible pixels.

    View 0 is paired with every other view, and GT geometry gives their mutual
    pixel correspondences. e_mv is the AbsRel error of e_point, but the target
    of each view is the other view's prediction warped to its pixel grid
    instead of the GT, on co-visible pixels only.

    For N-view inputs, view 0's result is the mean of its N-1 pairwise errors.

    Args:
        views: Per-view GT dictionaries with "pts3d" (B, H, W, 3) in a shared world
            frame, "camera_pose" (B, 4, 4) c2w, "camera_intrinsics" (B, 3, 3) and
            "valid_mask" (B, H, W).
        preds: Per-view predictions, with "pts3d" (B, H, W, 3) in view 0's frame.
        tolerance_px: Maximum round-trip pixel error for a mutual
            correspondence.

    Returns:
        Per-view tensors of per-sample errors. Each non-reference view contains
        its pairwise error with view 0, while view 0 contains the mean of its
        pairwise errors with all other views.
    """
    reference_errors = []
    other_errors = []
    reference = views[0]

    for view_idx in range(1, len(views)):
        other = views[view_idx]

        # Project GT points into the opposite camera to find mutual correspondences.
        reference_to_other = warp_pc_to_pixel(
            reference["pts3d"],
            other["camera_pose"],
            other["camera_intrinsics"],
        )
        other_to_reference = warp_pc_to_pixel(
            other["pts3d"],
            reference["camera_pose"],
            reference["camera_intrinsics"],
        )
        reference_mask, other_mask = symmetric_mutual_correspondence_masks_from_maps(
            view1_map=reference_to_other,
            view2_map=other_to_reference,
            valid_mask1=reference["valid_mask"],
            valid_mask2=other["valid_mask"],
            tolerance_px=tolerance_px,
        )
        reference_mask = reference_mask & reference["valid_mask"]
        other_mask = other_mask & other["valid_mask"]

        # Target: the other prediction warped to this view.
        reference_pts = preds[0]["pts3d"]
        other_pts = preds[view_idx]["pts3d"]
        target_pts = [
            warp_field(other_pts, reference_to_other, reference_mask),
            warp_field(reference_pts, other_to_reference, other_mask),
        ]

        # Compute pointmap error without prior scale normalization.
        reference_error, other_error = pointmap_absrel_errors(
            target_pts, [reference_pts, other_pts], [reference_mask, other_mask]
        )
        reference_errors.append(reference_error)
        other_errors.append(other_error)

    reference_error = torch.stack(reference_errors).nanmean(dim=0)
    return [reference_error, *other_errors]


def evaluate_pointmap_batch(
    views: Sequence[Dict[str, Any]],
    preds: Sequence[Dict[str, torch.Tensor]],
    procrustes_align: bool = False,
    compute_multiview_error: bool = False,
) -> Dict[str, List[Float[torch.Tensor, "batch"]]]:
    """Evaluate pointmap predictions with global avg-distance alignment.

    Args:
        views: Per-view GT dictionaries with "pts3d" (B, H, W, 3) in a shared world
            frame, "camera_pose" (B, 4, 4) c2w and "valid_mask" (B, H, W), plus
            "camera_intrinsics" (B, 3, 3) for the multi-view error.
        preds: Either a prediction dictionary with a "pointmaps" entry or a
            per-view pointmap prediction sequence. Predicted "pts3d" (B, H, W, 3)
            are expected in the first-view frame.
        procrustes_align: Whether to compute metrics after per-view rigid
            alignment.
        compute_multiview_error: Whether to compute non-Procrustes multi-view
            consistency using GT pixel correspondences.

    Returns:
        A mapping from metric names to per-view lists of per-sample metrics.
    """
    views = list(views)
    if isinstance(preds, dict) and "pointmaps" in preds:
        preds = preds["pointmaps"]
    preds = list(preds)
    if len(views) != len(preds):
        raise ValueError(
            "Expected the same number of views and predictions, "
            f"got {len(views)} and {len(preds)}"
        )
    if len(views) < 2:
        raise ValueError(f"Expected at least 2 views, got {len(views)}")

    # Express GT in the first-view frame, then normalize GT and pred by mean distance.
    gt_pts_views, pred_pts_views, valid_masks = pointmap_alignment(
        views,
        preds,
    )

    # Compute metrics.
    metrics = {
        "pointmaps_abs_rel": pointmap_absrel_errors(
            gt_pts_views,
            pred_pts_views,
            valid_masks,
        ),
    }

    if compute_multiview_error:
        metrics["multiview_error"] = pointmap_multiview_errors(views, preds)

    # Compute metrics after Procrustes alignment.
    if procrustes_align:
        pred_pts_views_proc = per_view_procrustes_align(
            pred_pts_views,
            gt_pts_views,
            valid_masks,
        )
        metrics["Procrustes_pointmaps_abs_rel"] = pointmap_absrel_errors(
            gt_pts_views,
            pred_pts_views_proc,
            valid_masks,
        )

    return metrics
