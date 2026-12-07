"""Reference-frame projection, scale normalization and alignment of pointmaps."""

import sys
import torch

from jaxtyping import Bool, Float
from typing import Any, Dict, List, Sequence, Tuple

sys.path.append(str("thirdp/mast3r"))
sys.path.append(str("thirdp/mast3r/dust3r"))

from src.utils.geometry import procrustes_alignment
from src.utils.util import masked_mean
from thirdp.mast3r.dust3r.dust3r.utils.geometry import geotrf, inv


def _view_scale_factor(
    scale_factor: Float[torch.Tensor, "batch *factor_dims"],
    pts: Float[torch.Tensor, "batch height width xyz=3"],
) -> Float[torch.Tensor, "batch *broadcast_dims"]:
    """Reshape a per-sample scale factor for broadcasting over pointmaps.

    Args:
        scale_factor: Per-sample scale factor.
        pts: Pointmaps the factor is applied to.

    Returns:
        The scale factor with trailing singleton dimensions, up to `pts.ndim`.
    """
    while scale_factor.ndim < pts.ndim:
        scale_factor = scale_factor.unsqueeze(-1)
    return scale_factor


def project_reference_frame_gt(
    views: Sequence[Dict[str, Any]],
) -> Tuple[
    List[Float[torch.Tensor, "batch height width xyz=3"]],
    List[Bool[torch.Tensor, "batch height width"]],
]:
    """Project all GT pointmaps into the first view coordinate system.

    Args:
        views: Per-view GT dictionaries with "pts3d" (B, H, W, 3), pixel-aligned
            3D points in a shared world frame, "camera_pose" (B, 4, 4), c2w
            transforms in OpenCV camera coordinates, and "valid_mask" (B, H, W).

    Returns:
        Per-view pointmaps in the first-view coordinate system, and copies of the
        per-view valid masks.
    """
    in_reference = inv(views[0]["camera_pose"])  # first-view OpenCV w2c

    gt_pts_views = []
    valid_masks = []
    for view in views:
        gt_pts_views.append(geotrf(in_reference, view["pts3d"]))
        valid_masks.append(view["valid_mask"].clone())

    return gt_pts_views, valid_masks


def get_pointmaps_avg_distance(
    pts_views: Sequence[Float[torch.Tensor, "batch height width xyz=3"]],
    valid_masks: Sequence[Bool[torch.Tensor, "batch height width"]],
    norm_mode: str = "avg_dis",
) -> Float[torch.Tensor, "batch"]:
    """Compute the average point norm over the valid points of all views.

    Args:
        pts_views: Per-view pointmaps in a shared coordinate system.
        valid_masks: Per-view valid pointmap masks.
        norm_mode: Normalization mode. Only ``avg_dis`` (average point norm
            across all views) is supported.

    Returns:
        Per-sample normalization factor.
    """
    B = pts_views[0].shape[0]
    if norm_mode != "avg_dis":
        raise ValueError(f"Only norm_mode='avg_dis' is supported, got {norm_mode!r}")

    # Concatenate views.
    all_pts = torch.cat(
        [pts.reshape(B, -1, 3) for pts in pts_views], dim=1
    )  # (B, N, 3)
    all_masks = torch.cat([mask.reshape(B, -1) for mask in valid_masks], dim=1).to(
        all_pts.device
    )  # (B, N)

    # Compute average norm across all points.
    pts_norm = all_pts.norm(dim=-1)  # (B, N)
    avg_norm = masked_mean(
        pts_norm,
        all_masks,
        dim=1,
        keepdim=False,
    ).clamp_min(1e-8)

    return avg_norm


def normalize_pointmaps_by_avg_distance(
    pts_views: Sequence[Float[torch.Tensor, "batch height width xyz=3"]],
    valid_masks: Sequence[Bool[torch.Tensor, "batch height width"]],
    norm_mode: str = "avg_dis",
) -> List[Float[torch.Tensor, "batch height width xyz=3"]]:
    """Rescale pointmaps by their average norm over the valid points of all views.

    Args:
        pts_views: Per-view pointmaps in a shared coordinate system.
        valid_masks: Per-view valid pointmap masks.
        norm_mode: Normalization mode. Only ``avg_dis`` (average point norm
            across all views) is supported.

    Returns:
        Normalized per-view pointmaps in the same coordinate system.
    """
    # Get normalization factor.
    B = len(pts_views[0])
    avg_norm = get_pointmaps_avg_distance(pts_views, valid_masks, norm_mode)
    avg_norm = avg_norm.view(B, *([1] * (pts_views[0].ndim - 1)))  # (B, 1, 1, 1)

    # Rescale points.
    return [pts / avg_norm.to(device=pts.device, dtype=pts.dtype) for pts in pts_views]


def per_view_procrustes_align(
    pred_pts_views: Sequence[Float[torch.Tensor, "batch height width xyz=3"]],
    gt_pts_views: Sequence[Float[torch.Tensor, "batch height width xyz=3"]],
    valid_masks: Sequence[Bool[torch.Tensor, "batch height width"]],
) -> List[Float[torch.Tensor, "batch height width xyz=3"]]:
    """Align each predicted pointmap to GT with its own rigid fit.

    Args:
        pred_pts_views: Per-view predicted pointmaps.
        gt_pts_views: Per-view GT pointmaps.
        valid_masks: Per-view valid masks, used as Procrustes weights.

    Returns:
        Per-view predicted pointmaps after rigid alignment to GT.
    """
    pred_pts_views_aligned = []
    for pred_pts, gt_pts, valid_mask in zip(pred_pts_views, gt_pts_views, valid_masks):
        batch_size = len(pred_pts)
        flat_pred = pred_pts.reshape(batch_size, -1, 3)
        flat_gt = gt_pts.reshape(batch_size, -1, 3)
        flat_valid = valid_mask.reshape(batch_size, -1).float()
        pred_aligned, _ = procrustes_alignment(flat_pred, flat_gt, weights=flat_valid)
        pred_pts_views_aligned.append(pred_aligned.reshape_as(pred_pts))

    return pred_pts_views_aligned


def pointmap_alignment(
    views: Sequence[Dict[str, Any]],
    preds: Sequence[Dict[str, torch.Tensor]],
    norm_mode: str = "avg_dis",
) -> Tuple[
    List[Float[torch.Tensor, "batch height width xyz=3"]],
    List[Float[torch.Tensor, "batch height width xyz=3"]],
    List[Bool[torch.Tensor, "batch height width"]],
]:
    """Project GT to view 0, then normalize GT and predictions by their scale.

    GT and predictions are each divided by their own average point norm over the
    valid pixels of all views.

    Args:
        views: Per-view GT dictionaries with "pts3d" (B, H, W, 3) in a shared world
            frame, "camera_pose" (B, 4, 4) c2w and "valid_mask" (B, H, W).
        preds: Per-view prediction dictionaries with "pts3d" (B, H, W, 3) in the
            first-view frame, and optionally a per-sample "metric_scaling_factor",
            which is undone before normalizing.
        norm_mode: Normalization mode. Only ``avg_dis`` is supported.

    Returns:
        gt_pts_views: Normalized GT pointmaps in the first-view frame.
        pred_pts_views: Normalized predicted pointmaps.
        valid_masks: Per-view valid masks.
    """
    if norm_mode != "avg_dis":
        raise ValueError(f"Only norm_mode='avg_dis' is supported, got {norm_mode!r}")

    # Project GT points in first view frame.
    gt_pts_views, valid_masks = project_reference_frame_gt(views)

    # Undo the metric scaling of predictions that provide one.
    pred_pts_views = []
    for pred in preds:
        pred_pts = pred["pts3d"]
        if "metric_scaling_factor" in pred:
            pred_pts = pred_pts / _view_scale_factor(
                pred["metric_scaling_factor"],
                pred_pts,
            )
        pred_pts_views.append(pred_pts)

    # Normalize pred and GT separately by their average distance over valid points.
    gt_pts_views = normalize_pointmaps_by_avg_distance(
        gt_pts_views,
        valid_masks,
        norm_mode=norm_mode,
    )
    pred_pts_views = normalize_pointmaps_by_avg_distance(
        pred_pts_views,
        valid_masks,
        norm_mode=norm_mode,
    )
    return gt_pts_views, pred_pts_views, valid_masks
