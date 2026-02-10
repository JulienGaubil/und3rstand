"""Metrics for evaluating pointmap predictions."""

import sys
import torch

from typing import Any, Dict, Tuple

sys.path.append(str("thirdp/mast3r"))
sys.path.append(str("thirdp/mast3r/dust3r"))

from thirdp.mast3r.dust3r.dust3r.losses import L21, Regr3D_ScaleShiftInv
from src.utils.geometry import procrustes_alignment


class PointmapError(Regr3D_ScaleShiftInv):
    """Scale-shift invariant pointmap error with optional Procrustes alignment.

    Extends DUSt3R's Regr3D_ScaleShiftInv to optionally apply Procrustes alignment
    before computing the error, which removes rigid transformation differences.

    Attributes:
        procrustes_align: Whether to apply Procrustes alignment before error computation.
    """

    def __init__(
        self, criterion: type, procrustes_align: bool = False, **kwargs: Any
    ) -> None:
        """Initialize the pointmap error metric.

        Args:
            criterion: Loss criterion class (e.g., L21).
            procrustes_align: Whether to align predictions to GT using Procrustes fitting.
            **kwargs: Additional arguments passed to Regr3D_ScaleShiftInv.
        """
        super().__init__(criterion, **kwargs)

        self.procrustes_align = procrustes_align

    def get_all_pts3d(
        self,
        gt1: Dict[str, Any],
        gt2: Dict[str, Any],
        pred1: Dict[str, torch.Tensor],
        pred2: Dict[str, torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict,
    ]:
        """Get all 3D points with optional Procrustes alignment.

        Args:
            gt1: Ground truth for view 1.
            gt2: Ground truth for view 2.
            pred1: Predictions for view 1.
            pred2: Predictions for view 2.

        Returns:
            Tuple of (gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, monitoring).
        """
        gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, monitoring = (
            super().get_all_pts3d(gt1, gt2, pred1, pred2)
        )
        if self.procrustes_align:
            # Use valid mask as weights in order not to take into account invalid points.
            valid_mask1 = mask1
            valid_mask2 = mask2
            weights1 = valid_mask1.float()
            weights2 = valid_mask2.float()

            # Align predictions to GT with Procrustes fit.
            B, H, W = gt_pts1.shape[:3]
            pred_pts_aligned1, transform1 = procrustes_alignment(
                pred_pts1.reshape(B, H * W, 3),
                gt_pts1.reshape(B, H * W, 3),
                weights=weights1.reshape(B, H * W),
            )
            pred_pts_aligned2, transform2 = procrustes_alignment(
                pred_pts2.reshape(B, H * W, 3),
                gt_pts2.reshape(B, H * W, 3),
                weights=weights2.reshape(B, H * W),
            )
            pred_pts1 = pred_pts_aligned1.reshape(B, H, W, 3)
            pred_pts2 = pred_pts_aligned2.reshape(B, H, W, 3)

        return gt_pts1, gt_pts2, pred_pts1, pred_pts2, mask1, mask2, monitoring

    def forward(
        self,
        view1: Dict[str, Any],
        view2: Dict[str, Any],
        pred1: Dict[str, torch.Tensor],
        pred2: Dict[str, torch.Tensor],
    ) -> Tuple[Any, Dict[str, Any]]:
        """Compute the pointmap error for a pair of views.

        Args:
            view1: Ground truth dictionary for view 1.
            view2: Ground truth dictionary for view 2.
            pred1: Predictions for view 1.
            pred2: Predictions for view 2.

        Returns:
            Tuple of (loss, details) where details contains per-view metrics.
        """
        pred2_loss = {
            "pts3d_in_other_view": pred2["pts3d"],
            "conf": pred2["conf"],
        }

        loss, details = super().forward(view1, view2, pred1, pred2_loss)

        if self.procrustes_align:
            details_procrustes = {}
            for k in details:
                details_procrustes[f"Procrustes_{k}"] = details[k]
            details = details_procrustes

        return loss, details


def evaluate_pointmap(
    view1: Dict[str, Any],
    view2: Dict[str, Any],
    pred1: Dict[str, torch.Tensor],
    pred2: Dict[str, torch.Tensor],
    procrustes_align: bool = False,
) -> Dict[str, torch.Tensor]:
    """Evaluate pointmap predictions against ground truth.

    Computes scale-shift invariant error metrics, optionally with Procrustes alignment.

    Args:
        view1: Ground truth dictionary for view 1.
        view2: Ground truth dictionary for view 2.
        pred1: Predictions for view 1 (contains pts3d, conf).
        pred2: Predictions for view 2 (contains pts3d, conf).
        procrustes_align: Whether to also compute Procrustes-aligned metrics.

    Returns:
        Dictionary mapping metric names to per-sample error tensors.
    """
    criterion = PointmapError(L21, gt_scale=True, procrustes_align=False)
    criterion = criterion.with_reduction(mode="none")

    # Compute metrics.
    ((view1_loss, view1_mask), (view2_loss, view2_mask)), _ = criterion(
        view1, view2, pred1, pred2
    )
    details = {
        "Regr3D_ScaleShiftInv_pts3d_1": view1_loss.cpu(),
        "Regr3D_ScaleShiftInv_pts3d_2": view2_loss.cpu(),
    }

    # Compute Procrustes alignment metrics.
    if procrustes_align:
        criterion_procrustes = PointmapError(L21, gt_scale=True, procrustes_align=True)
        criterion_procrustes = criterion_procrustes.with_reduction(mode="none")

        # Compute metrics after Procrustes alignment.
        (
            (view1_loss_procrustes, view1_mask_procrustes),
            (view2_loss_procrustes, view2_mask_procrustes),
        ), _ = criterion_procrustes(view1, view2, pred1, pred2)
        details.update(
            {
                "Procrustes_Regr3D_ScaleShiftInv_pts3d_1": view1_loss_procrustes.cpu(),
                "Procrustes_Regr3D_ScaleShiftInv_pts3d_2": view2_loss_procrustes.cpu(),
            }
        )

    return details
