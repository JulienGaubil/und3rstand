"""Confidence-weighted pointmap loss used to train the probes."""

from __future__ import annotations

import sys
import torch
import torch.nn as nn

from copy import deepcopy
from typing import Dict, Any, Sequence

sys.path.append(str("thirdp/mast3r"))
sys.path.append(str("thirdp/mast3r/dust3r"))

from src.utils.normalization import pointmap_alignment
from thirdp.mast3r.dust3r.dust3r.losses import L21


class PointmapLoss(nn.Module):
    """Confidence-weighted n-view pointmap loss.

    All views are compared in the reference frame of view 0.
    The normalization is fitted jointly on all views at once.
    """

    def __init__(self, alpha: float = 0.2, norm_mode: str = "avg_dis") -> None:
        """Initialize the n-view pointmap loss.

        Args:
            alpha: Confidence regularization weight.
            norm_mode: DUSt3R point normalization mode.
        """
        super().__init__()
        self.alpha = alpha
        self.norm_mode = norm_mode
        self.criterion = deepcopy(L21)
        self.criterion.reduction = "none"

    def forward(
        self,
        views: Sequence[Dict[str, Any]],
        preds: Sequence[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute the n-view pointmap loss.

        Args:
            views: Per-view GT dictionaries. ``camera_pose`` is c2w and ``pts3d``
                is in a shared world frame.
            preds: Either a prediction dictionary with a "pointmaps" entry or a
                per-view pointmap prediction sequence. Predicted ``pts3d`` values
                are expected in the first-view frame.

        Returns:
            Scalar n-view pointmap loss.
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

        # Project GT to the first view and normalize preds and GT by average norm.
        gt_pts_views, pred_pts_views, valid_masks = pointmap_alignment(
            views,
            preds,
            self.norm_mode,
        )

        # Compute confidence-weighted loss.
        pred_conf_views = [pred["conf"] for pred in preds]
        total_loss = pred_pts_views[0].new_zeros(())
        for gt_pts, pred_pts, pred_conf, valid_mask in zip(
            gt_pts_views,
            pred_pts_views,
            pred_conf_views,
            valid_masks,
        ):
            point_loss = self.criterion(pred_pts[valid_mask], gt_pts[valid_mask])
            if point_loss.numel() == 0:
                continue

            conf = pred_conf[valid_mask]
            conf_loss = point_loss * conf - self.alpha * torch.log(conf)
            total_loss = total_loss + conf_loss.mean()

        return total_loss
