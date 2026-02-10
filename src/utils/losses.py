"""Loss functions for pointmap prediction training."""

import sys
import torch
import torch.nn as nn

from typing import Dict, Any

sys.path.append(str("thirdp/mast3r"))
sys.path.append(str("thirdp/mast3r/dust3r"))

from thirdp.mast3r.dust3r.dust3r.losses import L21, ConfLoss, Regr3D


class PointmapLoss(nn.Module):
    """Confidence-weighted regression loss for pointmap prediction.

    Wraps DUSt3R's ConfLoss with Regr3D criterion for training pointmap probes.
    The loss weights per-pixel regression errors by learned confidence scores.
    """

    def __init__(self, alpha: float = 0.2, norm_mode: str = "avg_dis") -> None:
        """Initialize the pointmap loss.

        Args:
            alpha: Confidence loss weight controlling the confidence regularization.
            norm_mode: Normalization mode for 3D point regression ("avg_dis" or "none").
        """
        super().__init__()

        self.criterion = ConfLoss(Regr3D(L21, norm_mode=norm_mode), alpha=alpha)

    def forward(
        self,
        view1: Dict[str, Any],
        view2: Dict[str, Any],
        pred1: Dict[str, torch.Tensor],
        pred2: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute the pointmap loss for a pair of views.

        Args:
            view1: Ground truth dictionary for view 1 (contains pts3d, valid_mask, etc.).
            view2: Ground truth dictionary for view 2.
            pred1: Predictions for view 1 (contains pts3d, conf).
            pred2: Predictions for view 2 (contains pts3d, conf).

        Returns:
            Scalar loss tensor.
        """
        pred2_loss = {
            "pts3d_in_other_view": pred2["pts3d"],
            "conf": pred2["conf"],
        }

        loss, details = self.criterion(view1, view2, pred1, pred2_loss)

        return loss
