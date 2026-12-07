"""Probe heads mapping patch features to dense per-pixel predictions."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from jaxtyping import Float
from typing import Sequence, List


def make_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    num_layers: int,
) -> nn.Module:
    """Build an MLP with ReLU activations and a constant hidden dimension.

    Args:
        input_dim: Input feature dimension.
        output_dim: Output feature dimension.
        hidden_dim: Hidden layer dimension.
        num_layers: Number of linear layers. A single layer gives a linear map.

    Returns:
        The MLP module.
    """
    if num_layers == 1:
        mlp = [nn.Linear(input_dim, output_dim)]
    else:
        mlp = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        ]
        for _ in range(num_layers - 2):
            mlp.append(nn.Linear(hidden_dim, hidden_dim))
            mlp.append(nn.ReLU())
        mlp.append(nn.Linear(hidden_dim, output_dim))

    return nn.Sequential(*mlp)


class MLPHead(nn.Module):
    """MLP for dense pixel prediction from patch tokens."""

    def __init__(
        self,
        input_dim: int | Sequence[int],
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        patch_size: int = 16,
    ) -> None:
        """Initialize the MLP probe.

        Args:
            input_dim: Input feature dimension from backbone.
            hidden_dim: Hidden layer dimension.
            output_dim: Output dimension.
            num_layers: Number of linear layers in the MLP.
            patch_size: Backbone patch size, used for pixel shuffle upsampling.
        """
        super().__init__()
        self.patch_size = patch_size

        if not isinstance(input_dim, int):
            assert len(input_dim) == 1
            input_dim = input_dim[0]
        mlp_output_dim = output_dim * (patch_size**2)
        self.proj = make_mlp(input_dim, mlp_output_dim, hidden_dim, num_layers)

        self.norm = nn.LayerNorm(input_dim)

    def forward(
        self,
        input_tokens: List[Float[torch.Tensor, "batch channel grid_height grid_width"]],
    ) -> Float[torch.Tensor, "batch channel height width"]:
        """Forward pass through MLP with pixel shuffle upsampling.

        Args:
            input_tokens: Single-element list with patch-level features of shape
                (B, C, H_grid, W_grid).

        Returns:
            Pixel-level predictions of shape (B, C_out, H, W).
        """
        if len(input_tokens) != 1:
            raise ValueError(
                f"{len(input_tokens)} block embeddings provided, should be 1."
            )
        input_tokens = input_tokens[0]
        input_tokens = input_tokens.permute(0, 2, 3, 1)

        feats = self.norm(input_tokens)
        feats = self.proj(feats)  # (B, patch_size**2 * C_out, H // patch_size, W // patch_size)
        feats = feats.permute(0, 3, 1, 2)
        preds = F.pixel_shuffle(feats, self.patch_size)  # (B, C_out, H, W)

        return preds
