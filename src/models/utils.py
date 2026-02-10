"""Utility functions for model feature processing.

Borrowed from Probe3D: https://github.com/mbanani/probe3d/blob/main/evals/models/utils.py
"""

import torch
import einops as E

from typing import Literal
from jaxtyping import Float


def tokens_to_output(
    output_type: Literal["cls", "gap", "patch", "patch-cls"],
    patch_tokens: Float[torch.Tensor, "batch tokens channel"],
    cls_token: torch.Tensor | None,
    feat_hw: tuple[int, int],
) -> Float[torch.Tensor, "batch channel grid_height grid_width"]:
    """Convert transformer tokens to spatial feature maps.

    Args:
        output_type: Type of output to produce:
            - "cls": Use only the CLS token (global feature).
            - "gap": Global average pooling over patch tokens.
            - "patch": Reshape patch tokens to spatial grid.
            - "patch-cls": Concatenate patch tokens with broadcasted CLS token.
        patch_tokens: Patch tokens of shape (B, N_tokens, C).
        cls_token: Optional CLS token of shape (B, C).
        feat_hw: Tuple of (height, width) for reshaping patch tokens.

    Returns:
        Spatial feature map of shape (B, C, H, W).
    """
    if output_type == "cls":
        assert cls_token is not None
        output = cls_token
    elif output_type == "gap":
        output = patch_tokens.mean(dim=1)
    elif output_type == "patch":
        h, w = feat_hw
        patch_tokens = E.rearrange(patch_tokens, "b (h w) c -> b c h w", h=h, w=w)
        output = patch_tokens.contiguous()
    elif output_type == "patch-cls":
        assert cls_token is not None
        h, w = feat_hw
        patch_tokens = E.rearrange(patch_tokens, "b (h w) c -> b c h w", h=h, w=w)
        cls_token = cls_token[:, :, None, None].repeat(1, 1, h, w)
        output = torch.cat((patch_tokens, cls_token), dim=1).contiguous()
    else:
        raise ValueError(f"Invalid output type: {output_type}")

    return output
