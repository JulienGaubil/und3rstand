"""Utility functions for model feature processing."""

import torch
import einops as E
import torch.nn as nn

from typing import Iterator, Literal
from contextlib import contextmanager
from jaxtyping import Float


class OptionalMLP(nn.Module):
    """An MLP residual branch whose parameters can be permanently removed.

    When disabled, the original MLP is not retained as a child module, so its
    parameters do not contribute to the model's parameter count or memory use.
    Returning zero makes the surrounding residual update ``x + mlp(...)`` an
    identity operation.
    """

    def __init__(self, mlp: nn.Module, enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.mlp = mlp
        else:
            del mlp

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        """Accept checkpoints saved before MLPs were wrapped."""
        if self.enabled:
            for key in self.mlp.state_dict():
                old_key = prefix + key
                new_key = prefix + "mlp." + key
                if old_key in state_dict and new_key not in state_dict:
                    state_dict[new_key] = state_dict.pop(old_key)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x) if self.enabled else torch.zeros_like(x)


def tokens_to_output(
    output_type: Literal["cls", "gap", "patch", "patch-cls"],
    patch_tokens: Float[torch.Tensor, "batch tokens channel"],
    cls_token: torch.Tensor | None,
    feat_hw: tuple[int, int],
) -> Float[torch.Tensor, "batch channel grid_height grid_width"]:
    """Convert transformer tokens to spatial feature maps.

    Borrowed from Probe3D: https://github.com/mbanani/probe3d/blob/main/evals/models/utils.py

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


@contextmanager
def tf32_matmul(enabled: bool = True) -> Iterator[None]:
    """Set TF32 matmuls (as used by DUSt3R and CroCo) within a block or function."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
