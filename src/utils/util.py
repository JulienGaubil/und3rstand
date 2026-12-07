"""Small helpers shared across the repo: masked means and batch preparation."""

import sys
import torch

from jaxtyping import Bool, Float
from typing import List, Sequence, Dict, Any

sys.path.append(str("thirdp/mast3r"))
sys.path.append(str("thirdp/mast3r/dust3r"))

from thirdp.mast3r.dust3r.dust3r.inference import make_batch_symmetric

# Non-tensor (or CPU-only) view fields that are not moved to the device.
_HOST_KEYS = {"depthmap", "dataset", "label", "instance", "idx", "true_shape", "rng"}


def masked_mean(
    x: Float[torch.Tensor, "..."],
    mask: Bool[torch.Tensor, "..."] | None,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = True,
    ignore_nonfinite: bool = False,
    empty_value: float = 0.0,
) -> Float[torch.Tensor, "..."]:
    """Masked average of a tensor.

    Args:
        x: Tensor to average.
        mask: Valid entries of `x`, with the same shape. All entries if None.
        dim: Dimensions to average over. All dimensions if None.
        keepdim: Whether to keep the reduced dimensions.
        ignore_nonfinite: Also exclude the NaN and infinite entries of `x`.
        empty_value: Value of the averages without any valid entry.

    Returns:
        Masked average of the tensor.
    """
    if mask is None and not ignore_nonfinite:
        return x.mean(dim=dim, keepdim=keepdim)

    # Define validity mask.
    valid = torch.ones_like(x, dtype=torch.bool) if mask is None else mask
    valid = valid.to(device=x.device, dtype=torch.bool)
    if ignore_nonfinite:
        valid = valid & torch.isfinite(x)

    # Average valid values.
    num_valid = valid.sum(dim=dim, keepdim=True)
    mask_mean = torch.where(valid, x, torch.zeros_like(x)).sum(
        dim=dim, keepdim=True
    ) / num_valid.clamp(min=1).to(x.dtype)
    mask_mean = torch.where(
        num_valid > 0, mask_mean, torch.full_like(mask_mean, empty_value)
    )

    if not keepdim:
        mask_mean = mask_mean.squeeze(dim)

    return mask_mean


def _move_views_to_device(
    views: List[Dict[str, Any]],
    device: int | torch.device,
    host_keys: set[str],
) -> List[Dict[str, Any]]:
    """Move every view field except `host_keys` to `device`, in place."""
    for view in views:
        for name in view.keys():
            if name not in host_keys:
                view[name] = view[name].to(device, non_blocking=True)
    return views


def is_mapanything_batch(batch: Any) -> bool:
    """Whether a batch comes from the MapAnything benchmark loaders."""
    return (
        isinstance(batch, (list, tuple))
        and len(batch) >= 2
        and isinstance(batch[0], dict)
        and "data_norm_type" in batch[0]
    )


def prepare_batch(
    batch: Sequence[Dict[str, Any]],
    rank: int | torch.device,
    make_symmetric: bool = True,
) -> List[Dict[str, Any]]:
    """Prepare a batch of views and move tensors to device.

    Args:
        batch: Per-view dictionaries collated by the dataloader.
        rank: Device or device index to move the tensors to.
        make_symmetric: Whether to symmetrize 2-view batches as in DUSt3R, by
            concatenating the swapped pair (view2, view1) along the batch axis.

    Returns:
        List of per-view dictionaries with tensors on device.
    """
    batch = list(batch)
    host_keys = _HOST_KEYS
    if is_mapanything_batch(batch):
        # Prepare MapAnything benchmark views as MapAnything's benchmark does.
        for view in batch:
            view["idx"] = view["idx"][2:]
        host_keys = _HOST_KEYS | {"data_norm_type"}
    if make_symmetric and len(batch) == 2:
        batch = list(make_batch_symmetric(batch))
    return _move_views_to_device(batch, rank, host_keys)
