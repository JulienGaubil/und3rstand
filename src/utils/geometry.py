"""Geometry utilities."""

import torch

from jaxtyping import Float
from typing import Tuple


def procrustes_alignment(
    source: Float[torch.Tensor, "*batch num_points 3"],
    target: Float[torch.Tensor, "*batch num_points 3"],
    weights: Float[torch.Tensor, "*batch num_points"] | None = None,
) -> Tuple[
    Float[torch.Tensor, "*batch num_points 3"], Float[torch.Tensor, "*batch 4 4"]
]:
    """
    Align source point cloud to target point cloud using Procrustes alignment (rigid transformation).

    Finds the rigid transformation (rotation + translation) that minimizes the weighted
    squared distance between transformed source points and target points.

    Based on "Least-Squares Rigid Motion Using SVD" by Olga Sorkine-Hornung and Michael Rabinovich.
    https://igl.ethz.ch/projects/ARAP/svd_rot.pdf

    Adapted from flowmap: dust3r/thirdp/diffmap/ldm/thirdp/flowmap/flowmap/model/procrustes.py

    Args:
        source: Source point cloud of shape (*batch, num_points, 3).
        target: Target point cloud of shape (*batch, num_points, 3).
        weights: Optional weights for each point correspondence of shape (*batch, num_points).
                 If None, uniform weights are used.

    Returns:
        aligned_source: Source points transformed to align with target, shape (*batch, num_points, 3).
        transform: The 4x4 rigid transformation matrix that aligns source to target, shape (*batch, 4, 4).
                   Apply as: aligned = (transform @ homogeneous_source.T).T
    """
    device = source.device
    dtype = source.dtype
    *batch, num_points, _ = source.shape

    # Default to uniform weights if not provided.
    if weights is None:
        weights = torch.ones(*batch, num_points, device=device, dtype=dtype)

    # Normalize weights.
    weights_sum = weights.sum(dim=-1, keepdim=True) + 1e-8
    weights_normalized = weights / weights_sum

    # 1. Compute weighted centroids.
    source_centroid = (weights_normalized[..., None] * source).sum(
        dim=-2
    )  # (*batch, 3)
    target_centroid = (weights_normalized[..., None] * target).sum(
        dim=-2
    )  # (*batch, 3)

    # 2. Center the point clouds.
    source_centered = source - source_centroid[..., None, :]  # (*batch, num_points, 3)
    target_centered = target - target_centroid[..., None, :]  # (*batch, num_points, 3)

    # 3. Compute the 3x3 covariance matrix: H = sum_i(w_i * target_i * source_i^T).
    covariance = (target_centered * weights[..., None]).transpose(
        -1, -2
    ) @ source_centered  # (*batch, 3, 3)

    # 4. SVD to find optimal rotation.
    u, _, vt = torch.linalg.svd(covariance)

    # Handle reflection case: ensure proper rotation (det = 1, not -1).
    s = torch.eye(3, dtype=dtype, device=device)
    s = s.expand(*batch, 3, 3).contiguous()
    s[..., 2, 2] = (u.det() * vt.det()).sign()

    # Rotation matrix: R = U @ S @ V^T.
    rotation = u @ s @ vt  # (*batch, 3, 3)

    # 5. Compute translation: t = target_centroid - R @ source_centroid.
    translation = target_centroid - torch.einsum(
        "...ij,...j->...i", rotation, source_centroid
    )  # (*batch, 3)

    # 6. Compose into 4x4 transformation matrix.
    transform = (
        torch.eye(4, dtype=dtype, device=device).expand(*batch, 4, 4).contiguous()
    )  # (*batch, 4, 4)
    transform[..., :3, :3] = rotation
    transform[..., :3, 3] = translation

    # 7. Apply transformation to source points.
    aligned_source = (
        torch.einsum("...ij,...nj->...ni", rotation, source) + translation[..., None, :]
    )

    return aligned_source, transform
