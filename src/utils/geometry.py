"""Geometry utilities: Procrustes alignment, reprojection and GT correspondences."""

import torch

from typing import Tuple
from jaxtyping import Float, Int, Bool


def procrustes_alignment(
    source: Float[torch.Tensor, "*batch num_points 3"],
    target: Float[torch.Tensor, "*batch num_points 3"],
    weights: Float[torch.Tensor, "*batch num_points"] | None = None,
) -> Tuple[
    Float[torch.Tensor, "*batch num_points 3"], Float[torch.Tensor, "*batch 4 4"]
]:
    """Align a source point cloud to a target point cloud with a rigid transform.

    Finds the rotation and translation that minimize the weighted squared distance
    between transformed source points and target points, following
    "Least-Squares Rigid Motion Using SVD" (Sorkine-Hornung and Rabinovich,
    https://igl.ethz.ch/projects/ARAP/svd_rot.pdf).

    Adapted from: https://github.com/dcharatan/flowmap

    Args:
        source: Source point cloud.
        target: Target point cloud.
        weights: Optional per-correspondence weights. Uniform if None.

    Returns:
        aligned_source: Source points aligned to the target.
        transform: The 4x4 rigid transform that aligns source to target, applied
            as ``aligned = (transform @ homogeneous_source.T).T``.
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


def world_to_local_points(
    world_pts: Float[torch.Tensor, "*batch height width xyz=3"],
    c2w: Float[torch.Tensor, "*batch 4 4"],
) -> Float[torch.Tensor, "*batch height width xyz=3"]:
    """Transform pointmaps from world coordinates to camera coordinates.

    Args:
        world_pts: Pointmaps in world coordinates.
        c2w: Camera-to-world poses of the target cameras.

    Returns:
        Pointmaps in the camera coordinates of `c2w`, in float64.
    """
    world_pts = world_pts.to(torch.float64)
    c2w = c2w.to(torch.float64)
    rotation = c2w[..., :3, :3]
    translation = c2w[..., :3, 3]

    return (
        torch.einsum("...xyj,...jk->...xyk", world_pts, rotation)
        + (-torch.einsum("...ij,...j->...i", rotation.transpose(-1, -2), translation))[
            ..., None, None, :
        ]
    )


def local_to_pixel(
    local_pts: Float[torch.Tensor, "*batch height width xyz=3"],
    intrinsics: Float[torch.Tensor, "*batch 3 3"],
) -> Tuple[
    Int[torch.Tensor, "*batch height width row_col=2"],
    Float[torch.Tensor, "*batch height width"],
]:
    """Project pointmaps in camera coordinates to rounded pixel coordinates.

    Args:
        local_pts: Pointmaps in camera coordinates.
        intrinsics: Pinhole intrinsics of the cameras.

    Returns:
        pixel_coordinates: Rounded (row, col) pixel of each point, -1 for points
            behind the camera or with a non-finite projection. Points may project
            outside the image bounds.
        depths: Depth of each point along the camera axis.
    """
    # Project to camera plane.
    local_pts = local_pts.to(torch.float64)
    intrinsics = intrinsics.to(torch.float64)
    projected = torch.einsum("...ij,...xyj->...xyi", intrinsics, local_pts)
    depths = projected[..., 2]
    valid_depth = torch.isfinite(depths) & (depths > 1e-8)

    # Get uv coordinates.
    pixel_coordinates = torch.full(
        (*local_pts.shape[:-1], 2),
        -1,
        dtype=torch.int64,
        device=local_pts.device,
    )
    projected_uv = projected[..., :2] / depths[..., None]
    finite_uv = torch.isfinite(projected_uv).all(dim=-1)
    valid = valid_depth & finite_uv
    if torch.any(valid):
        uv = projected_uv[..., [1, 0]]
        pixel_coordinates[valid] = torch.round(uv[valid]).to(torch.int64)

    return pixel_coordinates, depths


def warp_pc_to_pixel(
    world_src_pcl: Float[torch.Tensor, "*batch height width xyz=3"],
    c2w_trgt: Float[torch.Tensor, "*batch 4 4"],
    k_trgt: Float[torch.Tensor, "*batch 3 3"],
) -> Int[torch.Tensor, "*batch height width row_col=2"]:
    """Project the pointmap of a source view into the pixel grid of a target view.

    Args:
        world_src_pcl: Source-view pointmaps in world coordinates.
        c2w_trgt: Camera-to-world poses of the target views.
        k_trgt: Intrinsics of the target views.

    Returns:
        For each source pixel, the rounded (row, col) target pixel its point projects
        to, -1 when it does not project in front of the target camera.
    """
    pts3d_trgt = world_to_local_points(world_src_pcl, c2w_trgt)
    pixel_coordinates_warped, _ = local_to_pixel(pts3d_trgt, k_trgt)

    return pixel_coordinates_warped


def mutual_correspondence_masks_from_maps(
    view1_map: Int[torch.Tensor, "batch height1 width1 row_col=2"],
    view2_map: Int[torch.Tensor, "batch height2 width2 row_col=2"],
    valid_mask1: Bool[torch.Tensor, "batch height1 width1"] | None = None,
    valid_mask2: Bool[torch.Tensor, "batch height2 width2"] | None = None,
    tolerance_px: int = 0,
    filter_out_of_bounds: bool = True,
) -> Tuple[
    Bool[torch.Tensor, "batch height1 width1"],
    Bool[torch.Tensor, "batch height2 width2"],
]:
    """Find the pixels of view 1 whose correspondence in view 2 maps back to them.

    A view 1 pixel is kept if its view 2 pixel is valid and maps back to it within
    `tolerance_px` (round-trip check), starting from view 1.

    Args:
        view1_map: For each view 1 pixel, its (row, col) pixel in view 2, e.g. from
            `warp_pc_to_pixel`.
        view2_map: For each view 2 pixel, its (row, col) pixel in view 1.
        valid_mask1: Valid view 1 pixels. All pixels if None.
        valid_mask2: Valid view 2 pixels. All pixels if None.
        tolerance_px: Allowed round-trip error, in pixels along each axis.
        filter_out_of_bounds: Reject view 1 pixels that map outside view 2. If
            False, clamp them to the view 2 image bounds instead.

    Returns:
        mask1: View 1 pixels with a mutual correspondence.
        mask2: View 2 pixels that these view 1 pixels map to.
    """
    batch_size, h1, w1, _ = view1_map.shape
    h2, w2 = view2_map.shape[1:3]
    device = view1_map.device

    if valid_mask1 is None:
        valid_mask1 = torch.ones((batch_size, h1, w1), dtype=torch.bool, device=device)
    if valid_mask2 is None:
        valid_mask2 = torch.ones((batch_size, h2, w2), dtype=torch.bool, device=device)

    # Row and column index of each view 1 pixel, to check the round trip against.
    ii = torch.arange(h1, device=device).view(1, h1, 1).expand(batch_size, -1, w1)
    jj = torch.arange(w1, device=device).view(1, 1, w1).expand(batch_size, h1, -1)
    mask1 = torch.zeros((batch_size, h1, w1), dtype=torch.bool, device=device)
    mask2 = torch.zeros((batch_size, h2, w2), dtype=torch.bool, device=device)
    tol = max(0, int(tolerance_px))

    for batch_idx in range(batch_size):
        # Forward step: the view 2 pixel (u, v) of each view 1 pixel.
        u = view1_map[batch_idx, ..., 0]
        v = view1_map[batch_idx, ..., 1]
        valid_map = (u >= 0) & (u < h2) & (v >= 0) & (v < w2)
        if filter_out_of_bounds:
            target_u = u
            target_v = v
            corr_mask = valid_mask1[batch_idx] & valid_map
        else:
            target_u = u.clamp(min=0, max=h2 - 1)
            target_v = v.clamp(min=0, max=w2 - 1)
            corr_mask = valid_mask1[batch_idx]
        if not torch.any(corr_mask):
            continue

        # Keep the view 1 pixels whose view 2 pixel is valid.
        corr_mask = corr_mask & torch.zeros_like(corr_mask).masked_scatter(
            corr_mask,
            valid_mask2[batch_idx, target_u[corr_mask], target_v[corr_mask]],
        )
        if not torch.any(corr_mask):
            continue

        # Backward step: map these view 2 pixels back to view 1.
        xy_back = view2_map[batch_idx, target_u[corr_mask], target_v[corr_mask]]
        x = torch.full((h1, w1), -1, dtype=torch.int64, device=device)
        y = torch.full((h1, w1), -1, dtype=torch.int64, device=device)
        x[corr_mask] = xy_back[:, 0]
        y[corr_mask] = xy_back[:, 1]

        # Mutual if the round trip lands within the tolerance of the starting pixel.
        mutual = (
            corr_mask
            & ((x - ii[batch_idx]).abs() <= tol)
            & ((y - jj[batch_idx]).abs() <= tol)
        )
        if not torch.any(mutual):
            continue

        # Mark the mutual view 1 pixels and the view 2 pixels they map to.
        mask1[batch_idx] = mutual
        mask2[batch_idx, target_u[mutual], target_v[mutual]] = True

    return mask1, mask2


def symmetric_mutual_correspondence_masks_from_maps(
    view1_map: Int[torch.Tensor, "batch height1 width1 row_col=2"],
    view2_map: Int[torch.Tensor, "batch height2 width2 row_col=2"],
    valid_mask1: Bool[torch.Tensor, "batch height1 width1"] | None = None,
    valid_mask2: Bool[torch.Tensor, "batch height2 width2"] | None = None,
    tolerance_px: int = 0,
    filter_out_of_bounds: bool = True,
) -> Tuple[
    Bool[torch.Tensor, "batch height1 width1"],
    Bool[torch.Tensor, "batch height2 width2"],
]:
    """Find the pixels of both views that have a mutual correspondence.

    Unions the masks of `mutual_correspondence_masks_from_maps` starting from view 1
    and from view 2. A single direction leaves holes in the other view's mask, since
    several pixels can round to the same target pixel.

    Args:
        view1_map: For each view 1 pixel, its (row, col) pixel in view 2.
        view2_map: For each view 2 pixel, its (row, col) pixel in view 1.
        valid_mask1: Valid view 1 pixels. All pixels if None.
        valid_mask2: Valid view 2 pixels. All pixels if None.
        tolerance_px: Allowed round-trip error, in pixels along each axis.
        filter_out_of_bounds: Reject pixels that map outside the other view. If
            False, clamp them to its image bounds instead.

    Returns:
        mask1: View 1 pixels with a mutual correspondence.
        mask2: View 2 pixels with a mutual correspondence.
    """
    mask1_forward, mask2_forward = mutual_correspondence_masks_from_maps(
        view1_map=view1_map,
        view2_map=view2_map,
        valid_mask1=valid_mask1,
        valid_mask2=valid_mask2,
        tolerance_px=tolerance_px,
        filter_out_of_bounds=filter_out_of_bounds,
    )
    mask2_backward, mask1_backward = mutual_correspondence_masks_from_maps(
        view1_map=view2_map,
        view2_map=view1_map,
        valid_mask1=valid_mask2,
        valid_mask2=valid_mask1,
        tolerance_px=tolerance_px,
        filter_out_of_bounds=filter_out_of_bounds,
    )

    return mask1_forward | mask1_backward, mask2_forward | mask2_backward


def warp_field(
    src_field: Float[torch.Tensor, "batch height width channel"],
    trgt_2_src_map: Int[torch.Tensor, "batch height width row_col=2"],
    trgt_stereo_mask: Bool[torch.Tensor, "batch height width"],
) -> Float[torch.Tensor, "batch height width channel"]:
    """Warp a pixel field from a source view to a target view.

    Args:
        src_field: Pixel field defined on the source view.
        trgt_2_src_map: For each target pixel, the (row, col) coordinates of the
            corresponding source pixel.
        trgt_stereo_mask: True for target pixels visible in both views.

    Returns:
        Source field warped to the target view, NaN outside the stereo mask.
    """
    warped = torch.full_like(src_field, torch.nan)
    batch_idx = torch.arange(src_field.shape[0], device=src_field.device)[
        :, None, None
    ].expand_as(trgt_stereo_mask)

    # Populate warped field.
    rows = trgt_2_src_map[..., 0].clamp(0, src_field.shape[1] - 1)
    cols = trgt_2_src_map[..., 1].clamp(0, src_field.shape[2] - 1)
    warped[trgt_stereo_mask] = src_field[
        batch_idx[trgt_stereo_mask], rows[trgt_stereo_mask], cols[trgt_stereo_mask]
    ]

    return warped
