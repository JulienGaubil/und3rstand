#!/usr/bin/env python3
"""Interactive viewer for layer-wise pointmap probe predictions.

`ProbeViewerAPI` runs a backbone and its probes on a stereo batch and serves the
pointmaps of every main-stream layer and of the final reconstruction, with
GT pointmaps, cameras, correspondences, Procrustes alignment and per-layer
errors when GT is given. The frontend is
`viewer/static/pointmap_viewer.js`.
"""

from __future__ import annotations

import torch
import logging
import argparse
import numpy as np

from typing import Any, Dict, List, Sequence, Tuple

from viewer.common import (
    ViewerAPI,
    ViewerServer,
    ViewerStore,
    batched,
    images_to_uint8,
    read_index,
    to_numpy,
)
from src.probes.probes import PointmapProbes
from src.utils.geometry import (
    mutual_correspondence_masks_from_maps,
    procrustes_alignment,
    warp_pc_to_pixel,
)
from src.utils.metrics import evaluate_pointmap_batch
from thirdp.mast3r.dust3r.dust3r.utils.geometry import geotrf, inv, normalize_pointcloud

logger = logging.getLogger(__name__)


# --- Store ---
def _rgb_colors(images: torch.Tensor, h: int, w: int) -> List[np.ndarray]:
    """Per-sample flattened `(H*W, 3)` uint8 colors of an image batch in [-1, 1]."""
    if images.shape[-2:] != (h, w):
        images = torch.nn.functional.interpolate(
            images, size=(h, w), mode="bilinear", align_corners=False
        )
    return [to_numpy(img.reshape(-1, 3), np.uint8) for img in images_to_uint8(images)]


def _layer_meta(model: torch.nn.Module) -> List[Dict[str, Any]]:
    """Id, display title and residual flag of every probed layer and the final head."""
    num_encoder_blocks = getattr(model, "num_encoder_blocks", None)
    layer_meta = []
    for layer in model.probed_layers:
        title = (
            layer.label[:1].upper() + layer.label[1:]
            if layer.label
            else layer.layer_id.replace("_", " ")
        )
        if num_encoder_blocks is not None:
            in_encoder = layer.block_idx < num_encoder_blocks
            block_idx = layer.block_idx - (0 if in_encoder else num_encoder_blocks)
            title += f" {'Encoder' if in_encoder else 'Decoder'} block {block_idx}"
        layer_meta.append(
            {
                "layer_id": layer.layer_id,
                "title": title,
                "is_residual": layer.is_residual,
            }
        )
    layer_meta.append(
        {
            "layer_id": "final reconstruction",
            "title": "Final Reconstruction",
            "is_residual": False,
        }
    )
    return layer_meta


def _correspondence_masks(
    views: Sequence[Dict[str, Any]], valid_masks: Sequence[torch.Tensor]
) -> List[List[np.ndarray]]:
    """Per-view, per-sample flat uint8 masks of the pixels with a mutual GT match."""
    pts1, pts2 = (batched(v["pts3d"], 3, "cpu", torch.float32) for v in views)
    pose1, pose2 = (batched(v["camera_pose"], 2, "cpu", torch.float32) for v in views)
    k1, k2 = (batched(v["camera_intrinsics"], 2, "cpu", torch.float32) for v in views)
    valid1, valid2 = (mask.cpu() for mask in valid_masks)

    # Pixel of the other view that each pixel reprojects to, kept if mutual.
    view1_map = warp_pc_to_pixel(pts1, pose2, k2)
    view2_map = warp_pc_to_pixel(pts2, pose1, k1)
    mask1, _ = mutual_correspondence_masks_from_maps(
        view1_map, view2_map, valid1, valid2, tolerance_px=10
    )

    # View 2 pixels matched by the view 1 pixels of `mask1`.
    mask2 = torch.zeros_like(valid2)
    batch_idx, rows, cols = mask1.nonzero(as_tuple=True)
    matches = view1_map[batch_idx, rows, cols]
    mask2[batch_idx, matches[:, 0], matches[:, 1]] = True
    return [
        [to_numpy(m.reshape(-1), np.uint8) for m in mask] for mask in (mask1, mask2)
    ]


def _scene_extent(points: Sequence[np.ndarray]) -> float:
    """Largest bounding-box side of the finite points, 1 if degenerate."""
    points = np.concatenate(points)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        return 1.0
    extent = float((points.max(axis=0) - points.min(axis=0)).max())
    return extent if extent > 1e-8 else 1.0


# --- Inference ---
@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    probes: PointmapProbes,
    view1: Dict[str, Any],
    view2: Dict[str, Any],
    batch_index: int = 0,
) -> ViewerStore:
    """Run the backbone and probes and build the store served by the viewer.

    Only the main-stream (non-residual) layers and the final reconstruction are
    shown. Predictions are normalized by their average distance, and also
    Procrustes-aligned per view to the GT when the views contain `pts3d` and
    `camera_pose`. GT is expressed in the first camera frame and normalized
    the same way.

    Args:
        model: Backbone exposing `probed_layers` and `predict_reconstruction`.
        probes: Pointmap probes of the backbone layers.
        view1: First view batch dict, with at least "img".
        view2: Second view batch dict, with at least "img".
        batch_index: Batch element selected by default in the UI.

    Returns:
        Viewer store with per-layer points and confidences, colors and GT overlays.
    """
    views = (view1, view2)
    images = [batched(view["img"], 3) for view in views]
    device = images[0].device

    # Probe predictions at every probed layer, then the backbone's final reconstruction.
    preds = list(probes(model(*images, is_symmetrized=False)))
    preds.append(model.predict_reconstruction(*images))
    bsz, h, w, _ = preds[0][0]["pts3d"].shape
    if not 0 <= batch_index < bsz:
        raise ValueError(f"batch_index {batch_index} out of range for batch size {bsz}")

    valid_masks = [
        batched(view["valid_mask"], 2, device, torch.bool)
        if "valid_mask" in view
        else torch.ones(bsz, h, w, dtype=torch.bool, device=device)
        for view in views
    ]

    # Main-stream layers, then the final reconstruction.
    layer_meta = _layer_meta(model)
    layer_indices = [i for i, meta in enumerate(layer_meta) if not meta["is_residual"]]
    layer_meta = [layer_meta[i] for i in layer_indices]

    has_gt = all("pts3d" in view and "camera_pose" in view for view in views)
    gt = None
    corres_masks = None
    if has_gt:
        # GT in the first camera frame, normalized by its average distance.
        poses = [
            batched(view["camera_pose"], 2, device, torch.float32) for view in views
        ]
        world_to_cam1 = inv(poses[0])
        gt_pts = [
            geotrf(world_to_cam1, batched(view["pts3d"], 3, device, torch.float32))
            for view in views
        ]
        *reference, gt_scale = normalize_pointcloud(
            *gt_pts, "avg_dis", *valid_masks, ret_factor=True
        )

        # GT cameras in the first camera frame, at the scale of the normalized GT.
        cam_poses = [world_to_cam1 @ pose for pose in poses]
        for cam_pose in cam_poses:
            cam_pose[:, :3, 3] /= gt_scale[:, 0, 0, 0, None]

        gt = {"cameras": {}}
        for view_idx, (pts, cam_pose) in enumerate(zip(reference, cam_poses)):
            gt[f"view{view_idx}"] = [
                {"points_np": to_numpy(p.reshape(-1, 3), np.float32)} for p in pts
            ]
            gt["cameras"][f"view{view_idx}"] = [
                {"pose_c2cam1": to_numpy(p, np.float32).tolist()} for p in cam_pose
            ]
        if all("camera_intrinsics" in view for view in views):
            corres_masks = _correspondence_masks(views, valid_masks)

        # GT views for the error curves, in world coordinates.
        gt_views = [
            {
                "pts3d": batched(view["pts3d"], 3, device, torch.float32),
                "camera_pose": pose,
                "valid_mask": valid,
            }
            for view, pose, valid in zip(views, poses, valid_masks)
        ]
    # Normalized points, with Procrustes alignment available only with GT.
    layers = []
    curves = {"layer_indices": [], "raw": [[], []], "procrustes": [[], []]}
    for layer_pos, layer_idx in enumerate(layer_indices):
        pred_views = preds[layer_idx]
        pts_norm = normalize_pointcloud(
            *(pred["pts3d"] for pred in pred_views), "avg_dis", *valid_masks
        )
        layer = {}
        for view_idx in range(2):
            pts, valid = pts_norm[view_idx], valid_masks[view_idx]
            invalid = ~valid.reshape(bsz, -1, 1)
            if has_gt:
                pts_proc, _ = procrustes_alignment(
                    pts.reshape(bsz, -1, 3),
                    reference[view_idx].reshape(bsz, -1, 3),
                    weights=valid.reshape(bsz, -1).float(),
                )
                pts_proc = pts_proc.masked_fill(invalid, float("nan"))
            pts = pts.reshape(bsz, -1, 3).masked_fill(invalid, float("nan"))
            conf = pred_views[view_idx]["conf"].reshape(bsz, -1)
            layer[f"view{view_idx}"] = [
                {
                    "points_np": to_numpy(pts[b], np.float32),
                    "conf_np": to_numpy(conf[b], np.float32),
                }
                for b in range(bsz)
            ]
            if has_gt:
                for b, sample in enumerate(layer[f"view{view_idx}"]):
                    sample["points_np_procrustes"] = to_numpy(pts_proc[b], np.float32)
        layers.append(layer)

        # Per-sample AbsRel errors to the GT.
        if has_gt:
            errors = evaluate_pointmap_batch(
                gt_views, pred_views, procrustes_align=True
            )
            curves["layer_indices"].append(layer_pos)
            for mode, metric in (
                ("raw", "pointmaps_abs_rel"),
                ("procrustes", "Procrustes_pointmaps_abs_rel"),
            ):
                for view_idx in range(2):
                    curves[mode][view_idx].append(errors[metric][view_idx].tolist())

    # Without GT, the extent of the last displayed layer sets the camera display scale.
    camera_scale_ref = None
    if not has_gt:
        camera_scale_ref = [
            _scene_extent([layers[-1][f"view{v}"][b]["points_np"] for v in range(2)])
            for b in range(bsz)
        ]

    logger.info("Stored %d layers", len(layers))
    return {
        "layer_meta": layer_meta,
        "layers": layers,
        "B": bsz,
        "H": h,
        "W": w,
        "default_batch": batch_index,
        "colors": [_rgb_colors(img, h, w) for img in images],
        "gt": gt,
        "corres_masks": corres_masks,
        "error_curves": curves if has_gt else None,
        "camera_scale_ref_by_batch": camera_scale_ref,
    }


# --- Requests ---
def _meta(store: ViewerStore) -> Dict[str, Any]:
    """Metadata of the served store."""
    gt = store["gt"]
    return {
        "num_layers": len(store["layers"]),
        "layer_ids": [meta["layer_id"] for meta in store["layer_meta"]],
        "layer_meta": [{"title": meta["title"]} for meta in store["layer_meta"]],
        "num_batches": store["B"],
        "default_batch": store["default_batch"],
        "H": store["H"],
        "W": store["W"],
        "N": store["H"] * store["W"],
        "has_colors": True,
        "has_gt": gt is not None,
        "has_gt_cameras": gt is not None,
        "gt_cameras": gt["cameras"] if gt is not None else None,
        "camera_scale_ref_by_batch": store["camera_scale_ref_by_batch"],
        "has_correspondences": store["corres_masks"] is not None,
        "has_procrustes_alignment": gt is not None,
    }


def _error_curves(
    store: ViewerStore, batch: int, align_procrustes: bool
) -> Dict[str, Any]:
    """Per-layer AbsRel errors of a batch element."""
    curves = store["error_curves"]
    mode = "procrustes" if align_procrustes else "raw"
    metric = "pointmaps_abs_rel"
    if align_procrustes:
        metric = "Procrustes_" + metric
    layer_ids = [meta["layer_id"] for meta in store["layer_meta"]]
    return {
        "cmd": "error_curves",
        "metric": metric,
        "batch": batch,
        "align_procrustes": align_procrustes,
        "layer_indices": curves["layer_indices"],
        "layer_ids": [layer_ids[i] for i in curves["layer_indices"]],
        "view0": [errors[batch] for errors in curves[mode][0]],
        "view1": [errors[batch] for errors in curves[mode][1]],
    }


def _handle_request(
    store: ViewerStore, msg: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[bytes]]:
    """Answer a viewer request with a JSON header and binary payloads."""
    cmd = msg.get("cmd")
    if cmd == "meta":
        return _meta(store), []

    batch = read_index(msg, "batch", store["B"], store["default_batch"])
    if cmd == "get_error_curves":
        if store["error_curves"] is None:
            header = {"cmd": "error_curves_unavailable", "batch": batch}
            return {**header, "reason": "no_gt"}, []
        align_procrustes = bool(msg.get("align_procrustes", False))
        return _error_curves(store, batch, align_procrustes), []

    view = read_index(msg, "view", 2)
    header = {"view": view, "batch": batch, "N": store["H"] * store["W"]}
    if cmd == "get":
        layer = read_index(msg, "layer", len(store["layers"]))
        send_conf = bool(msg.get("send_conf", True))
        data = store["layers"][layer][f"view{view}"][batch]
        align_procrustes = bool(msg.get("align_procrustes")) and store["gt"] is not None
        key = "points_np_procrustes" if align_procrustes else "points_np"
        payloads = [data[key].tobytes()]
        if send_conf:
            payloads.append(data["conf_np"].tobytes())
        return {"layer": layer, **header, "has_conf": send_conf}, payloads
    if cmd == "get_colors":
        return {"cmd": "colors", **header}, [store["colors"][view][batch].tobytes()]
    if cmd == "get_gt":
        if store["gt"] is None:
            raise ValueError("GT not available")
        points = store["gt"][f"view{view}"][batch]["points_np"]
        return {"cmd": "gt", **header}, [points.tobytes()]
    if cmd == "get_corres_mask":
        if store["corres_masks"] is None:
            raise ValueError("Correspondence masks not available")
        mask = store["corres_masks"][view][batch]
        return {"cmd": "corres_mask", **header}, [mask.tobytes()]
    raise ValueError(f"Unknown command: {cmd}")


SERVER = ViewerServer("Probe Viewer", "pointmap_viewer.html", _handle_request)
app = SERVER.app


# --- API ---
class ProbeViewerAPI(ViewerAPI):
    """Prepare and serve pointmap viewer data.

    Typical usage:
    1) `api = ProbeViewerAPI.from_checkpoint(checkpoint)`, or
       `ProbeViewerAPI(model, probes)` with an already loaded backbone and probes.
    2) `api.show_images(images_view1, images_view2)` or `api.show_batch(batch)`.

    Batches with "pts3d" and "camera_pose" views get GT overlays and error curves,
    and GT correspondences when they also have "camera_intrinsics".
    """

    server = SERVER
    default_port = 8000

    def __init__(
        self, model: torch.nn.Module, probes: PointmapProbes, device: str = "cpu"
    ):
        """Initialize the API.

        Args:
            model: Backbone exposing `probed_layers` and `predict_reconstruction`.
            probes: Pointmap probes matching the backbone's probed layers.
            device: Device used for inference.
        """
        super().__init__(device)
        self.model = model.to(device).eval()
        self.probes = probes.to(device).eval()

    @classmethod
    def from_checkpoint(cls, checkpoint: str, device: str = "cpu") -> "ProbeViewerAPI":
        """Load the backbone and probes from a checkpoint.

        Args:
            checkpoint: HuggingFace repository ID or local checkpoint directory.
            device: Device used for inference.

        Returns:
            The viewer API.
        """
        model, probes = PointmapProbes.load_backbone_and_probe(checkpoint)
        return cls(model=model, probes=probes, device=device)

    def build_store(
        self, view1: Dict[str, Any], view2: Dict[str, Any], batch_index: int = 0
    ) -> ViewerStore:
        """Run the backbone and probes on two views, see `run_inference`."""
        return run_inference(self.model, self.probes, view1, view2, batch_index)


# --- CLI ---
def main() -> None:
    """Launch the viewer on an image pair."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Interactive pointmap probe viewer")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="jgaubil/und-dust3r",
        help="HuggingFace repository ID or local probe checkpoint",
    )
    parser.add_argument("--image1", type=str, required=True, help="First-view image")
    parser.add_argument("--image2", type=str, required=True, help="Second-view image")
    parser.add_argument("--device", type=str, default="cpu", help="Inference device")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument(
        "--resolution", type=int, default=512, help="Square resize/crop of the images"
    )
    args = parser.parse_args()

    logger.info("Loading models")
    api = ProbeViewerAPI.from_checkpoint(checkpoint=args.checkpoint, device=args.device)
    logger.info("Running inference on %s and %s", args.image1, args.image2)
    store = api.prepare_from_images(
        [args.image1], [args.image2], resolution=args.resolution
    )
    logger.info("Starting server at http://%s:%d", args.host, args.port)
    api.run(store=store, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
