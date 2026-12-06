#!/usr/bin/env python3
"""Interactive viewer for the attention maps of a multi-view transformer.

`AttentionViewerAPI` runs a backbone on a stereo batch and serves, for every probed
attention layer, the per-head attention maps from the tokens of a query view to the
tokens of each target view. The frontend (`viewer/static/attention_viewer.js`) shows
the attention of a selected query token over the target views.
"""

from __future__ import annotations

import torch
import logging
import argparse
import numpy as np

from typing import Any, Dict, List, Tuple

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

logger = logging.getLogger(__name__)


# --- Store ---
@torch.no_grad()
def build_attention_store(
    model: torch.nn.Module,
    view1: Dict[str, Any],
    view2: Dict[str, Any],
    batch_index: int = 0,
) -> ViewerStore:
    """Run the backbone with attention outputs and build the store served by the viewer.

    Args:
        model: Backbone whose forward with `return_attention=True` returns
            `(features, {"token_hw": ..., "layers": {layer_id: {query_view: maps}}})`,
            where `maps[target_view]` is a `(B, heads, Q, K)` tensor or None, and
            `maps` itself may be None.
        view1: First view batch dict, with "img" in [-1, 1].
        view2: Second view batch dict, with "img" in [-1, 1].
        batch_index: Batch element selected by default in the UI.

    Returns:
        Viewer store with the float16 attention maps of every layer and the images.
    """
    images = [batched(view["img"], 3) for view in (view1, view2)]
    bsz, _, h, w = images[0].shape
    if not 0 <= batch_index < bsz:
        raise ValueError(f"batch_index {batch_index} out of range for batch size {bsz}")
    _, attention = model(*images, is_symmetrized=False, return_attention=True)

    layers = []
    for layer_id in model.probed_layers.layer_ids:
        maps_by_query = attention["layers"].get(layer_id)
        if not maps_by_query:
            continue

        # Attention maps of each (query view, target view) direction.
        maps = {}
        for query_view, target_maps in maps_by_query.items():
            for target_view, attn in enumerate(target_maps or []):
                if attn is not None:
                    maps[int(query_view), target_view] = to_numpy(attn, np.float16)
        if not maps:
            continue

        # Target views of each view as a query, None if it has no maps.
        views = sorted({view for direction in maps for view in direction})
        targets_by_query = {}
        for view in views:
            target_maps = maps_by_query.get(view)
            targets_by_query[view] = None
            if target_maps is not None:
                targets_by_query[view] = [
                    target for target in views if (view, target) in maps
                ]

        num_heads, num_queries, num_keys = next(iter(maps.values())).shape[1:]
        layers.append(
            {
                "layer_id": layer_id,
                "num_heads": num_heads,
                "Q": num_queries,
                "K": num_keys,
                "targets_by_query": targets_by_query,
                "maps": maps,
            }
        )

    logger.info("Stored the attention maps of %d layers", len(layers))
    return {
        "layers": layers,
        "B": bsz,
        "token_hw": list(attention.get("token_hw") or (0, 0)),
        "img_h": h,
        "img_w": w,
        "default_batch": batch_index,
        "images": [
            [to_numpy(img, np.uint8) for img in images_to_uint8(x)] for x in images
        ],
    }


# --- Requests ---
def _meta(store: ViewerStore) -> Dict[str, Any]:
    """Metadata of the served store."""
    layer_keys = ("layer_id", "num_heads", "Q", "K", "targets_by_query")
    return {
        "num_layers": len(store["layers"]),
        "layer_ids": [layer["layer_id"] for layer in store["layers"]],
        "layers_meta": [
            {key: layer[key] for key in layer_keys} for layer in store["layers"]
        ],
        "num_batches": store["B"],
        "default_batch": store["default_batch"],
        "token_hw": store["token_hw"],
        "img_h": store["img_h"],
        "img_w": store["img_w"],
        "views": [0, 1],
    }


def _handle_request(
    store: ViewerStore, msg: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[bytes]]:
    """Answer a viewer request with a JSON header and binary payloads."""
    cmd = msg.get("cmd")
    if cmd == "meta":
        return _meta(store), []

    batch = read_index(msg, "batch", store["B"], store["default_batch"])
    if cmd == "get_image":
        view = read_index(msg, "view", 2)
        image = store["images"][view][batch]
        header = {"cmd": "image", "view": view, "batch": batch}
        return {**header, "H": image.shape[0], "W": image.shape[1]}, [image.tobytes()]
    if cmd == "get_attn":
        layer_idx = read_index(msg, "layer", len(store["layers"]))
        layer = store["layers"][layer_idx]
        query_view = int(msg.get("src_view", 0))
        targets = layer["targets_by_query"].get(query_view)
        if not targets:
            raise ValueError(f"No target view for source view {query_view}")
        target_view = msg.get("tgt_view")
        target_view = targets[0] if target_view is None else int(target_view)
        if target_view not in targets:
            raise ValueError(
                f"Target view {target_view} is not valid for source view {query_view}"
            )
        header = {
            "cmd": "attn",
            "layer": layer_idx,
            "batch": batch,
            "src_view": query_view,
            "tgt_view": target_view,
            "num_heads": layer["num_heads"],
            "Q": layer["Q"],
            "K": layer["K"],
        }
        return header, [layer["maps"][query_view, target_view][batch].tobytes()]
    raise ValueError(f"Unknown command: {cmd}")


SERVER = ViewerServer("Attention Viewer", "attention_viewer.html", _handle_request)
app = SERVER.app


# --- API ---
class AttentionViewerAPI(ViewerAPI):
    """Prepare and serve attention viewer data.

    Typical usage:
    1) `api = AttentionViewerAPI.from_checkpoint(checkpoint)`, or
       `AttentionViewerAPI(model)` with an already loaded backbone.
    2) `api.show_images(images_view1, images_view2)` or `api.show_batch(batch)`.
    """

    server = SERVER
    default_port = 8010

    def __init__(self, model: torch.nn.Module, device: str = "cpu"):
        """Initialize the API.

        Args:
            model: Backbone supporting `return_attention=True`.
            device: Device used for inference.
        """
        super().__init__(device)
        self.model = model.to(device).eval()

    @classmethod
    def from_checkpoint(
        cls, checkpoint: str, device: str = "cpu"
    ) -> "AttentionViewerAPI":
        """Load the backbone of a probe checkpoint.

        Args:
            checkpoint: HuggingFace repository ID or local checkpoint directory.
            device: Device used for inference.

        Returns:
            The viewer API.
        """
        model, _ = PointmapProbes.load_backbone_and_probe(checkpoint)
        return cls(model=model, device=device)

    def build_store(
        self, view1: Dict[str, Any], view2: Dict[str, Any], batch_index: int = 0
    ) -> ViewerStore:
        """Run the backbone on two views, see `build_attention_store`."""
        return build_attention_store(self.model, view1, view2, batch_index)


# --- CLI ---
def main() -> None:
    """Launch the attention viewer on an image pair."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Interactive attention viewer")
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
    parser.add_argument("--port", type=int, default=8010, help="Port to bind to")
    parser.add_argument(
        "--resolution", type=int, default=512, help="Square resize/crop of the images"
    )
    args = parser.parse_args()

    logger.info("Loading the backbone")
    api = AttentionViewerAPI.from_checkpoint(args.checkpoint, device=args.device)
    logger.info("Running inference on %s and %s", args.image1, args.image2)
    store = api.prepare_from_images(
        [args.image1], [args.image2], resolution=args.resolution
    )
    logger.info("Starting server at http://%s:%d", args.host, args.port)
    api.run(store=store, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
