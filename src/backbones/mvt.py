"""Wrapper of a trained MVT (``thirdp/mvt``) for feature extraction and probing."""

import sys
import torch
import torchvision.transforms as tvf

from pathlib import Path
from jaxtyping import Float
from contextlib import nullcontext
from typing import Any, Dict, List, Literal, Sequence, Tuple, Type

# Make third-party packages importable regardless of the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "thirdp/mast3r/dust3r"))
sys.path.append(str(REPO_ROOT / "thirdp/mvt"))

from mvt import MVT as MVT_Model
from src.datasets.utils import dust3r_inv, imagenet_norm
from src.backbones.layers import (
    SingleViewAttnLayer,
    CrossViewAttnLayer,
    SingleViewMLPLayer,
    CrossViewMLPLayer,
    LayerList,
    Layer,
)
from src.backbones.utils import OptionalMLP, tf32_matmul, tokens_to_output
from thirdp.mast3r.dust3r.dust3r.utils.geometry import geotrf
from thirdp.vggt.vggt.models.aggregator import slice_expand_and_flatten
from thirdp.vggt.vggt.utils.geometry import unproject_depth_map_to_point_map
from thirdp.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri

MVT_ENC_LAYER_BLOCK_ORDER = [SingleViewAttnLayer, SingleViewMLPLayer]
MVT_DEC_LAYER_BLOCK_ORDER = [
    SingleViewAttnLayer,
    SingleViewMLPLayer,
    CrossViewAttnLayer,
    CrossViewMLPLayer,
]


def get_prev_layer_cls(layer: Layer) -> Type[Layer]:
    """Get the type of the previous layer."""
    layer_order = (
        MVT_ENC_LAYER_BLOCK_ORDER if layer.isin_encoder else MVT_DEC_LAYER_BLOCK_ORDER
    )

    layer_idx = layer_order.index(type(layer))
    return layer_order[(layer_idx - 1) % len(layer_order)]


class MVT(torch.nn.Module):
    """Wrapper around a trained MVT for intermediate feature extraction.

    This module loads an MVT trained with ``thirdp/mvt`` and provides access to
    intermediate features from specified layers for probing. Only the final
    encoder output can be probed in the encoder.
    """

    def __init__(
        self,
        checkpoint: str,
        encoder_block_idxs: int | List[int] = [23],
        decoder_block_idxs: int | List[int] = list(range(12)),
        block_layers: str
        | List[str] = [
            "singleview_attn_residual",
            "singleview_attn",
            "crossview_attn_residual",
            "crossview_attn",
            "mlp_singleview_attn_residual",
            "mlp_singleview_attn",
            "mlp_crossview_attn_residual",
            "mlp_crossview_attn",
        ],
        skip_mlp_layers: bool = False,
    ) -> None:
        """Initialize the MVT wrapper.

        Args:
            checkpoint: MVT experiment directory containing ``config.yaml`` and
                ``ckpt.pth``, or path to the checkpoint file.
            encoder_block_idxs: Encoder block indices to probe.
            decoder_block_idxs: Decoder block indices to probe.
            block_layers: Layer types to extract features from.
            skip_mlp_layers: Remove MVT MLPs and skip their residual branches.
                Encoder MLPs are unaffected.
        """
        super().__init__()
        self.skip_mlp_layers = skip_mlp_layers

        # Load model.
        self.checkpoint_name = checkpoint
        model = MVT_Model.from_pretrained(checkpoint)
        self.vit = model.eval().to(torch.float32)
        self.patch_size = self.vit.patch_size
        feat_dim = self.vit.embed_dim
        if hasattr(self.vit.encoder, "blocks"):
            self.num_encoder_blocks = len(self.vit.encoder.blocks)
        elif hasattr(self.vit.encoder, "enc_blocks"):
            self.num_encoder_blocks = len(self.vit.encoder.enc_blocks)
        else:
            raise NotImplementedError(
                f"Unsupported MVT encoder: {type(self.vit.encoder).__name__}"
            )
        for block in self.vit.mvt_blocks:
            block.mlp = OptionalMLP(block.mlp, enabled=not skip_mlp_layers)

        # Initialize probing layers.
        if isinstance(encoder_block_idxs, int):
            encoder_block_idxs = [encoder_block_idxs]
        if isinstance(decoder_block_idxs, int):
            decoder_block_idxs = [decoder_block_idxs]
        if isinstance(block_layers, str):
            block_layers = [block_layers]
        if not all(
            layer
            in [
                "singleview_attn_residual",
                "singleview_attn",
                "crossview_attn_residual",
                "crossview_attn",
                "mlp_singleview_attn_residual",
                "mlp_singleview_attn",
                "mlp_crossview_attn_residual",
                "mlp_crossview_attn",
            ]
            for layer in block_layers
        ):
            raise ValueError("Invalid block layers")
        requested_mlp_layers = [
            layer for layer in block_layers if layer.startswith("mlp_")
        ]
        if not self.vit.use_ffn_layers and decoder_block_idxs and requested_mlp_layers:
            raise ValueError(
                "Cannot probe MVT decoder MLP layers because the loaded "
                "checkpoint has use_ffn_layers=False. "
                f"Requested: {requested_mlp_layers}"
            )

        probed_layers = list()
        for block_idx in encoder_block_idxs:
            enc_kwargs = dict(feat_dim=self.vit.encoder_embed_dim, isin_decoder=False)

            if "mlp_singleview_attn" in block_layers:
                probed_layers.append(
                    SingleViewMLPLayer(
                        block_idx=block_idx,
                        label="mlp",
                        layer_id=f"enc_mlp_sva_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )

        for block_idx in decoder_block_idxs:
            block_idx_absolute = block_idx + self.num_encoder_blocks
            dec_kwargs = dict(feat_dim=feat_dim)

            if "singleview_attn_residual" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx_absolute,
                        is_residual=True,
                        label="single-view attention",
                        layer_id=f"dec_sva_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "singleview_attn" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx_absolute,
                        label="single-view attention",
                        layer_id=f"dec_sva_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "mlp_singleview_attn_residual" in block_layers:
                probed_layers.append(
                    SingleViewMLPLayer(
                        block_idx=block_idx_absolute,
                        is_residual=True,
                        label="mlp",
                        layer_id=f"dec_mlp_sva_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "mlp_singleview_attn" in block_layers:
                probed_layers.append(
                    SingleViewMLPLayer(
                        block_idx=block_idx_absolute,
                        label="mlp",
                        layer_id=f"dec_mlp_sva_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )

            if "crossview_attn_residual" in block_layers:
                probed_layers.append(
                    CrossViewAttnLayer(
                        block_idx=block_idx_absolute,
                        is_residual=True,
                        label="cross-view attention",
                        layer_id=f"dec_cva_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "crossview_attn" in block_layers:
                probed_layers.append(
                    CrossViewAttnLayer(
                        block_idx=block_idx_absolute,
                        label="cross-view attention",
                        layer_id=f"dec_cva_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )

            if "mlp_crossview_attn_residual" in block_layers:
                probed_layers.append(
                    CrossViewMLPLayer(
                        block_idx=block_idx_absolute,
                        is_residual=True,
                        label="mlp",
                        layer_id=f"dec_mlp_cva_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "mlp_crossview_attn" in block_layers:
                probed_layers.append(
                    CrossViewMLPLayer(
                        block_idx=block_idx_absolute,
                        label="mlp",
                        layer_id=f"dec_mlp_cva_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )

        self.probed_layers = LayerList(probed_layers)

        # Map images from DUSt3R to ImageNet normalization.
        self.image_transform = tvf.Compose(
            [
                dust3r_inv,
                imagenet_norm,
            ]
        )

    def get_consecutive_nonresidual_layer_pairs(
        self, decoder_only: bool = True
    ) -> List[Tuple[Layer, Layer]]:
        """Return pairs of consecutive non-residual probed layers.

        Args:
            decoder_only: Whether to only consider decoder layers.

        Returns:
            List of (previous layer, next layer) pairs.
        """

        # Select non-residual layers.
        layers = [
            layer
            for layer in self.probed_layers
            if (not layer.is_residual) and (layer.isin_decoder or not decoder_only)
        ]

        layer_pairs = list()
        for layer_idx in range(len(layers) - 1):
            curr_layer = layers[layer_idx]
            next_layer = layers[layer_idx + 1]

            valid_pair = False
            if isinstance(curr_layer, get_prev_layer_cls(next_layer)):
                if curr_layer.isin_encoder and isinstance(
                    curr_layer, SingleViewMLPLayer
                ):
                    valid_pair = next_layer.block_idx == curr_layer.block_idx + 1
                elif curr_layer.isin_decoder and isinstance(
                    curr_layer, CrossViewMLPLayer
                ):
                    valid_pair = next_layer.block_idx == curr_layer.block_idx + 1
                else:
                    valid_pair = curr_layer.block_idx == next_layer.block_idx

            # The last encoder layer is followed by the first decoder layer.
            if (
                isinstance(curr_layer, SingleViewMLPLayer)
                and curr_layer.block_idx == self.num_encoder_blocks - 1
            ):
                valid_pair = (
                    next_layer.block_idx == curr_layer.block_idx + 1
                ) and isinstance(next_layer, SingleViewAttnLayer)

            if valid_pair:
                layer_pairs.append((curr_layer, next_layer))

        return layer_pairs

    @tf32_matmul()
    def forward(
        self,
        *view_images: Float[torch.Tensor, "batch rgb=3 height width"],
        return_attention: bool = False,
        **kwargs: Any,
    ) -> (
        List[List[Float[torch.Tensor, "batch channel grid_height grid_width"]]]
        | Tuple[
            List[List[Float[torch.Tensor, "batch channel grid_height grid_width"]]],
            Dict[str, Any],
        ]
    ):
        """Replicate MVT forward pass while storing intermediate features.

        Args:
            *view_images: Input images of shape (B, 3, H, W), one per view.
            return_attention: Whether to also return the attention maps of the
                probed attention layers.
            **kwargs: Unused, for compatibility with the other backbones.

        Returns:
            Per-layer features for all views, with one tensor of shape
            (B, C, H_grid, W_grid) per view. If ``return_attention`` is True, also
            returns a metadata dictionary with the token grid size ("token_hw")
            and the attention maps indexed by layer id and query view ("layers").
        """
        # Prepare input images.
        images = torch.stack(view_images, dim=1)
        images = self.image_transform(images)

        B, V, C_in, H, W = images.shape
        h_token, w_token = H // self.patch_size, W // self.patch_size
        images = images.view(B * V, C_in, H, W)

        # Encode images.
        embeds = list()
        encoder_context = torch.no_grad() if self.vit.freeze_encoder else nullcontext()
        with encoder_context:
            if self.vit.encoder_init == "dinov2":
                patch_tokens = self.vit.encoder.forward_features(images)[
                    "x_norm_patchtokens"
                ]
            else:
                patch_tokens, _, _ = self.vit.encoder._encode_image(images)

        # Store final encoder features.
        _, N, C = patch_tokens.shape
        block_idx = self.num_encoder_blocks - 1
        if self.probed_layers.has_probe(block_idx, SingleViewMLPLayer, residual=False):
            x_intermediate = patch_tokens.view(B, V, N, C)
            embeds.append(list(x_intermediate.unbind(dim=1)))

        patch_tokens = self.vit.encoder_proj(patch_tokens)

        # Broadcast special tokens.
        register_token = slice_expand_and_flatten(self.vit.register_token, B, V)
        camera_token = slice_expand_and_flatten(self.vit.camera_token, B, V)
        x = torch.cat(
            [camera_token, register_token, patch_tokens], dim=1
        )  # ((batch view) token channel)

        # Add positional encoding.
        pos = None
        if self.vit.rope is not None:
            pos = self.vit.position_getter(
                B * V, h_token, w_token, device=images.device
            )

            num_special_tokens = (
                self.vit.register_token.shape[2] + self.vit.camera_token.shape[2]
            )
            if num_special_tokens > 0:
                pos = pos + 1
                pos_special = (
                    torch.zeros(B * V, num_special_tokens, 2).to(x.device).to(pos.dtype)
                )
                pos = torch.cat([pos_special, pos], dim=1)

        _, N, C = x.shape
        x = x.reshape(B, V, N, C)  # (batch view token channel)
        if pos is not None:
            pos = pos.reshape(B, V, N, 2)

        # MVT forward pass.
        attention_by_layer: Dict[str, Dict[int, List[torch.Tensor | None]]] = {}
        if len(embeds) < len(self.probed_layers):
            for k in range(len(self.vit.mvt_blocks) // 2):
                block_idx = self.num_encoder_blocks + k
                blk_sva = self.vit.mvt_blocks[2 * k]
                blk_cva = self.vit.mvt_blocks[2 * k + 1]

                # SVA forward pass.
                x_sva_norm = blk_sva.norm1(x)
                x_sva_res = blk_sva.ls1(blk_sva.attn(x_sva_norm, pos=pos))
                x_sva = x + x_sva_res

                if return_attention and self.probed_layers.has_probe(
                    block_idx, SingleViewAttnLayer, residual=None
                ):
                    attn = self._compute_attention(
                        blk_sva.attn,
                        x_sva_norm,
                        pos=pos,
                    )
                    attn = attn.view(B, V, attn.shape[1], N, N)
                    self._store_self_attention(
                        attention_by_layer,
                        block_idx,
                        list(attn.unbind(dim=1)),
                    )

                intermediates = [
                    (x_sva_res, SingleViewAttnLayer, True),
                    (x_sva, SingleViewAttnLayer, False),
                ]
                if blk_sva.use_ffn_layers:
                    x_sva_mlp_res = blk_sva.ls2(blk_sva.mlp(blk_sva.norm2(x_sva)))
                    x_sva = x_sva + x_sva_mlp_res
                    intermediates.extend(
                        [
                            (x_sva_mlp_res, SingleViewMLPLayer, True),
                            (x_sva, SingleViewMLPLayer, False),
                        ]
                    )

                # CVA forward pass.
                x_cva_norm = blk_cva.norm1(x_sva)
                x_cva_res = blk_cva.ls1(blk_cva.attn(x_cva_norm, pos=pos))
                x_cva = x_sva + x_cva_res

                if return_attention and self.probed_layers.has_probe(
                    block_idx, CrossViewAttnLayer, residual=None
                ):
                    attn = self._compute_attention(
                        blk_cva.attn,
                        x_cva_norm,
                        pos=pos,
                    )
                    self._store_crossview_attention(
                        attention_by_layer,
                        block_idx,
                        attn,
                        num_views=V,
                        tokens_per_view=N,
                    )

                intermediates.extend(
                    [
                        (x_cva_res, CrossViewAttnLayer, True),
                        (x_cva, CrossViewAttnLayer, False),
                    ]
                )
                if blk_cva.use_ffn_layers:
                    x_cva_mlp_res = blk_cva.ls2(blk_cva.mlp(blk_cva.norm2(x_cva)))
                    x_cva = x_cva + x_cva_mlp_res
                    intermediates.extend(
                        [
                            (x_cva_mlp_res, CrossViewMLPLayer, True),
                            (x_cva, CrossViewMLPLayer, False),
                        ]
                    )

                # Store intermediate features.
                for x_intermediate, layer_type, residual in intermediates:
                    if self.probed_layers.has_probe(block_idx, layer_type, residual):
                        x_intermediate = x_intermediate.view(B, V, N, C)
                        embeds.append(list(x_intermediate.unbind(dim=1)))

                x = x_cva
                if len(embeds) == len(self.probed_layers):
                    break

        # Map tokens to output.
        if len(embeds) != len(self.probed_layers):
            raise ValueError(
                f"Expected {len(self.probed_layers)} embeds, got {len(embeds)}"
            )
        outputs = list()
        patch_token_count = h_token * w_token
        for layer_views in embeds:
            view_outputs = [
                tokens_to_output(
                    "patch",
                    patch_tokens=view_tokens[:, -patch_token_count:, :],
                    cls_token=None,
                    feat_hw=(h_token, w_token),
                )
                for view_tokens in layer_views
            ]
            outputs.append(view_outputs)

        if not return_attention:
            return outputs

        metadata = {
            "token_hw": [h_token, w_token],
            "layers": attention_by_layer,
        }
        return outputs, metadata

    @staticmethod
    def _compute_attention(
        attn_module: torch.nn.Module,
        x: Float[torch.Tensor, "batch view tokens dim"],
        pos: Float[torch.Tensor, "batch view tokens two"] | None = None,
    ) -> Float[torch.Tensor, "batch heads query_tokens key_tokens"]:
        """Recompute the probabilities produced by an MVT view-attention module."""
        num_views = x.shape[1]
        q, k, _ = attn_module.compute_qkv(x)
        effective_batch, _, num_tokens, _ = q.shape

        if (
            attn_module.rope is not None
            and not attn_module.cross_view
            and pos is not None
        ):
            flat_pos = pos.reshape(effective_batch, num_tokens, 2)
            q = attn_module.rope(q, flat_pos)
            k = attn_module.rope(k, flat_pos)

        q = q * attn_module.scale
        logits = q @ k.transpose(-2, -1)

        if attn_module.cross_view and attn_module.cva_param == "cross_attn":
            tokens_per_view = num_tokens // num_views
            mask = torch.ones(
                effective_batch,
                attn_module.num_heads,
                num_views,
                tokens_per_view,
                num_views,
                tokens_per_view,
                dtype=torch.bool,
                device=x.device,
            )
            view_indices = torch.arange(num_views, device=x.device)
            mask[:, :, view_indices, :, view_indices, :] = False
            logits = logits.masked_fill(
                ~mask.reshape(
                    effective_batch,
                    attn_module.num_heads,
                    num_tokens,
                    num_tokens,
                ),
                -float("inf"),
            )

        return logits.softmax(dim=-1)

    def _store_self_attention(
        self,
        attention_by_layer: Dict[str, Dict[int, List[torch.Tensor | None]]],
        block_idx: int,
        view_attn: Sequence[Float[torch.Tensor, "batch heads query_tokens key_tokens"]],
    ) -> None:
        """Store patch-only single-view attention using the shared wrapper contract."""
        layers = self.probed_layers.get_probe_layers(
            block_idx,
            SingleViewAttnLayer,
            residual=None,
        )
        layer = next((layer for layer in layers if not layer.is_residual), layers[0])
        patch_start_idx = self.vit.num_camera_tokens + self.vit.num_register_tokens

        attention_by_layer[layer.layer_id] = {}
        for view_idx, view_map in enumerate(view_attn):
            view_map = view_map[
                :,
                :,
                patch_start_idx:,
                patch_start_idx:,
            ]
            targets: List[torch.Tensor | None] = [None] * len(view_attn)
            targets[view_idx] = view_map.detach()
            attention_by_layer[layer.layer_id][view_idx] = targets

    def _store_crossview_attention(
        self,
        attention_by_layer: Dict[str, Dict[int, List[torch.Tensor | None]]],
        block_idx: int,
        attn: Float[
            torch.Tensor,
            "batch heads total_query_tokens total_key_tokens",
        ],
        num_views: int,
        tokens_per_view: int,
    ) -> None:
        """Split joint MVT attention into patch-only source/target view blocks."""
        layers = self.probed_layers.get_probe_layers(
            block_idx,
            CrossViewAttnLayer,
            residual=None,
        )
        layer = next((layer for layer in layers if not layer.is_residual), layers[0])
        patch_start_idx = self.vit.num_camera_tokens + self.vit.num_register_tokens

        query_to_targets: Dict[int, List[torch.Tensor | None]] = {}
        for src_view in range(num_views):
            src_start = src_view * tokens_per_view + patch_start_idx
            src_end = (src_view + 1) * tokens_per_view
            target_maps: List[torch.Tensor | None] = []
            for tgt_view in range(num_views):
                tgt_start = tgt_view * tokens_per_view + patch_start_idx
                tgt_end = (tgt_view + 1) * tokens_per_view
                target_maps.append(
                    attn[
                        :,
                        :,
                        src_start:src_end,
                        tgt_start:tgt_end,
                    ].detach()
                )
            query_to_targets[src_view] = target_maps
        attention_by_layer[layer.layer_id] = query_to_targets

    @torch.no_grad()
    @tf32_matmul()
    def predict_reconstruction(
        self,
        *view_images: Float[torch.Tensor, "batch rgb=3 height width"],
        mode: Literal["pointmap", "depth"] = "pointmap",
    ) -> Sequence[Dict[str, torch.Tensor]]:
        """Run the MVT's own reconstruction heads.

        Args:
            *view_images: Input images of shape (B, 3, H, W), one per view.
            mode: "pointmap" returns the pointmap head predictions. "depth"
                unprojects the predicted depth maps with the predicted cameras and
                maps the points into the first view camera frame (requires a
                factorised or mixed MVT).

        Returns:
            One dictionary per view with "pts3d" (B, H, W, 3), in the first view
            coordinate system, and "conf" (B, H, W).

        Raises:
            ValueError: If ``mode`` is neither "pointmap" nor "depth".
        """
        prediction = self.vit(*view_images)

        if mode == "pointmap":
            # MVT point maps are trained directly in the canonical first-view frame.
            return prediction["pointmaps"]
        elif mode == "depth":
            depth = torch.stack(
                [view_prediction["depth"] for view_prediction in prediction["depths"]],
                dim=1,
            ).unsqueeze(-1)
            conf = torch.stack(
                [view_prediction["conf"] for view_prediction in prediction["depths"]],
                dim=1,
            )
            pose_enc = torch.stack(
                [
                    view_prediction["pose_enc"]
                    for view_prediction in prediction["poses"]
                ],
                dim=1,
            )

            extrinsics, intrinsics = pose_encoding_to_extri_intri(
                pose_enc,
                image_size_hw=view_images[0].shape[-2:],
            )  # OpenCV world-to-cam extrinsics

            # As in VGGT, unproject the predicted depth to world coordinates.
            world_points = []
            for depth_batch, extrinsics_batch, intrinsics_batch in zip(
                depth,
                extrinsics,
                intrinsics,
            ):
                points = unproject_depth_map_to_point_map(
                    depth_batch.detach(),
                    extrinsics_batch.detach(),
                    intrinsics_batch.detach(),
                )
                world_points.append(
                    torch.from_numpy(points).to(depth.device, dtype=depth.dtype)
                )
            world_points = torch.stack(world_points, dim=0)

            # Map to the first-view frame (predicted first pose is only near identity).
            camera0_w2c = extrinsics[:, 0].to(
                device=world_points.device,
                dtype=world_points.dtype,
            )
            pts3d = geotrf(camera0_w2c, world_points)
        else:
            raise ValueError(
                f"Invalid mode={mode!r}. Expected one of {{'pointmap', 'depth'}}."
            )

        preds = []
        for pts3d_view, conf_view in zip(pts3d.unbind(dim=1), conf.unbind(dim=1)):
            preds.append({"pts3d": pts3d_view, "conf": conf_view})
        return preds
