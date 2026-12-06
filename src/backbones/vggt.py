"""VGGT backbone wrapper for feature extraction and probing."""

import sys
import torch
import torchvision.transforms as tvf

from pathlib import Path
from jaxtyping import Float
from typing import Any, Dict, List, Sequence, Tuple, Type, Literal

# Make third-party packages importable regardless of the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "thirdp/vggt"))
sys.path.append(str(REPO_ROOT / "thirdp/mast3r"))
sys.path.append(str(REPO_ROOT / "thirdp/mast3r/dust3r"))

from src.datasets.utils import dust3r_inv, imagenet_norm
from src.backbones.layers import (
    SingleViewAttnLayer,
    CrossViewAttnLayer,
    SingleViewMLPLayer,
    CrossViewMLPLayer,
    LayerList,
    Layer,
)
from src.backbones.utils import OptionalMLP, tokens_to_output
from thirdp.mast3r.dust3r.dust3r.utils.geometry import geotrf
from thirdp.vggt.vggt.models.aggregator import slice_expand_and_flatten
from thirdp.vggt.vggt.models.vggt import VGGT as VGGT_Model
from thirdp.vggt.vggt.utils.geometry import unproject_depth_map_to_point_map
from thirdp.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri

VGGT_ENC_LAYER_BLOCK_ORDER = [SingleViewAttnLayer, SingleViewMLPLayer]
VGGT_DEC_LAYER_BLOCK_ORDER = [
    SingleViewAttnLayer,
    SingleViewMLPLayer,
    CrossViewAttnLayer,
    CrossViewMLPLayer,
]


def get_prev_layer_cls(layer: Layer) -> Type[Layer]:
    """Get the type of the previous layer."""
    layer_order = (
        VGGT_ENC_LAYER_BLOCK_ORDER if layer.isin_encoder else VGGT_DEC_LAYER_BLOCK_ORDER
    )

    layer_idx = layer_order.index(type(layer))
    return layer_order[(layer_idx - 1) % len(layer_order)]


def view_patch_slice(
    view_idx: int,
    tokens_per_view: int,
    patch_start_idx: int,
) -> slice:
    """Return one view's patch-token slice in a flattened multiview sequence.

    Args:
        view_idx: View position in the sequence.
        tokens_per_view: Total number of tokens allocated to each view.
        patch_start_idx: Number of prefix tokens before patches in each view.

    Returns:
        Slice addressing the view's patch tokens in the original sequence.
    """
    view_start = view_idx * tokens_per_view
    return slice(
        view_start + patch_start_idx,
        view_start + tokens_per_view,
    )


class VGGT(torch.nn.Module):
    """Wrapper around VGGT model for intermediate feature extraction.

    This module loads a pretrained VGGT model and provides access to
    intermediate features from specified layers for probing.
    """

    def __init__(
        self,
        checkpoint: str = "facebook/VGGT-1B",
        encoder_block_idxs: int | List[int] = [23],
        decoder_block_idxs: int | List[int] = list(range(24)),
        block_layers: str | List[str] = [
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
        """Initialize the VGGT wrapper.

        Args:
            checkpoint: HuggingFace checkpoint name of the pretrained model, or path
                to a local VGGT checkpoint file.
            encoder_block_idxs: Encoder block indices to probe.
            decoder_block_idxs: Decoder block indices to probe.
            block_layers: Layer types to extract features from.
            skip_mlp_layers: Remove decoder MLPs and skip their residual
                branches. Encoder MLPs are unaffected.
        """
        super().__init__()
        self.skip_mlp_layers = skip_mlp_layers

        # Load model.
        self.checkpoint_name = checkpoint
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.is_file():
            # VGGT training snapshots store the full state dict under ``model``.
            checkpoint_data = torch.load(
                checkpoint_path,
                map_location="cpu",
                mmap=True,
                weights_only=False,
            )
            state_dict = checkpoint_data.get("model", checkpoint_data)
            enable_track = any(key.startswith("track_head.") for key in state_dict)
            model = VGGT_Model(enable_track=enable_track)
            model.load_state_dict(state_dict, strict=True)
        else:
            model = VGGT_Model.from_pretrained(checkpoint)
        self.vit = model.eval().to(torch.float32)
        self.patch_size = self.vit.aggregator.patch_size
        feat_dim = 1024  # VGGT uses 1024-dimensional tokens
        self.num_encoder_blocks = len(self.vit.aggregator.patch_embed.blocks)
        for block in [
            *self.vit.aggregator.frame_blocks,
            *self.vit.aggregator.global_blocks,
        ]:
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

        probed_layers = list()
        for block_idx in encoder_block_idxs:
            enc_kwargs = dict(feat_dim=feat_dim, isin_decoder=False)

            if "singleview_attn_residual" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx,
                        is_residual=True,
                        label="single-view attention",
                        layer_id=f"enc_sva_residual_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )
            if "singleview_attn" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx,
                        label="single-view attention",
                        layer_id=f"enc_sva_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )
            if "mlp_singleview_attn_residual" in block_layers:
                probed_layers.append(
                    SingleViewMLPLayer(
                        block_idx=block_idx,
                        is_residual=True,
                        label="mlp",
                        layer_id=f"enc_mlp_residual_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )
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
            block_idx_absolute = block_idx + len(self.vit.aggregator.patch_embed.blocks)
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

    @staticmethod
    def _compute_attention(
        attn_module: torch.nn.Module,
        x: Float[torch.Tensor, "batch tokens dim"],
        pos: Float[torch.Tensor, "batch tokens two"] | None = None,
    ) -> Float[torch.Tensor, "batch heads query_tokens key_tokens"]:
        """Compute attention probabilities from a VGGT attention module.

        Args:
            attn_module: VGGT attention module.
            x: Normalized token embeddings.
            pos: Optional token positions for RoPE.

        Returns:
            Attention probabilities with shape (B, H, Q, K).
        """
        bsz, n_tokens, dim = x.shape
        qkv = (
            attn_module.qkv(x)
            .reshape(bsz, n_tokens, 3, attn_module.num_heads, attn_module.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, _ = qkv.unbind(0)
        q, k = attn_module.q_norm(q), attn_module.k_norm(k)

        if attn_module.rope is not None:
            q = attn_module.rope(q, pos)
            k = attn_module.rope(k, pos)

        q = q * attn_module.scale
        attn = q @ k.transpose(-2, -1)
        return attn.softmax(dim=-1)

    def _store_self_attention(
        self,
        attention_by_layer: Dict[
            str,
            Dict[
                int,
                List[Float[torch.Tensor, "batch heads query_tokens key_tokens"] | None],
            ],
        ],
        block_idx: int,
        view_attn: Sequence[Float[torch.Tensor, "batch heads query_tokens key_tokens"]],
    ) -> None:
        """Store frame/single-view attention maps for a probed block.

        Args:
            attention_by_layer: Attention output dictionary indexed by layer id.
            block_idx: Transformer block index.
            view_attn: Self-attention of each view to itself.
        """
        layers = self.probed_layers.get_probe_layers(
            block_idx, SingleViewAttnLayer, residual=None
        )
        layer = next((layer for layer in layers if not layer.is_residual), layers[0])

        # Filter camera and register tokens.
        if layer.isin_encoder:
            special_tokens = int(
                self.vit.aggregator.patch_embed.num_register_tokens + 1
            )
        else:
            special_tokens = int(self.vit.aggregator.patch_start_idx)
        attention_by_layer[layer.layer_id] = {}
        for view_idx, view_map in enumerate(view_attn):
            if special_tokens > 0:
                view_map = view_map[:, :, special_tokens:, special_tokens:]
            targets = [None] * len(view_attn)
            targets[view_idx] = view_map.detach()
            attention_by_layer[layer.layer_id][view_idx] = targets

    def _store_crossview_attention(
        self,
        attention_by_layer: Dict[
            str,
            Dict[
                int,
                List[Float[torch.Tensor, "batch heads query_tokens key_tokens"] | None],
            ],
        ],
        block_idx: int,
        attn: Float[torch.Tensor, "batch heads total_query_tokens total_key_tokens"],
        num_views: int,
        tokens_per_view: int,
    ) -> None:
        """Store dense cross-view attention maps split into query/target view blocks.

        Args:
            attention_by_layer: Attention output dictionary indexed by layer id.
            block_idx: Transformer block index.
            attn: Full global attention over concatenated tokens from all views.
            num_views: Number of views in the batch sequence.
            tokens_per_view: Number of tokens per view.
        """
        layers = self.probed_layers.get_probe_layers(
            block_idx, CrossViewAttnLayer, residual=None
        )
        layer = next((layer for layer in layers if not layer.is_residual), layers[0])

        # Filter camera and register tokens.
        if layer.isin_encoder:
            special_tokens = int(
                self.vit.aggregator.patch_embed.num_register_tokens + 1
            )
        else:
            special_tokens = int(self.vit.aggregator.patch_start_idx)

        query_to_targets: Dict[int, List[torch.Tensor]] = {}
        for src_view in range(num_views):
            src_slice = view_patch_slice(
                view_idx=src_view,
                tokens_per_view=tokens_per_view,
                patch_start_idx=special_tokens,
            )
            target_maps: List[torch.Tensor] = []

            for tgt_view in range(num_views):
                tgt_slice = view_patch_slice(
                    view_idx=tgt_view,
                    tokens_per_view=tokens_per_view,
                    patch_start_idx=special_tokens,
                )
                target_maps.append(attn[:, :, src_slice, tgt_slice].detach())
            query_to_targets[src_view] = target_maps
        attention_by_layer[layer.layer_id] = query_to_targets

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
        """Replicate VGGT forward pass while storing intermediate features.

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
        images = torch.stack(view_images, dim=1)
        images = self.image_transform(images)

        h, w = view_images[0].shape[-2:]
        h_token, w_token = h // self.patch_size, w // self.patch_size
        B, S, C_in, H, W = images.shape

        # Tokenize and embed.
        aggregator = self.vit.aggregator
        dinov2_backbone = aggregator.patch_embed
        images = images.view(B * S, C_in, H, W)
        x = dinov2_backbone.prepare_tokens_with_masks(images, None)
        _, N, D = x.shape

        # Encoder forward pass.
        embeds = []
        attention_by_layer: Dict[str, Dict[str, Any]] = {}
        block_idx = 0
        for blk in dinov2_backbone.blocks:
            x_norm = blk.norm1(x)

            # Encoder block forward pass.
            x_sva_res = blk.ls1(blk.attn(x_norm))
            x_sva = x + x_sva_res
            x_mlp_res = blk.ls2(blk.mlp(blk.norm2(x_sva)))
            x_mlp = x_sva + x_mlp_res

            if return_attention and self.probed_layers.has_probe(
                block_idx, SingleViewAttnLayer, residual=None
            ):
                attn = self._compute_attention(blk.attn, x_norm)
                attn = attn.view(B, S, attn.shape[1], N, N)
                self._store_self_attention(
                    attention_by_layer,
                    block_idx,
                    list(attn.unbind(dim=1)),
                )

            # Store intermediate features.
            for x_intermediate, layer_type, residual in zip(
                [x_sva_res, x_sva, x_mlp_res, x_mlp],
                [
                    SingleViewAttnLayer,
                    SingleViewAttnLayer,
                    SingleViewMLPLayer,
                    SingleViewMLPLayer,
                ],
                [True, False, True, False],
            ):
                if self.probed_layers.has_probe(block_idx, layer_type, residual):
                    x_intermediate = x_intermediate.view(B, S, N, D)
                    embeds.append(list(x_intermediate.unbind(dim=1)))

            x = x_mlp
            block_idx += 1
            if len(embeds) == len(self.probed_layers):
                break

        # Decoder forward pass.
        if len(embeds) < len(self.probed_layers):

            # Prepare decoder inputs.
            x = dinov2_backbone.norm(x)
            patch_tokens = x[:, dinov2_backbone.num_register_tokens + 1 :]
            camera_token = slice_expand_and_flatten(aggregator.camera_token, B, S)
            register_token = slice_expand_and_flatten(aggregator.register_token, B, S)
            x = torch.cat([camera_token, register_token, patch_tokens], dim=1)
            _, N, D = x.shape

            # Get RoPE position encoding.
            pos = None
            if aggregator.rope is not None:
                pos = aggregator.position_getter(
                    B * S, h_token, w_token, device=images.device
                )
            if aggregator.patch_start_idx > 0:
                pos = pos + 1
                pos_special = (
                    torch.zeros(B * S, aggregator.patch_start_idx, 2)
                    .to(images.device)
                    .to(pos.dtype)
                )
                pos = torch.cat([pos_special, pos], dim=1)

            # VGGT alternating attention.
            frame_idx = 0
            global_idx = 0
            for _ in range(aggregator.aa_block_num):
                for attn_type in aggregator.aa_order:

                    # Single-view attention.
                    if attn_type == "frame":
                        blk = aggregator.frame_blocks[frame_idx]
                        if x.shape != (B * S, N, D):
                            x = x.view(B, S, N, D).view(B * S, N, D)

                        if pos is not None and pos.shape != (B * S, N, 2):
                            pos = pos.view(B, S, N, 2).view(B * S, N, 2)
                        x_norm = blk.norm1(x)

                        # Block forward pass.
                        x_sva_res = blk.ls1(blk.attn(x_norm, pos=pos))
                        x_sva = x + x_sva_res
                        x_mlp_res = blk.ls2(blk.mlp(blk.norm2(x_sva)))
                        x_mlp = x_sva + x_mlp_res

                        # Compute and store attention.
                        if return_attention and self.probed_layers.has_probe(
                            block_idx, SingleViewAttnLayer, residual=None
                        ):
                            attn = self._compute_attention(blk.attn, x_norm, pos=pos)
                            attn = attn.view(B, S, attn.shape[1], N, N)
                            self._store_self_attention(
                                attention_by_layer,
                                block_idx,
                                list(attn.unbind(dim=1)),
                            )

                        # Store intermediate features.
                        for x_intermediate, layer_type, residual in zip(
                            [x_sva_res, x_sva, x_mlp_res, x_mlp],
                            [
                                SingleViewAttnLayer,
                                SingleViewAttnLayer,
                                SingleViewMLPLayer,
                                SingleViewMLPLayer,
                            ],
                            [True, False, True, False],
                        ):
                            if self.probed_layers.has_probe(
                                block_idx, layer_type, residual
                            ):
                                x_intermediate = x_intermediate.view(B, S, N, D)
                                embeds.append(list(x_intermediate.unbind(dim=1)))

                        x = x_mlp
                        frame_idx += 1

                    # Cross-view attention.
                    elif attn_type == "global":
                        blk = aggregator.global_blocks[global_idx]

                        if x.shape != (B, S * N, D):
                            x = x.view(B, S, N, D).view(B, S * N, D)

                        if pos is not None and pos.shape != (B, S * N, 2):
                            pos = pos.view(B, S, N, 2).view(B, S * N, 2)
                        x_norm = blk.norm1(x)

                        # Block forward pass.
                        x_cva_res = blk.ls1(blk.attn(x_norm, pos=pos))
                        x_cva = x + x_cva_res
                        x_mlp_res = blk.ls2(blk.mlp(blk.norm2(x_cva)))
                        x_mlp = x_cva + x_mlp_res

                        # Recompute and store attention.
                        if return_attention and self.probed_layers.has_probe(
                            block_idx, CrossViewAttnLayer, residual=None
                        ):
                            attn = self._compute_attention(blk.attn, x_norm, pos=pos)
                            self._store_crossview_attention(
                                attention_by_layer,
                                block_idx,
                                attn,
                                num_views=S,
                                tokens_per_view=N,
                            )

                        # Store intermediate features.
                        for x_intermediate, layer_type, residual in zip(
                            [x_cva_res, x_cva, x_mlp_res, x_mlp],
                            [
                                CrossViewAttnLayer,
                                CrossViewAttnLayer,
                                CrossViewMLPLayer,
                                CrossViewMLPLayer,
                            ],
                            [True, False, True, False],
                        ):
                            if self.probed_layers.has_probe(
                                block_idx, layer_type, residual
                            ):
                                x_intermediate = x_intermediate.view(B, S, N, D)
                                embeds.append(list(x_intermediate.unbind(dim=1)))

                        x = x_mlp
                        global_idx += 1

                    else:
                        raise ValueError(f"Unknown attention type: {attn_type}")

                block_idx += 1
                if len(embeds) == len(self.probed_layers):
                    break

        # Map tokens to output.
        if len(embeds) != len(self.probed_layers):
            raise ValueError(
                f"Expected {len(self.probed_layers)} embeds, got {len(embeds)}"
            )
        outputs = list()
        for layer, layer_views in zip(self.probed_layers, embeds):
            if layer.isin_encoder:
                layer_views = [
                    view_tokens[:, dinov2_backbone.num_register_tokens + 1 :]
                    for view_tokens in layer_views
                ]
            else:
                layer_views = [
                    view_tokens[:, aggregator.patch_start_idx :]
                    for view_tokens in layer_views
                ]

            view_outputs = [
                tokens_to_output(
                    "patch",
                    patch_tokens=view_tokens,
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

    @torch.no_grad()
    def predict_reconstruction(
        self,
        *view_images: Float[torch.Tensor, "batch rgb=3 height width"],
        mode: Literal["depth", "pointmap"] = "depth",
    ) -> Sequence[Dict[str, torch.Tensor]]:
        """Run VGGT's native heads and return pointmaps in the first-view frame.

        Args:
            *view_images: Per-view RGB images in the repository's DUSt3R
                normalization, each shaped ``(B, 3, H, W)``. All views must
                have the same spatial shape.
            mode: Reconstruction source. ``"pointmap"`` returns the direct
                VGGT point-head prediction, which is trained in the canonical
                first-view frame. ``"depth"`` predicts depth, camera poses,
                and intrinsics, unprojects depth into the predicted world
                frame, and then maps the points into predicted camera 0.

        Returns:
            One dictionary per view. Each dictionary contains ``pts3d`` with
            shape ``(B, H, W, 3)`` in the first-view coordinate system and
            ``conf`` with shape ``(B, H, W)``. Confidence comes from the point
            head in ``"pointmap"`` mode and from the depth head in ``"depth"``
            mode.

        Raises:
            ValueError: If ``mode`` is neither ``"depth"`` nor ``"pointmap"``.
        """
        images = torch.stack(view_images, dim=1)
        images = dust3r_inv(images)

        prediction = self.vit(images)
        extrinsics, intrinsics = pose_encoding_to_extri_intri(
            prediction["pose_enc"],
            image_size_hw=view_images[0].shape[-2:],
        )  # OpenCV w2c, assumes centered principal point.

        if mode == "pointmap":
            # VGGT point maps are trained in the canonical first-view frame.
            pts3d = prediction["world_points"]  # (B, S, H, W, 3)
            conf = prediction["world_points_conf"]  # (B, S, H, W)
        elif mode == "depth":
            depth = prediction["depth"]  # (B, S, H, W, 1)
            conf = prediction["depth_conf"]  # (B, S, H, W)

            # Follow VGGT's reference geometry path: unproject depth with cameras.
            world_points = []
            for b in range(depth.shape[0]):
                wp_b = unproject_depth_map_to_point_map(
                    depth[b].detach(),
                    extrinsics[b].detach(),
                    intrinsics[b].detach(),
                )
                world_points.append(
                    torch.from_numpy(wp_b).to(depth.device, dtype=depth.dtype)
                )
            world_points = torch.stack(world_points, dim=0)  # (B, S, H, W, 3)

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
