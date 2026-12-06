"""DA3 backbone wrapper for feature extraction and probing."""

import sys
import torch
import torchvision.transforms as tvf

from pathlib import Path
from jaxtyping import Float
from typing import Any, Dict, List, Sequence, Tuple, Literal, Type

# Make third-party packages importable regardless of the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "thirdp/da3"))
sys.path.append(str(REPO_ROOT / "thirdp/da3/src"))
sys.path.append(str(REPO_ROOT / "thirdp/vggt"))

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
from thirdp.da3.src.depth_anything_3.api import DepthAnything3 as DA3_backbone
from thirdp.da3.src.depth_anything_3.utils.geometry import (
    unproject_depth,
    world_space_to_camera_space,
)
from thirdp.vggt.vggt.models.aggregator import slice_expand_and_flatten

DA3_CHECKPOINTS = Literal["depth-anything/DA3-GIANT-1.1"]

# (encoder, decoder) block counts; a decoder block is a single/cross-view ViT pair.
DA_3_NUM_BLOCKS = {
    "depth-anything/DA3-GIANT-1.1": (12, 14),
}

DA3_ENC_LAYER_BLOCK_ORDER = [SingleViewAttnLayer, SingleViewMLPLayer]
DA3_DEC_LAYER_BLOCK_ORDER = [
    SingleViewAttnLayer,
    SingleViewMLPLayer,
    CrossViewAttnLayer,
    CrossViewMLPLayer,
]


def get_prev_layer_cls(layer: Layer) -> Type[Layer]:
    """Get the type of the previous layer."""
    layer_order = (
        DA3_ENC_LAYER_BLOCK_ORDER if layer.isin_encoder else DA3_DEC_LAYER_BLOCK_ORDER
    )

    layer_idx = layer_order.index(type(layer))
    return layer_order[(layer_idx - 1) % len(layer_order)]


class DepthAnything3(torch.nn.Module):
    """Wrapper around Depth Anything 3 model for intermediate feature extraction.

    This module loads a pretrained Depth Anything 3 model and provides access to
    intermediate features from specified layers for probing.
    """

    def __init__(
        self,
        checkpoint: DA3_CHECKPOINTS = "depth-anything/DA3-GIANT-1.1",
        encoder_block_idxs: int | List[int] = [11],
        decoder_block_idxs: int | List[int] = list(range(14)),
        block_layers: str | List[str] = [
            "singleview_attn",
            "mlp_singleview_attn",
            "crossview_attn",
            "mlp_crossview_attn",
        ],
        include_pose_token: bool = False,
        skip_mlp_layers: bool = False,
    ) -> None:
        """Initialize the DA3 wrapper.

        Args:
            checkpoint: HuggingFace checkpoint name for the pretrained model.
            encoder_block_idxs: Encoder block indices to probe.
            decoder_block_idxs: Decoder block indices to probe.
            block_layers: Layer types to extract features from.
            include_pose_token: Whether decoder patch features should be
                concatenated with their frame-level camera token.
            skip_mlp_layers: Remove decoder MLPs and skip their residual
                branches. Encoder MLPs are unaffected.
        """
        super().__init__()

        self.include_pose_token = include_pose_token
        self.skip_mlp_layers = skip_mlp_layers

        # Load model.
        self.checkpoint_name = checkpoint
        self.vit = DA3_backbone.from_pretrained(checkpoint).eval().to(torch.float32)
        self.patch_size = self.vit.model.PATCH_SIZE
        self.base_feat_dim = self.vit.model.backbone.pretrained.embed_dim

        self.num_encoder_blocks, self.num_decoder_blocks = DA_3_NUM_BLOCKS[checkpoint]
        for block in self.vit.model.backbone.pretrained.blocks[
            self.num_encoder_blocks :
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
            if block_idx >= self.num_encoder_blocks:
                raise ValueError(
                    f"Encoder block index {block_idx} is out of range for checkpoint {checkpoint} with {self.num_encoder_blocks} encoder blocks"
                )
            enc_kwargs = dict(feat_dim=self.base_feat_dim, isin_decoder=False)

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
            if block_idx >= self.num_decoder_blocks:
                raise ValueError(
                    f"Decoder block index {block_idx} is out of range for checkpoint {checkpoint} with {self.num_decoder_blocks} decoder blocks"
                )
            block_idx_absolute = block_idx + self.num_encoder_blocks
            feat_dim = (
                self.base_feat_dim
                if not self.include_pose_token
                else 2 * self.base_feat_dim
            )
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
        """Replicate DA3 forward pass while storing intermediate features.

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
        dinov2_backbone = self.vit.model.backbone.pretrained
        x = dinov2_backbone.prepare_tokens_with_masks(images)
        _, _, N, D = x.shape
        x = x.view(B * S, N, D)
        num_register_tokens = (
            0
            if dinov2_backbone.register_tokens is None
            else dinov2_backbone.register_tokens.shape[1]
        )

        # Get RoPE position encoding.
        pos, pos_nodiff = None, None
        if dinov2_backbone.rope is not None:
            pos, pos_nodiff = dinov2_backbone._prepare_rope(B, S, H, W, x.device)

        # Encoder forward pass.
        embeds = []
        attention_by_layer: Dict[str, Dict[str, Any]] = {}
        block_idx = 0
        for idx in range(self.num_encoder_blocks):
            blk = dinov2_backbone.blocks[idx]
            lpos = pos if block_idx >= dinov2_backbone.rope_start else None

            # Encoder block forward pass.
            x_norm = blk.norm1(x)
            x_sva_res = blk.ls1(blk.attn(x_norm, pos=lpos))
            x_sva = x + x_sva_res
            x_mlp_res = blk.ls2(blk.mlp(blk.norm2(x_sva)))
            x_mlp = x_sva + x_mlp_res

            if return_attention and self.probed_layers.has_probe(
                block_idx, SingleViewAttnLayer, residual=None
            ):
                attn = self._compute_attention(blk.attn, x_norm, pos=lpos)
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

            # DA3 alternating attention.
            for dec_idx in range(len(dinov2_backbone.blocks) - self.num_encoder_blocks):
                idx = self.num_encoder_blocks + dec_idx
                blk = dinov2_backbone.blocks[idx]
                lpos = pos if idx >= dinov2_backbone.rope_start else None
                gpos = pos_nodiff if idx >= dinov2_backbone.rope_start else None

                # Insert the camera token where alternating attention starts in DA3.
                if idx == dinov2_backbone.alt_start:
                    patch_tokens = x[:, num_register_tokens + 1 :]
                    camera_token = slice_expand_and_flatten(
                        dinov2_backbone.camera_token.unsqueeze(-2), B, S
                    )
                    if num_register_tokens > 0:
                        register_tokens = slice_expand_and_flatten(
                            dinov2_backbone.register_tokens, B, S
                        )
                        x = torch.cat(
                            [camera_token, register_tokens, patch_tokens], dim=1
                        )
                    else:
                        x = torch.cat([camera_token, patch_tokens], dim=1)
                    _, N, D = x.shape

                # Cross-view attention.
                if idx % 2 == 1:

                    if x.shape != (B, S * N, D):
                        x = x.view(B, S, N, D).view(B, S * N, D)

                    if gpos is not None and gpos.shape != (B, S * N, 2):
                        gpos = gpos.view(B, S, N, 2).view(B, S * N, 2)

                    # Block forward pass.
                    x_norm = blk.norm1(x)
                    x_cva_res = blk.ls1(blk.attn(x_norm, pos=gpos))
                    x_cva = x + x_cva_res
                    x_mlp_res = blk.ls2(blk.mlp(blk.norm2(x_cva)))
                    x_mlp = x_cva + x_mlp_res

                    # Recompute and store attention.
                    if return_attention and self.probed_layers.has_probe(
                        block_idx, CrossViewAttnLayer, residual=None
                    ):
                        attn = self._compute_attention(blk.attn, x_norm, pos=gpos)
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

                # Per-view attention.
                else:
                    if x.shape != (B * S, N, D):
                        x = x.view(B, S, N, D).view(B * S, N, D)

                    if lpos is not None and lpos.shape != (B * S, N, 2):
                        lpos = lpos.view(B, S, N, 2).view(B * S, N, 2)

                    # Block forward pass.
                    x_norm = blk.norm1(x)
                    x_sva_res = blk.ls1(blk.attn(x_norm, pos=lpos))
                    x_sva = x + x_sva_res
                    x_mlp_res = blk.ls2(blk.mlp(blk.norm2(x_sva)))
                    x_mlp = x_sva + x_mlp_res

                    # Compute and store attention.
                    if return_attention and self.probed_layers.has_probe(
                        block_idx, SingleViewAttnLayer, residual=None
                    ):
                        attn = self._compute_attention(blk.attn, x_norm, pos=lpos)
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

                # A decoder block groups one single-view and one cross-view block.
                if dec_idx % 2 == 1:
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
                    view_tokens[:, num_register_tokens + 1 :]
                    for view_tokens in layer_views
                ]
            else:
                patch_views = []
                for view_tokens in layer_views:
                    camera_token = view_tokens[:, 0]
                    patch_tokens = view_tokens[:, num_register_tokens + 1 :]
                    if self.include_pose_token:
                        patch_tokens = self._append_pose_token_to_patches(
                            patch_tokens,
                            camera_token,
                        )
                    patch_views.append(patch_tokens)
                layer_views = patch_views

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

    @staticmethod
    def _append_pose_token_to_patches(
        patch_tokens: Float[torch.Tensor, "batch patches dim"],
        pose_token: Float[torch.Tensor, "batch dim"],
    ) -> Float[torch.Tensor, "batch patches doubled_dim"]:
        """Concatenate every patch token with its frame-level camera token."""
        pose_tokens = pose_token[:, None, :].expand(-1, patch_tokens.shape[1], -1)
        return torch.cat([patch_tokens, pose_tokens], dim=-1)

    def _compute_attention(
        self,
        attn_module: torch.nn.Module,
        x: Float[torch.Tensor, "batch tokens dim"],
        pos: Float[torch.Tensor, "batch tokens two"] | None = None,
    ) -> Float[torch.Tensor, "batch heads query_tokens key_tokens"]:
        """Compute attention probabilities from a DA3 attention module.

        Args:
            attn_module: DA3 attention module.
            x: Normalized token embeddings.
            pos: Optional token positions for RoPE.

        Returns:
            Attention probabilities with shape (B, H, Q, K).
        """
        feat_dim = self.base_feat_dim
        attn_head_dim = feat_dim // self.vit.model.backbone.pretrained.num_heads

        bsz, n_tokens, dim = x.shape
        qkv = (
            attn_module.qkv(x)
            .reshape(bsz, n_tokens, 3, attn_module.num_heads, attn_head_dim)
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
        """Store self-view attention maps for a probed block.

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
        num_register_tokens = (
            0
            if self.vit.model.backbone.pretrained.register_tokens is None
            else self.vit.model.backbone.pretrained.register_tokens.shape[1]
        )
        special_tokens = num_register_tokens + 1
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
            attn: Full cross-view attention over concatenated tokens from all views.
            num_views: Number of views in the batch sequence.
            tokens_per_view: Number of tokens per view.
        """
        layers = self.probed_layers.get_probe_layers(
            block_idx, CrossViewAttnLayer, residual=None
        )
        layer = next((layer for layer in layers if not layer.is_residual), layers[0])

        # Filter camera and register tokens.
        num_register_tokens = (
            0
            if self.vit.model.backbone.pretrained.register_tokens is None
            else self.vit.model.backbone.pretrained.register_tokens.shape[1]
        )
        special_tokens = num_register_tokens + 1

        query_to_targets: Dict[int, List[torch.Tensor]] = {}
        for src_view in range(num_views):
            src_start = src_view * tokens_per_view + special_tokens
            src_end = (src_view + 1) * tokens_per_view
            src_slice = slice(src_start, src_end)
            target_maps: List[torch.Tensor] = []

            for tgt_view in range(num_views):
                tgt_start = tgt_view * tokens_per_view + special_tokens
                tgt_end = (tgt_view + 1) * tokens_per_view
                tgt_slice = slice(tgt_start, tgt_end)
                target_maps.append(attn[:, :, src_slice, tgt_slice].detach())
            query_to_targets[src_view] = target_maps
        attention_by_layer[layer.layer_id] = query_to_targets

    @torch.no_grad()
    def predict_reconstruction(
        self,
        *view_images: Float[torch.Tensor, "batch rgb=3 height width"],
    ) -> List[Dict[str, torch.Tensor]]:
        """Run the pretrained DA3 depth and ray-pose pipeline.

        Args:
            *view_images: Input images of shape (B, 3, H, W), one per view.

        Returns:
            One dictionary per view with "pts3d" (B, H, W, 3), in the first view
            camera coordinate system, and "conf" (B, H, W).
        """
        images = torch.stack(view_images, dim=1)
        images = self.image_transform(images)
        device = images.device

        raw_output = self.vit.model(images, use_ray_pose=True)

        prediction = self.vit._convert_to_prediction(raw_output)
        prediction = self.vit._align_to_input_extrinsics_intrinsics(
            None, None, prediction
        )

        intrinsics = torch.from_numpy(prediction.intrinsics).to(device)
        extrinsics = torch.from_numpy(prediction.extrinsics).to(device)
        depth = torch.from_numpy(prediction.depth).to(device)
        conf = torch.from_numpy(prediction.conf).to(device)

        # DA3 predictions are flattened over batch and views: reshape to (B, S, ...).
        bsz = view_images[0].shape[0]
        nviews = len(view_images)
        intrinsics = intrinsics.reshape(bsz, nviews, 3, 3)
        extrinsics = extrinsics.reshape(bsz, nviews, *extrinsics.shape[-2:])
        if extrinsics.shape[-2:] == (4, 4):
            extrinsics = extrinsics[..., :3, :]
        depth = depth.reshape(bsz, nviews, *depth.shape[-2:]).unsqueeze(-1)
        conf = conf.reshape(bsz, nviews, *conf.shape[-2:])

        w2cs = torch.zeros(
            *extrinsics.shape[:-2],
            4,
            4,
            dtype=extrinsics.dtype,
            device=extrinsics.device,
        )
        w2cs[..., :3, :4] = extrinsics
        w2cs[..., 3, 3] = 1
        c2ws = torch.linalg.inv(w2cs)
        world_points = unproject_depth(depth, intrinsics, c2ws)

        # Express points in the first view camera coordinate system.
        ref_c2w = c2ws[:, :1]
        points_in_ref = world_space_to_camera_space(world_points, ref_c2w).squeeze(2)

        preds = []
        for pts3d_view, conf_view in zip(
            points_in_ref.unbind(dim=1), conf.unbind(dim=1)
        ):
            preds.append({"pts3d": pts3d_view, "conf": conf_view})
        return preds
