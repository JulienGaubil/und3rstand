"""DUSt3R (and MASt3R) backbone wrapper for feature extraction and probing."""

import sys
import torch
import numpy as np

from pathlib import Path
from jaxtyping import Float
from typing import Any, Dict, List, Tuple, Literal, Type

# Make third-party packages importable regardless of the working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO_ROOT / "thirdp/mast3r"))
sys.path.append(str(REPO_ROOT / "thirdp/mast3r/dust3r"))

from src.backbones.layers import (
    Layer,
    SingleViewAttnLayer,
    CrossViewAttnLayer,
    MLPLayer,
    LayerList,
)
from src.backbones.utils import OptionalMLP, tf32_matmul, tokens_to_output

# CroCo enables TF32 matmuls globally at import: restore the setting, the
# forward passes enable them locally.
_ALLOW_TF32 = torch.backends.cuda.matmul.allow_tf32
from thirdp.mast3r.dust3r.dust3r.model import AsymmetricCroCo3DStereo
from thirdp.mast3r.dust3r.dust3r.utils.misc import interleave
from thirdp.mast3r.mast3r.model import AsymmetricMASt3R

torch.backends.cuda.matmul.allow_tf32 = _ALLOW_TF32

DUST3R_ENC_LAYER_BLOCK_ORDER = [SingleViewAttnLayer, MLPLayer]
DUST3R_DEC_LAYER_BLOCK_ORDER = [SingleViewAttnLayer, CrossViewAttnLayer, MLPLayer]


def get_prev_layer_cls(layer: Layer) -> Type[Layer]:
    """Get the type of the previous layer."""
    layer_order = (
        DUST3R_ENC_LAYER_BLOCK_ORDER
        if layer.isin_encoder
        else DUST3R_DEC_LAYER_BLOCK_ORDER
    )

    layer_idx = layer_order.index(type(layer))
    return layer_order[(layer_idx - 1) % len(layer_order)]


def create_custom_dustr_batch(
    im1: (
        Float[torch.Tensor, "batch channel height width"]
        | Float[torch.Tensor, "channel height width"]
    ),
    im2: (
        Float[torch.Tensor, "batch channel height width"]
        | Float[torch.Tensor, "channel height width"]
    ),
    device: str | torch.device,
) -> List[Dict[str, Any]]:
    """Create DUSt3R/MASt3R view dictionaries from a pair of image batches.

    Args:
        im1: First view images of shape (B, C, H, W) or (C, H, W).
        im2: Second view images, with the same shape as ``im1``.
        device: Device of the output tensors.

    Returns:
        The two view dictionaries expected by the DUSt3R/MASt3R forward pass.

    Raises:
        ValueError: If the image shapes are invalid or do not match.
    """

    if im1.ndim == 3:
        im1 = im1.unsqueeze(0)
    if im2.ndim == 3:
        im2 = im2.unsqueeze(0)
    if im1.ndim != 4 or im2.ndim != 4:
        raise ValueError(
            f"Expected image tensors of shape (B,C,H,W) or (C,H,W), got {tuple(im1.shape)} and {tuple(im2.shape)}"
        )
    if im1.shape[0] != im2.shape[0]:
        raise ValueError(f"Batch size mismatch: {im1.shape[0]} vs {im2.shape[0]}")
    if im1.shape[-2:] != im2.shape[-2:]:
        raise ValueError(f"Image size mismatch: {im1.shape[-2:]} vs {im2.shape[-2:]}")

    # Keep only the RGB channels.
    if im1.shape[1] != 3:
        im1 = im1[:, :3]
    if im2.shape[1] != 3:
        im2 = im2[:, :3]
    ims = [im1, im2]
    batch_size = im1.shape[0]
    device = torch.device(device)

    views = list()
    for k in range(2):
        im = ims[k]
        height, width = im.shape[-2:]
        true_shape = torch.tensor(np.int32((height, width)), device=device)[None].to(
            torch.int32
        )
        true_shape = true_shape.repeat(batch_size, 1)

        sample_idx = torch.arange(batch_size, device=device, dtype=torch.long)
        aug_cro_idx = torch.zeros(batch_size, device=device, dtype=torch.long)
        view_idx = torch.full((batch_size,), k, device=device, dtype=torch.long)

        view = dict(
            img=im.to(device),
            true_shape=true_shape,
            idx=(sample_idx, aug_cro_idx, view_idx),
            label="custom",
            instance=[f"custom_{i}" for i in range(batch_size)],
        )
        views.append(view)
    return views


class DUSt3R(torch.nn.Module):
    """Wrapper around DUSt3R/MASt3R models for intermediate feature extraction.

    This module loads a pretrained DUSt3R or MASt3R model and provides access to
    intermediate features from specified encoder and decoder layers for probing.
    """

    def __init__(
        self,
        checkpoint: Literal[
            "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear",
            "naver/DUSt3R_ViTLarge_BaseDecoder_512_linear",
            "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt",
            "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric",
        ] = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt",
        encoder_block_idxs: int | List[int] = [23],
        decoder_block_idxs: int | List[int] = list(range(12)),
        block_layers: str | List[str] = ["self_attn", "cross_attn", "mlp"],
        skip_mlp_layers: bool = False,
    ) -> None:
        """Initialize the DUSt3R wrapper.

        Args:
            checkpoint: HuggingFace checkpoint name for the pretrained model.
            encoder_block_idxs: Encoder block indices to probe.
            decoder_block_idxs: Decoder block indices to probe.
            block_layers: Layer types to extract features from.
            skip_mlp_layers: Remove decoder MLPs and skip their residual
                branches. Encoder MLPs are unaffected.
        """
        super().__init__()
        self.skip_mlp_layers = skip_mlp_layers

        # Load model.
        self.checkpoint_name = checkpoint.split("/")[-1]
        model_name = self.checkpoint_name.split("_")[0].lower()
        if model_name == "mast3r":
            model = AsymmetricMASt3R.from_pretrained(checkpoint)
        elif model_name == "dust3r":
            model = AsymmetricCroCo3DStereo.from_pretrained(checkpoint)
        else:
            raise ValueError(f"Invalid model name: {model_name}")
        self.vit = model.eval().to(torch.float32)
        self.patch_size = model.croco_args["patch_size"]
        self.num_encoder_blocks = len(self.vit.enc_blocks)
        for block in [*self.vit.dec_blocks, *self.vit.dec_blocks2]:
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
                "self_attn_residual",
                "self_attn",
                "cross_attn_residual",
                "cross_attn",
                "mlp_residual",
                "mlp",
            ]
            for layer in block_layers
        ):
            raise ValueError("Invalid block layers")

        probed_layers = list()
        for block_idx in encoder_block_idxs:
            enc_kwargs = dict(feat_dim=model.enc_embed_dim, isin_decoder=False)

            if "self_attn_residual" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx,
                        is_residual=True,
                        label="single-view attention",
                        layer_id=f"enc_sa_residual_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )
            if "self_attn" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx,
                        label="single-view attention",
                        layer_id=f"enc_sa_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )
            if "mlp_residual" in block_layers:
                probed_layers.append(
                    MLPLayer(
                        block_idx=block_idx,
                        is_residual=True,
                        label="mlp",
                        layer_id=f"enc_mlp_residual_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )
            if "mlp" in block_layers:
                probed_layers.append(
                    MLPLayer(
                        block_idx=block_idx,
                        label="mlp",
                        layer_id=f"enc_mlp_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )

        for block_idx in decoder_block_idxs:
            block_idx_absolute = block_idx + len(self.vit.enc_blocks)
            dec_kwargs = dict(feat_dim=model.dec_embed_dim)

            if "self_attn_residual" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx_absolute,
                        is_residual=True,
                        label="single-view attention",
                        layer_id=f"dec_sa_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "self_attn" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx_absolute,
                        label="single-view attention",
                        layer_id=f"dec_sa_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "cross_attn_residual" in block_layers:
                probed_layers.append(
                    CrossViewAttnLayer(
                        block_idx=block_idx_absolute,
                        is_residual=True,
                        label="cross-view attention",
                        layer_id=f"dec_ca_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "cross_attn" in block_layers:
                probed_layers.append(
                    CrossViewAttnLayer(
                        block_idx=block_idx_absolute,
                        label="cross-view attention",
                        layer_id=f"dec_ca_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "mlp_residual" in block_layers:
                probed_layers.append(
                    MLPLayer(
                        block_idx=block_idx_absolute,
                        is_residual=True,
                        label="mlp",
                        layer_id=f"dec_mlp_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "mlp" in block_layers:
                probed_layers.append(
                    MLPLayer(
                        block_idx=block_idx_absolute,
                        label="mlp",
                        layer_id=f"dec_mlp_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )

        self.probed_layers = LayerList(probed_layers)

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
                if isinstance(curr_layer, MLPLayer):
                    valid_pair = next_layer.block_idx == curr_layer.block_idx + 1
                else:
                    valid_pair = curr_layer.block_idx == next_layer.block_idx

            if valid_pair:
                layer_pairs.append((curr_layer, next_layer))

        return layer_pairs

    @tf32_matmul()
    def forward(
        self,
        view1_images: Float[torch.Tensor, "batch rgb=3 height width"],
        view2_images: Float[torch.Tensor, "batch rgb=3 height width"],
        is_symmetrized: bool = False,
        return_attention: bool = False,
    ) -> (
        List[
            Tuple[
                Float[torch.Tensor, "batch channel grid_height grid_width"],
                Float[torch.Tensor, "batch channel grid_height grid_width"],
            ]
        ]
        | Tuple[
            List[
                Tuple[
                    Float[torch.Tensor, "batch channel grid_height grid_width"],
                    Float[torch.Tensor, "batch channel grid_height grid_width"],
                ]
            ],
            Dict[str, Any],
        ]
    ):
        """Replicate DUSt3R / MASt3R forward pass while storing intermediate features.

        Args:
            view1_images: First view images of shape (B, 3, H, W).
            view2_images: Second view images of shape (B, 3, H, W).
            is_symmetrized: Whether the input batch is already symmetrized (interleaved).
            return_attention: Whether to also return the attention maps of the
                probed attention layers.

        Returns:
            List of tuples (view1_features, view2_features) for each probed layer,
            where each feature tensor has shape (B, C, H_grid, W_grid). If
            ``return_attention`` is True, also returns a metadata dictionary with
            the token grid size ("token_hw") and the attention maps indexed by
            layer id and query view ("layers").
        """
        h, w = view1_images.shape[-2:]
        h_token, w_token = h // self.patch_size, w // self.patch_size

        # Tokenize the images.
        if is_symmetrized:
            # Symmetrized pairs share images, which saves half of the encoder pass.
            images = torch.cat((view1_images[::2], view2_images[::2]), dim=0)
        else:
            images = torch.cat((view1_images, view2_images), dim=0)
        x, patch_positions = self.vit.patch_embed(images)  # (batch token channel)

        # Encoder forward pass.
        embeds = []
        attention_by_layer: Dict[str, Dict[str, Any]] = {}
        block_idx = 0
        for blk in self.vit.enc_blocks:
            x_norm = blk.norm1(x)

            # Encoder block forward pass.
            x_sa_res = blk.drop_path(blk.attn(x_norm, patch_positions))
            x_sa = x + x_sa_res
            x_mlp_res = blk.drop_path(blk.mlp(blk.norm2(x_sa)))
            x_mlp = x_sa + x_mlp_res

            # Recompute and store self-attention.
            if return_attention and self.probed_layers.has_probe(
                block_idx, SingleViewAttnLayer, residual=None
            ):
                attn = self._compute_self_attention(blk.attn, x_norm, patch_positions)
                x1_attn, x2_attn = attn.chunk(2, dim=0)
                if is_symmetrized:
                    x1_attn, x2_attn = interleave(x1_attn, x2_attn)
                self._store_self_attention(
                    attention_by_layer, block_idx, x1_attn, x2_attn
                )

            # Store intermediate features.
            for x_intermediate, layer_type, residual in zip(
                [x_sa_res, x_sa, x_mlp_res, x_mlp],
                [SingleViewAttnLayer, SingleViewAttnLayer, MLPLayer, MLPLayer],
                [True, False, True, False],
            ):
                if self.probed_layers.has_probe(block_idx, layer_type, residual):
                    x1, x2 = x_intermediate.chunk(2, dim=0)
                    if is_symmetrized:
                        x1, x2 = interleave(x1, x2)
                    embeds.append((x1, x2))

            x = x_mlp
            block_idx += 1
            if len(embeds) == len(self.probed_layers):
                break

        # Decoder forward pass.
        if len(embeds) < len(self.probed_layers):

            # Prepare decoder inputs.
            x = self.vit.enc_norm(x)
            x1, x2 = x.chunk(2, dim=0)
            patch_positions1, patch_positions2 = patch_positions.chunk(2, dim=0)
            if is_symmetrized:
                x1, x2 = interleave(x1, x2)
                patch_positions1, patch_positions2 = interleave(
                    patch_positions1, patch_positions2
                )
            x1 = self.vit.decoder_embed(x1)
            x2 = self.vit.decoder_embed(x2)

            # Iterate through pairs of decoder blocks.
            for blk1, blk2 in zip(self.vit.dec_blocks, self.vit.dec_blocks2):
                x1_norm = blk1.norm1(x1)
                x2_norm = blk2.norm1(x2)

                # Self-attention forward pass.
                x1_sa_res = blk1.drop_path(blk1.attn(x1_norm, patch_positions1))
                x2_sa_res = blk2.drop_path(blk2.attn(x2_norm, patch_positions2))
                x1_sa = x1 + x1_sa_res
                x2_sa = x2 + x2_sa_res

                # Recompute and store self-attention.
                if return_attention and self.probed_layers.has_probe(
                    block_idx, SingleViewAttnLayer, residual=None
                ):
                    x1_attn = self._compute_self_attention(
                        blk1.attn, x1_norm, patch_positions1
                    )
                    x2_attn = self._compute_self_attention(
                        blk2.attn, x2_norm, patch_positions2
                    )
                    self._store_self_attention(
                        attention_by_layer, block_idx, x1_attn, x2_attn
                    )

                if self.probed_layers.has_probe(
                    block_idx, SingleViewAttnLayer, residual=True
                ):
                    embeds.append((x1_sa_res, x2_sa_res))
                if self.probed_layers.has_probe(block_idx, SingleViewAttnLayer):
                    embeds.append((x1_sa, x2_sa))

                # Cross-attention forward pass.
                y1_ = blk1.norm_y(x2)
                y2_ = blk2.norm_y(x1)
                x1_ca_norm = blk1.norm2(x1_sa)
                x2_ca_norm = blk2.norm2(x2_sa)
                x1_ca_res = blk1.drop_path(
                    blk1.cross_attn(
                        x1_ca_norm, y1_, y1_, patch_positions1, patch_positions2
                    )
                )
                x2_ca_res = blk2.drop_path(
                    blk2.cross_attn(
                        x2_ca_norm, y2_, y2_, patch_positions2, patch_positions1
                    )
                )
                x1_ca = x1_sa + x1_ca_res
                x2_ca = x2_sa + x2_ca_res

                # Recompute and store cross-attention.
                if return_attention and self.probed_layers.has_probe(
                    block_idx, CrossViewAttnLayer, residual=None
                ):
                    x1_attn = self._compute_cross_attention(
                        blk1.cross_attn,
                        x1_ca_norm,
                        y1_,
                        y1_,
                        patch_positions1,
                        patch_positions2,
                    )
                    x2_attn = self._compute_cross_attention(
                        blk2.cross_attn,
                        x2_ca_norm,
                        y2_,
                        y2_,
                        patch_positions2,
                        patch_positions1,
                    )
                    self._store_crossview_attention(
                        attention_by_layer, block_idx, x1_attn, x2_attn
                    )

                if self.probed_layers.has_probe(
                    block_idx, CrossViewAttnLayer, residual=True
                ):
                    embeds.append((x1_ca_res, x2_ca_res))
                if self.probed_layers.has_probe(block_idx, CrossViewAttnLayer):
                    embeds.append((x1_ca, x2_ca))

                # MLP forward pass.
                x1_mlp_res = blk1.drop_path(blk1.mlp(blk1.norm3(x1_ca)))
                x2_mlp_res = blk2.drop_path(blk2.mlp(blk2.norm3(x2_ca)))
                x1_mlp = x1_ca + x1_mlp_res
                x2_mlp = x2_ca + x2_mlp_res

                if self.probed_layers.has_probe(block_idx, MLPLayer, residual=True):
                    embeds.append((x1_mlp_res, x2_mlp_res))
                if self.probed_layers.has_probe(block_idx, MLPLayer):
                    embeds.append((x1_mlp, x2_mlp))

                x1, x2 = x1_mlp, x2_mlp
                block_idx += 1
                if len(embeds) == len(self.probed_layers):
                    break

        # Map tokens to output.
        if len(embeds) != len(self.probed_layers):
            raise ValueError(
                f"Expected {len(self.probed_layers)} embeds, got {len(embeds)}"
            )
        outputs = list()
        for x1, x2 in embeds:
            x1 = tokens_to_output(
                "patch", patch_tokens=x1, cls_token=None, feat_hw=(h_token, w_token)
            )
            x2 = tokens_to_output(
                "patch", patch_tokens=x2, cls_token=None, feat_hw=(h_token, w_token)
            )
            outputs.append((x1, x2))

        if not return_attention:
            return outputs

        metadata = {
            "token_hw": [h_token, w_token],
            "layers": attention_by_layer,
        }
        return outputs, metadata

    @torch.no_grad()
    @tf32_matmul()
    def predict_reconstruction(
        self,
        view1_images: Float[torch.Tensor, "batch rgb=3 height width"],
        view2_images: Float[torch.Tensor, "batch rgb=3 height width"],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Run the pretrained DUSt3R/MASt3R head on an image pair.

        Args:
            view1_images: First view images of shape (B, 3, H, W).
            view2_images: Second view images of shape (B, 3, H, W).

        Returns:
            One dictionary per view with "pts3d" (B, H, W, 3), in the first view
            coordinate system, and "conf" (B, H, W).
        """
        view1, view2 = create_custom_dustr_batch(
            view1_images,
            view2_images,
            device=view1_images.device,
        )
        pred1, pred2 = self.vit(view1, view2)
        pred1_out = {"pts3d": pred1["pts3d"], "conf": pred1["conf"]}
        pred2_out = {"pts3d": pred2["pts3d_in_other_view"], "conf": pred2["conf"]}
        return pred1_out, pred2_out

    @staticmethod
    def _compute_self_attention(
        attn_module: torch.nn.Module,
        x: Float[torch.Tensor, "batch tokens dim"],
        xpos: Float[torch.Tensor, "batch tokens two"],
    ) -> Float[torch.Tensor, "batch heads query_tokens key_tokens"]:
        """Compute self-attention probabilities from a DUSt3R self-attention module.

        Args:
            attn_module: DUSt3R self-attention module.
            x: Normalized token embeddings.
            xpos: Token positions used by RoPE.

        Returns:
            Self-attention probabilities with shape (B, H, Q, K).
        """
        bsz, n_tokens, dim = x.shape
        qkv = (
            attn_module.qkv(x)
            .reshape(
                bsz, n_tokens, 3, attn_module.num_heads, dim // attn_module.num_heads
            )
            .transpose(1, 3)
        )
        q, k, _ = [qkv[:, :, i] for i in range(3)]

        if attn_module.rope is not None:
            q = attn_module.rope(q, xpos)
            k = attn_module.rope(k, xpos)

        attn = (q @ k.transpose(-2, -1)) * attn_module.scale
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
        x1_attn: Float[torch.Tensor, "batch heads query_tokens key_tokens"],
        x2_attn: Float[torch.Tensor, "batch heads query_tokens key_tokens"],
    ) -> None:
        """Store 2-view self-attention maps for a probed block.

        Args:
            attention_by_layer: Attention output dictionary indexed by layer id.
            block_idx: Transformer block index.
            x1_attn: Self-attention of view 1 to view 1.
            x2_attn: Self-attention of view 2 to view 2.

        """
        layers = self.probed_layers.get_probe_layers(
            block_idx, SingleViewAttnLayer, residual=None
        )
        layer = next((layer for layer in layers if not layer.is_residual), layers[0])
        attention_by_layer[layer.layer_id] = {
            0: [x1_attn.detach(), None],
            1: [None, x2_attn.detach()],
        }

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
        x1_attn: Float[torch.Tensor, "batch heads query_tokens key_tokens"],
        x2_attn: Float[torch.Tensor, "batch heads query_tokens key_tokens"],
    ) -> None:
        """Store 2-view cross-attention maps for a probed block.

        Args:
            attention_by_layer: Attention output dictionary indexed by layer id.
            block_idx: Transformer block index.
            x1_attn: Cross-attention of view 1 to view 2.
            x2_attn: Cross-attention of view 2 to view 1.

        """
        layers = self.probed_layers.get_probe_layers(
            block_idx, CrossViewAttnLayer, residual=None
        )
        layer = next((layer for layer in layers if not layer.is_residual), layers[0])
        attention_by_layer[layer.layer_id] = {
            0: [None, x1_attn.detach()],
            1: [x2_attn.detach(), None],
        }

    @staticmethod
    def _compute_cross_attention(
        attn_module: torch.nn.Module,
        query: Float[torch.Tensor, "batch query_tokens dim"],
        key: Float[torch.Tensor, "batch key_tokens dim"],
        value: Float[torch.Tensor, "batch key_tokens dim"],
        qpos: Float[torch.Tensor, "batch query_tokens two"],
        kpos: Float[torch.Tensor, "batch key_tokens two"],
    ) -> Float[torch.Tensor, "batch heads query_tokens key_tokens"]:
        """Compute cross-attention probabilities from a DUSt3R cross-attention module.

        Args:
            attn_module: DUSt3R cross-attention module.
            query: Query tokens.
            key: Key tokens.
            value: Value tokens.
            qpos: Query token positions for RoPE.
            kpos: Key token positions for RoPE.

        Returns:
            Cross-attention probabilities with shape (B, H, Q, K).
        """
        bsz, n_query, dim = query.shape
        n_key = key.shape[1]

        q = (
            attn_module.projq(query)
            .reshape(bsz, n_query, attn_module.num_heads, dim // attn_module.num_heads)
            .permute(0, 2, 1, 3)
        )
        k = (
            attn_module.projk(key)
            .reshape(bsz, n_key, attn_module.num_heads, dim // attn_module.num_heads)
            .permute(0, 2, 1, 3)
        )
        _ = attn_module.projv(value)

        if attn_module.rope is not None:
            q = attn_module.rope(q, qpos)
            k = attn_module.rope(k, kpos)

        attn = (q @ k.transpose(-2, -1)) * attn_module.scale
        return attn.softmax(dim=-1)
