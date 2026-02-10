"""MASt3R / DUSt3R backbone wrapper for feature extraction and probing."""

import sys
import torch

from jaxtyping import Float
from typing import Literal, List, Tuple

sys.path.append(str("thirdp/mast3r"))

from thirdp.mast3r.dust3r.dust3r.utils.misc import interleave
from thirdp.mast3r.mast3r.model import AsymmetricMASt3R
from thirdp.mast3r.dust3r.dust3r.model import AsymmetricCroCo3DStereo
from src.models.utils import tokens_to_output
from src.models.layers import (
    SingleViewAttnLayer,
    CrossViewAttnLayer,
    MLPLayer,
    LayerList,
)


class MASt3R(torch.nn.Module):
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
        ] = "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear",
        encoder_block_idxs: int | List[int] = [23],
        decoder_block_idxs: int | List[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        block_layers: str | List[str] = [
            "self_attn_residual",
            "self_attn",
            "cross_attn_residual",
            "cross_attn",
            "mlp_residual",
            "mlp",
        ],
    ) -> None:
        """Initialize the MASt3R wrapper.

        Args:
            checkpoint: HuggingFace checkpoint name for the pretrained model.
            encoder_block_idxs: Encoder block indices to probe.
            decoder_block_idxs: Decoder block indices to probe.
            block_layers: Layer types to extract features from.
        """
        super().__init__()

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
                        label="self-attention",
                        layer_id=f"enc_sa_residual_{block_idx:02d}",
                        **enc_kwargs,
                    )
                )
            if "self_attn" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx,
                        label="self-attention",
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
                        label="self-attention",
                        layer_id=f"dec_sa_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "self_attn" in block_layers:
                probed_layers.append(
                    SingleViewAttnLayer(
                        block_idx=block_idx_absolute,
                        label="self-attention",
                        layer_id=f"dec_sa_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "cross_attn_residual" in block_layers:
                probed_layers.append(
                    CrossViewAttnLayer(
                        block_idx=block_idx_absolute,
                        is_residual=True,
                        label="cross-attention",
                        layer_id=f"dec_ca_residual_{block_idx:02d}",
                        **dec_kwargs,
                    )
                )
            if "cross_attn" in block_layers:
                probed_layers.append(
                    CrossViewAttnLayer(
                        block_idx=block_idx_absolute,
                        label="cross-attention",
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

    def forward(
        self,
        view1_images: Float[torch.Tensor, "batch rgb=3 height width"],
        view2_images: Float[torch.Tensor, "batch rgb=3 height width"],
        is_symmetrized: bool = False,
    ) -> List[
        Tuple[
            Float[torch.Tensor, "batch channel grid_height grid_width"],
            Float[torch.Tensor, "batch channel grid_height grid_width"],
        ]
    ]:
        """Replicate DUSt3R / MASt3R forward pass while storing intermediate features.

        Args:
            view1_images: First view images of shape (B, 3, H, W).
            view2_images: Second view images of shape (B, 3, H, W).
            is_symmetrized: Whether the input batch is already symmetrized (interleaved).

        Returns:
            List of tuples (view1_features, view2_features) for each probed layer,
            where each feature tensor has shape (B, C, H_grid, W_grid).
        """
        h, w = view1_images.shape[-2:]
        h_token, w_token = h // self.patch_size, w // self.patch_size

        # Tokenize the images.
        if is_symmetrized:
            images = torch.cat(
                (view1_images[::2], view2_images[::2]), dim=0
            )  # saves half of the encoder forward pass
        else:
            images = torch.cat((view1_images, view2_images), dim=0)
        x, patch_positions = self.vit.patch_embed(images)  # (batch token channel)

        # Encoder forward pass.
        embeds = []
        block_idx = 0
        for blk in self.vit.enc_blocks:

            # Encoder block forward pass.
            x_sa_res = blk.drop_path(blk.attn(blk.norm1(x), patch_positions))
            x_sa = x + x_sa_res
            x_mlp_res = blk.drop_path(blk.mlp(blk.norm2(x_sa)))
            x_mlp = x_sa + x_mlp_res

            # Store intermediate features.
            for x_intermediate, layer_type, is_residual in zip(
                [x_sa_res, x_sa, x_mlp_res, x_mlp],
                [SingleViewAttnLayer, SingleViewAttnLayer, MLPLayer, MLPLayer],
                [True, False, True, False],
            ):
                if self.probed_layers.has_probe(block_idx, layer_type, is_residual):
                    x1, x2 = x_intermediate.chunk(2, dim=0)
                    if is_symmetrized:
                        x1, x2 = interleave(x1, x2)
                    embeds.append((x1, x2))

            x = x_mlp
            block_idx += 1
            if len(embeds) == len(self.probed_layers):
                break

        # Decoder forward pass.
        if len(embeds) < len(self.probed_layers.block_idxs):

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

                # Self-attention forward pass.
                x1_sa_res = blk1.drop_path(blk1.attn(blk1.norm1(x1), patch_positions1))
                x2_sa_res = blk2.drop_path(blk2.attn(blk2.norm1(x2), patch_positions2))
                x1_sa = x1 + x1_sa_res
                x2_sa = x2 + x2_sa_res

                if self.probed_layers.has_probe(
                    block_idx, SingleViewAttnLayer, is_residual=True
                ):
                    embeds.append((x1_sa_res, x2_sa_res))
                if self.probed_layers.has_probe(block_idx, SingleViewAttnLayer):
                    embeds.append((x1_sa, x2_sa))

                # Cross-attention forward pass.
                y1_ = blk1.norm_y(x2)
                y2_ = blk2.norm_y(x1)
                x1_ca_res = blk1.drop_path(
                    blk1.cross_attn(
                        blk1.norm2(x1_sa), y1_, y1_, patch_positions1, patch_positions2
                    )
                )
                x2_ca_res = blk2.drop_path(
                    blk2.cross_attn(
                        blk2.norm2(x2_sa), y2_, y2_, patch_positions2, patch_positions1
                    )
                )
                x1_ca = x1_sa + x1_ca_res
                x2_ca = x2_sa + x2_ca_res

                if self.probed_layers.has_probe(
                    block_idx, CrossViewAttnLayer, is_residual=True
                ):
                    embeds.append((x1_ca_res, x2_ca_res))
                if self.probed_layers.has_probe(block_idx, CrossViewAttnLayer):
                    embeds.append((x1_ca, x2_ca))

                # MLP forward pass.
                x1_mlp_res = blk1.drop_path(blk1.mlp(blk1.norm3(x1_ca)))
                x2_mlp_res = blk2.drop_path(blk2.mlp(blk2.norm3(x2_ca)))
                x1_mlp = x1_ca + x1_mlp_res
                x2_mlp = x2_ca + x2_mlp_res

                if self.probed_layers.has_probe(block_idx, MLPLayer, is_residual=True):
                    embeds.append((x1_mlp_res, x2_mlp_res))
                if self.probed_layers.has_probe(block_idx, MLPLayer):
                    embeds.append((x1_mlp, x2_mlp))

                x1, x2 = x1_mlp, x2_mlp
                block_idx += 1
                if len(embeds) == len(self.probed_layers):
                    break

        # Map tokens to output.
        if len(embeds) != len(self.probed_layers.block_idxs):
            raise ValueError(
                f"Expected {len(self.probed_layers.block_idxs)} embeds, got {len(embeds)}"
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

        return outputs


if __name__ == "__main__":
    model = MASt3R(
        checkpoint="naver/DUSt3R_ViTLarge_BaseDecoder_224_linear",
        encoder_block_idxs=[0, 22, 23],
        decoder_block_idxs=[0, 1, 2, 11],
        block_layers=[
            "self_attn_residual",
            "cross_attn_residual",
            "mlp_residual",
            "self_attn",
            "cross_attn",
            "mlp",
        ],
    )
    view1_images = torch.randn(8, 3, 224, 224)
    view2_images = torch.randn(8, 3, 224, 224)
    view1_images, view2_images = interleave(view1_images, view2_images)
    outputs = model(view1_images, view2_images)

    for i in range(len(outputs)):
        layer_id = model.probed_layers.layer_ids[i]
        layer_feats = outputs[i]
        print(layer_id, layer_feats[0].shape)
