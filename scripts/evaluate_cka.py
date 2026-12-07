"""Calibrated linear CKA between the MVT layers of a backbone.

Linear CKA is accumulated over every patch token of the dataset. For every
layer pair, a fixed random subset of patch tokens is also stored and used to
calibrate the score against a permutation baseline
(`calibrated_similarity.calibrate`): the calibrated score rescales the observed
one so that the baseline threshold maps to 0. Scores are computed for view 1,
view 2 and both views pooled ("global").

Example:
    python -m scripts.evaluate_cka --backbone dust3r \\
        --save-path metrics/features/cka_dust3r.pkl
"""

import torch
import pickle
import argparse
import numpy as np

from tqdm import tqdm
from pathlib import Path
from typing import Any, Iterable
from omegaconf import OmegaConf
from calibrated_similarity import calibrate
from torch.utils.data import DataLoader

from scripts.common import (
    BACKBONE_CONFIGS,
    LOCAL_EVALUATION_DATASETS,
    build_single_evaluation_dataloader,
    get_backbone,
)
from src.backbones.layers import Layer
from src.utils.util import prepare_batch

VIEWS = ("view_1", "view_2")
# Seed offsets of the calibration permutations, per view.
CALIBRATION_SEED_OFFSETS = {"view_1": 30_000, "view_2": 40_000, "global": 50_000}

LayerPair = tuple[int, int]


def select_layers(layers: list[Layer], layer_selection: str) -> list[tuple[int, Layer]]:
    """Select non-residual decoder layers.

    Args:
        layers: Ordered probed layers of the backbone wrapper.
        layer_selection: `"all"` to keep every such layer, or `"block_output"`
            to keep only the last one of each block.

    Returns:
        `(layer_index, layer)` pairs in forward order.
    """
    layers = [
        (layer_idx, layer)
        for layer_idx, layer in enumerate(layers)
        if not layer.is_residual and layer.isin_decoder
    ]
    if layer_selection == "all":
        return layers
    if layer_selection != "block_output":
        raise ValueError(f"Unsupported layer_selection: {layer_selection}")

    # Layers are in forward order, so the last one seen for a block is its output.
    last_layer_by_block = {layer.block_idx: (idx, layer) for idx, layer in layers}
    return list(last_layer_by_block.values())


def linear_cka(features_x: torch.Tensor, features_y: torch.Tensor) -> torch.Tensor:
    """Biased linear CKA between two `(sample, channel)` feature matrices."""
    centered_x = features_x.float() - features_x.float().mean(dim=0, keepdim=True)
    centered_y = features_y.float() - features_y.float().mean(dim=0, keepdim=True)
    norm_x = torch.linalg.norm(centered_x.T @ centered_x)
    norm_y = torch.linalg.norm(centered_y.T @ centered_y)
    if norm_x <= 0 or norm_y <= 0:
        raise ValueError("Linear CKA is undefined for a constant feature matrix.")
    return torch.linalg.norm(centered_x.T @ centered_y) ** 2 / (norm_x * norm_y)


class StreamingLinearCKA:
    """Dataset-level linear CKA between layer pairs, from streamed patch features.

    Stores, in float64, the feature sum and Gram matrix of every layer and the
    cross-covariance of every pair, from which the CKA of centered features is
    computed at the end.
    """

    def __init__(self, pairs: list[LayerPair]) -> None:
        self.pairs = pairs
        self.n = 0
        self.sums: dict[int, torch.Tensor] = {}
        self.grams: dict[int, torch.Tensor] = {}
        self.cross: dict[LayerPair, torch.Tensor] = {}

    @staticmethod
    def _add(store: dict, key: Any, value: torch.Tensor) -> None:
        if key in store:
            store[key] += value
        else:
            store[key] = value

    @torch.no_grad()
    def update(self, feats: list[torch.Tensor]) -> None:
        """Accumulate the `(patch_token, channel)` features of every layer."""
        feats = [feat.double() for feat in feats]
        for idx, feat in enumerate(feats):
            self._add(self.sums, idx, feat.sum(dim=0))
            self._add(self.grams, idx, feat.T @ feat)
        for idx_x, idx_y in self.pairs:
            if idx_x != idx_y:
                self._add(self.cross, (idx_x, idx_y), feats[idx_x].T @ feats[idx_y])
        self.n += int(feats[0].shape[0])

    @torch.no_grad()
    def compute(self, pooled_with: "StreamingLinearCKA | None" = None) -> np.ndarray:
        """Return the symmetric CKA matrix, pooling `pooled_with`'s statistics if given.

        Entries of degenerate (constant) features are `nan`.
        """
        stats = [self] if pooled_with is None else [self, pooled_with]
        n = sum(stat.n for stat in stats)
        if n == 0:
            raise ValueError(
                "StreamingLinearCKA.compute() requires at least one batch."
            )

        means, grams, norms = {}, {}, {}
        for idx in self.sums:
            means[idx] = sum(stat.sums[idx] for stat in stats) / n
            grams[idx] = sum(stat.grams[idx] for stat in stats)
            norms[idx] = torch.linalg.norm(
                grams[idx] - n * torch.outer(means[idx], means[idx])
            )
        eps = torch.finfo(torch.float64).eps

        num_layers = len(self.sums)
        cka = np.full((num_layers, num_layers), np.nan, dtype=np.float64)
        for idx_x, idx_y in self.pairs:
            if norms[idx_x] <= eps or norms[idx_y] <= eps:
                continue
            if idx_x == idx_y:
                cross = grams[idx_x]
            else:
                cross = sum(stat.cross[(idx_x, idx_y)] for stat in stats)
            cross = cross - n * torch.outer(means[idx_x], means[idx_y])
            score = float((cross**2).sum() / (norms[idx_x] * norms[idx_y]))
            cka[idx_x, idx_y] = cka[idx_y, idx_x] = score
        return cka


class CalibrationSamples:
    """Store, for every layer pair, the patch tokens at a fixed random subset of indices.

    Each pair gets its own sorted subset of `num_samples` dataset-level patch
    indices (seeded per pair); the tokens at these indices are kept for both
    views.
    """

    def __init__(
        self,
        pairs: list[LayerPair],
        num_layers: int,
        total_patch_count: int,
        num_samples: int,
        seed: int,
    ) -> None:
        self.num_samples = min(num_samples, total_patch_count)
        if self.num_samples <= 0:
            raise ValueError("Calibration requires at least one patch token.")
        self.indices = {}
        for idx_x, idx_y in pairs:
            generator = torch.Generator().manual_seed(seed + idx_x * num_layers + idx_y)
            sampled = torch.randperm(total_patch_count, generator=generator)
            self.indices[(idx_x, idx_y)] = sampled[: self.num_samples].sort().values
        self.rows = {pair: {view: ([], []) for view in VIEWS} for pair in self.indices}
        self.offset = 0

    def update(self, tokens: dict[str, list[torch.Tensor]]) -> None:
        """Keep the tokens of this batch that belong to each pair's subset."""
        batch_patch_count = int(tokens[VIEWS[0]][0].shape[0])
        batch_indices = torch.arange(self.offset, self.offset + batch_patch_count)
        self.offset += batch_patch_count

        for (idx_x, idx_y), sampled in self.indices.items():
            local = torch.nonzero(torch.isin(batch_indices, sampled)).flatten()
            if local.numel() == 0:
                continue
            local = local.to(tokens[VIEWS[0]][idx_x].device)
            for view in VIEWS:
                rows_x, rows_y = self.rows[(idx_x, idx_y)][view]
                rows_x.append(tokens[view][idx_x][local].cpu())
                rows_y.append(tokens[view][idx_y][local].cpu())

    def samples(
        self, pair: LayerPair, view: str, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the stored tokens of `pair` for `view`, or "global".

        For "global", both views' tokens are pooled and `num_samples` of them
        are drawn at random with `seed`.
        """
        views = VIEWS if view == "global" else (view,)
        samples_x = torch.cat([row for v in views for row in self.rows[pair][v][0]])
        samples_y = torch.cat([row for v in views for row in self.rows[pair][v][1]])
        if view == "global":
            generator = torch.Generator().manual_seed(seed)
            keep = torch.randperm(samples_x.shape[0], generator=generator)
            keep = keep[: self.num_samples]
            samples_x, samples_y = samples_x[keep], samples_y[keep]
        if samples_x.shape[0] != self.num_samples:
            raise ValueError(
                f"Expected {self.num_samples} calibration tokens for pair {pair}, "
                f"got {samples_x.shape[0]}."
            )
        return samples_x, samples_y


def calibrated_cka(
    observed: np.ndarray,
    calibration: CalibrationSamples,
    view: str,
    seed: int,
    verbose: bool = True,
) -> np.ndarray:
    """Calibrate observed CKA scores against a permutation baseline.

    For each pair, `calibrate` returns the baseline threshold `t` of the
    stored tokens; the calibrated score is `clip((s - t) / (1 - t), 0, 1)`.
    """
    num_layers = observed.shape[0]
    calibrated = np.full(observed.shape, np.nan, dtype=np.float64)
    pairs: Iterable[LayerPair] = calibration.indices
    if verbose:
        pairs = tqdm(pairs, desc=f"Calibrate CKA {view}")
    for idx_x, idx_y in pairs:
        pair_seed = seed + idx_x * num_layers + idx_y
        samples_x, samples_y = calibration.samples((idx_x, idx_y), view, pair_seed)
        generator = torch.Generator().manual_seed(
            CALIBRATION_SEED_OFFSETS[view] + pair_seed
        )
        _, _, threshold = calibrate(
            samples_x,
            samples_y,
            linear_cka,
            generator=generator,
            K=calibration.num_samples,
        )
        threshold = float(threshold)
        score = (observed[idx_x, idx_y] - threshold) / max(1.0 - threshold, 1e-12)
        calibrated[idx_x, idx_y] = calibrated[idx_y, idx_x] = min(max(score, 0.0), 1.0)
    return calibrated


@torch.no_grad()
def evaluate_cka(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    layer_selection: str = "block_output",
    calibration_num_samples: int = 500,
    calibration_seed: int = 0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Compute observed and calibrated CKA between the selected layers of a model.

    Args:
        model: Backbone wrapper returning one feature map pair per probed layer.
        dataloader: Two-view dataloader.
        device: Device for inference.
        layer_selection: `"all"` non-residual decoder layers, or only the
            `"block_output"` layers.
        calibration_num_samples: Number of patch tokens stored per layer pair
            for calibration.
        calibration_seed: Base seed of the token sampling and permutations.
        verbose: Show progress bars.

    Returns:
        A dict with the selected layer indices and the `"observed"` and
        calibrated (`"permuted_baseline"`) CKA matrices for `"view_1"`,
        `"view_2"` and `"global"`.
    """
    layer_idxs = [
        idx for idx, _ in select_layers(list(model.probed_layers), layer_selection)
    ]
    num_layers = len(layer_idxs)
    pairs = [(i, j) for i in range(num_layers) for j in range(i, num_layers)]

    streaming_cka = {view: StreamingLinearCKA(pairs) for view in VIEWS}
    calibration: CalibrationSamples | None = None
    num_samples = 0

    for batch in tqdm(dataloader, desc="CKA") if verbose else dataloader:
        batch_size = int(batch[0]["img"].shape[0])
        num_samples += batch_size

        # Flatten the selected feature maps to (patch_token, channel), per view.
        view1, view2 = prepare_batch(batch, device, make_symmetric=True)
        feat_list = model(view1["img"], view2["img"], is_symmetrized=True)
        tokens = {
            view: [
                feat_list[idx][view_idx].float().permute(0, 2, 3, 1).flatten(0, 2)
                for idx in layer_idxs
            ]
            for view_idx, view in enumerate(VIEWS)
        }

        for view in VIEWS:
            streaming_cka[view].update(tokens[view])

        if calibration is None:
            patches_per_sample = int(tokens[VIEWS[0]][0].shape[0]) // batch_size
            calibration = CalibrationSamples(
                pairs,
                num_layers=num_layers,
                total_patch_count=len(dataloader.dataset) * patches_per_sample,
                num_samples=calibration_num_samples,
                seed=calibration_seed,
            )
        calibration.update(tokens)

    if calibration is None:
        raise ValueError("CKA evaluation requires at least one batch.")

    observed = {view: streaming_cka[view].compute() for view in VIEWS}
    observed["global"] = streaming_cka["view_1"].compute(
        pooled_with=streaming_cka["view_2"]
    )
    del streaming_cka
    calibrated = {
        view: calibrated_cka(
            observed[view], calibration, view, seed=calibration_seed, verbose=verbose
        )
        for view in observed
    }

    return {
        "num_samples": num_samples,
        "layer_selection": layer_selection,
        "layer_idxs": layer_idxs,
        "calibration_num_samples": calibration.num_samples,
        "observed": {"cka": observed},
        "permuted_baseline": {"cka": calibrated},
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Calibrated linear CKA between the MVT layers of a backbone."
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="dust3r",
        choices=tuple(BACKBONE_CONFIGS),
        help="Backbone to evaluate.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint override of the backbone config.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=tuple(LOCAL_EVALUATION_DATASETS),
        default="habitat",
        help="Evaluation dataset (test split).",
    )
    parser.add_argument("--resolution", type=int, default=512, help="Image resolution.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optionally evaluate only the first N samples.",
    )
    parser.add_argument(
        "--layer-selection",
        type=str,
        choices=["all", "block_output"],
        default="block_output",
        help="Compare all non-residual decoder layers or only block outputs.",
    )
    parser.add_argument(
        "--calibration-num-samples",
        type=int,
        default=500,
        help="Number of patch tokens stored per layer pair for calibration.",
    )
    parser.add_argument(
        "--calibration-seed",
        type=int,
        default=0,
        help="Base seed of the calibration token sampling and permutations.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Inference device.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size.")
    parser.add_argument(
        "--num-workers", type=int, default=8, help="Dataloader worker processes."
    )
    parser.add_argument(
        "--save-path", type=str, required=True, help="Where to save the results (.pkl)."
    )
    return parser.parse_args()


def main() -> None:
    """Run the CKA evaluation from the command line."""
    args = parse_args()
    save_path = Path(args.save_path).with_suffix(".pkl")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model, backbone_cfg = get_backbone(
        args.backbone, args.device, checkpoint=args.checkpoint
    )
    results = evaluate_cka(
        model,
        build_single_evaluation_dataloader(args),
        args.device,
        layer_selection=args.layer_selection,
        calibration_num_samples=args.calibration_num_samples,
        calibration_seed=args.calibration_seed,
    )
    results["backbone_name"] = args.backbone
    results["backbone_config"] = OmegaConf.to_container(backbone_cfg, resolve=True)
    results["dataset"] = args.dataset

    with open(save_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved CKA to: {save_path}")


if __name__ == "__main__":
    main()
