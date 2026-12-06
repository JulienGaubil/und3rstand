"""Probe convergence towards the final probe on easy and difficult test subsets.

Samples are first ranked by the per-sample AbsRel of the backbone's pretrained
reconstruction; the easy / difficult subsets are the best / worst
`--subset-percent` of them. Each probed layer is then compared to the
reconstruction of the final non-residual decoder probe (inlier ratio of AbsRel
below `--inlier-threshold`), on the full test set and on both subsets.

Example:
    python -m scripts.evaluate_pointmaps_subsets --checkpoint jgaubil/und-dust3r \\
        --dataset habitat --subset-percent 20 \\
        --save-path metrics/pointmaps/dust3r_subsets.json
"""

import json
import torch
import argparse
import numpy as np

from tqdm import tqdm
from pathlib import Path
from collections import defaultdict
from torch.utils.data import DataLoader, Subset

from scripts.common import LOCAL_EVALUATION_DATASETS, build_single_evaluation_dataloader
from scripts.evaluate_pointmaps import convert_metric_to_list, layer_type_name
from src.probes.probes import PointmapProbes
from src.utils.metrics import (
    evaluate_pointmap_batch,
    pointmap_absrel_errors,
    pointmap_absrel_inlier_ratios,
)
from src.utils.normalization import pointmap_alignment
from src.utils.util import prepare_batch

SUBSET_NAMES = ("full", "easy", "difficult")
INLIER_THRESHOLD = 0.05


def final_probe_index(model) -> int:
    """Use the final decoder state, never an isolated residual update."""
    indices = [
        idx
        for idx, layer in enumerate(model.probed_layers)
        if layer.isin_decoder and not layer.is_residual
    ]
    if not indices:
        raise ValueError("No non-residual decoder probe available as the reference")
    return indices[-1]


def _save_subset_metrics_json(results: dict, out_path: str | Path) -> Path:
    """Save results as JSON, forcing the `.json` suffix."""
    out_path = Path(out_path)
    if out_path.suffix != ".json":
        out_path = out_path.with_suffix(".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
    return out_path


def _build_subset_indices(
    per_sample_errors: np.ndarray,
    subset_percent: float,
) -> dict[str, list[int]]:
    """Return full / easy (lowest error) / difficult (highest error) sample indices."""
    if not (0.0 < subset_percent <= 50.0):
        raise ValueError("subset_percent must be in the interval (0, 50].")

    per_sample_errors = np.asarray(per_sample_errors, dtype=np.float64).reshape(-1)
    finite_mask = np.isfinite(per_sample_errors)
    finite_indices = np.flatnonzero(finite_mask)
    if finite_indices.size == 0:
        raise ValueError("No finite per-sample errors to rank the samples with.")

    subset_count = max(1, int(np.ceil(finite_indices.size * subset_percent / 100.0)))
    if 2 * subset_count > finite_indices.size:
        raise ValueError(
            "Easy and difficult subsets would overlap. Use a smaller subset_percent."
        )

    ranked_indices = finite_indices[
        np.argsort(per_sample_errors[finite_indices], kind="stable")
    ]
    return {
        "full": list(range(per_sample_errors.size)),
        "easy": ranked_indices[:subset_count].tolist(),
        "difficult": ranked_indices[-subset_count:].tolist(),
    }


@torch.no_grad()
def evaluate_final_reconstruction_per_sample(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    verbose: bool = True,
) -> np.ndarray:
    """Per-sample AbsRel of the backbone's pretrained reconstruction.

    Each sample's value averages the AbsRel of both views, over its two
    symmetrized pairs (both view orders), ignoring NaNs.

    Args:
        model: Backbone exposing `predict_reconstruction`.
        dataloader: Two-view dataloader, in dataset order.
        device: Device for inference.
        verbose: Show a progress bar.

    Returns:
        A float32 array with one AbsRel value per sample of the dataloader.
    """
    sample_errors = []
    iterator = tqdm(dataloader, desc="Ranking samples") if verbose else dataloader
    for batch in iterator:
        # Symmetrized batch: rows 2b and 2b + 1 hold sample b in both view orders.
        view1, view2 = prepare_batch(batch, device, make_symmetric=True)
        pred1, pred2 = model.predict_reconstruction(view1["img"], view2["img"])

        errors = evaluate_pointmap_batch([view1, view2], [pred1, pred2])
        errors = torch.stack(errors["pointmaps_abs_rel"], dim=1)  # (2B, views)

        # Average the views of each pair, then the two pairs of each sample.
        sample_errors.append(errors.nanmean(dim=1).reshape(-1, 2).nanmean(dim=1))
    return torch.cat(sample_errors).numpy()


def _clone_view_with_final_reconstruction_target(
    view: dict,
    target_pts3d: torch.Tensor,
) -> dict:
    """Copy a GT view, replacing its pointmap by the final probe reconstruction."""
    target_view = {}
    for key, value in view.items():
        if torch.is_tensor(value):
            target_view[key] = value.clone()
        else:
            target_view[key] = value

    batch_size = int(target_pts3d.shape[0])
    eye = torch.eye(4, dtype=target_pts3d.dtype, device=target_pts3d.device)
    target_view["pts3d"] = target_pts3d.detach().clone()
    target_view["camera_pose"] = eye.unsqueeze(0).expand(batch_size, -1, -1).clone()
    return target_view


@torch.no_grad()
def evaluate_pointmaps_vs_final_reconstruction(
    model: torch.nn.Module,
    probes: torch.nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    verbose: bool = True,
    inlier_threshold: float = INLIER_THRESHOLD,
) -> list[dict[str, dict]]:
    """Compare probe reconstructions with the final probe, using GT valid masks.

    Args:
        model: Backbone wrapper exposing `probed_layers`.
        probes: Pointmap probes of the backbone layers.
        dataloader: Two-view dataloader of the evaluated subset.
        device: Device for inference.
        verbose: Show a progress bar.
        inlier_threshold: AbsRel error below which a pixel is an inlier.

    Returns:
        A per-layer list of metric dicts, as returned by `convert_metric_to_list`:
        AbsRel and inlier ratio to the final probe, as (mean, std) for each view
        ("view_1", "view_2") and over both ("global").
    """
    reference_idx = final_probe_index(model)
    inlier_metric = f"pointmaps_absrel_inlier_thres_{round(inlier_threshold * 100):03d}"
    values = defaultdict(list)  # (metric_key, stat_name) -> per-sample values

    iterator = tqdm(dataloader, desc="Evaluation") if verbose else dataloader
    for batch in iterator:
        views = prepare_batch(batch, device, make_symmetric=True)
        if len(views) != 2:
            raise ValueError("Difficulty-subset evaluation expects two views")

        # Probe reconstructions at every layer.
        features = model(*[view["img"] for view in views], is_symmetrized=True)
        preds = probes(features)

        # Targets: the final probe reconstruction, with the GT valid masks.
        target_views = [
            _clone_view_with_final_reconstruction_target(view, pred["pts3d"])
            for view, pred in zip(views, preds[reference_idx])
        ]

        for layer_id, pred_views in zip(model.probed_layers.layer_ids, preds):
            # AbsRel to the final reconstruction, and its inlier ratio.
            target_pts, pred_pts, masks = pointmap_alignment(target_views, pred_views)
            batch_metrics = {
                "pointmaps_abs_rel": pointmap_absrel_errors(
                    target_pts, pred_pts, masks
                ),
                inlier_metric: pointmap_absrel_inlier_ratios(
                    target_pts, pred_pts, masks, threshold=inlier_threshold
                ),
            }

            # Collect the per-sample values of each view and of both views.
            for name, (view_1, view_2) in batch_metrics.items():
                metric_key = f"{layer_id}_{name}"
                values[metric_key, "view_1"].append(view_1)
                values[metric_key, "view_2"].append(view_2)
                values[metric_key, "global"].append(torch.cat([view_1, view_2]))

    # Mean and std of the finite values, NaN when there is none.
    metrics = defaultdict(dict)
    for (metric_key, stat_name), chunks in values.items():
        stat_values = torch.cat(chunks).double()
        stat_values = stat_values[torch.isfinite(stat_values)]
        if stat_values.numel() == 0:
            metrics[metric_key][stat_name] = (torch.nan, torch.nan)
        else:
            metrics[metric_key][stat_name] = (
                stat_values.mean(),
                stat_values.std(unbiased=False),
            )

    return convert_metric_to_list(metrics, model.probed_layers)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the difficulty-subset evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute layer-wise pointmap metrics on the full test set and on easy / "
            "difficult subsets, ranked by the error of the pretrained reconstruction."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="jgaubil/und-dust3r",
        help="Path to probe checkpoint dir or HuggingFace repo.",
    )
    parser.add_argument(
        "--subset-percent",
        type=float,
        default=20.0,
        help="Percent of best / worst samples to keep for easy / difficult subsets.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="habitat",
        choices=tuple(LOCAL_EVALUATION_DATASETS),
        help="Evaluation dataset (test split).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for inference (e.g. cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for inference.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="Dataset resolution.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of dataloader workers.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        required=True,
        help="Where to save the computed subset pointmap metrics.",
    )
    parser.add_argument(
        "--inlier-threshold",
        type=float,
        choices=[0.03, 0.05, 0.07],
        default=INLIER_THRESHOLD,
        help="Full-3D AbsRel inlier threshold (default: 0.05).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the difficulty-subset evaluation from the command line."""
    args = parse_args()

    model, probes = PointmapProbes.load_backbone_and_probe(args.checkpoint)
    model = model.eval().to(args.device)
    probes = probes.eval().to(args.device)

    # Rank the test samples by the error of the pretrained reconstruction.
    dataloader = build_single_evaluation_dataloader(args)
    dataset_test = dataloader.dataset
    per_sample_errors = evaluate_final_reconstruction_per_sample(
        model, dataloader, args.device
    )
    subset_indices = _build_subset_indices(
        per_sample_errors=per_sample_errors,
        subset_percent=args.subset_percent,
    )

    # Compare every probe with the final probe on the full set and both subsets.
    metrics_by_subset = {}
    for subset_name in SUBSET_NAMES:
        dataloader = DataLoader(
            Subset(dataset_test, subset_indices[subset_name]),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        metrics_by_subset[subset_name] = evaluate_pointmaps_vs_final_reconstruction(
            model=model,
            probes=probes,
            dataloader=dataloader,
            device=args.device,
            verbose=True,
            inlier_threshold=args.inlier_threshold,
        )

    # Save results.
    results = {
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "resolution": args.resolution,
        "subset_percent": args.subset_percent,
        "inlier_threshold": args.inlier_threshold,
        "reference_layer_id": model.probed_layers[final_probe_index(model)].layer_id,
        "layers": [
            {
                "layer_id": layer.layer_id,
                "layer_type": layer_type_name(layer),
                "is_residual": layer.is_residual,
                "isin_decoder": layer.isin_decoder,
            }
            for layer in model.probed_layers
        ],
        "per_sample_errors": per_sample_errors.tolist(),
        "easy_indices": subset_indices["easy"],
        "difficult_indices": subset_indices["difficult"],
        "metrics": metrics_by_subset,
    }

    out_path = _save_subset_metrics_json(results, args.save_path)
    print(f"Saved subset pointmap metrics to: {out_path}")


if __name__ == "__main__":
    main()
