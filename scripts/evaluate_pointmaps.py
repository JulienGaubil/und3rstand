"""Evaluate layer-wise pointmap probes and save per-layer metrics as JSON.

For every probed layer (and the pretrained reconstruction head), this computes
e_point (AbsRel after scale normalization), e_proc (after per-view Procrustes
alignment) and e_mv (multi-view consistency). It also
reports the Accumulated Layer Contribution Percentage (ALCP) of each decoder
layer type. `main.py` uses `evaluate_pointmaps` for validation during probe
training.

Example:
    python -m scripts.evaluate_pointmaps --checkpoint jgaubil/und-dust3r \
        --dataset habitat --save-path metrics/pointmaps/dust3r.json
"""

import json
import math
import torch
import argparse
import itertools
import torch.distributed as dist

from tqdm import tqdm
from pathlib import Path
from contextlib import nullcontext
from collections import defaultdict
from torch.utils.data import DataLoader

from scripts.common import (
    EVALUATION_DATASETS,
    build_mapanything_dataloaders,
    build_single_evaluation_dataloader,
)
from src.backbones.layers import (
    CrossViewAttnLayer,
    LayerList,
    MLPLayer,
    OutputHead,
    SingleViewAttnLayer,
)
from src.probes.probes import PointmapProbes
from src.utils.losses import PointmapLoss
from src.utils.metrics import evaluate_pointmap_batch
from src.utils.util import prepare_batch

# Metrics whose layer-type contributions (ALCP) are reported: e_point, e_proc, e_mv.
ALCP_METRIC_NAMES = (
    "pointmaps_abs_rel",
    "Procrustes_pointmaps_abs_rel",
    "multiview_error",
)


def convert_metric_to_list(
    metrics: dict[str, dict[str, tuple]],
    layers: LayerList,
) -> list[dict[str, dict]]:
    """Convert a flat metric dict into a list of per-layer metric dicts.

    Args:
        metrics: Flat dict mapping "<layer_id>_<metric_name>" to a dict of statistics,
            e.g. {"view_1": (mean, std), "view_2": (mean, std), "global": (mean, std)}.
            Scalar metrics such as the loss may only expose {"global": (mean, std)}.
        layers: Probed layers, defining the output order.

    Returns:
        One dict per layer, in the order of `layers`, mapping metric names to their
        statistics.
    """
    # Convert metrics to float.
    metrics_float = {}
    for k, v in metrics.items():
        metrics_float[k] = {
            stat_name: tuple(map(float, v[stat_name])) for stat_name in sorted(v.keys())
        }

    # Get all metric names.
    layer_ids = list(layers.layer_ids)
    layer_id_set = set(layer_ids)
    metric_names = set()
    for key in metrics_float.keys():
        for layer_id in layer_id_set:
            prefix = f"{layer_id}_"
            if key.startswith(prefix):
                metric_name = key[len(prefix) :]
                metric_names.add(metric_name)
                break

    # Convert to layer-ordered list.
    converted_metrics_list = list()
    for layer_id in layer_ids:
        layer_metrics = dict()
        for metric_name in sorted(metric_names):
            metric_value = metrics_float.get(f"{layer_id}_{metric_name}")
            if metric_value is not None:
                layer_metrics[metric_name] = metric_value
        converted_metrics_list.append(layer_metrics)

    return converted_metrics_list


@torch.no_grad()
def evaluate_pointmaps(
    model: torch.nn.Module,
    probes: torch.nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    verbose: bool = True,
    loss_fn: torch.nn.Module | None = None,
    procrustes_align: bool = True,
    compute_multiview_error: bool = True,
    include_pretrained: bool = True,
    pretrained_only: bool = False,
    use_bf16: bool = False,
):
    """Evaluate pointmap metrics for each probed layer.

    Args:
        model: Backbone model exposing `probed_layers`, callable inference, and
            `predict_reconstruction`.
        probes: Per-layer probe module(s), callable on `feat_list`. Unused when
            `pretrained_only` is set.
        dataloader: Batches of local dataset or MapAnything benchmark samples,
            symmetrized with `prepare_batch` for two views.
        device: Device for inference (e.g. "cpu" or "cuda:0").
        verbose: Show progress bar when True.
        loss_fn: Optional loss function. When provided, computes a scalar loss
            for each layer and stores it under the metric name "loss" with only
            the "global" field.
        procrustes_align: Whether to compute Procrustes-aligned metrics.
        compute_multiview_error: Whether to compute multi-view consistency.
        include_pretrained: Whether to append and evaluate the pretrained
            reconstruction head output.
        pretrained_only: Evaluate only the pretrained reconstruction output.
        use_bf16: Run CUDA inference under BF16 autocast.

    Returns:
        A per-layer list of metric dicts.
        Most metrics map to {"view_1": (mean_view1, std_view1),
        "view_2": (mean_view2, std_view2), "global": (mean_global, std_global)}.
        Global statistics are computed after averaging views within each
        sample.
        Scalar metrics such as loss may contain only "global".
    """
    # Aggregate statistics per metric and view.
    metric_sums = defaultdict(lambda: defaultdict(float))
    metric_sums_sq = defaultdict(lambda: defaultdict(float))
    metric_counts = defaultdict(lambda: defaultdict(float))
    metric_stat_names = defaultdict(set)
    probe_indices, evaluated_layers = get_evaluated_layers(
        model, include_pretrained, pretrained_only
    )
    pretrained_layer = (
        evaluated_layers[-1] if include_pretrained or pretrained_only else None
    )
    skipped_layer_ids = (
        []
        if pretrained_only
        else [
            model.probed_layers[layer_idx].layer_id
            for layer_idx in range(len(model.probed_layers))
            if layer_idx not in probe_indices
        ]
    )
    if skipped_layer_ids:
        print(
            "Skipping unavailable decoder MLP-residual probes: "
            + ", ".join(skipped_layer_ids)
        )

    def accumulate(metric_key, metric_value):
        for metric_stats, values in metric_value.items():
            metric_stat_names[metric_key].add(metric_stats)
            values = values.detach().cpu().reshape(-1)
            finite_values = values[torch.isfinite(values)]
            if finite_values.numel() == 0:
                continue
            metric_sums[metric_key][metric_stats] += finite_values.sum().item()
            metric_sums_sq[metric_key][metric_stats] += (
                finite_values.square().sum().item()
            )
            metric_counts[metric_key][metric_stats] += float(finite_values.numel())

    pbar = tqdm(dataloader, desc="Evaluation") if verbose else dataloader
    for batch in pbar:
        views = prepare_batch(batch, device, make_symmetric=True)
        is_symmetrized = len(views) == 2
        view_images = [view["img"] for view in views]

        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16 and torch.device(device).type == "cuda"
            else nullcontext()
        )
        with autocast:
            # Inference.
            if pretrained_only:
                layer_ids = [pretrained_layer.layer_id]
                preds = [model.predict_reconstruction(*view_images)]
            elif include_pretrained:
                feat_list = model(*view_images, is_symmetrized=is_symmetrized)
                pretrained_preds = model.predict_reconstruction(*view_images)
                layer_ids = [
                    *(
                        model.probed_layers[layer_idx].layer_id
                        for layer_idx in probe_indices
                    ),
                    pretrained_layer.layer_id,
                ]
                preds = [
                    *probes(feat_list, layer_indices=probe_indices),
                    pretrained_preds,
                ]
            else:
                feat_list = model(*view_images, is_symmetrized=is_symmetrized)
                layer_ids = [
                    model.probed_layers[layer_idx].layer_id
                    for layer_idx in probe_indices
                ]
                preds = probes(feat_list, layer_indices=probe_indices)

        for layer_id, pred_views in zip(layer_ids, preds):
            if loss_fn is not None:
                loss = loss_fn(views, pred_views)
                accumulate(
                    f"{layer_id}_loss",
                    {"global": torch.as_tensor(loss, device=device).reshape(1)},
                )

            # Evaluate pointmaps.
            batch_metrics = evaluate_pointmap_batch(
                views,
                pred_views,
                procrustes_align=procrustes_align,
                compute_multiview_error=compute_multiview_error,
            )

            # Accumulate batch results.
            for key, value in batch_metrics.items():
                metric_key = f"{layer_id}_{key}"
                metric_value = {
                    f"view_{view_idx + 1}": view_value
                    for view_idx, view_value in enumerate(value)
                }
                metric_value["global"] = torch.stack(
                    [view_value.reshape(-1) for view_value in value],
                    dim=0,
                ).nanmean(dim=0)
                accumulate(metric_key, metric_value)

    if dist.is_available() and dist.is_initialized():
        reduce_device = torch.device(device)
        local_metric_stats = [
            (key, stat_name)
            for key, stat_names in metric_stat_names.items()
            for stat_name in stat_names
        ]
        gathered_metric_stats = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_metric_stats, local_metric_stats)
        global_metric_stats = sorted(
            {
                metric_stat
                for rank_metric_stats in gathered_metric_stats
                for metric_stat in rank_metric_stats
            }
        )

        for key, stat_name in global_metric_stats:
            metric_stat_names[key].add(stat_name)
            stats = torch.tensor(
                [
                    metric_sums[key][stat_name],
                    metric_sums_sq[key][stat_name],
                    metric_counts[key][stat_name],
                ],
                dtype=torch.float64,
                device=reduce_device,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            (
                metric_sums[key][stat_name],
                metric_sums_sq[key][stat_name],
                metric_counts[key][stat_name],
            ) = stats.cpu().tolist()

    # Final per-key reduction result: {metric_key: {"view_1": (m,s), "view_2": (m,s), "global": (m,s)}}.
    metrics = {}
    all_metric_keys = set(metric_sums.keys())
    for key in all_metric_keys:
        metrics[key] = {}
        for stat_name in sorted(metric_stat_names[key]):
            if metric_counts[key][stat_name] == 0:
                metrics[key][stat_name] = (torch.nan, torch.nan)
                continue

            metric_sum = torch.as_tensor(
                metric_sums[key][stat_name], dtype=torch.float64
            )
            metric_sum_sq = torch.as_tensor(
                metric_sums_sq[key][stat_name], dtype=torch.float64
            )
            count = torch.as_tensor(metric_counts[key][stat_name], dtype=torch.float64)
            mean = metric_sum / count
            variance = torch.clamp(metric_sum_sq / count - mean.square(), min=0.0)
            metrics[key][stat_name] = (mean, variance.sqrt())

    # Convert flat dict keys into per-layer view tuples.
    metrics_list = convert_metric_to_list(metrics, evaluated_layers)
    return metrics_list


def get_evaluated_layers(
    model: torch.nn.Module,
    include_pretrained: bool = True,
    pretrained_only: bool = False,
) -> tuple[list[int], LayerList]:
    """List the layers evaluated by `evaluate_pointmaps`, in output order.

    Args:
        model: Backbone model, optionally exposing `probed_layers`.
        include_pretrained: Whether the pretrained reconstruction head is evaluated.
        pretrained_only: Whether only the pretrained reconstruction head is evaluated.

    Returns:
        The indices of the evaluated probed layers, and the evaluated layers
        (followed by a pseudo-layer for the pretrained head, if evaluated).
    """
    # Decoder MLP residual branches are removed when skipping MLP layers.
    probe_indices = (
        []
        if pretrained_only
        else [
            layer_idx
            for layer_idx, layer in enumerate(model.probed_layers)
            if not (
                getattr(model, "skip_mlp_layers", False)
                and layer.isin_decoder
                and isinstance(layer, MLPLayer)
                and layer.is_residual
            )
        ]
    )
    layers = [model.probed_layers[layer_idx] for layer_idx in probe_indices]
    if include_pretrained or pretrained_only:
        pretrained_block_idx = (
            model.probed_layers.block_idxs[-1] + 1
            if hasattr(model, "probed_layers")
            else 0
        )
        layers.append(
            OutputHead(
                feat_dim=0,
                block_idx=pretrained_block_idx,
                layer_id="pretrained_output",
                label="pretrained_output",
            )
        )
    return probe_indices, LayerList(layers)


def layer_type_name(layer: object) -> str:
    """Map a probed layer to a compact layer-type label."""
    if isinstance(layer, SingleViewAttnLayer):
        return "single-view"
    if isinstance(layer, CrossViewAttnLayer):
        return "cross-view"
    if isinstance(layer, MLPLayer):
        return "mlp"
    return "other"


def layer_type_contributions(
    metrics_list: list[dict[str, dict]],
    layers: LayerList,
    layer_pairs: list[tuple[object, object]],
    metric_names: tuple[str, ...] = ALCP_METRIC_NAMES,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute the Accumulated Layer Contribution Percentage (ALCP) of each layer type.

    The error reduction of each decoder layer with respect to the previous
    non-residual layer is attributed to its layer type, and expressed as a
    percentage of the total error reduction across the decoder.

    Args:
        metrics_list: Per-layer metrics, as returned by `evaluate_pointmaps`.
        layers: Evaluated layers, in the order of `metrics_list`.
        layer_pairs: Consecutive (previous, current) non-residual layer pairs.
        metric_names: Metrics to aggregate, where lower is better.

    Returns:
        `{metric_name: {layer_type: {view_key: percentage}}}`.
    """
    layer_idx_by_id = {layer.layer_id: idx for idx, layer in enumerate(layers)}
    decoder_pairs = [
        (layer_idx_by_id[prev.layer_id], layer_idx_by_id[curr.layer_id])
        for prev, curr in layer_pairs
        if curr.isin_decoder
        and prev.layer_id in layer_idx_by_id
        and curr.layer_id in layer_idx_by_id
    ]

    contributions = {}
    for metric_name in metric_names:
        totals = defaultdict(float)
        by_type = defaultdict(lambda: defaultdict(float))
        for prev_idx, curr_idx in decoder_pairs:
            prev_metric = metrics_list[prev_idx].get(metric_name)
            curr_metric = metrics_list[curr_idx].get(metric_name)
            if prev_metric is None or curr_metric is None:
                continue
            layer_type = layer_type_name(layers[curr_idx])
            for view_key, (curr_value, _) in curr_metric.items():
                delta = prev_metric[view_key][0] - curr_value
                if not math.isfinite(delta):
                    continue
                totals[view_key] += delta
                by_type[layer_type][view_key] += delta

        if by_type:
            contributions[metric_name] = {
                layer_type: {
                    view_key: (
                        100.0 * delta / totals[view_key]
                        if abs(totals[view_key]) >= 1e-8
                        else math.nan
                    )
                    for view_key, delta in deltas.items()
                }
                for layer_type, deltas in sorted(by_type.items())
            }
    return contributions


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the pointmap evaluation."""
    parser = argparse.ArgumentParser(
        description="Compute layer-wise pointmap metrics from a checkpointed backbone and probes."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="jgaubil/und-dust3r",
        help="Path to probe checkpoint dir or HuggingFace repo.",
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
        "--dataset",
        type=str,
        default="habitat",
        choices=tuple(EVALUATION_DATASETS.keys()),
        help="Evaluation dataset. 'mapanything' pools the MapAnything benchmark datasets.",
    )
    parser.add_argument(
        "--num-views",
        type=int,
        default=2,
        help="Number of views requested from datasets that support it.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of dataloader workers.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Evaluate only the first N samples of a local dataset.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        required=True,
        help="Where to save computed pointmap metrics.",
    )
    parser.add_argument(
        "--compute-loss",
        action="store_true",
        help="Also compute PointmapLoss for each layer and store it as a global-only metric.",
    )
    parser.add_argument(
        "--compute-multiview-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute multi-view 3D consistency (enabled by default).",
    )
    parser.add_argument(
        "--skip-mlp-layers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Remove and bypass decoder/MVT MLP residual branches.",
    )
    parser.add_argument(
        "--pretrained-only",
        action="store_true",
        help="Evaluate only the pretrained reconstruction output.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the pointmap evaluation from the command line."""
    args = parse_args()
    save_path = Path(args.save_path).with_suffix(".json")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Load backbone and probes.
    backbone_overrides = {"skip_mlp_layers": True} if args.skip_mlp_layers else None
    model, probes = PointmapProbes.load_backbone_and_probe(
        args.checkpoint,
        backbone_overrides=backbone_overrides,
    )
    model = model.eval().to(args.device)
    probes = probes.eval().to(args.device)

    # Build dataloaders.
    if args.dataset == "mapanything":
        dataloaders = list(build_mapanything_dataloaders(args).values())
    else:
        dataloaders = [build_single_evaluation_dataloader(args)]
    for dataloader in dataloaders:
        if hasattr(dataloader.dataset, "set_epoch"):
            dataloader.dataset.set_epoch(0)

    # Evaluate pointmaps.
    metrics_list = evaluate_pointmaps(
        model=model,
        probes=probes,
        dataloader=itertools.chain.from_iterable(dataloaders),
        device=args.device,
        verbose=True,
        loss_fn=PointmapLoss() if args.compute_loss else None,
        compute_multiview_error=args.compute_multiview_error,
        pretrained_only=args.pretrained_only,
    )

    # Compute contributions per layer type.
    _, layers = get_evaluated_layers(model, pretrained_only=args.pretrained_only)
    layer_pairs = (
        model.get_consecutive_nonresidual_layer_pairs(decoder_only=False)
        if hasattr(model, "get_consecutive_nonresidual_layer_pairs")
        else []
    )
    layer_contribs = layer_type_contributions(metrics_list, layers, layer_pairs)

    # Save results.
    results = {
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "num_views": args.num_views,
        "layers": [
            {
                "layer_id": layer.layer_id,
                "layer_type": layer_type_name(layer),
                "is_residual": bool(getattr(layer, "is_residual", False)),
                "isin_decoder": bool(getattr(layer, "isin_decoder", False)),
            }
            for layer in layers
        ],
        "metrics": metrics_list,
        "layer_type_contributions": layer_contribs,
    }
    with open(save_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Saved pointmap metrics to: {save_path}")


if __name__ == "__main__":
    main()
