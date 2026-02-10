"""Reproduce paper plots as a script."""

from __future__ import annotations

import torch
import argparse
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")

from pathlib import Path
from typing import Dict
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader

from main import validate as validate_pointmap
from src.utils.losses import PointmapLoss
from src.datasets.habitat import habitat_builder
from src.models.probes import PointmapProbes
from src.models.layers import (
    CrossViewAttnLayer,
    MLPLayer,
    SingleViewAttnLayer,
    LayerList,
)

MARKERS = {
    SingleViewAttnLayer: "s",
    CrossViewAttnLayer: "D",
    MLPLayer: "^",
}

MARKER_COLORS = {
    SingleViewAttnLayer: "#E69F00",
    CrossViewAttnLayer: "#CC79A7",
    MLPLayer: "#D55E00",
}

VIEW_COLORS = {1: "#1f77b4", 2: "#2ecc71"}


def plot_all_blocks_and_views(
    layers: LayerList,
    metrics: Dict[str, float],
    out_path: Path,
    metric: str = "Regr3D_ScaleShiftInv_pts3d",
):
    """Plot metrics for all probed layers, with view split and marker types.

    Args:
        layers: List of layers with probes information.
        metrics: Dictionary of metrics for each layer.
        out_path: Path to save the plot.
        metric: Metric to plot.
    """
    plt.figure(figsize=(15, 8))
    skip_marker = "o"

    for view_num in [1, 2]:
        # Create x-axis labels
        layers_dec = [layer for layer in layers if layer.isin_decoder]
        x_labels = [int(layer.layer_id[-2:]) for layer in layers_dec]
        view_metrics_keys = [
            f"{layer.layer_id}_{metric}_{view_num}" for layer in layers_dec
        ]
        view_metrics = [metrics[key] for key in view_metrics_keys]

        # Plot dashed lines for all layers.
        plt.plot(
            range(len(x_labels)),
            view_metrics,
            color=VIEW_COLORS[view_num],
            linestyle="--",
            linewidth=4,
            alpha=0.5,
        )

        # Plot curves for skip connections.
        skip_idxs = [i for i, layer in enumerate(layers_dec) if not layer.is_residual]
        plt.plot(
            skip_idxs,
            [view_metrics[i] for i in skip_idxs],
            color=VIEW_COLORS[view_num],
            linestyle="-",
            linewidth=4,
        )

        # Plot markers for each layer.
        for k, layer in enumerate(layers_dec):
            layer_cls = type(layer)
            marker = MARKERS[layer_cls] if layer.is_residual else skip_marker
            color = (
                MARKER_COLORS[layer_cls] if layer.is_residual else VIEW_COLORS[view_num]
            )

            plt.plot(
                [k],
                [view_metrics[k]],
                marker=marker,
                color=color,
                markersize=8,
            )

    # Ticks and grid.
    tick_positions = [
        i
        for i, layer in enumerate(layers_dec)
        if isinstance(layer, SingleViewAttnLayer) and layer.is_residual
    ]
    plt.xticks(range(len(x_labels)), x_labels, rotation=0, ha="center", fontsize=20)
    plt.grid(axis="y", alpha=0.3)
    plt.gca().xaxis.set_ticks_position("bottom")
    plt.gca().set_xticks(tick_positions)
    plt.gca().xaxis.grid(True, which="major", alpha=0.3)
    plt.grid(True, alpha=0.3)

    # Labels and legend.
    plt.xlabel("Block Number", fontsize=30)
    plt.ylabel("Scale-shift invariant error", fontsize=30)

    line_legend_elements = [
        Line2D(
            [0], [0], color=VIEW_COLORS[1], linewidth=4, linestyle="-", label="View 1"
        ),
        Line2D(
            [0], [0], color=VIEW_COLORS[2], linewidth=4, linestyle="-", label="View 2"
        ),
        Line2D(
            [0],
            [0],
            color=VIEW_COLORS[1],
            linewidth=4,
            linestyle="--",
            alpha=0.5,
            label="View 1 (w/ residual)",
        ),
        Line2D(
            [0],
            [0],
            color=VIEW_COLORS[2],
            linewidth=4,
            linestyle="--",
            alpha=0.5,
            label="View 2 (w/ residual)",
        ),
    ]
    marker_legend_elements = [
        Line2D(
            [0],
            [0],
            marker=MARKERS[SingleViewAttnLayer],
            color=MARKER_COLORS[SingleViewAttnLayer],
            linewidth=0,
            markersize=10,
            label="Self-attn",
        ),
        Line2D(
            [0],
            [0],
            marker=MARKERS[CrossViewAttnLayer],
            color=MARKER_COLORS[CrossViewAttnLayer],
            linewidth=0,
            markersize=10,
            label="Cross-attn",
        ),
        Line2D(
            [0],
            [0],
            marker=MARKERS[MLPLayer],
            color=MARKER_COLORS[MLPLayer],
            linewidth=0,
            markersize=10,
            label="MLP",
        ),
        Line2D(
            [0],
            [0],
            marker=skip_marker,
            color="gray",
            linewidth=0,
            markersize=10,
            label="Skip connections",
        ),
    ]
    legend1 = plt.legend(
        handles=line_legend_elements,
        loc="upper right",
        bbox_to_anchor=(0.75, 1.0),
        fontsize=20,
    )
    plt.legend(
        handles=marker_legend_elements,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=20,
    )
    plt.gca().add_artist(legend1)

    plt.title("Pointmap error for all blocks", fontsize=30)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_layer_specific_curves(
    layers: LayerList,
    metrics: Dict[str, float],
    out_path: Path,
    metric: str = "Regr3D_ScaleShiftInv_pts3d",
):
    """Plot layer-specific curves for decoder blocks without residuals.

    Args:
        layers: List of layers with probes information.
        metrics: Dictionary of metrics for each layer.
        out_path: Path to save the plot.
        metric: Metric to plot.
    """
    plt.figure(figsize=(15, 8))

    for view_num in [1, 2]:
        for layer_cls in MARKERS.keys():

            # Select layer-specific metrics and plot curve.
            layer_idxs = [
                idx
                for idx, layer in enumerate(layers)
                if isinstance(layer, layer_cls)
                and (not layer.is_residual)
                and layer.isin_decoder
            ]
            x_labels = [int(layers.layer_ids[idx][-2:]) for idx in layer_idxs]
            view_metrics_keys = [
                f"{layers.layer_ids[idx]}_{metric}_{view_num}" for idx in layer_idxs
            ]
            view_metrics = [metrics[key] for key in view_metrics_keys]

            plt.plot(
                range(len(x_labels)),
                view_metrics,
                color=VIEW_COLORS[view_num],
                linestyle="--",
                markersize=8,
                linewidth=4,
                marker=MARKERS[layer_cls],
                markerfacecolor=MARKER_COLORS[layer_cls],
                markeredgecolor=MARKER_COLORS[layer_cls],
            )

    # Ticks and grid.
    tick_positions = list(range(len(x_labels)))
    plt.xticks(range(len(x_labels)), x_labels, rotation=0, ha="center", fontsize=20)
    plt.grid(axis="y", alpha=0.3)
    plt.gca().xaxis.set_ticks_position("bottom")
    plt.gca().set_xticks(tick_positions)
    plt.gca().xaxis.grid(True, which="major", alpha=0.3)
    plt.grid(True, alpha=0.3)

    # Labels and legend.
    plt.xlabel("Block Number", fontsize=30)
    plt.ylabel("Scale-shift invariant error", fontsize=30)

    line_legend_elements = [
        Line2D(
            [0], [0], color=VIEW_COLORS[1], linewidth=4, linestyle="-", label="View 1"
        ),
        Line2D(
            [0], [0], color=VIEW_COLORS[2], linewidth=4, linestyle="-", label="View 2"
        ),
    ]
    marker_legend_elements = [
        Line2D(
            [0],
            [0],
            marker=MARKERS[SingleViewAttnLayer],
            color=MARKER_COLORS[SingleViewAttnLayer],
            linewidth=0,
            markersize=10,
            label="Self-attn",
        ),
        Line2D(
            [0],
            [0],
            marker=MARKERS[CrossViewAttnLayer],
            color=MARKER_COLORS[CrossViewAttnLayer],
            linewidth=0,
            markersize=10,
            label="Cross-attn",
        ),
        Line2D(
            [0],
            [0],
            marker=MARKERS[MLPLayer],
            color=MARKER_COLORS[MLPLayer],
            linewidth=0,
            markersize=10,
            label="MLP",
        ),
    ]
    legend1 = plt.legend(
        handles=line_legend_elements,
        loc="upper right",
        bbox_to_anchor=(0.75, 1.0),
        fontsize=20,
    )
    plt.legend(
        handles=marker_legend_elements,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=20,
    )
    plt.gca().add_artist(legend1)

    plt.title("Layer-specific pointmap error curves", fontsize=30)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_procrustes_alignment(
    layers: LayerList,
    metrics: Dict[str, float],
    out_path: Path,
    metric: str = "Procrustes_Regr3D_ScaleShiftInv_pts3d",
) -> None:
    """Plot procrustes-aligned error for decoder blocks without residuals.

    Args:
        layers: List of layers with probes information.
        metrics: Dictionary of metrics for each layer.
        out_path: Path to save the plot.
        metric: Metric to plot.
    """
    plt.figure(figsize=(15, 8))

    for view_num in [1, 2]:

        # Plot error for all non-residual decoder layers.
        layer_idxs = [
            idx
            for idx, layer in enumerate(layers)
            if (not layer.is_residual) and layer.isin_decoder
        ]
        x_labels = [int(layers.layer_ids[idx][-2:]) for idx in layer_idxs]
        view_metrics_keys = [
            f"{layers.layer_ids[idx]}_{metric}_{view_num}" for idx in layer_idxs
        ]
        view_metrics = [metrics[key] for key in view_metrics_keys]

        plt.plot(
            range(len(x_labels)),
            view_metrics,
            label=f"view_{view_num}",
            color=VIEW_COLORS[view_num],
            linestyle="--",
            markersize=6,
            linewidth=4,
        )

        for k in range(len(layer_idxs)):
            layer = layers[layer_idxs[k]]
            plt.plot(
                [k],
                [view_metrics[k]],
                marker=MARKERS[type(layer)],
                color=MARKER_COLORS[type(layer)],
                markersize=8,
            )

    # Ticks and grid.
    tick_positions = [
        i
        for i, idx in enumerate(layer_idxs)
        if isinstance(layers[idx], SingleViewAttnLayer) and not layers[idx].is_residual
    ]
    plt.xticks(range(len(x_labels)), x_labels, rotation=0, ha="center", fontsize=20)
    plt.grid(axis="y", alpha=0.3)
    plt.gca().xaxis.set_ticks_position("bottom")
    plt.gca().set_xticks(tick_positions)
    plt.gca().xaxis.grid(True, which="major", alpha=0.3)
    plt.yticks(fontsize=20)
    plt.grid(True, alpha=0.3)

    # Labels and legend.
    plt.xlabel("Block Number", fontsize=30)
    plt.ylabel("Scale-shift invariant error", fontsize=27)

    line_legend_elements = [
        Line2D(
            [0], [0], color=VIEW_COLORS[1], linewidth=4, linestyle="-", label="View 1"
        ),
        Line2D(
            [0], [0], color=VIEW_COLORS[2], linewidth=4, linestyle="-", label="View 2"
        ),
    ]
    marker_legend_elements = [
        Line2D(
            [0],
            [0],
            marker=MARKERS[SingleViewAttnLayer],
            color=MARKER_COLORS[SingleViewAttnLayer],
            linewidth=0,
            markersize=11,
            label="Self-attn",
        ),
        Line2D(
            [0],
            [0],
            marker=MARKERS[CrossViewAttnLayer],
            color=MARKER_COLORS[CrossViewAttnLayer],
            linewidth=0,
            markersize=11,
            label="Cross-attn",
        ),
        Line2D(
            [0],
            [0],
            marker=MARKERS[MLPLayer],
            color=MARKER_COLORS[MLPLayer],
            linewidth=0,
            markersize=11,
            label="MLP",
        ),
    ]
    legend1 = plt.legend(
        handles=line_legend_elements,
        loc="upper right",
        bbox_to_anchor=(0.75, 1.0),
        fontsize=20,
    )
    plt.legend(
        handles=marker_legend_elements,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.0),
        fontsize=20,
    )
    plt.gca().add_artist(legend1)

    plt.title("Procrustes-aligned pointmap error", fontsize=30)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_relative_error_evolution(
    layers: LayerList,
    metrics: Dict[str, float],
    out_path: Path,
    metric: str = "Procrustes_Regr3D_ScaleShiftInv_pts3d",
) -> None:
    """Plot relative error changes across decoder layers for each view.

    Args:
        layers: List of layers with probes information.
        metrics: Dictionary of metrics for each layer.
        out_path: Path to save the plot.
        metric: Metric to plot.
    """
    fig, axes = plt.subplots(2, 1, figsize=(15, 12))
    bar_width = 1 / 3

    block_idxs = list()
    for i, view_num in enumerate([1, 2]):
        ax = axes[i]

        # For every decoder layer, compute and plot error relative to previous layer.
        for layer in layers:
            layer_id = layer.layer_id

            if layer.isin_decoder and not layer.is_residual:
                block_idx = int(layer_id[-2:])
                metric_key = f"{layer_id}_{metric}_{view_num}"
                layer_metric = metrics[metric_key]
                block_idxs.append(block_idx)

                # Get previous layer info.
                if isinstance(layer, SingleViewAttnLayer):
                    if block_idx == 0:
                        id_previous_layer = "enc_mlp_23"
                    else:
                        id_previous_layer = f"dec_mlp_{block_idx - 1:02d}"
                    bar_position = block_idx
                elif isinstance(layer, CrossViewAttnLayer):
                    id_previous_layer = f"dec_sa_{block_idx:02d}"
                    bar_position = block_idx + bar_width
                elif isinstance(layer, MLPLayer):
                    id_previous_layer = f"dec_ca_{block_idx:02d}"
                    bar_position = block_idx + 2 * bar_width
                else:
                    continue

                # Compute and plot error relative to previous layer.
                metric_key_previous_layer = f"{id_previous_layer}_{metric}_{view_num}"
                if metric_key_previous_layer in metrics:
                    previous_layer_metric = metrics[metric_key_previous_layer]
                    relative_error = (
                        (layer_metric - previous_layer_metric) / previous_layer_metric
                    ) * 100
                    ax.bar(
                        [bar_position],
                        [relative_error],
                        bar_width,
                        color=MARKER_COLORS[type(layer)],
                        alpha=0.8,
                        align="edge",
                    )

        # Ticks and grid.
        x_labels = list(range(max(block_idxs) + 1))
        ax.set_xticks(
            range(len(x_labels)), x_labels, rotation=0, ha="center", fontsize=20
        )
        ax.xaxis.set_ticks_position("bottom")
        ax.tick_params(axis="y", labelsize=20)
        ax.grid(axis="x", which="major", alpha=0.3)
        ax.grid(axis="y", alpha=0.3)

        # Legend and labels.
        ax.set_xlabel("Block Number", fontsize=30)
        ax.set_ylabel("Relative error (%)", fontsize=25)
        ax.set_title(f"View {view_num}", fontsize=25)
        marker_legend_elements = [
            Line2D(
                [0],
                [0],
                color=MARKER_COLORS[SingleViewAttnLayer],
                lw=8,
                label="Self-attn",
            ),
            Line2D(
                [0],
                [0],
                color=MARKER_COLORS[CrossViewAttnLayer],
                lw=8,
                label="Cross-attn",
            ),
            Line2D([0], [0], color=MARKER_COLORS[MLPLayer], lw=8, label="MLP"),
        ]
        ax.legend(
            handles=marker_legend_elements,
            loc="lower right",
            bbox_to_anchor=(1.0, 0.0),
            fontsize=18,
        )

    fig.suptitle("Relative pointmap error w.r.t. previous layer", fontsize=30)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run test inference and save plots from results notebook."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="jgaubil/und3rstand-dust3r-224-linear",
        help="Path to probe checkpoint dir or HuggingFace repo.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for inference (e.g., cuda, cuda:0, cpu).",
    )
    parser.add_argument(
        "--resolution", type=int, default=224, help="Dataset resolution."
    )
    parser.add_argument(
        "--output-dir", type=str, default="paper", help="Where to save plots."
    )
    parser.add_argument(
        "--data-dir", type=str, default="data/habitat", help="Where to load dataset."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # Load model and probes.
    model, probes = PointmapProbes.load_backbone_and_probe(args.checkpoint)
    model.eval()
    probes.eval()
    model.to(device)
    probes.to(device)

    # Build test dataloader.
    dataset = habitat_builder(
        ROOT=args.data_dir, split="test", resolution=args.resolution
    )
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=8)

    # Compute test metrics.
    loss = PointmapLoss()
    _, metrics = validate_pointmap(
        model,
        probes,
        dataloader,
        loss,
        procrustes_align=True,
        device=device,
        verbose=True,
    )

    # Plot metrics.
    plot_all_blocks_and_views(
        model.probed_layers, metrics, output_dir / "all_blocks_error.pdf"
    )
    plot_layer_specific_curves(
        model.probed_layers, metrics, output_dir / "layer_specific_error.pdf"
    )
    plot_procrustes_alignment(
        model.probed_layers, metrics, output_dir / "procrustes_aligned_error.pdf"
    )
    plot_relative_error_evolution(
        model.probed_layers, metrics, output_dir / "procrustes_relative_error.pdf"
    )

    print(f"Saved plots to: {output_dir}")


if __name__ == "__main__":
    main()
