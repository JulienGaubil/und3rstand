"""
Train layer-wise pointmap probes on top of a frozen multi-view transformer.

Adapted from: https://github.com/mbanani/probe3d/blob/main/train_depth.py
"""

from __future__ import annotations

import sys
import json
import uuid
import hydra
import torch
import wandb
import torch.nn as nn
import torch.multiprocessing as mp

from tqdm import tqdm
from pathlib import Path
from loguru import logger
from datetime import datetime
from typing import Dict, Tuple
from contextlib import nullcontext
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import LambdaLR
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.append(str("thirdp/mast3r"))
sys.path.append(str("thirdp/mast3r/dust3r"))

from scripts.evaluate_pointmaps import evaluate_pointmaps
from src.datasets.builder import build_loader
from src.utils.experiment import (
    ddp_setup,
    rank_device,
    resolve_experiment_path,
    sanitize_exp_name,
    set_global_seed,
)
from src.utils.optim import cosine_decay_linear_warmup
from src.utils.util import prepare_batch


def autocast_context(device: torch.device, enabled: bool):
    """Return a bf16 autocast context on CUDA, or a no-op context otherwise."""
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def save_checkpoint(
    checkpoint_path: Path,
    cfg: DictConfig,
    probes: nn.Module,
) -> None:
    """Save the config and the probe weights."""
    checkpoint = {
        "cfg": cfg,
        "probes": (
            probes.module.state_dict()
            if isinstance(probes, DDP)
            else probes.state_dict()
        ),
    }
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Saved checkpoint at {checkpoint_path}")


def train(
    model: nn.Module,
    probes: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    n_epochs: int,
    n_val_per_epoch: int,
    loss_fn: nn.Module,
    rank: int = 0,
    world_size: int = 1,
    valid_loader: torch.utils.data.DataLoader | None = None,
    wandb_run: wandb.Run | None = None,
    checkpoint_path: Path | None = None,
    cfg: DictConfig | None = None,
    use_bf16: bool = False,
    val_every_n_epochs: int = 1,
) -> None:
    """Train probes on top of a frozen backbone model.

    Args:
        model: Backbone multi-view transformer wrapper.
        probes: Probe heads for each probed layer.
        train_loader: Training dataloader.
        optimizer: Optimizer for training.
        scheduler: Learning rate scheduler.
        n_epochs: Number of training epochs.
        n_val_per_epoch: Number of extra validation runs to perform within each
            epoch. This excludes the initial validation and end-of-epoch validation.
        loss_fn: Loss function module.
        rank: DDP rank (0 for single GPU).
        world_size: Total number of GPUs.
        valid_loader: Optional validation dataloader.
        wandb_run: Optional wandb run for logging.
        checkpoint_path: Optional checkpoint path to save after every epoch.
        cfg: Training config to include in saved checkpoints.
        use_bf16: Whether to run the forward pass under bf16 autocast.
        val_every_n_epochs: Run the end-of-epoch validation every n epochs.
    """
    # Unwrap DDP for indexing while keeping original for backward pass.
    probes_unwrapped = probes.module if isinstance(probes, DDP) else probes

    def run_validation(label: str) -> None:
        if world_size > 1:
            torch.distributed.barrier()

        if valid_loader is not None:
            val_loss, val_metrics = validate(
                model,
                probes,
                valid_loader,
                loss_fn,
                verbose=rank == 0,
                wandb_run=wandb_run,
                compute_multiview_error=False,
                device=rank_device(rank),
                use_bf16=use_bf16,
            )
            if rank == 0:
                logger.info(f"valid loss {label}   | {val_loss:.4f}")
                for metric in val_metrics:
                    logger.info(f"valid {metric:10s} | {val_metrics[metric]:.4f}")

        if world_size > 1:
            torch.distributed.barrier()

    # Validation before first step.
    run_validation("initial")

    for ep in range(n_epochs):
        if world_size > 1 and train_loader.sampler is not None:
            train_loader.sampler.set_epoch(ep)

        train_loss = 0

        # Define validation steps within epoch.
        n_train_batches = len(train_loader)
        if n_val_per_epoch > 0:
            intra_epoch_val_steps = set(
                torch.linspace(
                    0,
                    n_train_batches,
                    n_val_per_epoch + 2,
                    dtype=torch.int64,
                )[1:-1].tolist()
            )
        else:
            intra_epoch_val_steps = set()

        pbar = tqdm(train_loader) if rank == 0 else train_loader
        for i, batch in enumerate(pbar):
            views = prepare_batch(batch, rank, make_symmetric=True)
            view_images = [view["img"] for view in views]

            optimizer.zero_grad()

            with autocast_context(torch.device("cuda", rank), use_bf16):
                # Backbone inference, without gradients (frozen backbone).
                with torch.no_grad():
                    feat_list = model(*view_images, is_symmetrized=len(views) == 2)

                # Per-layer probes: one for the reference view, one shared by the others
                total_loss = 0.0
                for j in range(len(feat_list)):
                    layer_probes = probes_unwrapped[j]
                    layer_feats = feat_list[j]
                    layer_preds = [layer_probes[0](layer_feats[0])]
                    for view_idx in range(1, len(layer_feats)):
                        layer_preds.append(layer_probes[1](layer_feats[view_idx]))

                    loss = loss_fn(views, layer_preds)
                    total_loss += loss

            total_loss.backward()
            optimizer.step()
            scheduler.step()

            pr_lr = optimizer.param_groups[0]["lr"]
            total_loss = total_loss.detach().float().item()
            train_loss += total_loss

            # Log training progress.
            if rank == 0:
                _loss = train_loss / (i + 1)
                pbar.set_description(
                    f"{ep} | loss: {total_loss:.4f} ({_loss:.4f}) probe_lr: {pr_lr:.2e}"
                )
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/train_loss": total_loss,
                            "probe_lr": pr_lr,
                            "epoch": ep,
                        }
                    )

            # Run validation.
            if (i + 1) in intra_epoch_val_steps:
                run_validation(f"{ep}.{i + 1}/{n_train_batches}")

        train_loss /= len(train_loader)

        # Log and validate end of epoch.
        if rank == 0:
            logger.info(f"train loss {ep}   | {train_loss:.4f}")
        if (ep + 1) % val_every_n_epochs == 0:
            run_validation(str(ep))
        if rank == 0:
            if checkpoint_path is not None and cfg is not None:
                save_checkpoint(checkpoint_path, cfg, probes)

        if world_size > 1:
            torch.distributed.barrier()


def validate(
    model: nn.Module,
    probes: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    procrustes_align: bool = False,
    compute_multiview_error: bool = False,
    verbose: bool = True,
    wandb_run: wandb.Run | None = None,
    device: str | torch.device | None = None,
    use_bf16: bool = False,
    save_path: str | Path | None = None,
) -> Tuple[float, Dict[str, torch.Tensor]]:
    """Validate model and probes on a dataloader.

    Args:
        model: Backbone model.
        probes: Probe heads.
        loader: Validation/test dataloader.
        loss_fn: Loss function module.
        procrustes_align: Whether to compute Procrustes-aligned metrics.
        compute_multiview_error: Whether to compute multi-view consistency.
        verbose: Whether to show progress bar.
        wandb_run: Optional wandb run for logging.
        device: Device to run validation on.
        use_bf16: Whether to run inference under bf16 autocast.
        save_path: Optional path for saving the per-layer metrics as JSON.

    Returns:
        Tuple of (total_loss, metrics) where metrics maps "<layer>_<metric>" names
        to mean values.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Unwrap DDP if necessary.
    is_training_probes = probes.training
    is_training_model = model.training
    model.eval()
    probes.eval()
    model_unwrapped = model.module if isinstance(model, DDP) else model
    probes_unwrapped = probes.module if isinstance(probes, DDP) else probes

    metrics_list = evaluate_pointmaps(
        model=model_unwrapped,
        probes=probes_unwrapped,
        dataloader=loader,
        device=device,
        verbose=verbose,
        loss_fn=loss_fn,
        procrustes_align=procrustes_align,
        compute_multiview_error=compute_multiview_error,
        include_pretrained=False,
        use_bf16=use_bf16,
    )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(metrics_list, f, indent=4)

    if is_training_probes:
        probes.train()
    if is_training_model:
        model.train()

    # Build wandb dict from metrics.
    total_loss = 0.0
    metrics = {}
    for layer_id, layer_metrics in zip(
        model_unwrapped.probed_layers.layer_ids, metrics_list
    ):
        loss_metric = layer_metrics.get("loss")
        if loss_metric is not None:
            total_loss += float(loss_metric["global"][0])

        for metric_name, metric_value in layer_metrics.items():
            if metric_name == "loss":
                continue
            metric_key = f"{layer_id}_{metric_name}"
            view_keys = sorted(
                [key for key in metric_value.keys() if key.startswith("view_")]
            )
            if view_keys:
                for view_key in view_keys:
                    metrics[f"{metric_key}_{view_key}"] = torch.as_tensor(
                        metric_value[view_key][0]
                    )
            if "global" in metric_value:
                metrics[metric_key] = torch.as_tensor(metric_value["global"][0])

    if wandb_run is not None:
        wandb_run.log({f"valid/{metric}": metrics[metric] for metric in metrics})

    return total_loss, metrics


def train_model(
    rank: int,
    world_size: int,
    cfg: DictConfig,
    exp_root: str,
    timestamp: str,
    rendezvous_file: Path | None = None,
) -> None:
    """Set up data, models and logging, then train and test the probes.

    Args:
        rank: DDP rank (0 for single GPU or master process).
        world_size: Total number of GPUs.
        cfg: Hydra configuration object.
        exp_root: Parent directory where pointmap experiment folders are written.
        timestamp: Timestamp and optional note prefix shared by this launch.
        rendezvous_file: Shared file used to initialize DDP.
    """
    seed = cfg.system.random_seed
    set_global_seed(seed)
    if world_size > 1:
        if rendezvous_file is None:
            raise ValueError("rendezvous_file is required for multi-GPU training.")
        ddp_setup(rank, world_size, rendezvous_file)

    # Build all loaders on every rank so DDP evaluation does not stall.
    train_loader = build_loader(
        cfg.dataset,
        "train",
        cfg.batch_size,
        world_size,
        n_workers=cfg.system.num_workers,
    )
    val_loader = build_loader(
        cfg.dataset,
        "val",
        cfg.batch_size,
        world_size,
        n_workers=cfg.system.num_workers,
    )
    test_loader = build_loader(
        cfg.dataset,
        "test",
        cfg.batch_size,
        world_size,
        n_workers=cfg.system.num_workers,
    )
    _ = train_loader.dataset.__getitem__(0)  # trigger lazy initialization

    # Get models.
    model = instantiate(cfg.backbone)
    probes = instantiate(
        cfg.probe,
        num_layers=len(model.probed_layers),
        feat_dims=model.probed_layers.feat_dims,
        patch_size=model.patch_size,
    )

    # Setup experiment info.
    train_dset = train_loader.dataset.__class__.__name__
    test_dset = test_loader.dataset.__class__.__name__
    model_info = [
        f"{model.checkpoint_name:40s}",
    ]
    probe_info = [f"{probes.layers[0][0].__class__.__name__:25s}"]
    batch_size = cfg.batch_size * cfg.system.num_gpus
    train_info = [
        f"{cfg.optimizer.n_epochs:3d}",
        f"{cfg.optimizer.warmup_epochs:4.2f}",
        f"{str(cfg.optimizer.probe_lr):>10s}",
        f"{batch_size:4d}",
        f"{train_dset:10s}",
        f"{test_dset:10s}",
    ]
    exp_name = "_".join(
        [timestamp] + model_info + probe_info + train_info + [f"seed_{seed}"]
    )
    exp_name = sanitize_exp_name(exp_name)

    # Setup logging.
    if rank == 0:
        exp_path = resolve_experiment_path(exp_root, exp_name)
        ckpt_path = exp_path / "ckpt.pth"
        cfg.output_dir = str(exp_path)
        logger_id = logger.add(exp_path / "training.log")
        logger.info(f"Config: \n {OmegaConf.to_yaml(cfg)}")

        # Setup wandb.
        if cfg.wandb.mode is not None:
            wandb_run = wandb.init(
                entity=cfg.wandb.entity,
                project=cfg.wandb.project,
                name=timestamp,
                config=OmegaConf.to_container(cfg, resolve=True),
                mode=cfg.wandb.mode,
                notes=cfg.wandb.notes,
                tags=["pointmap"],
            )
        else:
            wandb_run = None

        # Dump config.
        OmegaConf.save(cfg, exp_path / "config.yaml")
        logger.info(f"Saved config at {exp_path / 'config.yaml'}")
    else:
        exp_path = None
        wandb_run = None
        ckpt_path = None

    # Move models to device and set to DDP.
    model = model.to(rank)
    probes = probes.to(rank)
    if world_size > 1:
        model = DDP(model, device_ids=[rank], find_unused_parameters=True)
        probes = DDP(probes, device_ids=[rank])

    # Setup optimizer, for the probes only.
    optimizer = torch.optim.AdamW(
        [{"params": probes.parameters(), "lr": cfg.optimizer.probe_lr}]
    )

    lambda_fn = lambda epoch: cosine_decay_linear_warmup(  # noqa: E731
        epoch,
        cfg.optimizer.n_epochs * len(train_loader),
        cfg.optimizer.warmup_epochs * len(train_loader),
    )
    scheduler = LambdaLR(optimizer, lr_lambda=lambda_fn)
    loss_fn = instantiate(cfg.loss)

    # Train probes.
    train(
        model,
        probes,
        train_loader,
        optimizer,
        scheduler,
        cfg.optimizer.n_epochs,
        cfg.val.n_val_per_epoch,
        loss_fn=loss_fn,
        rank=rank,
        world_size=world_size,
        valid_loader=val_loader,
        wandb_run=wandb_run,
        checkpoint_path=ckpt_path,
        cfg=cfg,
        use_bf16=cfg.precision.bf16,
        val_every_n_epochs=cfg.val.every_n_epochs,
    )

    # Evaluate on test split.
    if world_size > 1:
        torch.distributed.barrier()

    test_loss, test_metrics = validate(
        model,
        probes,
        test_loader,
        loss_fn,
        procrustes_align=True,
        compute_multiview_error=True,
        verbose=rank == 0,
        device=rank_device(rank),
        use_bf16=cfg.precision.bf16,
        save_path=(
            exp_path / "evaluations" / "test" / "metrics.json" if rank == 0 else None
        ),
    )

    if rank == 0:
        logger.info(f"Evaluating on test split of {test_dset}")
        logger.info(f"Final test loss       | {test_loss:.4f}")
        for metric in test_metrics:
            logger.info(f"Final test {metric:10s} | {test_metrics[metric]:.4f}")
        results = ", ".join([f"{test_metrics[_m]:.4f}" for _m in test_metrics])
        if wandb_run is not None:
            wandb_run.log(
                {f"test/{metric}": test_metrics[metric] for metric in test_metrics}
            )

        # Log experiment summary.
        exp_info = ", ".join(model_info + probe_info + train_info)
        log = f"seed={seed}, {exp_info}, {results} \n"
        with open(f"pointmap_results_{test_dset}.log", "a") as f:
            f.write(log)

        # Save final checkpoint once more after final test logging.
        save_checkpoint(ckpt_path, cfg, probes)
        if wandb_run is not None:
            wandb.finish()
        logger.remove(logger_id)
    if world_size > 1:
        destroy_process_group()


@hydra.main(config_name="config", config_path="./configs", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train probes on one or more GPUs.

    Args:
        cfg: Hydra configuration object.
    """
    timestamp = datetime.now().strftime("%d%m%Y-%H%M%S")
    note_suffix = f"_{cfg.note}" if cfg.note != "" else ""
    timestamp = sanitize_exp_name(f"{timestamp}{note_suffix}")
    if cfg.output_dir is not None:
        exp_root = Path(cfg.output_dir).expanduser().resolve()
    else:
        exp_root = Path(__file__).parent / "pointmap_exps"
    exp_root.mkdir(parents=True, exist_ok=True)

    if cfg.system.num_gpus > 1:
        rendezvous_file = (
            exp_root / f".torch_distributed_init_{uuid.uuid4().hex}"
        ).resolve()
        try:
            mp.spawn(
                train_model,
                args=(
                    cfg.system.num_gpus,
                    cfg,
                    str(exp_root),
                    timestamp,
                    rendezvous_file,
                ),
                nprocs=cfg.system.num_gpus,
            )
        finally:
            rendezvous_file.unlink(missing_ok=True)
    else:
        train_model(0, 1, cfg, str(exp_root), timestamp)


if __name__ == "__main__":
    main()
