"""
Pointmap probing training script for DUSt3R / MASt3R models.

Adapted from: https://github.com/mbanani/probe3d/blob/main/train_depth.py
"""
from __future__ import annotations

import os
import sys
import hydra
import wandb
import torch
import torch.nn as nn
import torch.multiprocessing as mp

from tqdm import tqdm
from pathlib import Path
from loguru import logger
from datetime import datetime
from collections import defaultdict
from hydra.utils import instantiate
from typing import Any, Dict, Tuple
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import LambdaLR
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import destroy_process_group, init_process_group

sys.path.append(str("thirdp/mast3r"))
sys.path.append(str("thirdp/mast3r/dust3r"))

from src.datasets.builder import build_loader
from src.utils.losses import PointmapLoss
from src.utils.metrics import evaluate_pointmap
from src.utils.optim import cosine_decay_linear_warmup
from thirdp.mast3r.dust3r.dust3r.inference import make_batch_symmetric


def ddp_setup(rank: int, world_size: int, port: int) -> None:
    """Initialize distributed data parallel (DDP) training environment.

    Args:
        rank: Unique identifier of each process.
        world_size: Total number of processes.
        port: Port number for the master process.
    """
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(port)
    init_process_group(backend="nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def prepare_batch(
    batch: Tuple[Dict[str, Any], Dict[str, Any]],
    rank: int | torch.device,
    make_symmetric: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Prepare a batch for training by optionally symmetrizing and moving to device.

    Args:
        batch: Tuple of two view dictionaries from the dataloader.
        rank: Device rank (int for DDP) or torch.device to move tensors to.
        make_symmetric: Whether to symmetrize the batch for symmetric loss computation.

    Returns:
        Tuple of two view dictionaries with tensors moved to the specified device.
    """
    if make_symmetric:
        batch = make_batch_symmetric(batch)
    ignore_keys = set(
        ["depthmap", "dataset", "label", "instance", "idx", "true_shape", "rng"]
    )
    for view in batch:
        for name in view.keys():  # pseudo_focal
            if name in ignore_keys:
                continue
            view[name] = view[name].to(rank, non_blocking=True)
    return batch


def train(
    model: nn.Module,
    probes: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    n_epochs: int,
    detach_model: bool,
    loss_fn: nn.Module,
    rank: int = 0,
    world_size: int = 1,
    valid_loader: torch.utils.data.DataLoader | None = None,
    wandb_run: wandb.Run | None = None,
) -> None:
    """Train probes on top of a frozen or finetuned backbone model.

    Args:
        model: Backbone model (e.g., MASt3R or DUSt3R).
        probes: probe heads for each layer.
        train_loader: Training dataloader.
        optimizer: Optimizer for training.
        scheduler: Learning rate scheduler.
        n_epochs: Number of training epochs.
        detach_model: Whether to detach model gradients (freeze backbone).
        loss_fn: Loss function module.
        rank: DDP rank (0 for single GPU).
        world_size: Total number of GPUs.
        valid_loader: Optional validation dataloader.
        wandb_run: Optional wandb run for logging.
    """
    # Unwrap DDP for indexing while keeping original for backward pass.
    probes_unwrapped = probes.module if isinstance(probes, DDP) else probes

    for ep in range(n_epochs):
        if world_size > 1:
            train_loader.sampler.set_epoch(ep)

        train_loss = 0
        pbar = tqdm(train_loader) if rank == 0 else train_loader
        for i, batch in enumerate(pbar):

            view1, view2 = prepare_batch(batch, rank, make_symmetric=True)
            view1_images, view2_images = view1["img"], view2["img"]

            optimizer.zero_grad()

            # Backbone inference.
            if detach_model:
                with torch.no_grad():
                    feat_list = model(view1_images, view2_images, is_symmetrized=True)
            else:
                feat_list = model(view1_images, view2_images, is_symmetrized=True)

            # Probe inference and loss computation (incremental, faster than forward pass through all probes).
            total_loss = 0.0
            for j in range(len(feat_list)):
                layer_probes = probes_unwrapped[j]
                layer_feats = feat_list[j]

                pred1 = layer_probes[0](layer_feats[0])
                pred2 = layer_probes[1](layer_feats[1])

                loss = loss_fn(view1, view2, pred1, pred2)
                total_loss += loss

            total_loss.backward()
            optimizer.step()
            scheduler.step()

            pr_lr = optimizer.param_groups[0]["lr"]
            total_loss = total_loss.item()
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
                            f"train/train_loss": total_loss,
                            "probe_lr": pr_lr,
                            "epoch": ep,
                        }
                    )

        train_loss /= len(train_loader)

        # Log end of epoch.
        if rank == 0:
            logger.info(f"train loss {ep}   | {train_loss:.4f}")
            if valid_loader is not None:
                val_loss, val_metrics = validate(
                    model,
                    probes,
                    valid_loader,
                    loss_fn,
                    wandb_run=wandb_run,
                    procrustes_align=False,
                )
                logger.info(f"valid loss {ep}   | {val_loss:.4f}")
                for metric in val_metrics:
                    logger.info(f"valid {metric:10s} | {val_metrics[metric]:.4f}")


def validate(
    model: nn.Module,
    probes: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    procrustes_align: bool = False,
    verbose: bool = True,
    aggregate: bool = True,
    wandb_run: wandb.Run | None = None,
    device: str | torch.device | None = None,
) -> Tuple[float, Dict[str, torch.Tensor]]:
    """Validate model and probes on a dataloader.

    Args:
        model: Backbone model.
        probes: probe heads.
        loader: Validation/test dataloader.
        loss_fn: Loss function module.
        procrustes_align: Whether to compute Procrustes-aligned metrics.
        verbose: Whether to show progress bar.
        aggregate: Whether to aggregate metrics across batches (mean) or return per-sample.
        wandb_run: Optional wandb run for logging.
        device: Device to run validation on.

    Returns:
        Tuple of (total_loss, metrics_dict) where metrics_dict maps metric names to values.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_loss = 0.0
    metrics = defaultdict(list)

    # Unwrap DDP if necessary.
    is_training_probes = probes.training
    is_training_model = model.training
    model.eval()
    probes.eval()
    model_unwrapped = model.module if isinstance(model, DDP) else model
    probes_unwrapped = probes.module if isinstance(probes, DDP) else probes

    with torch.inference_mode():

        pbar = tqdm(loader, desc="Evaluation") if verbose else loader
        for batch in pbar:
            view1, view2 = prepare_batch(batch, device, make_symmetric=True)
            view1_images, view2_images = view1["img"], view2["img"]

            # Backbone inference.
            feat_list = model_unwrapped(view1_images, view2_images, is_symmetrized=True)

            # Probe inference and metrics computation (incremental, faster than forward pass through all probes).
            for j in range(len(feat_list)):
                layer_id = model_unwrapped.probed_layers.layer_ids[j]
                layer_probes = probes_unwrapped[j]
                layer_feats = feat_list[j]

                pred1 = layer_probes[0](layer_feats[0])
                pred2 = layer_probes[1](layer_feats[1])

                loss = loss_fn(view1, view2, pred1, pred2)
                total_loss += loss.item()

                # Compute metrics.
                batch_metrics = evaluate_pointmap(
                    view1, view2, pred1, pred2, procrustes_align=procrustes_align
                )
                for key, value in batch_metrics.items():
                    metrics_key = f"{layer_id}_{key}"
                    metrics[metrics_key].append(value)

    if is_training_probes:
        probes.train()
    if is_training_model:
        model.train()

    # Aggregate metrics.
    total_loss = total_loss / len(loader)
    for key in metrics:
        metric_key = torch.cat(metrics[key], dim=0)
        if not torch.all(torch.isnan(metric_key)):
            metrics[key] = metric_key.nanmean() if aggregate else metric_key
        else:
            metrics[key] = (
                torch.nan if aggregate else torch.full_like(metric_key, torch.nan)
            )

    if wandb_run is not None:
        wandb_run.log({f"valid/{metric}": metrics[metric] for metric in metrics})

    return total_loss, metrics


def train_model(rank: int, world_size: int, cfg: DictConfig) -> None:
    """Main training function that sets up and runs the training loop.

    Args:
        rank: DDP rank (0 for single GPU or master process).
        world_size: Total number of GPUs.
        cfg: Hydra configuration object.
    """
    if world_size > 1:
        ddp_setup(rank, world_size, cfg.system.port)

    # Get data loaders.
    # validate and test on single gpu
    train_loader = build_loader(cfg.dataset, "train", cfg.batch_size, world_size)
    val_loader = build_loader(cfg.dataset, "val", cfg.batch_size, 1)
    test_loader = build_loader(cfg.dataset, "test", cfg.batch_size, 1)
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
    timestamp = datetime.now().strftime("%d%m%Y-%H%M")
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
        f"{str(cfg.optimizer.model_lr):>10s}",
        f"{batch_size:4d}",
        f"{train_dset:10s}",
        f"{test_dset:10s}",
    ]

    exp_name = "_".join([timestamp] + model_info + probe_info + train_info)
    exp_name = f"{exp_name}_{cfg.note}" if cfg.note != "" else exp_name
    exp_name = exp_name.replace(" ", "")  # remove spaces

    # Setup logging.
    if rank == 0:
        exp_path = Path(__file__).parent / f"pointmap_exps/{exp_name}"
        cfg.output_dir = exp_path
        exp_path.mkdir(parents=True, exist_ok=True)
        logger.add(exp_path / "training.log")
        logger.info(f"Config: \n {OmegaConf.to_yaml(cfg)}")

        # Setup wandb.
        run_name = "_".join(
            [timestamp, f"{model.checkpoint_name:40s}", f"{train_dset:10s}"]
        )
        run_name = run_name.replace(" ", "")  # remove spaces
        wandb_run = wandb.init(
            entity=cfg.wandb.entity,
            project=cfg.wandb.project,
            name=run_name,
            config=dict(cfg),
            mode=cfg.wandb.mode,
            tags=["pointmap"],
        )
        wandb.config.update(
            {
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "torch_cuda_device": torch.cuda.current_device(),
                "torch_cuda_device_name": torch.cuda.get_device_name(0),
            }
        )

        # Dump config.
        OmegaConf.save(cfg, exp_path / "config.yaml")
        logger.info(f"Saved config at {exp_path / 'config.yaml'}")
    else:
        wandb_run = None

    # Move models to device and set to DDP.
    model = model.to(rank)
    probes = probes.to(rank)
    if world_size > 1:
        model = DDP(model, device_ids=[rank], find_unused_parameters=True)
        probes = DDP(probes, device_ids=[rank])

    # Setup optimizer.
    if cfg.optimizer.model_lr == 0:
        optimizer = torch.optim.AdamW(
            [{"params": probes.parameters(), "lr": cfg.optimizer.probe_lr}]
        )
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": probes.parameters(), "lr": cfg.optimizer.probe_lr},
                {"params": model.parameters(), "lr": cfg.optimizer.model_lr},
            ]
        )

    lambda_fn = lambda epoch: cosine_decay_linear_warmup(  # noqa: E731
        epoch,
        cfg.optimizer.n_epochs * len(train_loader),
        cfg.optimizer.warmup_epochs * len(train_loader),
    )
    detach_model = cfg.optimizer.model_lr == 0
    scheduler = LambdaLR(optimizer, lr_lambda=lambda_fn)
    loss_fn = PointmapLoss()

    # Train probes.
    train(
        model,
        probes,
        train_loader,
        optimizer,
        scheduler,
        cfg.optimizer.n_epochs,
        detach_model=detach_model,
        loss_fn=loss_fn,
        rank=rank,
        world_size=world_size,
        valid_loader=val_loader,
        wandb_run=wandb_run,
    )

    # Evaluate on test split.
    if rank == 0:
        logger.info(f"Evaluating on test split of {test_dset}")

        # Log test metrics.
        test_loss, test_metrics = validate(
            model, probes, test_loader, loss_fn, procrustes_align=False
        )
        logger.info(f"Final test loss       | {test_loss:.4f}")
        for metric in test_metrics:
            logger.info(f"Final test {metric:10s} | {test_metrics[metric]:.4f}")
        results = ", ".join([f"{test_metrics[_m]:.4f}" for _m in test_metrics])
        wandb_run.log({f"test/{metric}": test_metrics[metric] for metric in test_metrics})

        # Log experiment summary.
        exp_info = ", ".join(model_info + probe_info + train_info)
        log = f"{timestamp}, {exp_info}, {results} \n"
        with open(f"pointmap_results_{test_dset}.log", "a") as f:
            f.write(log)

        # Save checkpoint.
        ckpt_path = exp_path / "ckpt.pth"
        checkpoint = {
            "cfg": cfg,
            "probes": (
                probes.module.state_dict()
                if isinstance(probes, DDP)
                else probes.state_dict()
            ),
        }
        if not detach_model:
            checkpoint["model"] = (
                model.module.state_dict()
                if isinstance(model, DDP)
                else model.state_dict()
            )

        torch.save(checkpoint, ckpt_path)
        logger.info(f"Saved checkpoint at {ckpt_path}")

    if world_size > 1:
        destroy_process_group()


@hydra.main(config_name="config", config_path="./configs", version_base=None)
def main(cfg: DictConfig) -> None:
    """Entry point for training. Handles single/multi-GPU setup.

    Args:
        cfg: Hydra configuration object.
    """
    world_size = cfg.system.num_gpus
    if world_size > 1:
        mp.spawn(train_model, args=(world_size, cfg), nprocs=world_size)
    else:
        train_model(0, world_size, cfg)


if __name__ == "__main__":
    main()
