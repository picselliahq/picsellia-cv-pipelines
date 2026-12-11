"""Losses, metrics, epoch loops and helpers of the ``train`` step."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from picsellia import Experiment
from picsellia.types.enums import InferenceType, LogType
from utils.log import get_logger

log = get_logger()

LR_SCHEDULERS = ("cosine", "step")


def validate_hyperparameters(hp: Any, export_format: str) -> None:
    if export_format != "torchscript":
        raise ValueError(
            f"export_format '{export_format}' is not supported: only 'torchscript'."
        )
    if hp.lr_scheduler not in LR_SCHEDULERS:
        raise ValueError(f"lr_scheduler must be one of {LR_SCHEDULERS}.")
    if hp.image_size % 32 != 0:
        raise ValueError("image_size must be a multiple of 32.")
    if not 0.0 <= hp.dice_weight <= 1.0:
        raise ValueError("dice_weight must be between 0 and 1.")
    for name in ("hflip_prob", "vflip_prob"):
        if not 0.0 <= getattr(hp, name) <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")


def validate_dataset_types(datasets: Any) -> None:
    for split in ("train", "val", "test"):
        version = datasets[split].dataset_version
        if version.type != InferenceType.MASK:
            raise ValueError(
                f"The '{split}' dataset version '{version.version}' is of type "
                f"{getattr(version.type, 'name', version.type)}, but this pipeline "
                "needs MASK dataset versions (RLE masks). Convert polygon datasets "
                "with polygons_to_RLE_mask."
            )


def log_device(device: torch.device) -> None:
    if device.type == "cuda":
        log.info("Device: cuda (%s)", torch.cuda.get_device_name(0))
    else:
        log.warning("Device: cpu (training will be slow)")


def build_lr_scheduler(optimizer: torch.optim.Optimizer, hp: Any):
    if hp.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, hp.epochs), eta_min=hp.learning_rate * 0.01
        )
    return torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=hp.lr_scheduler_step_size, gamma=hp.lr_scheduler_gamma
    )


class SegmentationLoss(torch.nn.Module):
    """``(1 - w) * cross-entropy + w * Dice`` (multiclass)."""

    def __init__(self, dice_weight: float) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target)
        if self.dice_weight <= 0:
            return ce
        return (1 - self.dice_weight) * ce + self.dice_weight * self.dice(
            logits, target
        )


# --------------------------------------------------------------------------- metrics
def update_confusion(
    confusion: np.ndarray, pred: torch.Tensor, target: torch.Tensor
) -> None:
    """Add a prediction / ground-truth pair of class maps to a (C, C) matrix (rows = GT)."""
    n = confusion.shape[0]
    idx = target.reshape(-1).long() * n + pred.reshape(-1).long()
    confusion += (
        torch.bincount(idx, minlength=n * n)
        .reshape(n, n)
        .cpu()
        .numpy()
        .astype(np.int64)
    )


def metrics_from_confusion(
    confusion: np.ndarray, class_names: list[str]
) -> dict[str, Any]:
    """Per-class IoU / Dice and the means.

    ``class_names[0]`` is the background. The means (``mIoU``, ``mDice``) cover the
    foreground classes that exist in the ground truth or are predicted; the
    background is reported apart (``IoU_background``).
    """
    tp = np.diag(confusion).astype(np.float64)
    gt = confusion.sum(axis=1).astype(np.float64)
    pred = confusion.sum(axis=0).astype(np.float64)
    union = gt + pred - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    dice = np.where(gt + pred > 0, 2 * tp / np.maximum(gt + pred, 1), np.nan)
    present = [c for c in range(1, len(class_names)) if union[c] > 0]
    total = confusion.sum()
    return {
        "mIoU": float(np.mean(iou[present])) if present else 0.0,
        "mDice": float(np.mean(dice[present])) if present else 0.0,
        "pixel_accuracy": float(tp.sum() / total) if total else 0.0,
        "IoU_background": 0.0 if math.isnan(iou[0]) else float(iou[0]),
        "per_class": {
            class_names[c]: {
                "iou": 0.0 if math.isnan(iou[c]) else float(iou[c]),
                "dice": 0.0 if math.isnan(dice[c]) else float(dice[c]),
                "gt_pixels": int(gt[c]),
                "pred_pixels": int(pred[c]),
            }
            for c in range(len(class_names))
        },
    }


# --------------------------------------------------------------------------- epochs
def train_one_epoch(
    model: torch.nn.Module,
    loader: Any,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    device: torch.device,
    epoch: int,
    hp: Any,
    scaler: torch.amp.GradScaler,
) -> dict[str, float]:
    model.train()
    log_every = hp.log_every if hp.log_every > 0 else max(1, len(loader) // 10)
    total, count, start = 0.0, 0, time.perf_counter()
    for i, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss = criterion(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "The loss is not finite: lower learning_rate or set amp=false."
            )
        scaler.scale(loss).backward()
        if hp.clip_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp.clip_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(x)
        count += len(x)
        if i % log_every == 0 or i == len(loader):
            log.info(
                "epoch %d/%d | iter %d/%d | loss %.4f | %.1fs",
                epoch + 1,
                hp.epochs,
                i,
                len(loader),
                total / count,
                time.perf_counter() - start,
            )
    return {"loss": total / max(count, 1)}


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: Any,
    criterion: torch.nn.Module,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    model.eval()
    confusion = np.zeros((len(class_names),) * 2, dtype=np.int64)
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += criterion(logits, y).item() * len(x)
        count += len(x)
        update_confusion(confusion, logits.argmax(1), y)
    result = metrics_from_confusion(confusion, class_names)
    result["loss"] = total / max(count, 1)
    return result


class BestCheckpoint:
    """Keeps the best weights (highest validation mIoU) and tells when to stop."""

    def __init__(self, patience: int = 0) -> None:
        self.patience = patience
        self.score = -math.inf
        self.epoch = -1
        self.state: dict[str, torch.Tensor] | None = None
        self.stale = 0

    def update(self, epoch: int, score: float | None, model: torch.nn.Module) -> None:
        if score is None:
            return
        if score >= self.score:
            self.score, self.epoch, self.stale = score, epoch, 0
            self.state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            self.stale += 1

    @property
    def should_stop(self) -> bool:
        return self.patience > 0 and self.stale >= self.patience

    def restore(self, model: torch.nn.Module) -> bool:
        if self.state is None:
            return False
        model.load_state_dict(self.state)
        return True


class PicselliaLogger:
    def __init__(self, experiment: Experiment) -> None:
        self.experiment = experiment

    def log_metrics(self, metrics: dict[str, Any], prefix: str) -> None:
        for name, value in metrics.items():
            if isinstance(value, int | float) and math.isfinite(value):
                self.experiment.log(
                    name=f"{prefix}/{name}", data=float(value), type=LogType.LINE
                )
