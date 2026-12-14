"""Metrics, epoch loops and helpers of the ``train`` step."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from picsellia import Experiment
from picsellia.types.enums import InferenceType, LogType
from utils.log import get_logger

log = get_logger()

LR_SCHEDULERS = ("cosine", "step")


DEFAULT_BACKBONE = "convnext_tiny"


def resolve_backbone(hp: Any, model_version_name: str | None) -> str:
    """Replace `backbone = "auto"` by the name of the model version, when it is a timm model."""
    import timm

    if hp.backbone != "auto":
        return hp.backbone
    if model_version_name and timm.is_model(model_version_name):
        return model_version_name
    return DEFAULT_BACKBONE


def validate_hyperparameters(hp: Any, export_format: str) -> None:
    import timm

    if export_format != "torchscript":
        raise ValueError(
            f"export_format '{export_format}' is not supported: only 'torchscript'."
        )
    if hp.lr_scheduler not in LR_SCHEDULERS:
        raise ValueError(f"lr_scheduler must be one of {LR_SCHEDULERS}.")
    if not timm.is_model(hp.backbone):
        raise ValueError(
            f"'{hp.backbone}' is not a timm model name "
            "(see timm.list_models() for the available ones)."
        )
    if not 0.0 <= hp.label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1).")
    for name in ("hflip_prob", "random_crop_scale", "drop_rate"):
        if not 0.0 <= getattr(hp, name) <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")


def validate_dataset_types(datasets: Any) -> None:
    for split in ("train", "val", "test"):
        version = datasets[split].dataset_version
        if version.type != InferenceType.CLASSIFICATION:
            raise ValueError(
                f"The '{split}' dataset version '{version.version}' is of type "
                f"{getattr(version.type, 'name', version.type)}, but this pipeline "
                "needs CLASSIFICATION dataset versions."
            )


def log_device(device: torch.device) -> None:
    if device.type == "cuda":
        log.info("Device: cuda (%s)", torch.cuda.get_device_name(0))
    else:
        log.warning("Device: cpu (training will be slow)")


def build_lr_scheduler(optimizer: torch.optim.Optimizer, hp: Any):
    """Epoch-level schedule with a linear warmup over ``warmup_epochs``."""
    warmup = max(0, min(hp.warmup_epochs, hp.epochs - 1))
    if hp.lr_scheduler == "cosine":
        main = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, hp.epochs - warmup), eta_min=hp.learning_rate * 0.01
        )
    else:
        main = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=hp.lr_scheduler_step_size, gamma=hp.lr_scheduler_gamma
        )
    if warmup == 0:
        return main
    ramp = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, [ramp, main], milestones=[warmup]
    )


# --------------------------------------------------------------------------- metrics
def update_confusion(
    confusion: np.ndarray, pred: torch.Tensor, target: torch.Tensor
) -> None:
    """Add predictions to a (C, C) matrix (rows = ground truth, columns = prediction)."""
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
    """Accuracy, macro precision / recall / F1 (classes present in the GT) and per class."""
    tp = np.diag(confusion).astype(np.float64)
    gt = confusion.sum(axis=1).astype(np.float64)
    pred = confusion.sum(axis=0).astype(np.float64)
    precision = np.where(pred > 0, tp / np.maximum(pred, 1), 0.0)
    recall = np.where(gt > 0, tp / np.maximum(gt, 1), 0.0)
    f1 = np.where(
        precision + recall > 0,
        2 * precision * recall / np.maximum(precision + recall, 1e-12),
        0.0,
    )
    present = gt > 0
    total = confusion.sum()
    return {
        "accuracy": float(tp.sum() / total) if total else 0.0,
        "precision": float(precision[present].mean()) if present.any() else 0.0,
        "recall": float(recall[present].mean()) if present.any() else 0.0,
        "f1": float(f1[present].mean()) if present.any() else 0.0,
        "per_class": {
            class_names[c]: {
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
                "support": int(gt[c]),
            }
            for c in range(len(class_names))
        },
        "confusion_matrix": confusion.tolist(),
    }


def top_k_correct(logits: torch.Tensor, target: torch.Tensor, k: int) -> int:
    k = min(k, logits.shape[-1])
    return int((logits.topk(k, dim=-1).indices == target[:, None]).any(-1).sum().item())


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
    total, correct, count, start = 0.0, 0, 0, time.perf_counter()
    for i, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            logits = model(x)
            loss = criterion(logits, y)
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
        correct += int((logits.argmax(-1) == y).sum().item())
        count += len(x)
        if i % log_every == 0 or i == len(loader):
            log.info(
                "epoch %d/%d | iter %d/%d | loss %.4f | acc %.3f | %.1fs",
                epoch + 1,
                hp.epochs,
                i,
                len(loader),
                total / count,
                correct / count,
                time.perf_counter() - start,
            )
    return {"loss": total / max(count, 1), "accuracy": correct / max(count, 1)}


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
    total, top5, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += criterion(logits, y).item() * len(x)
        top5 += top_k_correct(logits, y, 5)
        count += len(x)
        update_confusion(confusion, logits.argmax(-1), y)
    result = metrics_from_confusion(confusion, class_names)
    result["loss"] = total / max(count, 1)
    result["top5_accuracy"] = top5 / max(count, 1)
    return result


class BestCheckpoint:
    """Keeps the best weights (highest score) and tells when to stop early."""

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
