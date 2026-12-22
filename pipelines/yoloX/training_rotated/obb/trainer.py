"""Training loop for YOLOX-OBB.

The YOLOX trainer vendored here only runs on CUDA (its data prefetcher uses
CUDA streams) and is tied to the COCO evaluator. This loop keeps its recipe
(SGD with nesterov and 3 parameter groups, ``yoloxwarmcos`` schedule, EMA,
mosaic switched off for the last epochs, AMP on CUDA) and runs on CUDA, MPS
or CPU, so the pipeline can also be checked offline.
"""

import os
import random
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from obb.data import ImageRecord, OBBTrainDataset
from obb.metrics import DetectionMetrics, evaluate_detections
from obb.predict import predict_images
from torch.utils.data import DataLoader
from YOLOX.yolox.utils import LRScheduler, ModelEMA

LogFn = Callable[[str, float], None]


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 8
    image_size: int = 640
    learning_rate: float = 0.01 / 64  # per image, as YOLOX's basic_lr_per_img
    warmup_epochs: int = 5
    no_aug_epochs: int = 15
    min_lr_ratio: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 5e-4
    ema: bool = True
    eval_interval: int = 5
    workers: int = 4
    device: str = "auto"
    amp: bool = True
    seed: int = 0
    val_conf: float = 0.01
    nms_thre: float = 0.45

    @property
    def input_size(self) -> tuple[int, int]:
        return (self.image_size, self.image_size)


@dataclass
class TrainResult:
    best_checkpoint: str
    last_checkpoint: str
    best_epoch: int
    best_map50_95: float
    history: list[dict] = field(default_factory=list)


def resolve_device(device: str) -> torch.device:
    if device and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def schedule_epochs(config: TrainConfig) -> tuple[int, int]:
    """Warmup and no-augmentation epochs that fit in the run: each at most a
    quarter of it, so that the cosine part is never empty."""
    quarter = config.epochs // 4
    return min(config.warmup_epochs, quarter), min(config.no_aug_epochs, quarter)


def build_optimizer(model: nn.Module, config: TrainConfig) -> torch.optim.SGD:
    no_decay, decay, biases = [], [], []
    for name, module in model.named_modules():
        if hasattr(module, "bias") and isinstance(module.bias, nn.Parameter):
            biases.append(module.bias)
        if isinstance(module, nn.BatchNorm2d) or "bn" in name:
            no_decay.append(module.weight)
        elif hasattr(module, "weight") and isinstance(module.weight, nn.Parameter):
            decay.append(module.weight)
    optimizer = torch.optim.SGD(
        no_decay, lr=0.0, momentum=config.momentum, nesterov=True
    )
    optimizer.add_param_group({"params": decay, "weight_decay": config.weight_decay})
    optimizer.add_param_group({"params": biases})
    return optimizer


def evaluate_model(
    model: nn.Module,
    records: list[ImageRecord],
    names: list[str],
    config: TrainConfig,
    device: torch.device,
    conf_thre: float | None = None,
) -> tuple[DetectionMetrics, dict[str, np.ndarray]]:
    predictions = predict_images(
        model,
        [r.path for r in records],
        config.input_size,
        device,
        batch_size=config.batch_size,
        conf_thre=config.val_conf if conf_thre is None else conf_thre,
        nms_thre=config.nms_thre,
    )
    ground_truth = {r.path: (r.boxes, r.classes) for r in records}
    return evaluate_detections(ground_truth, predictions, names), predictions


class _Optimization:
    """Optimizer, LR schedule, AMP scaler and EMA of one run."""

    def __init__(self, model: nn.Module, config: TrainConfig, iters_per_epoch: int):
        self.model = model
        self.device = next(model.parameters()).device
        self.use_amp = config.amp and self.device.type == "cuda"
        self.warmup_epochs, self.no_aug_epochs = schedule_epochs(config)
        self.optimizer = build_optimizer(model, config)
        self.scheduler = LRScheduler(
            "yoloxwarmcos",
            config.learning_rate * config.batch_size,
            iters_per_epoch,
            config.epochs,
            warmup_epochs=self.warmup_epochs,
            warmup_lr_start=0,
            no_aug_epochs=self.no_aug_epochs,
            min_lr_ratio=config.min_lr_ratio,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.ema = ModelEMA(model, 0.9998) if config.ema else None
        self.iteration = 0
        self.lr = 0.0

    @property
    def eval_model(self) -> nn.Module:
        return self.ema.ema if self.ema is not None else self.model

    def run_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.model.train()
        sums: dict[str, float] = defaultdict(float)
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                losses = self.model(images, labels)
            self.optimizer.zero_grad()
            self.scaler.scale(losses["total_loss"]).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.ema is not None:
                self.ema.update(self.model)
            self.iteration += 1
            self.lr = self.scheduler.update_lr(self.iteration)
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr
            for key, value in losses.items():
                sums[key] += float(value.detach() if torch.is_tensor(value) else value)
        return {k: v / max(len(loader), 1) for k, v in sums.items()}


def train(
    model: nn.Module,
    val_records: list[ImageRecord],
    names: list[str],
    train_dataset: OBBTrainDataset,
    config: TrainConfig,
    output_dir: str,
    log: LogFn | None = None,
    checkpoint_meta: dict | None = None,
) -> TrainResult:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    os.makedirs(output_dir, exist_ok=True)
    device = resolve_device(config.device)
    model.to(device).train()
    loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        drop_last=len(train_dataset) > config.batch_size,
        pin_memory=device.type == "cuda",
    )
    opt = _Optimization(model, config, len(loader))
    print(
        f"Training on {device} for {config.epochs} epochs ({len(loader)} "
        f"iterations each, warmup {opt.warmup_epochs}, last {opt.no_aug_epochs} "
        "without mosaic)"
    )
    log = log or (lambda name, value: None)
    result = TrainResult(
        best_checkpoint=os.path.join(output_dir, "best_ckpt.pth"),
        last_checkpoint=os.path.join(output_dir, "last_epoch_ckpt.pth"),
        best_epoch=0,
        best_map50_95=-1.0,
    )

    for epoch in range(1, config.epochs + 1):
        if epoch == config.epochs - opt.no_aug_epochs + 1:
            print("--- Mosaic and affine augmentations off for the last epochs")
            train_dataset.close_mosaic()
        start = time.time()
        losses = opt.run_epoch(loader)
        print(
            f"epoch {epoch}/{config.epochs} "
            + " ".join(f"{k}={v:.4f}" for k, v in losses.items())
            + f" lr={opt.lr:.2e} ({time.time() - start:.0f}s)"
        )
        for key in ("total_loss", "kld_loss", "conf_loss", "cls_loss"):
            log(f"train/{key}", losses.get(key, 0.0))
        log("train/lr", opt.lr)
        record = {"epoch": epoch, "lr": opt.lr, **losses}

        current_map = None
        if val_records and (
            epoch % config.eval_interval == 0 or epoch == config.epochs
        ):
            metrics, _ = evaluate_model(
                opt.eval_model, val_records, names, config, device
            )
            current_map = metrics.map50_95
            record.update({"val/mAP50": metrics.map50, "val/mAP50-95": current_map})
            print(f"  val mAP50={metrics.map50:.4f} mAP50-95={current_map:.4f}")
            log("val/mAP50", metrics.map50)
            log("val/mAP50-95", current_map)
        elif not val_records:
            current_map = 0.0  # without validation, the last epoch is the best
        result.history.append(record)
        _save(opt.eval_model, epoch, current_map, checkpoint_meta, result)

    print(f"Best epoch {result.best_epoch} (val mAP50-95 {result.best_map50_95:.4f})")
    result.best_map50_95 = max(result.best_map50_95, 0.0)
    return result


def _save(model, epoch, current_map, meta, result: TrainResult) -> None:
    state = {
        "model": model.state_dict(),
        "epoch": epoch,
        "map50_95": current_map,
        **(meta or {}),
    }
    torch.save(state, result.last_checkpoint)
    if current_map is not None and current_map >= result.best_map50_95:
        result.best_map50_95, result.best_epoch = current_map, epoch
        torch.save(state, result.best_checkpoint)
