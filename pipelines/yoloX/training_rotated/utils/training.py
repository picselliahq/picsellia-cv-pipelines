"""Glue between the pipeline parameters, the datasets and ``obb/``, shared by
``steps.py`` and ``offline/run_local.py``."""

from dataclasses import dataclass

import numpy as np
import torch
from obb.data import AugmentationConfig, ImageRecord, OBBTrainDataset, load_coco_split
from obb.metrics import DetectionMetrics
from obb.model import build_obb_model, load_weights
from obb.trainer import TrainConfig, evaluate_model, resolve_device
from utils.evaluation import RotatedRectangle, boxes_to_rectangles

SPLITS = ("train", "val", "test")


def train_config_from(hyperparameters) -> TrainConfig:
    hp = hyperparameters
    return TrainConfig(
        epochs=hp.epochs,
        batch_size=hp.batch_size,
        image_size=hp.image_size,
        learning_rate=hp.learning_rate,
        warmup_epochs=hp.warmup_epochs,
        no_aug_epochs=hp.no_aug_epochs,
        eval_interval=max(hp.eval_interval, 1),
        workers=hp.workers,
        device=hp.device,
        amp=hp.amp,
        ema=hp.ema,
        seed=hp.seed,
        nms_thre=hp.nms_threshold,
    )


def augmentation_config_from(augmentations) -> AugmentationConfig:
    aug = augmentations
    return AugmentationConfig(
        mosaic_prob=aug.mosaic_prob,
        degrees=aug.degrees,
        translate=aug.translate,
        scale=(aug.scale_min, aug.scale_max),
        flip_lr=aug.flip_lr,
        flip_ud=aug.flip_ud,
        hsv_prob=aug.hsv_prob,
    )


def load_splits(
    coco_by_split: dict[str, tuple[str, str]], names: list[str]
) -> dict[str, list[ImageRecord]]:
    """``coco_by_split[split] = (coco file, images dir)`` -> records per split.

    Raises if the training split has no rectangle at all; warns if no
    rectangle is rotated (the dataset was probably not exported with
    rotations, and the model would learn axis-aligned boxes only)."""
    records: dict[str, list[ImageRecord]] = {}
    rotated = 0
    for split in SPLITS:
        if split not in coco_by_split:
            continue
        coco_path, images_dir = coco_by_split[split]
        records[split], stats = load_coco_split(coco_path, images_dir, names)
        rotated += stats.rotated
        print(f"[{split}] {stats}")
    if not any(len(r.boxes) for r in records.get("train", [])):
        raise ValueError(
            "No rectangle in the training split: this pipeline trains on "
            "(rotated) rectangles of an OBJECT_DETECTION dataset."
        )
    if not rotated:
        print(
            "⚠️ No rotated rectangle in the datasets: the model will only see axis-aligned boxes."
        )
    return records


def build_model_with_weights(
    architecture: str, num_classes: int, weights_path: str | None
) -> torch.nn.Module:
    model = build_obb_model(architecture, num_classes)
    if weights_path:
        print(f"Loading weights from {weights_path}")
        load_weights(model, weights_path)
    else:
        print("No weights: training from scratch")
    return model


def build_train_dataset(records, config: TrainConfig, augmentation: AugmentationConfig):
    return OBBTrainDataset(records, config.input_size, augmentation)


@dataclass
class TestResult:
    metrics: DetectionMetrics
    values: dict[str, float]
    table: dict | None
    predictions: dict[str, list[RotatedRectangle]]


def run_test(
    checkpoint_path: str,
    architecture: str,
    records: list[ImageRecord],
    names: list[str],
    config: TrainConfig,
    prediction_confidence: float,
) -> TestResult:
    """Metrics of the checkpoint on the test split (every prediction above
    the validation confidence), and its predictions above
    ``prediction_confidence`` as platform rectangles."""
    device = resolve_device(config.device)
    model = build_model_with_weights(architecture, len(names), checkpoint_path)
    model.to(device)
    metrics, predictions = evaluate_model(model, records, names, config, device)
    values, table = metrics_summary(metrics, prefix="test")
    rectangles = {
        path: boxes_to_rectangles(boxes[boxes[:, 5] >= prediction_confidence], names)
        for path, boxes in predictions.items()
    }
    return TestResult(
        metrics=metrics, values=values, table=table, predictions=rectangles
    )


def metrics_summary(metrics: DetectionMetrics, prefix: str):
    values = {
        f"{prefix}/precision": round(metrics.precision, 4),
        f"{prefix}/recall": round(metrics.recall, 4),
        f"{prefix}/mAP50": round(metrics.map50, 4),
        f"{prefix}/mAP50-95": round(metrics.map50_95, 4),
    }
    rows = list(metrics.per_class)
    data = [
        [
            round(v.precision, 3),
            round(v.recall, 3),
            round(v.ap50, 3),
            round(v.ap50_95, 3),
        ]
        for v in metrics.per_class.values()
    ]
    table = (
        {"data": data, "rows": rows, "columns": ["P", "R", "mAP50", "mAP50-95"]}
        if data
        else None
    )
    return values, table


def ground_truth_of(
    records: list[ImageRecord],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {r.path: (r.boxes, r.classes) for r in records}
