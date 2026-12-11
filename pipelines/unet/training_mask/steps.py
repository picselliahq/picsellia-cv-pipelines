from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from picsellia.types.enums import InferenceType, LogType
from picsellia_cv_engine import Pipeline, step
from picsellia_cv_engine.core import CocoDataset, DatasetCollection, Model
from PIL import Image
from pycocotools.coco import COCO
from utils.data import (
    build_datasets,
    build_label_maps,
    cat_to_class_map,
    class_map_from_coco,
    make_loaders,
    seed_everything,
)
from utils.evaluation import (
    class_masks_to_evaluations,
    draw_overlay,
    predict_class_map,
    push_mask_evaluations,
)
from utils.log import fmt_duration, get_logger
from utils.model import (
    build_model,
    checkpoint_dict,
    export_to_torchscript,
    init_model,
    validate_torchscript,
)
from utils.training import (
    BestCheckpoint,
    PicselliaLogger,
    SegmentationLoss,
    build_lr_scheduler,
    log_device,
    metrics_from_confusion,
    train_one_epoch,
    update_confusion,
    validate,
    validate_dataset_types,
    validate_hyperparameters,
)

log = get_logger()


def _table(metrics: dict[str, Any]) -> dict[str, Any]:
    """Per-class table (one row per class plus ``all``) for ``LogType.TABLE``."""
    rows = {
        name: {
            "IoU": round(v["iou"], 4),
            "Dice": round(v["dice"], 4),
            "GT pixels": v["gt_pixels"],
            "Predicted pixels": v["pred_pixels"],
        }
        for name, v in metrics["per_class"].items()
    }
    rows["all (foreground)"] = {
        "IoU": round(metrics["mIoU"], 4),
        "Dice": round(metrics["mDice"], 4),
        "GT pixels": "",
        "Predicted pixels": "",
    }
    return rows


@step()
def train(
    picsellia_model: Model, picsellia_datasets: DatasetCollection[CocoDataset]
) -> None:
    """Train a UNet on MASK datasets and upload the weights."""
    ctx = Pipeline.get_active_context()
    hp = ctx.hyperparameters
    validate_hyperparameters(hp, ctx.export_parameters.export_format)
    validate_dataset_types(picsellia_datasets)
    seed_everything(hp.seed)

    id2label, label2id = build_label_maps(picsellia_datasets["train"])
    num_classes = len(id2label) + 1
    class_names = ["background", *id2label.values()]
    log.info(
        "UNet training | encoder=%s image_size=%d epochs=%d batch_size=%d lr=%g | classes (%d + background): %s",
        hp.encoder,
        hp.image_size,
        hp.epochs,
        hp.batch_size,
        hp.learning_rate,
        len(id2label),
        list(id2label.values()),
    )

    model = init_model(picsellia_model, ctx.experiment, hp, num_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_device(device)
    model.to(device)

    train_ds, val_ds = build_datasets(picsellia_datasets, label2id, hp)
    if len(train_ds) == 0:
        raise ValueError("The training split has no usable image (check the dataset).")
    for split, ds in (("train", train_ds), ("val", val_ds)):
        ctx.experiment.log(f"dataset/{split}_images", len(ds), LogType.VALUE)
        ctx.experiment.log(f"dataset/{split}_masks", ds.num_instances, LogType.VALUE)
    train_loader, val_loader = make_loaders(hp, train_ds, val_ds)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp.learning_rate, weight_decay=hp.weight_decay
    )
    scheduler = build_lr_scheduler(optimizer, hp)
    criterion = SegmentationLoss(hp.dice_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=hp.amp and device.type == "cuda")

    logger = PicselliaLogger(ctx.experiment)
    ctx.experiment.log_parameters(hp.to_dict())
    best = BestCheckpoint(patience=hp.patience)

    start = time.perf_counter()
    for epoch in range(hp.epochs):
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, criterion, device, epoch, hp, scaler
        )
        val = (
            validate(model, val_loader, criterion, device, class_names)
            if len(val_ds) > 0
            else None
        )
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        logger.log_metrics(train_metrics, "train")
        logger.log_metrics(
            {"lr": lr, "epoch_time_s": time.perf_counter() - epoch_start}, "train"
        )
        if val is not None:
            logger.log_metrics(
                {
                    k: val[k]
                    for k in (
                        "loss",
                        "mIoU",
                        "mDice",
                        "pixel_accuracy",
                        "IoU_background",
                    )
                },
                "val",
            )
            # With no foreground in val, fall back on the inverse of the loss.
            best.update(epoch, val["mIoU"] - 1e-6 * val["loss"], model)
        log.info(
            "epoch %d/%d done in %s | train loss %.4f%s | lr %.2e%s",
            epoch + 1,
            hp.epochs,
            fmt_duration(time.perf_counter() - epoch_start),
            train_metrics["loss"],
            f" | val loss {val['loss']:.4f} mIoU {val['mIoU']:.4f}" if val else "",
            lr,
            " | best so far" if best.epoch == epoch else "",
        )
        if best.should_stop:
            log.info("Early stopping: no improvement for %d epochs", hp.patience)
            break

    ctx.experiment.log("train/total_time_s", time.perf_counter() - start, LogType.VALUE)
    if best.epoch >= 0:
        ctx.experiment.log("train/best_epoch", best.epoch + 1, LogType.VALUE)
        ctx.experiment.log("train/best_mIoU", round(best.score, 4), LogType.VALUE)
        if hp.keep_best and best.restore(model):
            log.info("Best epoch: %d (the weights saved)", best.epoch + 1)

    _save_and_upload(
        picsellia_model, ctx.experiment, model, id2label, hp, val_ds, train_ds, device
    )
    log.info("Training step completed")


def _save_and_upload(
    picsellia_model: Model,
    experiment: Any,
    model: torch.nn.Module,
    id2label: dict[int, str],
    hp: Any,
    val_ds: Any,
    train_ds: Any,
    device: torch.device,
) -> None:
    """Checkpoint and metadata first, then the fragile TorchScript export."""
    final_dir = os.path.join(picsellia_model.results_dir, picsellia_model.name, "final")
    Path(final_dir).mkdir(parents=True, exist_ok=True)

    model_path = os.path.join(final_dir, "model.pth")
    torch.save(checkpoint_dict(model, id2label, hp.image_size, hp.encoder), model_path)
    picsellia_model.save_artifact_to_experiment(
        experiment=experiment,
        artifact_name="checkpoint-latest",
        artifact_path=model_path,
    )

    metadata = {
        "framework": "pytorch",
        "model_type": "unet",
        "task": "semantic segmentation, multiclass (MASK)",
        "encoder": hp.encoder,
        "labels": [id2label[i] for i in sorted(id2label)],
        "id2label": {str(i): id2label[i] for i in sorted(id2label)},
        "label_offset": 1,
        "num_classes_with_background": len(id2label) + 1,
        "image_size": hp.image_size,
        "input": (
            "RGB float32 tensor [B, 3, H, W] with values in [0, 1], any H and W: "
            "resizing to image_size and normalization are done inside the model"
        ),
        "torchscript_output": (
            "int64 class map [B, H, W] at the input size: 0 is the background, "
            "k + 1 is the label at index k of `labels`"
        ),
        "versions": {"torch": torch.__version__},
    }
    metadata_path = os.path.join(final_dir, "model_metadata.json")
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    experiment.store("model-metadata", metadata_path)

    torchscript_path = os.path.join(final_dir, "model.torchscript")
    export_to_torchscript(model, torchscript_path, device)
    picsellia_model.save_artifact_to_experiment(
        experiment=experiment,
        artifact_name="model-latest",
        artifact_path=torchscript_path,
    )

    source = val_ds if len(val_ds) > 0 else train_ds
    image_path = os.path.join(
        source.images_dir, source.coco.imgs[source.img_ids[0]]["file_name"]
    )
    sample = (
        torch.from_numpy(np.asarray(Image.open(image_path).convert("RGB")).copy())
        .permute(2, 0, 1)
        .float()
        / 255
    )
    report = validate_torchscript(torchscript_path, model, sample, device)
    log.info("TorchScript check: %s", report)
    experiment.log(
        "export/torchscript_matches_eager",
        1.0 if report["status"] == "ok" else 0.0,
        LogType.VALUE,
    )


@step()
def evaluate(
    picsellia_model: Model, picsellia_datasets: DatasetCollection[CocoDataset]
) -> None:
    """Evaluate on the test split at full resolution and report to Picsellia."""
    ctx = Pipeline.get_active_context()
    hp = ctx.hyperparameters
    experiment = ctx.experiment

    checkpoint_path = os.path.join(
        picsellia_model.results_dir, picsellia_model.name, "final", "model.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    id2label = checkpoint["id2label"]
    class_names = ["background", *id2label.values()]
    model = build_model(
        checkpoint["encoder"],
        checkpoint["num_classes"],
        checkpoint["image_size"],
        False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    ds = picsellia_datasets["test"]
    gt = COCO(ds.coco_file_path)
    label2id = {name: i for i, name in id2label.items()}
    cat_to_class = cat_to_class_map(gt, label2id)
    name_to_img_id = {im["file_name"]: i for i, im in gt.imgs.items()}

    confusion = np.zeros((len(class_names),) * 2, dtype=np.int64)
    per_asset: dict[Any, list] = {}
    overlay_paths: list[str] = []
    output_dir = os.path.join(ctx.working_dir, "evaluation", "overlays")
    os.makedirs(output_dir, exist_ok=True)

    assets = [a for a in ds.assets if a.id_with_extension in name_to_img_id]
    log.info("Test set: %d images", len(assets))
    forward_s, start = 0.0, time.perf_counter()
    for n, asset in enumerate(assets, start=1):
        path = os.path.join(ds.images_dir, asset.id_with_extension)
        image = Image.open(path).convert("RGB")
        t0 = time.perf_counter()
        class_map, probs = predict_class_map(model, image, device)
        forward_s += time.perf_counter() - t0
        target = class_map_from_coco(
            gt, name_to_img_id[asset.id_with_extension], cat_to_class
        )
        update_confusion(
            confusion, torch.from_numpy(class_map), torch.from_numpy(target)
        )
        per_asset[asset] = class_masks_to_evaluations(
            class_map, probs, id2label, hp.min_mask_pixels
        )
        if len(overlay_paths) < hp.overlay_images:
            overlay_path = os.path.join(output_dir, f"{n:04d}.jpg")
            draw_overlay(image, class_map).save(overlay_path, quality=90)
            overlay_paths.append(overlay_path)

    metrics = metrics_from_confusion(confusion, class_names)
    for name in ("mIoU", "mDice", "pixel_accuracy", "IoU_background"):
        experiment.log(f"test/{name}", round(metrics[name], 4), LogType.VALUE)
    experiment.log("test/metrics", _table(metrics), LogType.TABLE)
    if assets:
        experiment.log(
            "test/inference_time_ms",
            round(1000 * forward_s / len(assets), 2),
            LogType.VALUE,
        )
        experiment.log(
            "test/time_per_image_ms",
            round(1000 * (time.perf_counter() - start) / len(assets), 2),
            LogType.VALUE,
        )
    log.info(
        "Test metrics: mIoU %.4f | mDice %.4f | pixel accuracy %.4f",
        metrics["mIoU"],
        metrics["mDice"],
        metrics["pixel_accuracy"],
    )

    pushed = push_mask_evaluations(experiment, ds, per_asset, InferenceType.MASK)
    log.info("%d evaluations added to the experiment", pushed)
    for n, overlay_path in enumerate(overlay_paths, start=1):
        experiment.log(f"test/prediction_{n:02d}", overlay_path, LogType.IMAGE)

    metrics_path = os.path.join(ctx.working_dir, "evaluation", "mask_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    experiment.store("mask-metrics", metrics_path)
    log.info("Evaluation step completed")
