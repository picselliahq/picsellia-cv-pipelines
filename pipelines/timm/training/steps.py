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
from picsellia_cv_engine.core.models import (
    PicselliaClassificationPrediction,
    PicselliaConfidence,
    PicselliaLabel,
)
from picsellia_cv_engine.core.services.model.utils import evaluate_model_impl
from PIL import Image
from torch.utils.data import DataLoader
from utils.data import (
    ClassificationDataset,
    build_datasets,
    build_label_maps,
    class_counts,
    make_loaders,
    samples_from_coco,
    seed_everything,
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
    build_lr_scheduler,
    log_device,
    metrics_from_confusion,
    resolve_backbone,
    top_k_correct,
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
            "Precision": round(v["precision"], 4),
            "Recall": round(v["recall"], 4),
            "F1": round(v["f1"], 4),
            "Images": v["support"],
        }
        for name, v in metrics["per_class"].items()
    }
    rows["all"] = {
        "Precision": round(metrics["precision"], 4),
        "Recall": round(metrics["recall"], 4),
        "F1": round(metrics["f1"], 4),
        "Images": sum(v["support"] for v in metrics["per_class"].values()),
    }
    return rows


@step()
def train(
    picsellia_model: Model, picsellia_datasets: DatasetCollection[CocoDataset]
) -> None:
    """Train a timm classifier on CLASSIFICATION datasets and upload the weights."""
    ctx = Pipeline.get_active_context()
    hp = ctx.hyperparameters
    version = getattr(picsellia_model, "model_version", None)
    hp.backbone = resolve_backbone(hp, getattr(version, "name", None))
    validate_hyperparameters(hp, ctx.export_parameters.export_format)
    validate_dataset_types(picsellia_datasets)
    seed_everything(hp.seed)

    id2label, label2id = build_label_maps(picsellia_datasets["train"])
    class_names = list(id2label.values())
    log.info(
        "timm training | backbone=%s image_size=%d epochs=%d batch_size=%d lr=%g | %d classes: %s",
        hp.backbone,
        hp.image_size,
        hp.epochs,
        hp.batch_size,
        hp.learning_rate,
        len(class_names),
        class_names,
    )

    model = init_model(picsellia_model, ctx.experiment, hp, len(class_names))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_device(device)
    model.to(device)

    train_ds, val_ds = build_datasets(picsellia_datasets, label2id, hp)
    if len(train_ds) == 0:
        raise ValueError("The training split has no usable image (check the dataset).")
    for split, ds in (("train", train_ds), ("val", val_ds)):
        ctx.experiment.log(f"dataset/{split}_images", len(ds), LogType.VALUE)
    log.info("Images per class (train): %s", class_counts(train_ds.samples, id2label))
    train_loader, val_loader = make_loaders(hp, train_ds, val_ds)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hp.learning_rate, weight_decay=hp.weight_decay
    )
    scheduler = build_lr_scheduler(optimizer, hp)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=hp.label_smoothing)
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
                        "accuracy",
                        "top5_accuracy",
                        "precision",
                        "recall",
                        "f1",
                    )
                },
                "val",
            )
            # Best = highest accuracy, ties broken by the lowest loss.
            best.update(epoch, val["accuracy"] - 1e-6 * val["loss"], model)
        log.info(
            "epoch %d/%d done in %s | train loss %.4f acc %.3f%s | lr %.2e%s",
            epoch + 1,
            hp.epochs,
            fmt_duration(time.perf_counter() - epoch_start),
            train_metrics["loss"],
            train_metrics["accuracy"],
            f" | val loss {val['loss']:.4f} acc {val['accuracy']:.3f}" if val else "",
            lr,
            " | best so far" if best.epoch == epoch else "",
        )
        if best.should_stop:
            log.info("Early stopping: no improvement for %d epochs", hp.patience)
            break

    ctx.experiment.log("train/total_time_s", time.perf_counter() - start, LogType.VALUE)
    if best.epoch >= 0:
        ctx.experiment.log("train/best_epoch", best.epoch + 1, LogType.VALUE)
        ctx.experiment.log("train/best_accuracy", round(best.score, 4), LogType.VALUE)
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
    torch.save(checkpoint_dict(model, id2label, hp.image_size, hp.backbone), model_path)
    picsellia_model.save_artifact_to_experiment(
        artifact_name="checkpoint-latest", artifact_path=model_path
    )

    metadata = {
        "framework": "pytorch",
        "model_type": "timm",
        "task": "image classification (single-label)",
        "backbone": hp.backbone,
        "labels": [id2label[i] for i in sorted(id2label)],
        "id2label": {str(i): id2label[i] for i in sorted(id2label)},
        "num_classes": len(id2label),
        "image_size": hp.image_size,
        "input": (
            "RGB float32 tensor [B, 3, H, W] with values in [0, 1], any H and W: "
            "resizing to image_size and normalization are done inside the model"
        ),
        "torchscript_output": (
            "float32 class probabilities [B, num_classes] (softmax), column k is "
            "the label at index k of `labels`"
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
        artifact_name="model-latest", artifact_path=torchscript_path
    )

    source = val_ds if len(val_ds) > 0 else train_ds
    sample = (
        torch.from_numpy(
            np.asarray(Image.open(source.samples[0][0]).convert("RGB")).copy()
        )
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
    """Evaluate on the test split: metrics, Picsellia evaluations and confusion table."""
    ctx = Pipeline.get_active_context()
    hp = ctx.hyperparameters
    experiment = ctx.experiment

    checkpoint_path = os.path.join(
        picsellia_model.results_dir, picsellia_model.name, "final", "model.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    id2label = checkpoint["id2label"]
    class_names = [id2label[i] for i in sorted(id2label)]
    label2id = {name: i for i, name in id2label.items()}
    model = build_model(
        checkpoint["backbone"],
        checkpoint["num_classes"],
        checkpoint["image_size"],
        False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    ds = picsellia_datasets["test"]
    ground_truth = dict(samples_from_coco(ds.coco_data, ds.images_dir, label2id))
    assets = [
        a
        for a in ds.assets
        if os.path.isfile(os.path.join(ds.images_dir, a.id_with_extension))
    ]
    samples = [(os.path.join(ds.images_dir, a.id_with_extension), -1) for a in assets]
    samples = [(p, ground_truth.get(p, -1)) for p, _ in samples]
    log.info("Test set: %d images (%d with a label)", len(samples), len(ground_truth))

    loader = DataLoader(
        ClassificationDataset(samples, checkpoint["image_size"]),
        batch_size=hp.eval_batch_size,
        shuffle=False,
        num_workers=0,
    )
    confusion = np.zeros((len(class_names),) * 2, dtype=np.int64)
    predictions: list[PicselliaClassificationPrediction] = []
    labels_cache: dict[str, Any] = {}
    top5, labelled, forward_s, position = 0, 0, 0.0, 0
    start = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            t0 = time.perf_counter()
            probs = model(x.to(device)).softmax(-1).cpu()
            forward_s += time.perf_counter() - t0
            known = y >= 0
            if known.any():
                update_confusion(confusion, probs[known].argmax(-1), y[known])
                top5 += top_k_correct(probs[known], y[known], 5)
                labelled += int(known.sum())
            for row in probs:
                name = class_names[int(row.argmax())]
                if name not in labels_cache:
                    labels_cache[name] = ds.dataset_version.get_or_create_label(name)
                predictions.append(
                    PicselliaClassificationPrediction(
                        asset=assets[position],
                        label=PicselliaLabel(labels_cache[name]),
                        confidence=PicselliaConfidence(float(row.max())),
                    )
                )
                position += 1

    metrics = metrics_from_confusion(confusion, class_names)
    metrics["top5_accuracy"] = top5 / labelled if labelled else 0.0
    for name in ("accuracy", "top5_accuracy", "precision", "recall", "f1"):
        experiment.log(f"test/{name}", round(metrics[name], 4), LogType.VALUE)
    experiment.log("test/metrics", _table(metrics), LogType.TABLE)
    if samples:
        experiment.log(
            "test/inference_time_ms",
            round(1000 * forward_s / len(samples), 2),
            LogType.VALUE,
        )
        experiment.log(
            "test/time_per_image_ms",
            round(1000 * (time.perf_counter() - start) / len(samples), 2),
            LogType.VALUE,
        )
    log.info(
        "Test metrics: accuracy %.4f | top-5 %.4f | macro F1 %.4f",
        metrics["accuracy"],
        metrics["top5_accuracy"],
        metrics["f1"],
    )

    try:
        labelmap = experiment.get_log("labelmap").data
    except Exception:
        labelmap = {str(i): n for i, n in id2label.items()}
    evaluate_model_impl(
        context=ctx,
        picsellia_predictions=predictions,
        inference_type=InferenceType.CLASSIFICATION,
        assets=ds.assets,
        output_dir=os.path.join(ctx.working_dir, "evaluation"),
        training_labelmap=labelmap,
    )
    log.info("%d evaluations added to the experiment", len(predictions))

    metrics_path = os.path.join(
        ctx.working_dir, "evaluation", "classification_metrics.json"
    )
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    experiment.store("classification-metrics", metrics_path)
    log.info("Evaluation step completed")
