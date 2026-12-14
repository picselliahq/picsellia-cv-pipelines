from __future__ import annotations

import os

from obb.trainer import train as train_obb
from picsellia.types.enums import LogType
from picsellia_cv_engine import Pipeline, step
from picsellia_cv_engine.core import CocoDataset, DatasetCollection, Model
from utils.evaluation import upload_rotated_evaluations
from utils.export import export_to_onnx
from utils.training import (
    SPLITS,
    augmentation_config_from,
    build_model_with_weights,
    build_train_dataset,
    load_splits,
    run_test,
    train_config_from,
)


def _split(datasets: DatasetCollection[CocoDataset], name: str) -> CocoDataset | None:
    try:
        return datasets[name]
    except KeyError:
        return None


def _weights_path(picsellia_model: Model, transfer_learning: bool) -> str | None:
    if transfer_learning:
        path = picsellia_model.trained_weights_path
        if path and os.path.isfile(path):
            return path
        print(
            "Transfer learning: no best_ckpt.pth on the model, using pretrained-weights"
        )
    path = picsellia_model.pretrained_weights_path
    return path if path and os.path.isfile(path) else None


def _checkpoint_dir(picsellia_model: Model) -> str:
    return os.path.join(picsellia_model.results_dir, picsellia_model.name)


@step()
def train(
    picsellia_model: Model, picsellia_datasets: DatasetCollection[CocoDataset]
) -> None:
    """Train YOLOX-OBB on the rotated rectangles of the COCO export and save
    the checkpoints and the ONNX model to the experiment."""
    ctx = Pipeline.get_active_context()
    hp = ctx.hyperparameters

    names = list(picsellia_datasets["train"].labelmap.keys())
    ctx.experiment.log(
        "labelmap", {str(i): n for i, n in enumerate(names)}, "labelmap", replace=True
    )
    coco_by_split = {
        split: (ds.coco_file_path, ds.images_dir)
        for split in SPLITS
        if (ds := _split(picsellia_datasets, split)) is not None
    }
    records = load_splits(coco_by_split, names)

    model = build_model_with_weights(
        hp.architecture,
        len(names),
        _weights_path(picsellia_model, hp.transfer_learning),
    )
    config = train_config_from(hp)
    result = train_obb(
        model=model,
        val_records=records.get("val", []),
        names=names,
        train_dataset=build_train_dataset(
            records["train"],
            config,
            augmentation_config_from(ctx.augmentation_parameters),
        ),
        config=config,
        output_dir=_checkpoint_dir(picsellia_model),
        log=lambda name, value: ctx.experiment.log(name, float(value), LogType.LINE),
        checkpoint_meta={"architecture": hp.architecture, "names": names},
    )

    picsellia_model.save_artifact_to_experiment(
        artifact_name="best_ckpt.pth", artifact_path=result.best_checkpoint
    )
    picsellia_model.save_artifact_to_experiment(
        artifact_name="last-epoch-ckpt", artifact_path=result.last_checkpoint
    )
    onnx_path = os.path.join(_checkpoint_dir(picsellia_model), "best.onnx")
    best = build_model_with_weights(hp.architecture, len(names), result.best_checkpoint)
    export_to_onnx(
        best,
        onnx_path,
        hp.image_size,
        enable_dynamic_axis=ctx.export_parameters.enable_dynamic_axis,
    )
    picsellia_model.save_artifact_to_experiment(
        artifact_name="model-latest", artifact_path=onnx_path
    )
    ctx.experiment.log_parameters(hp.to_dict())


@step()
def evaluate(
    picsellia_model: Model, picsellia_datasets: DatasetCollection[CocoDataset]
) -> None:
    """Rotated-IoU metrics on the test split, and the test predictions
    uploaded as rotated rectangles."""
    ctx = Pipeline.get_active_context()
    hp = ctx.hyperparameters
    test = _split(picsellia_datasets, "test") or _split(picsellia_datasets, "val")
    if test is None:
        print("No test nor val split: nothing to evaluate.")
        return

    names = list(picsellia_datasets["train"].labelmap.keys())
    records = load_splits(
        {
            "train": (
                picsellia_datasets["train"].coco_file_path,
                picsellia_datasets["train"].images_dir,
            ),
            "test": (test.coco_file_path, test.images_dir),
        },
        names,
    )["test"]
    result = run_test(
        checkpoint_path=os.path.join(_checkpoint_dir(picsellia_model), "best_ckpt.pth"),
        architecture=hp.architecture,
        records=records,
        names=names,
        config=train_config_from(hp),
        prediction_confidence=hp.prediction_confidence,
    )
    for name, value in result.values.items():
        print(f"{name}: {value}")
        ctx.experiment.log(name, value, LogType.VALUE)
    if result.table:
        ctx.experiment.log("test/metrics", result.table, LogType.TABLE)

    uploaded = upload_rotated_evaluations(ctx.experiment, test, result.predictions)
    n_rect = sum(len(r) for r in result.predictions.values())
    print(
        f"✅ {n_rect} rotated rectangles uploaded as evaluations of {uploaded} assets"
    )
