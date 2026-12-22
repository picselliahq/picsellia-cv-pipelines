"""Test-split evaluation of a YOLO-OBB model, uploaded as rotated rectangles.

Picsellia rectangles and Ultralytics ``xywhr`` boxes use the same convention:
screen coordinates (y axis down) and an angle that turns the box clockwise on
screen around its centre, i.e. the box's local x axis points to
``(cos r, sin r)``. Only the units and the reference point differ:

- Ultralytics: centre ``(cx, cy)``, ``w``, ``h``, ``r`` in radians;
- Picsellia: top-left ``(x, y)`` of the *unrotated* box, ``w``, ``h``,
  ``rotation`` in degrees, normalized to ``[0, 180)`` and rounded to 3 decimals.

The Python SDK does not send ``rotation`` yet (``Experiment.add_evaluation``
only takes ``x, y, w, h``), so evaluations are posted to the same endpoint the
SDK uses, with the extra field.
"""

import math
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import orjson
from picsellia import Experiment, Label
from picsellia.types.enums import AddEvaluationType
from picsellia_cv_engine.core import CocoDataset
from ultralytics import YOLO

ROTATION_MODULO = 180.0
ROTATION_PRECISION = 3
UPLOAD_BATCH_SIZE = 50


@dataclass
class RotatedRectangle:
    x: int
    y: int
    w: int
    h: int
    rotation: float
    label_name: str
    score: float


def xywhr_to_rectangle(
    cx: float, cy: float, w: float, h: float, r: float
) -> tuple[int, int, int, int, float]:
    """Ultralytics ``xywhr`` (pixels, radians) -> Picsellia ``x, y, w, h,
    rotation`` (integer pixels, degrees in ``[0, 180)``)."""
    rotation = normalize_rotation(math.degrees(r))
    x = round(cx - w / 2)
    y = round(cy - h / 2)
    width = round(w)
    height = round(h)
    if not rotation:
        # Only a rotated rectangle may have a negative origin: crop an
        # unrotated box that sticks out of the top or left edge.
        if x < 0:
            width, x = width + x, 0
        if y < 0:
            height, y = height + y, 0
    return x, y, max(width, 0), max(height, 0), rotation


def normalize_rotation(rotation: float) -> float:
    """Same normalization as the platform (``core.schemas.geometry``)."""
    return round(rotation % ROTATION_MODULO, ROTATION_PRECISION) % ROTATION_MODULO


def predict_rotated_rectangles(
    yolo_model: YOLO,
    image_paths: list[str],
    batch_size: int,
    image_size: int,
    device: str,
) -> dict[str, list[RotatedRectangle]]:
    """Run the OBB model and return the rotated rectangles found per image."""
    predictions: dict[str, list[RotatedRectangle]] = {}
    for start in range(0, len(image_paths), batch_size):
        batch = image_paths[start : start + batch_size]
        results = yolo_model.predict(
            batch, imgsz=image_size, device=device, verbose=False
        )
        for image_path, result in zip(batch, results, strict=True):
            predictions[image_path] = _result_to_rectangles(result)
    return predictions


def _result_to_rectangles(result) -> list[RotatedRectangle]:
    obb = result.obb
    if obb is None or len(obb) == 0:
        return []
    rectangles = []
    for (cx, cy, w, h, r), cls, conf in zip(
        obb.xywhr.cpu().numpy().tolist(),
        obb.cls.cpu().numpy().tolist(),
        obb.conf.cpu().numpy().tolist(),
        strict=True,
    ):
        x, y, width, height, rotation = xywhr_to_rectangle(cx, cy, w, h, r)
        if width == 0 or height == 0:
            continue
        rectangles.append(
            RotatedRectangle(
                x=x,
                y=y,
                w=width,
                h=height,
                rotation=rotation,
                label_name=result.names[int(cls)],
                score=float(conf),
            )
        )
    return rectangles


@dataclass
class TestSplitResult:
    values: dict[str, float]
    table: dict[str, Any] | None
    predictions: dict[str, list[RotatedRectangle]] = field(default_factory=dict)


def run_test_split(
    yolo_model: YOLO,
    data_yaml_path: str,
    images_dir: str,
    hyperparameters,
    project_dir: str,
) -> TestSplitResult:
    """Evaluate the trained model on the test split and predict its images.

    Metrics come from Ultralytics' OBB validator (rotated IoU): the platform's
    evaluation metrics match boxes on their axis-aligned geometry, which would
    misjudge rotated predictions. Shared by the pipeline and ``offline/``."""
    metrics = yolo_model.val(
        data=data_yaml_path,
        split="test",
        imgsz=hyperparameters.image_size,
        batch=hyperparameters.batch_size,
        device=hyperparameters.device,
        project=project_dir,
        name="test",
        exist_ok=True,
        plots=False,
    )
    values, table = test_metrics_summary(metrics)

    image_paths = sorted(
        os.path.join(images_dir, name) for name in os.listdir(images_dir)
    )
    predictions = predict_rotated_rectangles(
        yolo_model=yolo_model,
        image_paths=image_paths,
        batch_size=max(hyperparameters.batch_size, 1),
        image_size=hyperparameters.image_size,
        device=hyperparameters.device,
    )
    return TestSplitResult(values=values, table=table, predictions=predictions)


def test_metrics_summary(metrics) -> tuple[dict[str, float], dict[str, Any] | None]:
    """Scalar test metrics and the per-class table, ready to be logged."""
    box = metrics.box
    values = {
        "test/precision(B)": round(float(box.mp), 4),
        "test/recall(B)": round(float(box.mr), 4),
        "test/mAP50(B)": round(float(box.map50), 4),
        "test/mAP50-95(B)": round(float(box.map), 4),
    }
    rows, data = [], []
    for i, class_index in enumerate(box.ap_class_index):
        rows.append(metrics.names[int(class_index)])
        data.append([round(float(v), 3) for v in box.class_result(i)])
    table = (
        {"data": data, "rows": rows, "columns": ["P", "R", "mAP50", "mAP50-95"]}
        if data
        else None
    )
    return values, table


def build_evaluation_payloads(
    predictions: dict[str, list[RotatedRectangle]],
    asset_id_for: Callable[[str], str | None],
    label_id_for: Callable[[str], str],
) -> list[dict[str, Any]]:
    """Bodies of ``POST /api/experiment/<id>/evaluations`` (``evaluations``
    entries), one per image whose asset is known."""
    payloads = []
    for image_path, rectangles in predictions.items():
        stem = os.path.splitext(os.path.basename(image_path))[0]
        asset_id = asset_id_for(stem)
        if asset_id is None:
            print(f"⚠️ No asset {stem} in the test dataset, skipped.")
            continue
        payloads.append(
            {
                "asset_id": asset_id,
                "rectangles": [
                    {
                        "x": rectangle.x,
                        "y": rectangle.y,
                        "w": rectangle.w,
                        "h": rectangle.h,
                        "rotation": rectangle.rotation,
                        "label_id": label_id_for(rectangle.label_name),
                        "score": rectangle.score,
                    }
                    for rectangle in rectangles
                ],
            }
        )
    return payloads


def upload_rotated_evaluations(
    experiment: Experiment,
    dataset: CocoDataset,
    predictions: dict[str, list[RotatedRectangle]],
) -> int:
    """Post the predictions as evaluations of the experiment, replacing any
    previous evaluation of the same assets. Returns the number of assets."""
    asset_ids = {str(asset.id) for asset in dataset.assets}
    labels: dict[str, Label] = dict(dataset.labelmap)

    def label_id_for(name: str) -> str:
        if name not in labels:
            labels[name] = dataset.dataset_version.get_or_create_label(name)
        return str(labels[name].id)

    payloads = build_evaluation_payloads(
        predictions=predictions,
        asset_id_for=lambda stem: stem if stem in asset_ids else None,
        label_id_for=label_id_for,
    )
    for start in range(0, len(payloads), UPLOAD_BATCH_SIZE):
        experiment.connection.post(
            f"/api/experiment/{experiment.id}/evaluations",
            data=orjson.dumps(
                {
                    "import_type": AddEvaluationType.REPLACE.value,
                    "evaluations": payloads[start : start + UPLOAD_BATCH_SIZE],
                }
            ),
        )
    return len(payloads)
