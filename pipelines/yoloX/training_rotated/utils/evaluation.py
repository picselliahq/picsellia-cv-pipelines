"""Predictions uploaded to the experiment as rotated rectangles.

The Python SDK does not send ``rotation`` yet (``Experiment.add_evaluation``
only takes ``x, y, w, h``), so evaluations are posted to the endpoint the SDK
uses, with the extra field (accepted by the platform since hinokuni v3.106).
"""

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import orjson
from obb.geometry import obb_to_rectangle
from picsellia import Experiment, Label
from picsellia.types.enums import AddEvaluationType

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


def boxes_to_rectangles(boxes: np.ndarray, names: list[str]) -> list[RotatedRectangle]:
    """``(k, 7)`` model boxes ``cx, cy, w, h, angle, score, class`` -> platform
    rectangles; boxes that round to an empty rectangle are dropped."""
    rectangles = []
    for cx, cy, w, h, angle, score, cls in boxes.tolist():
        x, y, width, height, rotation = obb_to_rectangle(cx, cy, w, h, angle)
        if width == 0 or height == 0:
            continue
        rectangles.append(
            RotatedRectangle(
                x=x,
                y=y,
                w=width,
                h=height,
                rotation=rotation,
                label_name=names[int(cls)],
                score=round(float(score), 4),
            )
        )
    return rectangles


def build_evaluation_payloads(
    predictions: dict[str, list[RotatedRectangle]],
    asset_id_for: Callable[[str], str | None],
    label_id_for: Callable[[str], str],
) -> list[dict[str, Any]]:
    """``evaluations`` entries of ``POST /api/experiment/<id>/evaluations``,
    one per image whose asset is known (the file stem is the asset id)."""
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
                        "x": r.x,
                        "y": r.y,
                        "w": r.w,
                        "h": r.h,
                        "rotation": r.rotation,
                        "label_id": label_id_for(r.label_name),
                        "score": r.score,
                    }
                    for r in rectangles
                ],
            }
        )
    return payloads


def upload_rotated_evaluations(
    experiment: Experiment,
    dataset,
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
