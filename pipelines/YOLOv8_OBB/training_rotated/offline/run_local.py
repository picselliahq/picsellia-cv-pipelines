"""Run the pipeline offline on a fixture made by ``offline/generate_fixture.py``.

The released platform and SDK do not handle oriented bounding boxes yet, so the
pipeline cannot download such a dataset nor upload rotated evaluations. This
runner executes the pipeline's own code (``utils/``) on the files the platform
will export, without any Picsellia call:

1. writes the YOLO-OBB labels from the COCO export (``utils.data``) and checks
   they match the platform's own ``YOLO_OBB`` export of the same annotations;
2. trains with the pipeline parameters (``utils.training``);
3. evaluates the test split and predicts it (``utils.evaluation``);
4. builds the evaluation payloads the pipeline would POST, checks them against
   the platform's rectangle rules, and writes them to ``evaluations.json``;
5. draws ground truth (green) and predictions (red) with the platform's
   rectangle geometry in ``previews/``.

Run from the pipeline folder::

    python -m offline.run_local --fixture /tmp/obb_fixture --config offline/run_config.toml
"""

import argparse
import json
import os

import cv2
import numpy as np
import toml  # type: ignore[import-untyped]  # no tomllib on Python 3.10
from offline.platform_export import Rectangle, origin_error, rectangle_to_corners
from picsellia_cv_engine.frameworks.ultralytics.parameters.augmentation_parameters import (
    UltralyticsAugmentationParameters,
)
from ultralytics import YOLO
from utils.data import annotation_to_corners, write_obb_dataset
from utils.evaluation import build_evaluation_payloads, run_test_split
from utils.parameters import TrainingHyperParameters
from utils.training import ultralytics_train_kwargs

SPLITS = ("train", "val", "test")
COORDINATE_TOLERANCE = 1e-5
PREVIEW_COUNT = 12
PREVIEW_MIN_SCORE = 0.25


def load_fixture(fixture: str) -> tuple[dict[str, dict], list[str]]:
    coco_by_split = {}
    for split in SPLITS:
        with open(
            os.path.join(fixture, "annotations", split, "coco_annotations.json")
        ) as f:
            coco_by_split[split] = json.load(f)
    categories = sorted(coco_by_split["train"]["categories"], key=lambda c: c["id"])
    return coco_by_split, [c["name"] for c in categories]


def compare_with_platform_yolo_obb(fixture: str) -> int:
    """Compare the labels written by the pipeline with the platform's
    ``YOLO_OBB`` export. Returns the number of mismatching files."""
    mismatches = 0
    for split in SPLITS:
        labels_dir = os.path.join(fixture, "labels", split)
        for file_name in sorted(os.listdir(labels_dir)):
            ours = _read_label_file(os.path.join(labels_dir, file_name))
            platform = _read_label_file(
                os.path.join(fixture, "yolo_obb", split, file_name)
            )
            if not _same_labels(ours, platform):
                mismatches += 1
                print(
                    f"❌ [{split}] {file_name}: pipeline {ours} != platform {platform}"
                )
    return mismatches


def _read_label_file(path: str) -> list[list[float]]:
    with open(path) as f:
        return [
            [float(v) for v in line.split()] for line in f.read().splitlines() if line
        ]


def _same_labels(ours: list[list[float]], platform: list[list[float]]) -> bool:
    if len(ours) != len(platform):
        return False
    return all(
        a[0] == b[0] and np.allclose(a[1:], b[1:], atol=COORDINATE_TOLERANCE)
        for a, b in zip(ours, platform, strict=True)
    )


def platform_rule_violations(payloads: list[dict]) -> list[str]:
    """What the platform's ``RectangleShapeIn`` would refuse."""
    violations = []
    for evaluation in payloads:
        for r in evaluation["rectangles"]:
            ints = all(isinstance(r[k], int) for k in ("x", "y", "w", "h"))
            if not ints or r["w"] < 0 or r["h"] < 0 or not 0 <= r["rotation"] < 180:
                violations.append(f"{evaluation['asset_id']}: {r}")
            elif error := origin_error(r["x"], r["y"], r["rotation"]):
                violations.append(f"{evaluation['asset_id']}: {r} ({error})")
    return violations


def draw_previews(fixture: str, coco: dict, payloads: list[dict], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    predictions = {p["asset_id"]: p["rectangles"] for p in payloads}
    annotations: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        annotations.setdefault(ann["image_id"], []).append(ann)

    for image_meta in coco["images"][:PREVIEW_COUNT]:
        image = cv2.imread(
            os.path.join(fixture, "images", "test", image_meta["file_name"])
        )
        for ann in annotations.get(image_meta["id"], []):
            _draw_polygon(image, annotation_to_corners(ann), (0, 255, 0))
        stem = os.path.splitext(image_meta["file_name"])[0]
        for r in predictions.get(stem, []):
            if r["score"] >= PREVIEW_MIN_SCORE:
                rectangle = Rectangle(
                    r["x"], r["y"], r["w"], r["h"], r["rotation"], r["label_id"]
                )
                _draw_polygon(image, rectangle_to_corners(rectangle), (0, 0, 255))
        cv2.imwrite(os.path.join(out_dir, image_meta["file_name"]), image)


def _draw_polygon(image: np.ndarray, corners, color: tuple[int, int, int]) -> None:
    if corners:
        points = np.round(np.array(corners)).astype(np.int32)
        cv2.polylines(image, [points], isClosed=True, color=color, thickness=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--config", default="offline/run_config.toml")
    parser.add_argument(
        "--weights",
        default="yolov8n-obb.yaml",
        help="pretrained OBB checkpoint (e.g. yolov8n-obb.pt); the default "
        "architecture yaml trains from scratch without downloading anything",
    )
    parser.add_argument("--out", help="defaults to <fixture>/run")
    args = parser.parse_args()
    fixture = os.path.abspath(args.fixture)
    out = os.path.abspath(args.out or os.path.join(fixture, "run"))

    config = toml.load(args.config)
    hyperparameters = TrainingHyperParameters(
        log_data=config.get("hyperparameters", {})
    )
    augmentations = UltralyticsAugmentationParameters(
        log_data=config.get("augmentations_parameters", {})
    )

    # 1. labels, checked against the platform's YOLO_OBB export
    coco_by_split, names = load_fixture(fixture)
    data_yaml_path = write_obb_dataset(coco_by_split, dataset_path=fixture, names=names)
    mismatches = compare_with_platform_yolo_obb(fixture)
    if mismatches:
        raise SystemExit(
            f"❌ {mismatches} label files differ from the platform YOLO_OBB export"
        )
    print("✅ Labels match the platform YOLO_OBB export")

    # 2. training
    yolo_model = YOLO(args.weights)
    yolo_model.train(
        data=data_yaml_path,
        project=out,
        name="train",
        **ultralytics_train_kwargs(hyperparameters, augmentations),
    )

    # 3. test split
    result = run_test_split(
        yolo_model=yolo_model,
        data_yaml_path=data_yaml_path,
        images_dir=os.path.join(fixture, "images", "test"),
        hyperparameters=hyperparameters,
        project_dir=out,
    )
    with open(os.path.join(out, "test_metrics.json"), "w") as f:
        json.dump({"values": result.values, "table": result.table}, f, indent=2)
    print("📊 Test metrics:", result.values)

    # 4. evaluation payloads (asset ids = file stems, label ids = label names)
    payloads = build_evaluation_payloads(
        predictions=result.predictions,
        asset_id_for=lambda stem: stem,
        label_id_for=lambda name: name,
    )
    with open(os.path.join(out, "evaluations.json"), "w") as f:
        json.dump({"import_type": "REPLACE", "evaluations": payloads}, f, indent=2)
    n_rectangles = sum(len(p["rectangles"]) for p in payloads)
    violations = platform_rule_violations(payloads)
    for violation in violations[:20]:
        print("❌", violation)
    if violations:
        raise SystemExit(f"❌ {len(violations)} predicted rectangles would be refused")
    print(
        f"✅ {n_rectangles} predicted rectangles on {len(payloads)} assets, all valid"
    )

    # 5. previews
    draw_previews(
        fixture, coco_by_split["test"], payloads, os.path.join(out, "previews")
    )
    print(f"🖼️ Previews (green = ground truth, red = predictions) in {out}/previews")


if __name__ == "__main__":
    main()
