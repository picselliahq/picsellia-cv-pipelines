"""Run the pipeline offline on a fixture made by ``offline/generate_fixture.py``.

This runner executes the pipeline's own code (``obb/`` and ``utils/``) on the
files the platform exports, without any Picsellia call:

1. reads the COCO export like the pipeline (``utils.training.load_splits``)
   and checks every box against the rectangle the platform stores
   (``rectangles/<split>.json`` of the fixture);
2. trains with the pipeline parameters (``obb.trainer``);
3. evaluates the best checkpoint on the test split (``utils.training.run_test``);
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
from obb.geometry import obb_to_corners
from obb.trainer import train
from offline.platform_export import Rectangle, origin_error, rectangle_to_corners
from utils.evaluation import build_evaluation_payloads
from utils.parameters import OBBAugmentationParameters, TrainingHyperParameters
from utils.training import (
    SPLITS,
    augmentation_config_from,
    build_model_with_weights,
    build_train_dataset,
    load_splits,
    run_test,
    train_config_from,
)

CORNER_TOLERANCE = 1e-2  # pixels: the export rounds corners to 3 decimals
PREVIEW_COUNT = 12


def check_against_platform_rectangles(fixture: str, records, names) -> int:
    """Compare the boxes read from the COCO export with the rectangles the
    platform stores. Returns the number of mismatching images."""
    mismatches = 0
    for split in SPLITS:
        with open(os.path.join(fixture, "rectangles", f"{split}.json")) as f:
            stored = {i["file_name"]: i["rectangles"] for i in json.load(f)["images"]}
        for record in records[split]:
            expected = _by_centre(
                (
                    names.index(r["label"]),
                    np.array(rectangle_to_corners(Rectangle(**r))),
                )
                for r in stored[os.path.basename(record.path)]
            )
            ours = _by_centre(
                zip(
                    record.classes.astype(int),
                    obb_to_corners(record.boxes),
                    strict=True,
                )
            )
            if len(ours) != len(expected) or not all(
                a[0] == b[0] and _same_rectangle(a[1], b[1])
                for a, b in zip(ours, expected, strict=True)
            ):
                mismatches += 1
                print(f"❌ [{split}] {record.path}")
    return mismatches


def _by_centre(rectangles) -> list[tuple[int, np.ndarray]]:
    return sorted(
        ((int(c), np.asarray(k, dtype=float)) for c, k in rectangles),
        key=lambda item: (item[0], *np.round(item[1].mean(axis=0), 1)),
    )


def _same_rectangle(a: np.ndarray, b: np.ndarray) -> bool:
    """Same 4 corners, whichever corner each list starts from: once its angle
    is brought into the model's [-90, 90), a rectangle may start from the
    opposite corner."""
    return any(
        np.allclose(np.roll(a, shift, axis=0), b, atol=CORNER_TOLERANCE)
        for shift in range(4)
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


def draw_previews(
    records, payloads: list[dict], min_score: float, out_dir: str
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    predictions = {p["asset_id"]: p["rectangles"] for p in payloads}
    for record in records[:PREVIEW_COUNT]:
        image = cv2.imread(record.path)
        for corners in obb_to_corners(record.boxes):
            _draw_polygon(image, corners, (0, 255, 0))
        stem = os.path.splitext(os.path.basename(record.path))[0]
        for r in predictions.get(stem, []):
            if r["score"] >= min_score:
                rectangle = Rectangle(r["x"], r["y"], r["w"], r["h"], r["rotation"], "")
                _draw_polygon(image, rectangle_to_corners(rectangle), (0, 0, 255))
        cv2.imwrite(os.path.join(out_dir, os.path.basename(record.path)), image)


def _draw_polygon(image: np.ndarray, corners, color: tuple[int, int, int]) -> None:
    points = np.round(np.asarray(corners)).astype(np.int32)
    cv2.polylines(image, [points], isClosed=True, color=color, thickness=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--config", default="offline/run_config.toml")
    parser.add_argument(
        "--weights", help="YOLOX checkpoint (e.g. yolox_s.pth); from scratch if omitted"
    )
    parser.add_argument("--out", help="defaults to <fixture>/run_yolox")
    args = parser.parse_args()
    fixture = os.path.abspath(args.fixture)
    out = os.path.abspath(args.out or os.path.join(fixture, "run_yolox"))

    config = toml.load(args.config)
    hp = TrainingHyperParameters(log_data=config.get("hyperparameters", {}))
    aug = OBBAugmentationParameters(log_data=config.get("augmentations_parameters", {}))

    # 1. COCO export -> model boxes, checked against the stored rectangles
    with open(
        os.path.join(fixture, "annotations", "train", "coco_annotations.json")
    ) as f:
        names = [
            c["name"] for c in sorted(json.load(f)["categories"], key=lambda c: c["id"])
        ]
    records = load_splits(
        {
            split: (
                os.path.join(fixture, "annotations", split, "coco_annotations.json"),
                os.path.join(fixture, "images", split),
            )
            for split in SPLITS
        },
        names,
    )
    mismatches = check_against_platform_rectangles(fixture, records, names)
    if mismatches:
        raise SystemExit(f"❌ {mismatches} images differ from the platform rectangles")
    print("✅ Boxes read from the COCO export match the platform rectangles")

    # 2. training
    train_config = train_config_from(hp)
    result = train(
        model=build_model_with_weights(hp.architecture, len(names), args.weights),
        val_records=records["val"],
        names=names,
        train_dataset=build_train_dataset(
            records["train"], train_config, augmentation_config_from(aug)
        ),
        config=train_config,
        output_dir=os.path.join(out, "checkpoints"),
        checkpoint_meta={"architecture": hp.architecture, "names": names},
    )

    # 3. test split
    test = run_test(
        checkpoint_path=result.best_checkpoint,
        architecture=hp.architecture,
        records=records["test"],
        names=names,
        config=train_config,
        prediction_confidence=hp.prediction_confidence,
    )
    with open(os.path.join(out, "test_metrics.json"), "w") as f:
        json.dump(
            {"values": test.values, "table": test.table, "history": result.history},
            f,
            indent=2,
        )
    print("📊 Test metrics:", test.values)

    # 4. evaluation payloads (asset ids = file stems, label ids = label names)
    payloads = build_evaluation_payloads(
        predictions=test.predictions,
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
        records["test"],
        payloads,
        hp.prediction_confidence,
        os.path.join(out, "previews"),
    )
    print(f"🖼️ Previews (green = ground truth, red = predictions) in {out}/previews")


if __name__ == "__main__":
    main()
