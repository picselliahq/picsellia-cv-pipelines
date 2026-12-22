"""Picsellia COCO export (rotated rectangles) -> Ultralytics YOLO-OBB dataset.

Since the oriented bounding box support on the platform, an OBJECT_DETECTION
rectangle carries a ``rotation`` (degrees, clockwise on screen, around the box
centre). COCO has no rotation field, so the platform's COCO export describes
each rectangle as follows:

- rotated rectangle: ``segmentation`` holds its 4 corners in one ring
  ``[[x1, y1, x2, y2, x3, y3, x4, y4]]`` and ``bbox`` is the axis-aligned
  envelope of the rotated box;
- unrotated rectangle: ``bbox`` is ``[x, y, w, h]`` and ``segmentation`` is
  ``[]``, exactly as before rotation existed.

The YOLO-OBB label format is ``class x1 y1 x2 y2 x3 y3 x4 y4`` with the corners
normalized to [0, 1], the same lines the platform writes in its ``YOLO_OBB``
export (corners clamped to the image, since a rotated box may stick out).
"""

import json
import os
from dataclasses import dataclass
from typing import Any

import yaml
from picsellia_cv_engine.core import CocoDataset
from picsellia_cv_engine.core.data.dataset.dataset_collection import DatasetCollection

Corners = list[tuple[float, float]]


@dataclass
class SplitStats:
    rotated: int = 0
    axis_aligned: int = 0
    skipped: int = 0

    @property
    def written(self) -> int:
        return self.rotated + self.axis_aligned


def prepare_obb_dataset(picsellia_datasets: DatasetCollection[CocoDataset]) -> str:
    """Write ``labels/<split>/*.txt`` in YOLO-OBB format for every split and a
    ``data.yaml`` next to them. Returns the path of the yaml file."""
    dataset_path = picsellia_datasets.dataset_path
    if dataset_path is None:
        raise ValueError("DatasetCollection.dataset_path is not set.")
    return write_obb_dataset(
        coco_by_split={
            split_name: load_coco_data(dataset)
            for split_name, dataset in picsellia_datasets.datasets.items()
        },
        dataset_path=dataset_path,
        names=list(picsellia_datasets["train"].labelmap.keys()),
    )


def write_obb_dataset(
    coco_by_split: dict[str, dict[str, Any]],
    dataset_path: str,
    names: list[str],
) -> str:
    """Write the YOLO-OBB labels of every split under
    ``<dataset_path>/labels/<split>`` (images are expected under
    ``<dataset_path>/images/<split>``) and the ``data.yaml``. Shared by the
    pipeline and the offline runner in ``offline/``."""
    name_to_index = {name: idx for idx, name in enumerate(names)}

    total = SplitStats()
    for split_name, coco in coco_by_split.items():
        stats = write_obb_labels_for_split(
            coco=coco,
            labels_dir=os.path.join(dataset_path, "labels", split_name),
            name_to_index=name_to_index,
        )
        print(
            f"✅ [{split_name}] {stats.written} OBB labels written "
            f"({stats.rotated} rotated, {stats.axis_aligned} axis-aligned, "
            f"{stats.skipped} skipped)"
        )
        total.rotated += stats.rotated
        total.axis_aligned += stats.axis_aligned
        total.skipped += stats.skipped

    if total.written == 0:
        raise ValueError(
            "No rectangle could be converted to an oriented bounding box. This "
            "pipeline expects OBJECT_DETECTION dataset versions; use the "
            "YOLOv8_OBB/training pipeline for polygon datasets."
        )
    if total.rotated == 0:
        print(
            "⚠️ No rotated rectangle found: the model will only learn "
            "axis-aligned boxes. Activate rotation on the dataset version and "
            "annotate rotated boxes to benefit from OBB."
        )

    data_yaml_path = os.path.join(dataset_path, "data.yaml")
    with open(data_yaml_path, "w") as f:
        yaml.dump(
            {
                "path": dataset_path,
                "train": os.path.join("images", "train"),
                "val": os.path.join("images", "val"),
                "test": os.path.join("images", "test"),
                "nc": len(names),
                "names": names,
            },
            f,
            default_flow_style=False,
        )
    return data_yaml_path


def write_obb_labels_for_split(
    coco: dict[str, Any],
    labels_dir: str,
    name_to_index: dict[str, int],
) -> SplitStats:
    os.makedirs(labels_dir, exist_ok=True)
    cat_id_to_name = {c["id"]: c["name"] for c in coco.get("categories", [])}

    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    stats = SplitStats()
    for image_meta in coco.get("images", []):
        lines = []
        for ann in annotations_by_image.get(image_meta["id"], []):
            line = annotation_to_obb_line(
                ann=ann,
                class_index=name_to_index.get(
                    cat_id_to_name.get(ann["category_id"], "")
                ),
                width=image_meta["width"],
                height=image_meta["height"],
            )
            if line is None:
                stats.skipped += 1
                continue
            lines.append(line)
            if is_rotated(ann):
                stats.rotated += 1
            else:
                stats.axis_aligned += 1

        stem, _ = os.path.splitext(image_meta["file_name"])
        with open(os.path.join(labels_dir, f"{stem}.txt"), "w") as f:
            f.write("\n".join(lines))
    return stats


def annotation_to_obb_line(
    ann: dict[str, Any], class_index: int | None, width: int, height: int
) -> str | None:
    """One YOLO-OBB label line, or None when the annotation is not a usable
    rectangle (unknown label, polygon, RLE, degenerate box)."""
    if class_index is None:
        return None
    corners = annotation_to_corners(ann)
    if corners is None:
        return None
    normalized = [
        f"{_clamp01(value):.6f}"
        for x, y in corners
        for value in (x / width, y / height)
    ]
    return " ".join([str(class_index), *normalized])


def is_rotated(ann: dict[str, Any]) -> bool:
    return bool(ann.get("segmentation"))


def annotation_to_corners(ann: dict[str, Any]) -> Corners | None:
    """Corners of an exported rectangle, in pixels, clockwise on screen."""
    segmentation = ann.get("segmentation")
    if segmentation:
        return _corners_from_segmentation(segmentation)
    return _corners_from_bbox(ann.get("bbox"))


def _corners_from_segmentation(segmentation: Any) -> Corners | None:
    # A rotated rectangle is a single ring of exactly 4 points. Anything else
    # (polygons, RLE dicts) is not a rectangle and is left out.
    if not isinstance(segmentation, list) or len(segmentation) != 1:
        return None
    ring = segmentation[0]
    if not isinstance(ring, list) or len(ring) != 8:
        return None
    return [(float(ring[i]), float(ring[i + 1])) for i in range(0, 8, 2)]


def _corners_from_bbox(bbox: Any) -> Corners | None:
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    x, y, w, h = (float(v) for v in bbox)
    if w <= 0 or h <= 0:
        return None
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def load_coco_data(dataset: CocoDataset) -> dict[str, Any]:
    if dataset.coco_data is not None:
        return dataset.coco_data
    coco_path = dataset.coco_file_path or os.path.join(
        dataset.annotations_dir or "", "coco_annotations.json"
    )
    with open(coco_path) as f:
        return json.load(f)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))
