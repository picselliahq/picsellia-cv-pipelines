"""Generate a dataset exactly as the platform will export it once oriented
bounding boxes are released (see ``offline/platform_export.py``).

Two sources:

- ``synthetic``: images with rotated rectangles drawn on a noisy background,
  some unrotated, some sticking out of the image;
- ``from-coco``: an existing COCO file with polygons or boxes (e.g. a DOTA
  export, or the output of the ``mask_to_obb`` pipeline), each shape turned
  into the minimum-area rotated rectangle the platform would store.

Output, per split (``train``, ``val``, ``test``)::

    <out>/images/<split>/<file>                            the images
    <out>/annotations/<split>/coco_annotations.json        platform COCO export
    <out>/yolo_obb/<split>/<stem>.txt + data.yaml          platform YOLO_OBB export
    <out>/rectangles/<split>.json                          rectangles as stored (x, y, w, h, rotation)

Run from the pipeline folder::

    python -m offline.generate_fixture synthetic --out /tmp/obb_fixture
    python -m offline.generate_fixture from-coco --coco dota.json --images dota/ --out /tmp/obb_fixture
"""

import argparse
import json
import math
import os
import random
import shutil
import uuid

import cv2
import numpy as np
from offline.platform_export import (
    ExportedImage,
    Rectangle,
    coco_export,
    normalize_rotation,
    origin_error,
    rectangle_to_corners,
    yolo_obb_data_yaml,
    yolo_obb_line,
)

SPLITS = ("train", "val", "test")

# name: (min long side, max long side, min aspect ratio, max aspect ratio, BGR)
SYNTHETIC_CLASSES = {
    "container": (60, 140, 3.0, 5.0, (40, 90, 200)),
    "vehicle": (24, 50, 1.6, 2.4, (200, 170, 40)),
    "roof": (50, 110, 1.0, 1.4, (90, 90, 90)),
}


# --------------------------------------------------------------------------
# Writing the platform export
# --------------------------------------------------------------------------


def write_split(
    out: str, split: str, images: list[ExportedImage], labels: list[str]
) -> None:
    annotations_dir = os.path.join(out, "annotations", split)
    os.makedirs(annotations_dir, exist_ok=True)
    with open(os.path.join(annotations_dir, "coco_annotations.json"), "w") as f:
        json.dump(coco_export(images, labels), f)

    yolo_dir = os.path.join(out, "yolo_obb", split)
    os.makedirs(yolo_dir, exist_ok=True)
    with open(os.path.join(yolo_dir, "data.yaml"), "w") as f:
        f.write(yolo_obb_data_yaml(labels))
    for image in images:
        stem = os.path.splitext(image.file_name)[0]
        with open(os.path.join(yolo_dir, f"{stem}.txt"), "w") as f:
            f.write(
                "\n".join(
                    yolo_obb_line(r, image.width, image.height, labels)
                    for r in image.rectangles
                )
            )

    # The rectangles as the platform stores them, for offline/upload_fixture.py
    rectangles_dir = os.path.join(out, "rectangles")
    os.makedirs(rectangles_dir, exist_ok=True)
    with open(os.path.join(rectangles_dir, f"{split}.json"), "w") as f:
        json.dump(
            {
                "labels": labels,
                "images": [
                    {
                        "file_name": image.file_name,
                        "rectangles": [vars(r) for r in image.rectangles],
                    }
                    for image in images
                ],
            },
            f,
        )

    n_rect = sum(len(i.rectangles) for i in images)
    n_rot = sum(1 for i in images for r in i.rectangles if r.rotation)
    print(f"[{split}] {len(images)} images, {n_rect} rectangles ({n_rot} rotated)")


# --------------------------------------------------------------------------
# Synthetic source
# --------------------------------------------------------------------------


def generate_synthetic(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    labels = list(SYNTHETIC_CLASSES)
    counts = dict(zip(SPLITS, args.images, strict=True))
    for split in SPLITS:
        images_dir = os.path.join(args.out, "images", split)
        os.makedirs(images_dir, exist_ok=True)
        images = []
        for _ in range(counts[split]):
            image, exported = synthetic_image(rng, args.size)
            cv2.imwrite(os.path.join(images_dir, exported.file_name), image)
            images.append(exported)
        write_split(args.out, split, images, labels)


def synthetic_image(rng: random.Random, size: int) -> tuple[np.ndarray, ExportedImage]:
    noise = np.random.default_rng(rng.randrange(2**32)).integers(
        60, 140, (size, size, 3), dtype=np.uint8
    )
    image = cv2.GaussianBlur(noise, (0, 0), 3)
    rectangles: list[Rectangle] = []
    for _ in range(rng.randint(2, 8)):
        rectangle = random_rectangle(rng, size)
        if rectangle is None or overlaps(rectangle, rectangles):
            continue
        draw_rectangle(image, rectangle, rng)
        rectangles.append(rectangle)
    return image, ExportedImage(
        file_name=f"{uuid.uuid4()}.jpg", width=size, height=size, rectangles=rectangles
    )


def random_rectangle(rng: random.Random, size: int) -> Rectangle | None:
    label = rng.choice(list(SYNTHETIC_CLASSES))
    min_long, max_long, min_ratio, max_ratio, _ = SYNTHETIC_CLASSES[label]
    long_side = rng.randint(min_long, max_long)
    short_side = max(8, round(long_side / rng.uniform(min_ratio, max_ratio)))
    w, h = (long_side, short_side) if rng.random() < 0.5 else (short_side, long_side)
    # a quarter of the boxes unrotated, like a dataset annotated before rotation
    rotation = 0.0 if rng.random() < 0.25 else normalize_rotation(rng.uniform(0, 180))
    # about 10% of the centres close to a border, so some boxes stick out
    margin = 0 if rng.random() < 0.1 else long_side // 2
    cx = rng.uniform(margin, size - margin)
    cy = rng.uniform(margin, size - margin)
    x, y = round(cx - w / 2), round(cy - h / 2)
    if origin_error(x, y, rotation):
        return None  # the platform refuses a negative origin on unrotated boxes
    return Rectangle(x=x, y=y, w=w, h=h, rotation=rotation, label=label)


def overlaps(rectangle: Rectangle, others: list[Rectangle]) -> bool:
    cx, cy = rectangle.x + rectangle.w / 2, rectangle.y + rectangle.h / 2
    radius = max(rectangle.w, rectangle.h) / 2
    for other in others:
        ox, oy = other.x + other.w / 2, other.y + other.h / 2
        if math.hypot(cx - ox, cy - oy) < radius + max(other.w, other.h) / 2:
            return True
    return False


def draw_rectangle(image: np.ndarray, rectangle: Rectangle, rng: random.Random) -> None:
    base = SYNTHETIC_CLASSES[rectangle.label][4]
    color = tuple(int(np.clip(c + rng.randint(-25, 25), 0, 255)) for c in base)
    cv2.fillPoly(
        image, [np.round(rectangle_to_corners(rectangle)).astype(np.int32)], color
    )
    # a darker band along the long side gives the box a visible orientation
    long_is_w = rectangle.w >= rectangle.h
    band = Rectangle(
        x=0,
        y=0,
        w=round(rectangle.w * (0.8 if long_is_w else 0.3)),
        h=round(rectangle.h * (0.3 if long_is_w else 0.8)),
        rotation=rectangle.rotation,
        label=rectangle.label,
    )
    band.x = round(rectangle.x + (rectangle.w - band.w) / 2)
    band.y = round(rectangle.y + (rectangle.h - band.h) / 2)
    dark = tuple(c // 2 for c in color)
    cv2.fillPoly(image, [np.round(rectangle_to_corners(band)).astype(np.int32)], dark)


# --------------------------------------------------------------------------
# From an existing COCO file
# --------------------------------------------------------------------------


def generate_from_coco(args: argparse.Namespace) -> None:
    with open(args.coco) as f:
        coco = json.load(f)
    labels = [c["name"] for c in sorted(coco["categories"], key=lambda c: c["id"])]
    category_names = {c["id"]: c["name"] for c in coco["categories"]}

    annotations_by_image: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        annotations_by_image.setdefault(ann["image_id"], []).append(ann)

    exported = []
    for image in coco["images"]:
        rectangles = [
            rectangle
            for ann in annotations_by_image.get(image["id"], [])
            if (rectangle := shape_to_rectangle(ann, category_names)) is not None
        ]
        exported.append(
            ExportedImage(
                image["file_name"], image["width"], image["height"], rectangles
            )
        )

    rng = random.Random(args.seed)
    rng.shuffle(exported)
    for split, images in split_images(exported, args.ratios).items():
        images_dir = os.path.join(args.out, "images", split)
        os.makedirs(images_dir, exist_ok=True)
        for image in images:
            shutil.copy(
                os.path.join(args.images, image.file_name),
                os.path.join(images_dir, image.file_name),
            )
        write_split(args.out, split, images, labels)


def split_images(
    images: list[ExportedImage], ratios: list[float]
) -> dict[str, list[ExportedImage]]:
    n_train = round(len(images) * ratios[0])
    n_val = round(len(images) * ratios[1])
    return {
        "train": images[:n_train],
        "val": images[n_train : n_train + n_val],
        "test": images[n_train + n_val :],
    }


def shape_to_rectangle(ann: dict, category_names: dict[int, str]) -> Rectangle | None:
    """Minimum-area rotated rectangle around a COCO polygon or box, stored the
    way the platform stores rectangles (integer x, y, w, h)."""
    points = shape_points(ann)
    if points is None or len(points) < 3:
        return None
    box = cv2.boxPoints(cv2.minAreaRect(np.array(points, dtype=np.float32)))
    edge_w, edge_h = box[1] - box[0], box[2] - box[1]
    w, h = float(np.hypot(*edge_w)), float(np.hypot(*edge_h))
    if round(w) == 0 or round(h) == 0:
        return None
    rotation = normalize_rotation(math.degrees(math.atan2(edge_w[1], edge_w[0])))
    if rotation == 90.0:
        # OpenCV reports axis-aligned boxes as turned by 90°: store them
        # unrotated, as an annotator drawing a plain box would.
        rotation, w, h = 0.0, h, w
    cx, cy = box.mean(axis=0)
    x, y = round(float(cx) - w / 2), round(float(cy) - h / 2)
    if origin_error(x, y, rotation):
        x, y = max(x, 0), max(y, 0)
    return Rectangle(
        x, y, round(w), round(h), rotation, category_names[ann["category_id"]]
    )


def shape_points(ann: dict) -> list[list[float]] | None:
    segmentation = ann.get("segmentation")
    if isinstance(segmentation, list) and segmentation:
        return [
            [ring[i], ring[i + 1]]
            for ring in segmentation
            for i in range(0, len(ring) - 1, 2)
        ]
    bbox = ann.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        x, y, w, h = bbox
        return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    return None


# --------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="source", required=True)

    synthetic = sub.add_parser("synthetic", help="draw rotated rectangles")
    synthetic.add_argument("--out", required=True)
    synthetic.add_argument("--size", type=int, default=512)
    synthetic.add_argument(
        "--images",
        type=int,
        nargs=3,
        default=[80, 20, 20],
        metavar=("TRAIN", "VAL", "TEST"),
    )
    synthetic.add_argument("--seed", type=int, default=0)

    from_coco = sub.add_parser("from-coco", help="convert a COCO polygon/box file")
    from_coco.add_argument("--coco", required=True)
    from_coco.add_argument("--images", required=True, help="folder of the COCO images")
    from_coco.add_argument("--out", required=True)
    from_coco.add_argument(
        "--ratios", type=float, nargs=2, default=[0.7, 0.15], metavar=("TRAIN", "VAL")
    )
    from_coco.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    if args.source == "synthetic":
        generate_synthetic(args)
    else:
        generate_from_coco(args)
    print(f"✅ Fixture written to {args.out}")


if __name__ == "__main__":
    main()
