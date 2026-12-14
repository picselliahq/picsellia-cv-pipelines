"""Rotated-rectangle datasets read from the platform's COCO export, and the
training augmentations.

YOLOX-OBB reads Pascal-VOC-like XML files; here each split is read straight
from the COCO file the pipeline downloads (``obb/geometry.py`` explains the
format). Augmentations move the 4 corners of every box and fit the box back,
so they stay exact under rotation, unlike YOLOX-OBB's mosaic which moved the
axis-aligned envelope (and therefore kept ``degrees = 0``):

- mosaic of 4 images, then a random affine transform (rotation, scale,
  translation; no shear, which would turn rectangles into parallelograms);
- horizontal and vertical flips (the angle changes sign);
- HSV jitter.

Images stay BGR, 0-255, letterboxed top-left on a 114 background, like the
YOLOX vendored here (``ValTransform`` with ``legacy=False``), so YOLOX COCO
checkpoints can be fine-tuned.
"""

import json
import os
import random
from dataclasses import dataclass, field

import cv2
import numpy as np
from obb.geometry import coco_annotation_to_obb, corners_to_obb, obb_to_corners
from torch.utils.data import Dataset
from YOLOX.yolox.data.data_augment import augment_hsv
from YOLOX.yolox.data.datasets.mosaicdetection import get_mosaic_coordinate

PAD_VALUE = 114
MIN_BOX_SIDE = 2.0


@dataclass
class ImageRecord:
    path: str
    width: int
    height: int
    boxes: np.ndarray  # (n, 5): cx, cy, w, h, angle
    classes: np.ndarray  # (n,)


@dataclass
class SplitStats:
    images: int = 0
    rotated: int = 0
    axis_aligned: int = 0
    skipped: int = 0
    skipped_categories: set[str] = field(default_factory=set)

    def __str__(self) -> str:
        return (
            f"{self.images} images, {self.rotated} rotated + {self.axis_aligned} "
            f"axis-aligned rectangles, {self.skipped} other shapes skipped"
        )


def load_coco_split(
    coco_path: str, images_dir: str, names: list[str]
) -> tuple[list[ImageRecord], SplitStats]:
    """Read a platform COCO export. ``names`` gives the class order."""
    with open(coco_path) as f:
        coco = json.load(f)
    name_to_index = {name: i for i, name in enumerate(names)}
    category_to_index = {
        c["id"]: name_to_index.get(c["name"]) for c in coco.get("categories", [])
    }
    annotations_by_image: dict[int, list[dict]] = {}
    for annotation in coco.get("annotations", []):
        annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

    stats = SplitStats()
    records = []
    for image in coco.get("images", []):
        path = os.path.join(images_dir, image["file_name"])
        if not os.path.isfile(path):
            continue
        boxes, classes = [], []
        for annotation in annotations_by_image.get(image["id"], []):
            class_index = category_to_index.get(annotation["category_id"])
            box = coco_annotation_to_obb(annotation)
            if class_index is None or box is None:
                stats.skipped += 1
                continue
            if annotation.get("segmentation"):
                stats.rotated += 1
            else:
                stats.axis_aligned += 1
            boxes.append(box)
            classes.append(class_index)
        records.append(
            ImageRecord(
                path=path,
                width=image["width"],
                height=image["height"],
                boxes=np.array(boxes, dtype=np.float64).reshape(-1, 5),
                classes=np.array(classes, dtype=np.float64),
            )
        )
        stats.images += 1
    return records, stats


# --------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------


def resize_to_fit(image: np.ndarray, input_size: tuple[int, int]):
    """Resize so the image fits in ``input_size`` (h, w); returns the ratio."""
    ratio = min(input_size[0] / image.shape[0], input_size[1] / image.shape[1])
    resized = cv2.resize(
        image,
        (int(image.shape[1] * ratio), int(image.shape[0] * ratio)),
        interpolation=cv2.INTER_LINEAR,
    )
    return resized, ratio


def letterbox(image: np.ndarray, input_size: tuple[int, int]):
    """Resize and pad top-left; returns the CHW float32 input and the ratio."""
    resized, ratio = resize_to_fit(image, input_size)
    padded = np.full((input_size[0], input_size[1], 3), PAD_VALUE, dtype=np.uint8)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    return to_input(padded), ratio


def to_input(image: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image.transpose(2, 0, 1), dtype=np.float32)


def scale_boxes(boxes: np.ndarray, ratio: float, dx: float = 0, dy: float = 0):
    boxes = boxes.copy()
    boxes[:, :4] *= ratio
    boxes[:, 0] += dx
    boxes[:, 1] += dy
    return boxes


def affine_boxes(boxes: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 2x3 similarity transform to boxes through their corners."""
    if not len(boxes):
        return boxes
    corners = obb_to_corners(boxes)
    moved = corners @ matrix[:, :2].T + matrix[:, 2]
    return corners_to_obb(moved)


def keep_visible(boxes: np.ndarray, classes: np.ndarray, width: int, height: int):
    """Drop the boxes whose centre left the image or that became too small."""
    keep = (
        (boxes[:, 0] >= 0)
        & (boxes[:, 0] < width)
        & (boxes[:, 1] >= 0)
        & (boxes[:, 1] < height)
        & (np.minimum(boxes[:, 2], boxes[:, 3]) > MIN_BOX_SIDE)
    )
    return boxes[keep], classes[keep]


# --------------------------------------------------------------------------
# Training dataset
# --------------------------------------------------------------------------


@dataclass
class AugmentationConfig:
    mosaic_prob: float = 1.0
    degrees: float = 10.0
    translate: float = 0.1
    scale: tuple[float, float] = (0.5, 1.5)
    flip_lr: float = 0.5
    flip_ud: float = 0.5
    hsv_prob: float = 1.0


class OBBTrainDataset(Dataset):
    def __init__(
        self,
        records: list[ImageRecord],
        input_size: tuple[int, int],
        augmentation: AugmentationConfig,
        max_labels: int = 120,
    ):
        self.records = records
        self.input_size = input_size
        self.augmentation = augmentation
        self.max_labels = max_labels
        self.mosaic = augmentation.mosaic_prob > 0

    def close_mosaic(self) -> None:
        """Last epochs without mosaic nor affine transform, as in YOLOX."""
        self.mosaic = False

    def __len__(self) -> int:
        return len(self.records)

    def load(self, index: int):
        record = self.records[index]
        image = cv2.imread(record.path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(record.path)
        image, ratio = resize_to_fit(image, self.input_size)
        return image, scale_boxes(record.boxes, ratio), record.classes.copy()

    def __getitem__(self, index: int):
        aug = self.augmentation
        if self.mosaic and random.random() < aug.mosaic_prob:
            image, boxes, classes = self._mosaic(index)
        else:
            image, boxes, classes = self.load(index)
            padded = np.full(
                (self.input_size[0], self.input_size[1], 3), PAD_VALUE, dtype=np.uint8
            )
            padded[: image.shape[0], : image.shape[1]] = image
            image = padded

        height, width = image.shape[:2]
        if random.random() < aug.flip_lr:
            image = image[:, ::-1]
            boxes[:, 0] = width - boxes[:, 0]
            boxes[:, 4] = -boxes[:, 4]
        if random.random() < aug.flip_ud:
            image = image[::-1, :]
            boxes[:, 1] = height - boxes[:, 1]
            boxes[:, 4] = -boxes[:, 4]
        image = np.ascontiguousarray(image)
        if random.random() < aug.hsv_prob:
            augment_hsv(image)

        boxes, classes = keep_visible(boxes, classes, width, height)
        boxes[:, 4] = (boxes[:, 4] + 90.0) % 180.0 - 90.0
        labels = np.zeros((self.max_labels, 6), dtype=np.float32)
        n = min(len(boxes), self.max_labels)
        labels[:n, 0] = classes[:n]
        labels[:n, 1:] = boxes[:n]
        return to_input(image), labels

    def _mosaic(self, index: int):
        input_h, input_w = self.input_size
        yc = int(random.uniform(0.5 * input_h, 1.5 * input_h))
        xc = int(random.uniform(0.5 * input_w, 1.5 * input_w))
        canvas = np.full((input_h * 2, input_w * 2, 3), PAD_VALUE, dtype=np.uint8)
        all_boxes, all_classes = [], []
        indices = [index] + [random.randrange(len(self.records)) for _ in range(3)]
        for i, idx in enumerate(indices):
            image, boxes, classes = self.load(idx)
            h, w = image.shape[:2]
            (l_x1, l_y1, l_x2, l_y2), (s_x1, s_y1, s_x2, s_y2) = get_mosaic_coordinate(
                canvas, i, xc, yc, w, h, input_h, input_w
            )
            canvas[l_y1:l_y2, l_x1:l_x2] = image[s_y1:s_y2, s_x1:s_x2]
            all_boxes.append(scale_boxes(boxes, 1.0, l_x1 - s_x1, l_y1 - s_y1))
            all_classes.append(classes)
        boxes = np.concatenate(all_boxes).reshape(-1, 5)
        classes = np.concatenate(all_classes)
        return self._random_affine(canvas, boxes, classes)

    def _random_affine(self, image, boxes, classes):
        aug = self.augmentation
        out_h, out_w = self.input_size
        centre = np.eye(3)
        centre[0, 2] = -image.shape[1] / 2
        centre[1, 2] = -image.shape[0] / 2
        rotation = np.eye(3)
        rotation[:2] = cv2.getRotationMatrix2D(
            center=(0, 0),
            angle=random.uniform(-aug.degrees, aug.degrees),
            scale=random.uniform(*aug.scale),
        )
        translation = np.eye(3)
        translation[0, 2] = (
            random.uniform(0.5 - aug.translate, 0.5 + aug.translate) * out_w
        )
        translation[1, 2] = (
            random.uniform(0.5 - aug.translate, 0.5 + aug.translate) * out_h
        )
        matrix = (translation @ rotation @ centre)[:2]
        image = cv2.warpAffine(
            image, matrix, dsize=(out_w, out_h), borderValue=(PAD_VALUE,) * 3
        )
        return image, affine_boxes(boxes, matrix), classes
