"""Copy of the oriented bounding box (OBB) export of the Picsellia platform.

Neither the released platform nor the Python SDK handle rotated rectangles yet.
This module reproduces, line for line where it matters, what the platform
branch will export, so the pipeline can be validated offline before release.

Source: picselliahq/hinokuni, branch ``development``, OBB stack
- #9506 ``feat: read and write the rotation of rectangles through the API``
  (``core/schemas/geometry.py``: rotation convention and normalization);
- #10014 ``feat: export rotated rectangles to COCO``
  (``core/coco/shape.py``, ``annotation_export/coco/image.py``);
- #10015 ``feat: export to YOLO OBB ...``
  (``annotation_export/yolo.py``: ``YoloObbAnnotationFileExporter``).

If those PRs change before release, update this file and re-run
``offline/generate_fixture.py``.

Convention (#9506): a rectangle is stored as integer ``x, y, w, h`` plus a
``rotation`` in degrees, clockwise on screen (y axis down), around the box
centre, normalized to ``[0, 180)`` and rounded to 3 decimals. ``(x, y)`` is the
top-left corner of the *unrotated* box, so a rotated box may have a negative
origin; an unrotated one may not.
"""

import math
from dataclasses import dataclass

from picsellia_annotations.coco import Annotation as COCOAnnotation
from picsellia_annotations.coco import Category, COCOFile, Image

# core/coco/shape.py
COORDINATE_PRECISION = 3
# core/schemas/geometry.py
ROTATION_MODULO = 180.0
ROTATION_PRECISION = 3


@dataclass
class Rectangle:
    """A rectangle as the platform stores it."""

    x: int
    y: int
    w: int
    h: int
    rotation: float
    label: str

    @property
    def area(self) -> int:
        return self.w * self.h


@dataclass
class ExportedImage:
    file_name: str
    width: int
    height: int
    rectangles: list[Rectangle]


def normalize_rotation(rotation: float) -> float:
    """``core.schemas.geometry.normalize_rotation``."""
    return round(rotation % ROTATION_MODULO, ROTATION_PRECISION) % ROTATION_MODULO


def origin_error(x: float, y: float, rotation: float) -> str | None:
    """``core.schemas.geometry.rectangle_origin_error``."""
    if rotation:
        return None
    if x < 0 or y < 0:
        return "x and y must be >= 0 on an unrotated rectangle"
    return None


def rectangle_to_corners(rectangle: Rectangle) -> list[tuple[float, float]]:
    """``GeometryConverter.rectangle_to_corners``: clockwise on screen from the
    corner that is top-left when rotation is 0."""
    half_w = rectangle.w / 2
    half_h = rectangle.h / 2
    center_x = rectangle.x + half_w
    center_y = rectangle.y + half_h

    theta = math.radians(rectangle.rotation)
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)

    return [
        (
            center_x + dx * cos_theta - dy * sin_theta,
            center_y + dx * sin_theta + dy * cos_theta,
        )
        for dx, dy in (
            (-half_w, -half_h),
            (half_w, -half_h),
            (half_w, half_h),
            (-half_w, half_h),
        )
    ]


def rectangle_to_bounding_box(
    rectangle: Rectangle,
) -> tuple[float, float, float, float]:
    """``GeometryConverter.rectangle_to_bounding_box``."""
    if not rectangle.rotation:
        return rectangle.x, rectangle.y, rectangle.w, rectangle.h

    corners = rectangle_to_corners(rectangle)
    xs = [corner[0] for corner in corners]
    ys = [corner[1] for corner in corners]
    min_x, min_y = min(xs), min(ys)
    return min_x, min_y, max(xs) - min_x, max(ys) - min_y


def rectangle_to_coco_bbox_segmentation(
    rectangle: Rectangle,
) -> tuple[list[float], list[list[float]]]:
    """``core.coco.shape.rectangle_to_coco_bbox_segmentation``."""
    if not rectangle.rotation:
        return [rectangle.x, rectangle.y, rectangle.w, rectangle.h], []

    corners = rectangle_to_corners(rectangle)
    bounding_box = rectangle_to_bounding_box(rectangle)
    segmentation = [
        [
            round(coordinate, COORDINATE_PRECISION)
            for corner in corners
            for coordinate in corner
        ]
    ]
    return [round(value, COORDINATE_PRECISION) for value in bounding_box], segmentation


def coco_export(images: list[ExportedImage], labels: list[str]) -> dict:
    """COCO file of an OBJECT_DETECTION dataset version, as
    ``CocoImageAnnotationFileExporter`` builds it: categories, images and
    annotations all numbered from 0, ``exclude_none=True``."""
    categories = {
        name: Category(id=index, name=name) for index, name in enumerate(labels)
    }
    coco_images: list[dict] = []
    coco_annotations: list[dict] = []
    for image_id, image in enumerate(images):
        coco_images.append(
            Image(
                id=image_id,
                file_name=image.file_name,
                width=image.width,
                height=image.height,
            ).model_dump(exclude_none=True)
        )
        for rectangle in image.rectangles:
            bbox, segmentation = rectangle_to_coco_bbox_segmentation(rectangle)
            coco_annotations.append(
                COCOAnnotation(
                    id=len(coco_annotations),
                    image_id=image_id,
                    category_id=categories[rectangle.label].id,
                    bbox=bbox,
                    segmentation=segmentation,
                    # area stays w * h, the area of the box, not of its envelope
                    area=rectangle.area,
                ).model_dump(exclude_none=True)
            )

    coco = COCOFile(
        categories=list(categories.values()), images=[], annotations=[]
    ).model_dump(exclude_none=True)
    coco["images"] = coco_images
    coco["annotations"] = coco_annotations
    return coco


def yolo_obb_line(
    rectangle: Rectangle, width: int, height: int, labels: list[str]
) -> str:
    """``YoloObbAnnotationFileExporter._format_rectangle``: ``class x1 y1 x2 y2
    x3 y3 x4 y4``, corners normalized and clamped to [0, 1]."""
    label_id = labels.index(rectangle.label)
    coordinates = [
        min(max(0.0, value), 1.0)
        for corner in rectangle_to_corners(rectangle)
        for value in (corner[0] / width, corner[1] / height)
    ]
    return f"{label_id} " + " ".join(str(coordinate) for coordinate in coordinates)


def yolo_obb_data_yaml(labels: list[str]) -> str:
    """``data.yaml`` written at the root of the YOLO export zip."""
    return f"nc: {len(labels)}\nnames: {labels!r}"
