"""Oriented boxes: the model's ``(cx, cy, w, h, angle)`` and the platform's
rotated rectangles.

Both use screen coordinates (y axis down) and an angle that turns the box
clockwise on screen around its centre: the box's local x axis (its ``w`` side)
points to ``(cos a, sin a)``. This is also OpenCV's ``RotatedRect`` convention.

- model: centre ``(cx, cy)``, ``w``, ``h``, ``angle`` in degrees in ``[-90, 90)``
  (the head predicts ``(sigmoid - 0.5) * 180``, as in YOLOX-OBB);
- platform: top-left ``(x, y)`` of the *unrotated* box (integers), ``w``, ``h``,
  ``rotation`` in degrees, normalized to ``[0, 180)`` and rounded to 3 decimals.
  The COCO export gives a rotated rectangle as its 4 corners, clockwise, the
  first edge along ``w``.
"""

import numpy as np

ROTATION_MODULO = 180.0
ROTATION_PRECISION = 3


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Any angle in degrees -> the same box orientation in ``[-90, 90)``."""
    return (angle + 90.0) % 180.0 - 90.0


def normalize_rotation(rotation: float) -> float:
    """Same normalization as the platform (``core.schemas.geometry``)."""
    return round(rotation % ROTATION_MODULO, ROTATION_PRECISION) % ROTATION_MODULO


def corners_to_obb(corners: np.ndarray) -> np.ndarray:
    """``(n, 4, 2)`` corners, first edge along ``w`` -> ``(n, 5)`` boxes.

    Works for any rectangle whose corners follow its edges in order, clockwise
    or not, so also after a flip, a rotation or a uniform scaling."""
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 4, 2)
    centre = corners.mean(axis=1)
    edge_w = corners[:, 1] - corners[:, 0]
    edge_h = corners[:, 2] - corners[:, 1]
    w = np.linalg.norm(edge_w, axis=1)
    h = np.linalg.norm(edge_h, axis=1)
    angle = wrap_angle(np.degrees(np.arctan2(edge_w[:, 1], edge_w[:, 0])))
    return np.stack([centre[:, 0], centre[:, 1], w, h, angle], axis=1)


def obb_to_corners(boxes: np.ndarray) -> np.ndarray:
    """``(n, 5)`` boxes -> ``(n, 4, 2)`` corners in the platform's order:
    ``(-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2)`` turned by ``angle``."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    cx, cy, w, h, angle = boxes.T
    a = np.radians(angle)
    cos, sin = np.cos(a), np.sin(a)
    local = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    lx = local[None, :, 0] * w[:, None]
    ly = local[None, :, 1] * h[:, None]
    x = cx[:, None] + lx * cos[:, None] - ly * sin[:, None]
    y = cy[:, None] + lx * sin[:, None] + ly * cos[:, None]
    return np.stack([x, y], axis=2)


def coco_annotation_to_obb(annotation: dict) -> np.ndarray | None:
    """Platform COCO annotation -> ``(cx, cy, w, h, angle)``.

    A rotated rectangle has a single 8-value segmentation ring (its corners);
    an unrotated one has an empty segmentation and its ``bbox``. Anything else
    (a polygon, a mask) is not a rectangle and gives None."""
    segmentation = annotation.get("segmentation") or []
    if isinstance(segmentation, list) and len(segmentation) == 1:
        ring = segmentation[0]
        if len(ring) == 8:
            return corners_to_obb(np.asarray(ring).reshape(1, 4, 2))[0]
        return None
    if segmentation:
        return None
    x, y, w, h = annotation["bbox"]
    return np.array([x + w / 2, y + h / 2, w, h, 0.0])


def obb_to_rectangle(
    cx: float, cy: float, w: float, h: float, angle: float
) -> tuple[int, int, int, int, float]:
    """Model box -> platform ``x, y, w, h, rotation``."""
    rotation = normalize_rotation(angle)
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


def rectangle_to_obb(
    x: float, y: float, w: float, h: float, rotation: float
) -> np.ndarray:
    """Platform rectangle -> model box."""
    return np.array([x + w / 2, y + h / 2, w, h, float(wrap_angle(rotation))])


def obb_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes).reshape(-1, 5)
    return boxes[:, 2] * boxes[:, 3]
