"""Detection metrics with rotated IoU.

COCO-style: per class, detections of all images sorted by score are matched
greedily to the unmatched ground truth with the highest IoU at or above the
threshold; AP is the 101-point interpolated area under the precision-recall
curve, averaged over IoU 0.50:0.05:0.95 for mAP50-95. Precision and recall are
read at the confidence that maximizes F1 at IoU 0.5, like Ultralytics.
"""

from dataclasses import dataclass

import cv2
import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)


def rotated_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix ``(len(a), len(b))`` between ``(cx, cy, w, h, angle)`` boxes."""
    ious = np.zeros((len(a), len(b)))
    if not len(a) or not len(b):
        return ious
    radius_a = np.hypot(a[:, 2], a[:, 3]) / 2
    radius_b = np.hypot(b[:, 2], b[:, 3]) / 2
    distance = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    candidates = np.argwhere(distance < radius_a[:, None] + radius_b[None, :])
    area_a = a[:, 2] * a[:, 3]
    area_b = b[:, 2] * b[:, 3]
    for i, j in candidates:
        ra = ((a[i, 0], a[i, 1]), (a[i, 2], a[i, 3]), a[i, 4])
        rb = ((b[j, 0], b[j, 1]), (b[j, 2], b[j, 3]), b[j, 4])
        flag, points = cv2.rotatedRectangleIntersection(ra, rb)
        if flag == cv2.INTERSECT_NONE or points is None:
            continue
        inter = cv2.contourArea(cv2.convexHull(points))
        union = area_a[i] + area_b[j] - inter
        if union > 0:
            ious[i, j] = inter / union
    return ious


@dataclass
class ClassMetrics:
    precision: float
    recall: float
    ap50: float
    ap50_95: float


@dataclass
class DetectionMetrics:
    precision: float
    recall: float
    map50: float
    map50_95: float
    per_class: dict[str, ClassMetrics]


def evaluate_detections(
    ground_truth: dict[str, tuple[np.ndarray, np.ndarray]],
    predictions: dict[str, np.ndarray],
    names: list[str],
) -> DetectionMetrics:
    """``ground_truth[image] = (boxes (n, 5), classes (n,))``;
    ``predictions[image] = (k, 7)`` rows of ``cx, cy, w, h, angle, score, cls``.
    Classes without ground truth are left out of the means."""
    per_class: dict[str, ClassMetrics] = {}
    for class_index, name in enumerate(names):
        result = _evaluate_class(ground_truth, predictions, class_index)
        if result is not None:
            per_class[name] = result
    if not per_class:
        return DetectionMetrics(0.0, 0.0, 0.0, 0.0, {})
    values = list(per_class.values())
    return DetectionMetrics(
        precision=float(np.mean([v.precision for v in values])),
        recall=float(np.mean([v.recall for v in values])),
        map50=float(np.mean([v.ap50 for v in values])),
        map50_95=float(np.mean([v.ap50_95 for v in values])),
        per_class=per_class,
    )


def _evaluate_class(ground_truth, predictions, class_index) -> ClassMetrics | None:
    n_gt = 0
    detections: list[tuple[float, str, int]] = []  # (score, image, row)
    ious: dict[str, np.ndarray] = {}
    for image, (gt_boxes, gt_classes) in ground_truth.items():
        gt = gt_boxes[gt_classes == class_index]
        n_gt += len(gt)
        pred = predictions.get(image, np.zeros((0, 7)))
        pred = pred[pred[:, 6] == class_index]
        ious[image] = rotated_iou(pred[:, :5], gt)
        detections.extend((score, image, row) for row, score in enumerate(pred[:, 5]))
    if n_gt == 0:
        return None
    detections.sort(key=lambda d: -d[0])

    true_positives = np.zeros((len(IOU_THRESHOLDS), len(detections)))
    for t, threshold in enumerate(IOU_THRESHOLDS):
        matched = {image: np.zeros(iou.shape[1], bool) for image, iou in ious.items()}
        for d, (_, image, row) in enumerate(detections):
            iou = ious[image][row].copy()
            iou[matched[image]] = -1
            if len(iou) and iou.max() >= threshold:
                matched[image][iou.argmax()] = True
                true_positives[t, d] = 1

    aps = []
    for tp in true_positives:
        recall, precision = _pr_curve(tp, n_gt)
        aps.append(_interpolated_ap(recall, precision))

    recall50, precision50 = _pr_curve(true_positives[0], n_gt)
    if len(recall50):
        f1 = 2 * precision50 * recall50 / np.maximum(precision50 + recall50, 1e-16)
        best = int(f1.argmax())
        precision, recall = float(precision50[best]), float(recall50[best])
    else:
        precision = recall = 0.0
    return ClassMetrics(
        precision=precision,
        recall=recall,
        ap50=float(aps[0]),
        ap50_95=float(np.mean(aps)),
    )


def _pr_curve(tp: np.ndarray, n_gt: int):
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(1 - tp)
    recall = cumulative_tp / n_gt
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-16)
    return recall, precision


def _interpolated_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    if not len(recall):
        return 0.0
    # Precision envelope, then sampled at 101 recall points
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(
        indices < len(envelope), envelope[np.minimum(indices, len(envelope) - 1)], 0.0
    )
    return float(sampled.mean())
