"""Inference: decoded head outputs -> rotated boxes, with rotated NMS.

YOLOX-OBB runs its NMS on polygons through a SWIG extension of the DOTA
devkit (``polyiou``); OpenCV's ``NMSBoxesRotated`` does the same on rotated
rectangles without any build step.
"""

import cv2
import numpy as np
import torch
from obb.data import letterbox

MAX_CANDIDATES = 3000
MAX_DETECTIONS = 300


def postprocess(
    outputs: torch.Tensor, conf_thre: float, nms_thre: float
) -> list[np.ndarray]:
    """``(batch, anchors, 6 + nc)`` -> per image ``(k, 7)`` arrays of
    ``cx, cy, w, h, angle, score, class``, in network input pixels."""
    results = []
    outputs = outputs.float().cpu()
    for prediction in outputs:
        class_conf, class_pred = prediction[:, 6:].max(dim=1)
        scores = prediction[:, 5] * class_conf
        keep = scores >= conf_thre
        boxes = prediction[keep, :5].numpy().astype(np.float64)
        scores_np = scores[keep].numpy()
        classes = class_pred[keep].numpy().astype(np.float64)
        if len(scores_np) > MAX_CANDIDATES:
            top = np.argsort(-scores_np)[:MAX_CANDIDATES]
            boxes, scores_np, classes = boxes[top], scores_np[top], classes[top]
        keep_idx = rotated_nms(boxes, scores_np, classes, nms_thre)[:MAX_DETECTIONS]
        results.append(
            np.concatenate(
                [boxes[keep_idx], scores_np[keep_idx, None], classes[keep_idx, None]],
                axis=1,
            ).reshape(-1, 7)
        )
    return results


def rotated_nms(
    boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, nms_thre: float
) -> np.ndarray:
    """Class-aware rotated NMS; returns kept indices by decreasing score."""
    if not len(boxes):
        return np.zeros(0, dtype=np.int64)
    # Shift each class far away so that boxes of different classes never overlap
    offset = (np.abs(boxes[:, :2]).max() + boxes[:, 2:4].max() + 1) * classes
    rects = [
        ((float(cx + o), float(cy + o)), (float(w), float(h)), float(a))
        for (cx, cy, w, h, a), o in zip(boxes, offset, strict=True)
    ]
    kept = cv2.dnn.NMSBoxesRotated(rects, scores.astype(float).tolist(), 0.0, nms_thre)
    kept = np.asarray(kept, dtype=np.int64).reshape(-1)
    return kept[np.argsort(-scores[kept])]


@torch.no_grad()
def predict_images(
    model: torch.nn.Module,
    image_paths: list[str],
    input_size: tuple[int, int],
    device: torch.device,
    batch_size: int = 8,
    conf_thre: float = 0.01,
    nms_thre: float = 0.45,
) -> dict[str, np.ndarray]:
    """Rotated boxes per image path, in the image's own pixels."""
    model.eval()
    predictions: dict[str, np.ndarray] = {}
    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start : start + batch_size]
        inputs, ratios = [], []
        for path in batch_paths:
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            tensor, ratio = letterbox(image, input_size)
            inputs.append(tensor)
            ratios.append(ratio)
        batch = torch.from_numpy(np.stack(inputs)).to(device)
        outputs = model(batch)
        for path, ratio, boxes in zip(
            batch_paths, ratios, postprocess(outputs, conf_thre, nms_thre), strict=True
        ):
            boxes[:, :4] /= ratio
            predictions[path] = boxes
    return predictions
