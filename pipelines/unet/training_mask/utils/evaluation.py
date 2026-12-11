"""Test-split evaluation: full-resolution metrics, Picsellia evaluations, overlays."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from utils.log import get_logger

log = get_logger()

PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (128, 0, 0), (0, 0, 128),
]  # fmt: skip


def encode_mask_rle(binary_mask: np.ndarray) -> dict[str, Any]:
    rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    return {
        "size": [int(s) for s in rle["size"]],
        "counts": rle["counts"].decode("utf-8"),
    }


@torch.no_grad()
def predict_class_map(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Class map ``(H, W)`` and per-class probabilities ``(C, H, W)`` at the image size."""
    x = torch.from_numpy(np.asarray(image.convert("RGB")).copy())
    x = x.permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    probs = model(x).softmax(1)[0]
    return probs.argmax(0).cpu().numpy().astype(np.uint8), probs.cpu().numpy()


def class_masks_to_evaluations(
    class_map: np.ndarray,
    probs: np.ndarray,
    id2label: dict[int, str],
    min_pixels: int,
) -> list[tuple[str, np.ndarray, float]]:
    """One binary mask per predicted class: ``(label, mask, mean probability)``."""
    out = []
    for class_id in np.unique(class_map):
        if class_id == 0:
            continue
        mask = class_map == class_id
        if int(mask.sum()) < min_pixels:
            continue
        out.append(
            (id2label[int(class_id) - 1], mask, float(probs[class_id][mask].mean()))
        )
    return out


def draw_overlay(
    image: Image.Image, class_map: np.ndarray, alpha: float = 0.5
) -> Image.Image:
    base = np.asarray(image.convert("RGB")).astype(np.float32)
    colors = np.array([(0, 0, 0)] + PALETTE * 20, dtype=np.float32)[: 1 + 300]
    color_map = colors[class_map]
    blend = np.where(
        (class_map > 0)[..., None], (1 - alpha) * base + alpha * color_map, base
    )
    return Image.fromarray(blend.astype(np.uint8))


def push_mask_evaluations(
    experiment: Any,
    ds: Any,
    per_asset: dict[Any, list[tuple[str, np.ndarray, float]]],
    inference_type: Any,
) -> int:
    """Send class masks to Picsellia as evaluations, then compute the platform metrics."""
    labels: dict[str, Any] = {}
    n = 0
    for asset, masks in per_asset.items():
        entries = []
        for name, mask, score in masks:
            if name not in labels:
                labels[name] = ds.dataset_version.get_or_create_label(name)
            entries.append((encode_mask_rle(mask)["counts"], labels[name], score))
        if entries:
            experiment.add_evaluation(asset, masks=entries)
            n += 1
    if n:
        job = experiment.compute_evaluations_metrics(inference_type=inference_type)
        job.wait_for_done(attempts=120)
    return n
