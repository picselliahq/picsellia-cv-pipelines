"""Run a UNet on the assets of a dataset and build the COCO file to import."""

from __future__ import annotations

import os
import time
from typing import Any

from PIL import Image
from pycocotools import mask as mask_utils
from utils.log import fmt_duration, get_logger
from utils.model import UNetPredictor, encode_mask_rle

log = get_logger()


def build_coco_predictions(
    predictor: UNetPredictor,
    assets: list[Any],
    images_dir: str,
    confidence_threshold: float,
    min_mask_pixels: int,
) -> dict[str, Any]:
    """COCO dict with one RLE annotation per predicted class and image.

    Images without any predicted mask are left out, so importing the file never touches
    their existing annotations, whatever the import mode.
    """
    labels = [predictor.id2label[i] for i in sorted(predictor.id2label)]
    category_ids = {name: i + 1 for i, name in enumerate(labels)}
    coco: dict[str, Any] = {
        "images": [],
        "annotations": [],
        "categories": [{"id": i, "name": name} for name, i in category_ids.items()],
    }

    start = time.perf_counter()
    skipped = 0
    for n, asset in enumerate(assets, start=1):
        path = os.path.join(images_dir, asset.id_with_extension)
        if not os.path.isfile(path):
            log.warning("Image not downloaded, skipped: %s", asset.id_with_extension)
            skipped += 1
            continue
        image = Image.open(path).convert("RGB")
        masks = predictor.predict(image, confidence_threshold, min_mask_pixels)
        if masks:
            image_id = len(coco["images"]) + 1
            coco["images"].append(
                {
                    "id": image_id,
                    "file_name": asset.id_with_extension,
                    "width": image.width,
                    "height": image.height,
                }
            )
            for item in masks:
                rle = encode_mask_rle(item.mask)
                coco["annotations"].append(
                    {
                        "id": len(coco["annotations"]) + 1,
                        "image_id": image_id,
                        "category_id": category_ids[item.label],
                        "segmentation": rle,
                        "area": float(mask_utils.area(rle)),
                        "bbox": [float(v) for v in mask_utils.toBbox(rle)],
                        "iscrowd": 0,
                        "score": item.score,
                    }
                )
        if n % 50 == 0 or n == len(assets):
            log.info(
                "%d/%d images processed (%s)",
                n,
                len(assets),
                fmt_duration(time.perf_counter() - start),
            )

    log.info(
        "%d masks predicted on %d images (%d without prediction or skipped)",
        len(coco["annotations"]),
        len(coco["images"]),
        len(assets) - len(coco["images"]),
    )
    if skipped:
        log.warning("%d images were not available locally", skipped)
    return coco
