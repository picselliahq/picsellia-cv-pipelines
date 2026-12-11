"""Semantic-segmentation data: COCO RLE masks -> one class map per image."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
from picsellia_cv_engine.core import CocoDataset
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset
from utils.log import get_logger

log = get_logger()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 - DataLoader signature
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_label_maps(ds: CocoDataset) -> tuple[dict[int, str], dict[str, int]]:
    """id2label / label2id from the labelmap of the train split (0-based)."""
    id2label = dict(enumerate(ds.labelmap.keys()))
    return id2label, {v: k for k, v in id2label.items()}


def class_map_from_coco(
    coco: COCO, img_id: int, cat_to_class: dict[int, int]
) -> np.ndarray:
    """(H, W) uint8 class map of an image: 0 is the background, ``k + 1`` the class k.

    Every RLE mask of the image is painted with the class of its category. Larger
    masks are painted first so that a small object stays visible on top of a large
    one; the remaining overlaps are resolved by that order.
    """
    info = coco.imgs[img_id]
    class_map = np.zeros((info["height"], info["width"]), dtype=np.uint8)
    anns = [
        a
        for a in coco.loadAnns(coco.getAnnIds(imgIds=[img_id]))
        if a["category_id"] in cat_to_class and isinstance(a.get("segmentation"), dict)
    ]
    masks = []
    for ann in anns:
        mask = mask_utils.decode(ann["segmentation"])
        if mask.shape != class_map.shape:
            continue
        masks.append((int(mask.sum()), cat_to_class[ann["category_id"]], mask))
    for _, class_id, mask in sorted(masks, key=lambda m: -m[0]):
        class_map[mask > 0] = class_id
    return class_map


def cat_to_class_map(coco: COCO, label2id: dict[str, int]) -> dict[int, int]:
    """COCO category id -> class index (1-based, 0 is the background)."""
    return {
        cat["id"]: label2id[cat["name"]] + 1
        for cat in coco.cats.values()
        if cat["name"] in label2id
    }


class CocoSemanticDataset(Dataset):
    """Image + class map, both resized to ``image_size`` x ``image_size``.

    ``fixed_size=False`` keeps the original resolution (used for the test split,
    where the prediction is scored against the full-resolution ground truth).
    """

    def __init__(
        self,
        images_dir: str,
        ann_json: str,
        label2id: dict[str, int],
        image_size: int,
        hflip_prob: float = 0.0,
        vflip_prob: float = 0.0,
    ) -> None:
        self.images_dir = images_dir
        self.coco = COCO(ann_json)
        self.image_size = image_size
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.cat_to_class = cat_to_class_map(self.coco, label2id)
        self.img_ids = [
            i
            for i, img in self.coco.imgs.items()
            if os.path.isfile(os.path.join(images_dir, img["file_name"]))
        ]
        self.num_instances = sum(
            len(self.coco.getAnnIds(imgIds=[i])) for i in self.img_ids
        )

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_id = self.img_ids[idx]
        info = self.coco.imgs[img_id]
        size = (self.image_size, self.image_size)
        image = Image.open(os.path.join(self.images_dir, info["file_name"])).convert(
            "RGB"
        )
        class_map = Image.fromarray(
            class_map_from_coco(self.coco, img_id, self.cat_to_class)
        )
        image = image.resize(size, Image.BILINEAR)
        class_map = class_map.resize(size, Image.NEAREST)
        x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255
        y = torch.from_numpy(np.asarray(class_map).copy()).long()
        if self.hflip_prob > 0 and random.random() < self.hflip_prob:
            x, y = x.flip(-1), y.flip(-1)
        if self.vflip_prob > 0 and random.random() < self.vflip_prob:
            x, y = x.flip(-2), y.flip(-2)
        return x, y


def build_datasets(
    datasets: Any, label2id: dict[str, int], hp: Any
) -> tuple[CocoSemanticDataset, CocoSemanticDataset]:
    train_ds = CocoSemanticDataset(
        datasets["train"].images_dir,
        datasets["train"].coco_file_path,
        label2id,
        hp.image_size,
        hflip_prob=hp.hflip_prob,
        vflip_prob=hp.vflip_prob,
    )
    val_ds = CocoSemanticDataset(
        datasets["val"].images_dir,
        datasets["val"].coco_file_path,
        label2id,
        hp.image_size,
    )
    return train_ds, val_ds


def make_loaders(
    hp: Any, train_ds: Dataset, val_ds: Dataset
) -> tuple[DataLoader, DataLoader]:
    workers = int(os.getenv("WORKERS", "4"))
    generator = torch.Generator()
    generator.manual_seed(hp.seed)
    common: dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_ds,
        batch_size=hp.batch_size,
        shuffle=True,
        generator=generator,
        drop_last=len(train_ds) > hp.batch_size,  # BatchNorm needs more than 1 sample
        **common,
    )
    val_loader = DataLoader(
        val_ds, batch_size=hp.eval_batch_size, shuffle=False, **common
    )
    log.info(
        "DataLoaders: %d workers, %d train batches, %d val batches",
        workers,
        len(train_loader),
        len(val_loader),
    )
    return train_loader, val_loader
