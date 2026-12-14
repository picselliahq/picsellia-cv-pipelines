"""Single-label classification data: COCO classification export -> (image, class)."""

from __future__ import annotations

import os
import random
from collections import Counter
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from utils.log import get_logger

log = get_logger()

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:  # noqa: ARG001 - DataLoader signature
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_label_maps(ds: Any) -> tuple[dict[int, str], dict[str, int]]:
    """id2label / label2id (0-based) from the labelmap of the train split."""
    id2label = dict(enumerate(ds.labelmap.keys()))
    return id2label, {v: k for k, v in id2label.items()}


def samples_from_coco(
    coco_data: dict[str, Any], images_dir: str, label2id: dict[str, int]
) -> list[tuple[str, int]]:
    """``(image path, class index)`` for every image that has a known label.

    The pipeline is single-label: when an image carries several different labels,
    the first one is kept and a warning gives the number of such images.
    """
    images = {img["id"]: img["file_name"] for img in coco_data.get("images", [])}
    names = {c["id"]: c["name"] for c in coco_data.get("categories", [])}
    per_image: dict[int, list[int]] = {}
    for ann in coco_data.get("annotations", []):
        name = names.get(ann.get("category_id"))
        if ann.get("image_id") in images and name in label2id:
            per_image.setdefault(ann["image_id"], []).append(label2id[name])
    samples, ambiguous = [], 0
    for image_id, classes in per_image.items():
        path = os.path.join(images_dir, images[image_id])
        if not os.path.isfile(path):
            continue
        ambiguous += len(set(classes)) > 1
        samples.append((path, classes[0]))
    if ambiguous:
        log.warning(
            "%d images have several different labels: only the first is used (single-label pipeline)",
            ambiguous,
        )
    return sorted(samples)


class ClassificationDataset(Dataset):
    """Images resized to ``image_size`` x ``image_size``, in [0, 1] (normalization is in the model)."""

    def __init__(
        self,
        samples: list[tuple[str, int]],
        image_size: int,
        train: bool = False,
        hflip_prob: float = 0.0,
        random_crop_scale: float = 0.0,
        color_jitter: float = 0.0,
    ) -> None:
        self.samples = samples
        steps: list[Any] = []
        if train and random_crop_scale > 0:
            steps.append(
                T.RandomResizedCrop(
                    (image_size, image_size), scale=(1 - random_crop_scale, 1.0)
                )
            )
        else:
            steps.append(T.Resize((image_size, image_size)))
        if train and hflip_prob > 0:
            steps.append(T.RandomHorizontalFlip(hflip_prob))
        if train and color_jitter > 0:
            steps.append(T.ColorJitter(color_jitter, color_jitter, color_jitter, 0.0))
        steps.append(T.ToTensor())
        self.transform = T.Compose(steps)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label


def class_counts(
    samples: list[tuple[str, int]], id2label: dict[int, str]
) -> dict[str, int]:
    counts = Counter(label for _, label in samples)
    return {id2label[i]: counts.get(i, 0) for i in sorted(id2label)}


def build_datasets(
    datasets: Any, label2id: dict[str, int], hp: Any
) -> tuple[ClassificationDataset, ClassificationDataset]:
    def samples(split: str) -> list[tuple[str, int]]:
        ds = datasets[split]
        return samples_from_coco(ds.coco_data, ds.images_dir, label2id)

    train_ds = ClassificationDataset(
        samples("train"),
        hp.image_size,
        train=True,
        hflip_prob=hp.hflip_prob,
        random_crop_scale=hp.random_crop_scale,
        color_jitter=hp.color_jitter,
    )
    val_ds = ClassificationDataset(samples("val"), hp.image_size)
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
