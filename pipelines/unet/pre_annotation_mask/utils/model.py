"""UNet inference: rebuild the network from a training checkpoint and predict masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image
from pycocotools import mask as mask_utils

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CHECKPOINT_KEYS = (
    "model_state_dict",
    "num_classes",
    "id2label",
    "image_size",
    "encoder",
)


class UNetSegmenter(torch.nn.Module):
    """Takes RGB images in [0, 1] of any size, returns per-class logits at that size.

    Same module as the training pipeline (``net`` + resize + normalization inside), so
    the checkpoint state dict loads as it is.
    """

    def __init__(self, net: torch.nn.Module, image_size: int, num_classes: int) -> None:
        super().__init__()
        self.net = net
        self.image_size = image_size
        self.num_classes = num_classes
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2], x.shape[-1]
        x = F.interpolate(
            x,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        logits = self.net((x - self.mean) / self.std)
        return F.interpolate(
            logits, size=(height, width), mode="bilinear", align_corners=False
        )


@dataclass
class ClassMask:
    label: str
    mask: np.ndarray  # (H, W) bool
    score: float  # mean probability of the class over the mask


@dataclass
class UNetPredictor:
    model: UNetSegmenter
    id2label: dict[int, str]  # 0-based, class index k + 1 in the class map
    device: torch.device

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        confidence_threshold: float = 0.0,
        min_pixels: int = 1,
    ) -> list[ClassMask]:
        """One binary mask per predicted class (background excluded)."""
        x = torch.from_numpy(np.asarray(image.convert("RGB")).copy())
        x = x.permute(2, 0, 1).float().div(255).unsqueeze(0).to(self.device)
        probs = self.model(x).softmax(1)[0]
        confidence, class_map = probs.max(0)
        if confidence_threshold > 0:
            class_map = torch.where(
                confidence >= confidence_threshold,
                class_map,
                torch.zeros_like(class_map),
            )
        out: list[ClassMask] = []
        for class_id in torch.unique(class_map).tolist():
            if class_id == 0:
                continue
            mask = class_map == class_id
            if int(mask.sum()) < min_pixels:
                continue
            out.append(
                ClassMask(
                    label=self.id2label[class_id - 1],
                    mask=mask.cpu().numpy(),
                    score=float(probs[class_id][mask].mean()),
                )
            )
        return out


def resolve_device(requested: str) -> torch.device:
    """Use exactly the requested device: a CUDA request fails without a GPU.

    There is no silent CPU fallback; the CPU is used only when ``device="cpu"`` is set.
    """
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"device={requested!r} requested but no CUDA GPU is available. "
            'Set device="cpu" to run on the CPU explicitly.'
        )
    return device


def load_predictor(checkpoint_path: str, device: torch.device) -> UNetPredictor:
    """Rebuild the UNet from a ``checkpoint-latest`` file of the training pipeline."""
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    missing = [k for k in CHECKPOINT_KEYS if k not in checkpoint]
    if missing:
        raise ValueError(
            f"{checkpoint_path} is not a UNet training checkpoint (missing {missing})."
        )
    if checkpoint["image_size"] % 32 != 0:
        raise ValueError(
            f"Invalid image_size in checkpoint: {checkpoint['image_size']}"
        )
    net = smp.Unet(
        encoder_name=checkpoint["encoder"],
        encoder_weights=None,
        in_channels=3,
        classes=checkpoint["num_classes"],
    )
    model = UNetSegmenter(net, checkpoint["image_size"], checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    id2label = {int(i): name for i, name in checkpoint["id2label"].items()}
    return UNetPredictor(model=model, id2label=id2label, device=device)


def encode_mask_rle(binary_mask: np.ndarray) -> dict[str, Any]:
    """COCO compressed RLE (column-major) of a boolean mask."""
    rle = mask_utils.encode(np.asfortranarray(binary_mask.astype(np.uint8)))
    return {
        "size": [int(s) for s in rle["size"]],
        "counts": rle["counts"].decode("utf-8"),
    }
