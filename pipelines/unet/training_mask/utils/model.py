"""UNet model (segmentation_models_pytorch), checkpoints and TorchScript export."""

from __future__ import annotations

import os
import tempfile
from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from utils.log import get_logger

log = get_logger()

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class UNetSegmenter(torch.nn.Module):
    """Takes RGB images in [0, 1] of any size, returns per-class logits at that size.

    The image is resized to ``image_size`` x ``image_size`` and normalized inside the
    module, the logits are resized back, so callers never deal with the resolution.
    """

    def __init__(self, net: torch.nn.Module, image_size: int, num_classes: int) -> None:
        super().__init__()
        self.net = net
        self.image_size = image_size
        self.num_classes = num_classes
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always resize (a no-op at image_size): a conditional would be frozen by
        # torch.jit.trace and the exported model would only accept image_size inputs.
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


class ExportWrapper(torch.nn.Module):
    """TorchScript output: the class map, int64 ``[B, H, W]`` (0 is the background)."""

    def __init__(self, model: UNetSegmenter) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).argmax(dim=1)


def build_model(
    encoder: str, num_classes: int, image_size: int, pretrained_encoder: bool
) -> UNetSegmenter:
    """``num_classes`` includes the background."""
    if image_size % 32 != 0:
        raise ValueError(f"image_size must be a multiple of 32 (got {image_size}).")
    net = smp.Unet(
        encoder_name=encoder,
        encoder_weights="imagenet" if pretrained_encoder else None,
        in_channels=3,
        classes=num_classes,
    )
    return UNetSegmenter(net, image_size, num_classes)


def checkpoint_dict(
    model: torch.nn.Module,
    id2label: dict[int, str],
    image_size: int,
    encoder: str,
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "num_classes": len(id2label) + 1,
        "id2label": id2label,
        "image_size": image_size,
        "encoder": encoder,
    }


def _resolve_checkpoint(
    picsellia_model: Any, experiment: Any, tmp_dir: str
) -> str | None:
    path = getattr(picsellia_model, "pretrained_weights_path", None)
    if path and os.path.isfile(path):
        log.info("Checkpoint: model version weights (%s)", path)
        return path
    artifact = next(
        (a for a in experiment.list_artifacts() if a.name == "checkpoint-latest"),
        None,
    )
    if artifact is None:
        log.warning("No checkpoint-latest in the model version nor in the experiment")
        return None
    artifact.download(tmp_dir)
    return os.path.join(tmp_dir, artifact.filename)


def init_model(
    picsellia_model: Any, experiment: Any, hp: Any, num_classes: int
) -> UNetSegmenter:
    """Model to train: a previous checkpoint if asked and compatible, else ImageNet encoder."""
    if hp.transfer_learning:
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                path = _resolve_checkpoint(picsellia_model, experiment, tmp_dir)
                checkpoint = (
                    torch.load(path, map_location="cpu") if path is not None else None
                )
            if checkpoint is None:
                raise ValueError("no checkpoint found")
            if checkpoint.get("encoder") != hp.encoder:
                raise ValueError(
                    f"encoder mismatch ({checkpoint.get('encoder')} vs {hp.encoder})"
                )
            model = build_model(hp.encoder, num_classes, hp.image_size, False)
            state = checkpoint["model_state_dict"]
            if checkpoint["num_classes"] != num_classes:
                log.info(
                    "Checkpoint has %d classes, dataset has %d: segmentation head re-initialized",
                    checkpoint["num_classes"],
                    num_classes,
                )
                state = {k: v for k, v in state.items() if "segmentation_head" not in k}
            missing = model.load_state_dict(state, strict=False)
            log.info("Starting from the checkpoint (transfer learning): %s", missing)
            return model
        except Exception:
            log.warning(
                "Transfer learning not possible, starting from the ImageNet encoder",
                exc_info=True,
            )
    log.info(
        "Starting from %s encoder weights",
        "ImageNet" if hp.pretrained_encoder else "random",
    )
    return build_model(hp.encoder, num_classes, hp.image_size, hp.pretrained_encoder)


def export_to_torchscript(
    model: UNetSegmenter, path: str, device: torch.device
) -> None:
    """Trace the model; the result accepts any image size."""
    wrapper = ExportWrapper(model).to(device).eval()
    example = torch.rand(1, 3, model.image_size, model.image_size, device=device)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, check_trace=False)
    traced.save(path)


def validate_torchscript(
    path: str, model: UNetSegmenter, image: torch.Tensor, device: torch.device
) -> dict[str, Any]:
    """Compare the exported model with the eager one on a real image (original size)."""
    loaded = torch.jit.load(path, map_location=device).eval()
    x = image.unsqueeze(0).to(device)
    with torch.no_grad():
        expected = ExportWrapper(model).to(device).eval()(x)
        got = loaded(x)
    agreement = float((expected == got).float().mean().item())
    return {
        "status": "ok" if agreement > 0.99 else "mismatch",
        "pixel_agreement": round(agreement, 5),
        "shape": list(got.shape),
    }
