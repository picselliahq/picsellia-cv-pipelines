"""timm classifier, checkpoints and TorchScript export."""

from __future__ import annotations

import os
import tempfile
from typing import Any

import timm
import torch
import torch.nn.functional as F
from utils.data import IMAGENET_MEAN, IMAGENET_STD
from utils.log import get_logger

log = get_logger()


class Classifier(torch.nn.Module):
    """RGB images in [0, 1] of any size -> class logits.

    Resizing to ``image_size`` and normalization are inside the module, so callers
    (and the exported TorchScript model) never deal with them.
    """

    def __init__(self, net: torch.nn.Module, image_size: int, mean, std) -> None:
        super().__init__()
        self.net = net
        self.image_size = image_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always resize (a no-op at image_size): a conditional would be frozen by
        # torch.jit.trace.
        x = F.interpolate(
            x,
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return self.net((x - self.mean) / self.std)


class ExportWrapper(torch.nn.Module):
    """TorchScript output: class probabilities ``[B, num_classes]``."""

    def __init__(self, model: Classifier) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).softmax(dim=-1)


def build_model(
    backbone: str,
    num_classes: int,
    image_size: int,
    pretrained: bool,
    drop_rate: float = 0.0,
) -> Classifier:
    net = timm.create_model(
        backbone, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate
    )
    cfg = getattr(net, "pretrained_cfg", {}) or {}
    return Classifier(
        net,
        image_size,
        cfg.get("mean", IMAGENET_MEAN),
        cfg.get("std", IMAGENET_STD),
    )


def checkpoint_dict(
    model: torch.nn.Module, id2label: dict[int, str], image_size: int, backbone: str
) -> dict[str, Any]:
    return {
        "model_state_dict": model.state_dict(),
        "num_classes": len(id2label),
        "id2label": id2label,
        "image_size": image_size,
        "backbone": backbone,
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
        return None
    artifact.download(tmp_dir)
    return os.path.join(tmp_dir, artifact.filename)


def init_model(
    picsellia_model: Any, experiment: Any, hp: Any, num_classes: int
) -> Classifier:
    """A previous checkpoint if asked and compatible, else the timm pretrained weights."""
    if hp.transfer_learning:
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                path = _resolve_checkpoint(picsellia_model, experiment, tmp_dir)
                if path is None:
                    raise ValueError("no checkpoint found")
                checkpoint = torch.load(path, map_location="cpu")
            if checkpoint.get("backbone") != hp.backbone:
                raise ValueError(
                    f"backbone mismatch ({checkpoint.get('backbone')} vs {hp.backbone})"
                )
            model = build_model(
                hp.backbone,
                checkpoint["num_classes"],
                hp.image_size,
                False,
                hp.drop_rate,
            )
            log.info(
                "Starting from the checkpoint (transfer learning): %s",
                model.load_state_dict(checkpoint["model_state_dict"]),
            )
            if checkpoint["num_classes"] != num_classes:
                log.info(
                    "Checkpoint has %d classes, dataset has %d: classifier head re-initialized",
                    checkpoint["num_classes"],
                    num_classes,
                )
                model.net.reset_classifier(num_classes)
            return model
        except Exception:
            log.warning(
                "Transfer learning not possible, starting from the timm weights",
                exc_info=True,
            )
    log.info(
        "Starting from %s %s weights",
        hp.backbone,
        "pretrained" if hp.pretrained_backbone else "random",
    )
    return build_model(
        hp.backbone, num_classes, hp.image_size, hp.pretrained_backbone, hp.drop_rate
    )


def export_to_torchscript(model: Classifier, path: str, device: torch.device) -> None:
    wrapper = ExportWrapper(model).to(device).eval()
    example = torch.rand(1, 3, model.image_size, model.image_size, device=device)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, check_trace=False)
    traced.save(path)


def validate_torchscript(
    path: str, model: Classifier, image: torch.Tensor, device: torch.device
) -> dict[str, Any]:
    """Compare the exported model with the eager one on a real image (original size)."""
    loaded = torch.jit.load(path, map_location=device).eval()
    x = image.unsqueeze(0).to(device)
    with torch.no_grad():
        expected = ExportWrapper(model).to(device).eval()(x)
        got = loaded(x)
    max_diff = float((expected - got).abs().max().item())
    same_class = bool((expected.argmax(-1) == got.argmax(-1)).all().item())
    return {
        "status": "ok" if same_class and max_diff < 1e-3 else "mismatch",
        "max_abs_diff": round(max_diff, 6),
        "shape": list(got.shape),
    }
