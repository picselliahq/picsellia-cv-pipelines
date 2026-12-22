"""Build a YOLOX-OBB model and load YOLOX checkpoints into it."""

import torch
import torch.nn as nn
from obb.head import YOLOXHeadOBB
from YOLOX.yolox.models import YOLOPAFPN, YOLOX
from YOLOX.yolox.utils import load_ckpt

# name: (depth, width, depthwise) as in YOLOX/exps/default
ARCHITECTURES = {
    "yolox-nano": (0.33, 0.25, True),
    "yolox-tiny": (0.33, 0.375, False),
    "yolox-s": (0.33, 0.50, False),
    "yolox-m": (0.67, 0.75, False),
    "yolox-l": (1.0, 1.0, False),
    "yolox-x": (1.33, 1.25, False),
}
IN_CHANNELS = [256, 512, 1024]


class YOLOXOBB(YOLOX):
    """YOLOX whose head returns its losses as a dict (``obb/head.py``)."""

    def forward(self, x, targets=None):
        fpn_outs = self.backbone(x)
        if self.training:
            assert targets is not None
            return self.head(fpn_outs, targets, x)
        return self.head(fpn_outs)


def build_obb_model(architecture: str, num_classes: int) -> YOLOXOBB:
    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. "
            f"Choose from: {', '.join(ARCHITECTURES)}"
        )
    depth, width, depthwise = ARCHITECTURES[architecture]
    backbone = YOLOPAFPN(depth, width, in_channels=IN_CHANNELS, depthwise=depthwise)
    head = YOLOXHeadOBB(
        num_classes, width=width, in_channels=IN_CHANNELS, depthwise=depthwise
    )
    model = YOLOXOBB(backbone, head)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps = 1e-3
            module.momentum = 0.03
    head.initialize_biases(1e-2)
    return model


def load_weights(model: YOLOXOBB, path: str) -> YOLOXOBB:
    """Load a YOLOX checkpoint (axis-aligned or OBB), skipping the tensors whose
    shape differs (the class branch when the labels differ) or that are
    missing (the angle branch of an axis-aligned checkpoint)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = (
        checkpoint.get("model", checkpoint)
        if isinstance(checkpoint, dict)
        else checkpoint
    )
    return load_ckpt(model, state)
