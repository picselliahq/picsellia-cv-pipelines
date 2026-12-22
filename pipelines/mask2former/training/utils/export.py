"""TorchScript export of Mask2Former and its check against the PyTorch model."""

from __future__ import annotations

import warnings
from typing import Any

import torch
from utils.log import get_logger

log = get_logger()

# Largest absolute difference tolerated between the TorchScript and the PyTorch logits.
# The class logits are of the order of 1-10; GPU kernels (TF32 convolutions) add a
# small noise, hence tolerances well above float32 rounding but far below anything
# that would change a prediction.
MAX_CLASS_LOGITS_DIFF = 1e-2
MAX_MASK_LOGITS_DIFF = 5e-2


class Mask2FormerTraceWrapper(torch.nn.Module):
    """Plain-tensor interface of Mask2Former, as TorchScript needs.

    Input: a normalized image batch ``[B, 3, S, S]``. Output: the raw logits
    ``(class_queries_logits [B, Q, num_classes + 1], masks_queries_logits [B, Q, S/4, S/4])``.
    The post-processing (scores, thresholds, one mask per instance) is not part of
    the graph: it is described in ``model-metadata``.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(pixel_values=pixel_values)
        return outputs.class_queries_logits, outputs.masks_queries_logits


def export_to_torchscript(
    model: torch.nn.Module,
    output_path: str,
    device: torch.device,
    image_size: int,
) -> str:
    """Trace the model on a ``image_size`` x ``image_size`` input and save it.

    The pipeline always feeds square, normalized images of that size, so the traced
    shapes are the ones used in practice. The model is left as it was found (mode and
    device).
    """
    was_training = model.training
    original_device = next(model.parameters()).device
    wrapper = Mask2FormerTraceWrapper(model).to(device).eval()
    example = torch.randn(1, 3, image_size, image_size, device=device)
    log.info(
        "Tracing the model with TorchScript (image_size=%d, %s)", image_size, device
    )
    try:
        with torch.no_grad(), warnings.catch_warnings():
            # Tracing emits dozens of TracerWarning lines about data-dependent shapes
            warnings.simplefilter("ignore")
            traced = torch.jit.trace(wrapper, example, strict=False)
        traced.save(output_path)
    finally:
        model.to(original_device).train(was_training)
    return output_path


def validate_torchscript(
    torchscript_path: str,
    model: torch.nn.Module,
    sample_pixels: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    """Compare the exported TorchScript with the PyTorch model on real preprocessed images.

    ``sample_pixels`` is a ``[B, 3, S, S]`` batch with the pipeline's preprocessing,
    so the check does not depend on any detection. It never raises on a mismatch: it
    returns a report with ``status`` ``ok`` or ``mismatch``.
    """
    was_training = model.training
    original_device = next(model.parameters()).device
    eager = Mask2FormerTraceWrapper(model).to(device).eval()
    traced = torch.jit.load(torchscript_path, map_location=device).eval()
    pixels = sample_pixels.to(device)
    try:
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            e_class, e_masks = eager(pixels)
            t_class, t_masks = traced(pixels)
    finally:
        model.to(original_device).train(was_training)

    report: dict[str, Any] = {
        "batch_shape": list(pixels.shape),
        "max_class_logits_diff": float((e_class - t_class).abs().max()),
        "max_mask_logits_diff": float((e_masks - t_masks).abs().max()),
        "same_top_class": bool((e_class.argmax(-1) == t_class.argmax(-1)).all().item()),
    }
    report["status"] = (
        "ok"
        if report["max_class_logits_diff"] <= MAX_CLASS_LOGITS_DIFF
        and report["max_mask_logits_diff"] <= MAX_MASK_LOGITS_DIFF
        and report["same_top_class"]
        else "mismatch"
    )
    return report
