"""ONNX export, as in ``yoloX/training/utils/steps_utils.py``.

The exported graph is the head without the final decoding: its output is
``(batch, anchors, 6 + num_classes)`` with raw ``tx, ty, tw, th`` (decode them
with the grids and strides 8/16/32 as YOLOX does), the angle already in
degrees in ``[-90, 90)``, then the objectness and class scores (sigmoid).
"""

import copy
import os

import torch


def export_to_onnx(
    model: torch.nn.Module,
    output_path: str,
    image_size: int,
    enable_dynamic_axis: bool = False,
) -> str:
    from YOLOX.yolox.models.network_blocks import SiLU
    from YOLOX.yolox.utils import replace_module

    export_model = copy.deepcopy(model).cpu()
    export_model = replace_module(export_model, torch.nn.SiLU, SiLU)
    export_model.head.decode_in_inference = False
    export_model.eval()

    dynamic_axes = (
        {"input": {0: "batch_size"}, "output_yolox_obb": {0: "batch_size"}}
        if enable_dynamic_axis
        else None
    )
    torch.onnx.export(
        export_model,
        torch.randn(1, 3, image_size, image_size),
        output_path,
        input_names=["input"],
        output_names=["output_yolox_obb"],
        dynamic_axes=dynamic_axes,
    )
    _inline_onnx_external_data(output_path)
    return output_path


def _inline_onnx_external_data(onnx_path: str) -> None:
    """Make the .onnx file self-contained: with torch>=2.9 the exporter writes
    the weights to a sibling ``.onnx.data`` file, and only the .onnx is
    uploaded."""
    import onnx
    from onnx.external_data_helper import uses_external_data

    model = onnx.load(onnx_path)
    onnx.save(model, onnx_path, save_as_external_data=False)
    external_data_path = f"{onnx_path}.data"
    if os.path.isfile(external_data_path):
        os.remove(external_data_path)
    reloaded = onnx.load(onnx_path, load_external_data=False)
    external = [t.name for t in reloaded.graph.initializer if uses_external_data(t)]
    if external:
        raise RuntimeError(
            f"ONNX export still references external data for {len(external)} tensors "
            f"(e.g. {external[0]}); the uploaded model would be unusable."
        )
