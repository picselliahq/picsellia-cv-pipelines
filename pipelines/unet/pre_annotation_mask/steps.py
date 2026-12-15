import json
import os

from picsellia.exceptions import PicselliaError
from picsellia.types.enums import ImportAnnotationMode, InferenceType
from picsellia_cv_engine.core import CocoDataset, Model
from picsellia_cv_engine.core.contexts import PicselliaDatasetProcessingContext
from picsellia_cv_engine.decorators.pipeline_decorator import Pipeline
from picsellia_cv_engine.decorators.step_decorator import step
from utils.log import get_logger
from utils.model import load_predictor, resolve_device
from utils.processing import build_coco_predictions

log = get_logger()

ANNOTATION_MODES = {
    "keep": ImportAnnotationMode.KEEP,
    "replace": ImportAnnotationMode.REPLACE,
    "concatenate": ImportAnnotationMode.CONCATENATE,
}


@step
def get_model() -> Model:
    """Download the UNet checkpoint of the model version."""
    context: PicselliaDatasetProcessingContext = Pipeline.get_active_context()
    parameters = context.processing_parameters
    model_version = context.model_version

    if model_version.type not in (InferenceType.MASK, InferenceType.NOT_CONFIGURED):
        raise PicselliaError(
            f"Model version {model_version.name} is of type {model_version.type}: "
            "a UNet model version trained for MASK is expected."
        )

    model = Model(
        name=model_version.name,
        model_version=model_version,
        pretrained_weights_name=parameters.model_file_name,
    )
    model.download_model_weights(
        destination_dir=os.path.join(context.working_dir, "model")
    )
    if not model.pretrained_weights_path:
        available = [f.name for f in model_version.list_files()]
        raise FileNotFoundError(
            f"File '{parameters.model_file_name}' not found in model version "
            f"{model_version.name}. Available files: {available}. It must be the "
            "PyTorch checkpoint (`checkpoint-latest`) of the UNet training pipeline."
        )
    return model


@step
def load_model(model: Model) -> Model:
    """Rebuild the network from the checkpoint and put it on the device."""
    context: PicselliaDatasetProcessingContext = Pipeline.get_active_context()
    device = resolve_device(context.processing_parameters.device)
    predictor = load_predictor(model.pretrained_weights_path, device)
    model.set_loaded_model(predictor)
    log.info(
        "UNet loaded on %s | image_size=%d | classes: %s",
        device,
        predictor.model.image_size,
        list(predictor.id2label.values()),
    )
    return model


@step
def process(model: Model, dataset: CocoDataset) -> CocoDataset:
    """Predict a class mask per image and write them as a COCO file (RLE)."""
    context: PicselliaDatasetProcessingContext = Pipeline.get_active_context()
    parameters = context.processing_parameters
    if parameters.annotation_mode.lower() not in ANNOTATION_MODES:
        raise ValueError(
            f"Invalid annotation_mode '{parameters.annotation_mode}', "
            f"expected one of {list(ANNOTATION_MODES)}."
        )

    dataset_version = dataset.dataset_version
    if dataset_version.type == InferenceType.NOT_CONFIGURED:
        dataset_version.set_type(InferenceType.MASK)
        log.info("Dataset version type set to MASK")
    elif dataset_version.type != InferenceType.MASK:
        raise PicselliaError(
            f"Can't pre-annotate a {dataset_version.type} dataset version with a UNet "
            "MASK model: use a MASK (or not configured) dataset version."
        )

    assets = (
        list(dataset.assets) if dataset.assets else list(dataset_version.list_assets())
    )
    log.info("Pre-annotating %d assets", len(assets))

    coco = build_coco_predictions(
        predictor=model.loaded_model,
        assets=assets,
        images_dir=dataset.images_dir,
        confidence_threshold=parameters.confidence_threshold,
        min_mask_pixels=parameters.min_mask_pixels,
    )

    output_dir = os.path.join(context.working_dir, "annotations", "output")
    os.makedirs(output_dir, exist_ok=True)
    dataset.coco_file_path = os.path.join(output_dir, "pre_annotations.json")
    dataset.coco_data = coco
    with open(dataset.coco_file_path, "w") as f:
        json.dump(coco, f)
    return dataset


@step
def upload_annotations(dataset: CocoDataset) -> None:
    """Import the predicted masks, honoring `annotation_mode`."""
    context: PicselliaDatasetProcessingContext = Pipeline.get_active_context()
    if not dataset.coco_data or not dataset.coco_data["annotations"]:
        log.warning("No mask predicted: nothing to upload")
        return
    dataset.dataset_version.import_annotations_coco_file(
        file_path=dataset.coco_file_path,
        use_id=True,
        fail_on_asset_not_found=True,
        mode=ANNOTATION_MODES[context.processing_parameters.annotation_mode.lower()],
    )
    log.info("Pre-annotations uploaded")
