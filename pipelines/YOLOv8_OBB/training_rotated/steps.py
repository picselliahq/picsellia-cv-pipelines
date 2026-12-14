from picsellia.types.enums import LogType
from picsellia_cv_engine import Pipeline, step
from picsellia_cv_engine.core import CocoDataset, DatasetCollection
from picsellia_cv_engine.frameworks.ultralytics.model.model import UltralyticsModel
from picsellia_cv_engine.frameworks.ultralytics.services.model.logger.object_detection import (
    UltralyticsObjectDetectionLogger,
    UltralyticsObjectDetectionMetricMapping,
)
from utils.callbacks import UltralyticsObbCallbacks
from utils.data import prepare_obb_dataset
from utils.evaluation import run_test_split, upload_rotated_evaluations
from utils.training import ultralytics_train_kwargs


@step()
def train(
    picsellia_model: UltralyticsModel,
    picsellia_datasets: DatasetCollection[CocoDataset],
):
    context = Pipeline.get_active_context()
    hyperparameters = context.hyperparameters

    data_yaml_path = prepare_obb_dataset(picsellia_datasets=picsellia_datasets)

    yolo_model = picsellia_model.loaded_model

    callback_handler = UltralyticsObbCallbacks(
        experiment=context.experiment,
        logger=UltralyticsObjectDetectionLogger,
        metric_mapping=UltralyticsObjectDetectionMetricMapping(),
        model=picsellia_model,
        save_period=hyperparameters.save_period,
    )
    for event, fn in callback_handler.get_callbacks().items():
        yolo_model.add_callback(event, fn)

    yolo_model.train(
        data=data_yaml_path,
        project=picsellia_model.results_dir,
        name=picsellia_model.name,
        **ultralytics_train_kwargs(hyperparameters, context.augmentation_parameters),
    )

    picsellia_model.set_latest_run_dir()
    picsellia_model.set_trained_weights_path()
    if not picsellia_model.trained_weights_path:
        raise FileNotFoundError("Trained weights path could not be resolved.")
    picsellia_model.save_artifact_to_experiment(
        artifact_name="best-model",
        artifact_path=picsellia_model.trained_weights_path,
    )

    _evaluate_on_test_split(
        picsellia_model=picsellia_model,
        picsellia_datasets=picsellia_datasets,
        data_yaml_path=data_yaml_path,
    )


def _evaluate_on_test_split(
    picsellia_model: UltralyticsModel,
    picsellia_datasets: DatasetCollection[CocoDataset],
    data_yaml_path: str,
) -> None:
    test_dataset = picsellia_datasets.datasets.get("test")
    if test_dataset is None or not test_dataset.assets or not test_dataset.images_dir:
        print("ℹ️ No test split available — skipping final evaluation.")
        return

    context = Pipeline.get_active_context()
    result = run_test_split(
        yolo_model=picsellia_model.loaded_model,
        data_yaml_path=data_yaml_path,
        images_dir=test_dataset.images_dir,
        hyperparameters=context.hyperparameters,
        project_dir=picsellia_model.results_dir,
    )

    for name, value in result.values.items():
        context.experiment.log(name, value, LogType.VALUE)
    if result.table:
        context.experiment.log("test/metrics", result.table, LogType.TABLE)

    uploaded = upload_rotated_evaluations(
        experiment=context.experiment,
        dataset=test_dataset,
        predictions=result.predictions,
    )
    print(f"✅ Uploaded rotated-rectangle evaluations for {uploaded} test assets.")
