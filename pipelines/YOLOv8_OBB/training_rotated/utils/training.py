from typing import Any


def ultralytics_train_kwargs(
    hyperparameters, augmentation_parameters
) -> dict[str, Any]:
    """Arguments of ``YOLO.train`` built from the pipeline parameters, except
    ``data``, ``project`` and ``name``. Shared by the pipeline and ``offline/``."""
    return {
        # Core
        "epochs": hyperparameters.epochs,
        "time": hyperparameters.time,
        "patience": hyperparameters.patience,
        "batch": hyperparameters.batch_size,
        "imgsz": hyperparameters.image_size,
        "save": True,
        "save_period": hyperparameters.save_period,
        "cache": hyperparameters.cache,
        "device": hyperparameters.device,
        "workers": hyperparameters.workers,
        "exist_ok": True,
        "pretrained": True,
        # Optimizer / schedule
        "optimizer": hyperparameters.optimizer,
        "seed": hyperparameters.seed,
        "deterministic": hyperparameters.deterministic,
        "single_cls": hyperparameters.single_cls,
        "rect": hyperparameters.rect,
        "cos_lr": hyperparameters.cos_lr,
        "close_mosaic": hyperparameters.close_mosaic,
        "amp": hyperparameters.amp,
        "fraction": hyperparameters.fraction,
        "profile": hyperparameters.profile,
        "freeze": hyperparameters.freeze,
        "lr0": hyperparameters.lr0,
        "lrf": hyperparameters.lrf,
        "momentum": hyperparameters.momentum,
        "weight_decay": hyperparameters.weight_decay,
        "warmup_epochs": hyperparameters.warmup_epochs,
        "warmup_momentum": hyperparameters.warmup_momentum,
        "warmup_bias_lr": hyperparameters.warmup_bias_lr,
        # Loss gains
        "box": hyperparameters.box,
        "cls": hyperparameters.cls,
        "dfl": hyperparameters.dfl,
        "label_smoothing": hyperparameters.label_smoothing,
        "nbs": hyperparameters.nbs,
        "dropout": hyperparameters.dropout,
        "val": hyperparameters.validate,
        "plots": hyperparameters.plots,
        # Augmentations
        "hsv_h": augmentation_parameters.hsv_h,
        "hsv_s": augmentation_parameters.hsv_s,
        "hsv_v": augmentation_parameters.hsv_v,
        "degrees": augmentation_parameters.degrees,
        "translate": augmentation_parameters.translate,
        "scale": augmentation_parameters.scale,
        "shear": augmentation_parameters.shear,
        "perspective": augmentation_parameters.perspective,
        "flipud": augmentation_parameters.flipud,
        "fliplr": augmentation_parameters.fliplr,
        "bgr": augmentation_parameters.bgr,
        "mosaic": augmentation_parameters.mosaic,
        "mixup": augmentation_parameters.mixup,
        "copy_paste": augmentation_parameters.copy_paste,
        "auto_augment": augmentation_parameters.auto_augment,
        "erasing": augmentation_parameters.erasing,
        "crop_fraction": augmentation_parameters.crop_fraction,
    }
