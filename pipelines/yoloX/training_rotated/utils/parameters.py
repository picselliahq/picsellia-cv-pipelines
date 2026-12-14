from picsellia.types.schemas import LogDataType
from picsellia_cv_engine.core.parameters import (
    AugmentationParameters,
    ExportParameters,
    HyperParameters,
)


class TrainingHyperParameters(HyperParameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)
        self.architecture = self.extract_parameter(
            ["architecture", "model_architecture"], expected_type=str, default="yolox-s"
        )
        self.epochs = self.extract_parameter(["epochs"], expected_type=int, default=100)
        self.batch_size = self.extract_parameter(
            ["batch_size"], expected_type=int, default=8
        )
        self.image_size = self.extract_parameter(
            ["image_size"], expected_type=int, default=640
        )
        # Per image, as YOLOX's basic_lr_per_img: the SGD rate is lr * batch_size
        self.learning_rate = self.extract_parameter(
            ["learning_rate", "lr"], expected_type=float, default=0.01 / 64
        )
        self.warmup_epochs = self.extract_parameter(
            ["warmup_epochs"], expected_type=int, default=5
        )
        self.no_aug_epochs = self.extract_parameter(
            ["no_aug_epochs"], expected_type=int, default=15
        )
        self.eval_interval = self.extract_parameter(
            ["eval_interval"], expected_type=int, default=5
        )
        self.device = self.extract_parameter(
            ["device"], expected_type=str, default="auto"
        )
        self.workers = self.extract_parameter(["workers"], expected_type=int, default=4)
        self.amp = self.extract_parameter(["amp"], expected_type=bool, default=True)
        self.ema = self.extract_parameter(["ema"], expected_type=bool, default=True)
        self.seed = self.extract_parameter(["seed"], expected_type=int, default=0)
        self.nms_threshold = self.extract_parameter(
            ["nms_threshold", "nms_thre"], expected_type=float, default=0.45
        )
        # Rectangles under this score are not uploaded as evaluations (the test
        # metrics are computed with every prediction above 0.01)
        self.prediction_confidence = self.extract_parameter(
            ["prediction_confidence", "confidence_threshold"],
            expected_type=float,
            default=0.25,
        )
        self.transfer_learning = self.extract_parameter(
            ["transfer_learning"], expected_type=bool, default=False
        )


class OBBAugmentationParameters(AugmentationParameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)
        self.mosaic_prob = self.extract_parameter(
            ["mosaic_prob", "mosaic"], expected_type=float, default=1.0
        )
        self.degrees = self.extract_parameter(
            ["degrees"], expected_type=float, default=10.0
        )
        self.translate = self.extract_parameter(
            ["translate"], expected_type=float, default=0.1
        )
        self.scale_min = self.extract_parameter(
            ["scale_min"], expected_type=float, default=0.5
        )
        self.scale_max = self.extract_parameter(
            ["scale_max"], expected_type=float, default=1.5
        )
        self.flip_lr = self.extract_parameter(
            ["flip_lr", "fliplr"], expected_type=float, default=0.5
        )
        self.flip_ud = self.extract_parameter(
            ["flip_ud", "flipud"], expected_type=float, default=0.5
        )
        self.hsv_prob = self.extract_parameter(
            ["hsv_prob"], expected_type=float, default=1.0
        )


class YOLOXExportParameters(ExportParameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)
        self.enable_dynamic_axis = self.extract_parameter(
            ["enable_dynamic_axis"], expected_type=bool, default=False
        )
