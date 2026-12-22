from picsellia.types.schemas import LogDataType
from picsellia_cv_engine.core.parameters import ExportParameters, HyperParameters


class TrainingHyperParameters(HyperParameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)
        # Data and model
        self.epochs = self.extract_parameter(["epochs"], expected_type=int, default=30)
        self.batch_size = self.extract_parameter(
            ["batch_size"], expected_type=int, default=8
        )
        self.image_size = self.extract_parameter(
            ["image_size"], expected_type=int, default=512
        )
        self.encoder = self.extract_parameter(
            ["encoder", "backbone", "model_backbone"],
            expected_type=str,
            default="resnet34",
        )
        self.pretrained_encoder = self.extract_parameter(
            ["pretrained_encoder"], expected_type=bool, default=True
        )
        self.transfer_learning = self.extract_parameter(
            ["transfer_learning"], expected_type=bool, default=False
        )
        self.seed = self.extract_parameter(["seed"], expected_type=int, default=0)
        # Optimisation
        self.learning_rate = self.extract_parameter(
            ["learning_rate", "lr"], expected_type=float, default=1e-3
        )
        self.weight_decay = self.extract_parameter(
            ["weight_decay"], expected_type=float, default=1e-4
        )
        self.lr_scheduler = self.extract_parameter(
            ["lr_scheduler"], expected_type=str, default="cosine"
        )
        self.lr_scheduler_step_size = self.extract_parameter(
            ["lr_scheduler_step_size", "step_size"], expected_type=int, default=10
        )
        self.lr_scheduler_gamma = self.extract_parameter(
            ["lr_scheduler_gamma", "gamma"], expected_type=float, default=0.1
        )
        self.dice_weight = self.extract_parameter(
            ["dice_weight"], expected_type=float, default=0.5
        )
        self.clip_grad_norm = self.extract_parameter(
            ["clip_grad_norm"], expected_type=float, default=1.0
        )
        self.amp = self.extract_parameter(["amp"], expected_type=bool, default=True)
        # Augmentation (train split only)
        self.hflip_prob = self.extract_parameter(
            ["hflip_prob"], expected_type=float, default=0.5
        )
        self.vflip_prob = self.extract_parameter(
            ["vflip_prob"], expected_type=float, default=0.0
        )
        # Model selection
        self.keep_best = self.extract_parameter(
            ["keep_best"], expected_type=bool, default=True
        )
        self.patience = self.extract_parameter(
            ["patience"], expected_type=int, default=0
        )
        # Evaluation and reporting
        self.eval_batch_size = self.extract_parameter(
            ["eval_batch_size"], expected_type=int, default=4
        )
        self.min_mask_pixels = self.extract_parameter(
            ["min_mask_pixels"], expected_type=int, default=16
        )
        self.overlay_images = self.extract_parameter(
            ["overlay_images"], expected_type=int, default=8
        )
        self.log_every = self.extract_parameter(
            ["log_every"], expected_type=int, default=0
        )


class UNetExportParameters(ExportParameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)
        self.export_format = self.extract_parameter(
            keys=["export_format"], expected_type=str, default="torchscript"
        )
