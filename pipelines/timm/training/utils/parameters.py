from picsellia.types.schemas import LogDataType
from picsellia_cv_engine.core.parameters import ExportParameters, HyperParameters


class TrainingHyperParameters(HyperParameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)
        # Data and model
        self.epochs = self.extract_parameter(["epochs"], expected_type=int, default=30)
        self.batch_size = self.extract_parameter(
            ["batch_size"], expected_type=int, default=32
        )
        self.image_size = self.extract_parameter(
            ["image_size"], expected_type=int, default=224
        )
        self.backbone = self.extract_parameter(
            ["backbone", "model_name", "model_backbone"],
            expected_type=str,
            default="convnext_tiny",
        )
        self.pretrained_backbone = self.extract_parameter(
            ["pretrained_backbone"], expected_type=bool, default=True
        )
        self.transfer_learning = self.extract_parameter(
            ["transfer_learning"], expected_type=bool, default=False
        )
        self.drop_rate = self.extract_parameter(
            ["drop_rate"], expected_type=float, default=0.0
        )
        self.seed = self.extract_parameter(["seed"], expected_type=int, default=0)
        # Optimisation
        self.learning_rate = self.extract_parameter(
            ["learning_rate", "lr"], expected_type=float, default=1e-4
        )
        self.weight_decay = self.extract_parameter(
            ["weight_decay"], expected_type=float, default=0.05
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
        self.warmup_epochs = self.extract_parameter(
            ["warmup_epochs"], expected_type=int, default=1
        )
        self.label_smoothing = self.extract_parameter(
            ["label_smoothing"], expected_type=float, default=0.1
        )
        self.clip_grad_norm = self.extract_parameter(
            ["clip_grad_norm"], expected_type=float, default=1.0
        )
        self.amp = self.extract_parameter(["amp"], expected_type=bool, default=True)
        # Augmentation (train split only)
        self.hflip_prob = self.extract_parameter(
            ["hflip_prob"], expected_type=float, default=0.5
        )
        self.random_crop_scale = self.extract_parameter(
            ["random_crop_scale"], expected_type=float, default=0.5
        )
        self.color_jitter = self.extract_parameter(
            ["color_jitter"], expected_type=float, default=0.2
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
            ["eval_batch_size"], expected_type=int, default=32
        )
        self.log_every = self.extract_parameter(
            ["log_every"], expected_type=int, default=0
        )


class TimmExportParameters(ExportParameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)
        self.export_format = self.extract_parameter(
            keys=["export_format"], expected_type=str, default="torchscript"
        )
