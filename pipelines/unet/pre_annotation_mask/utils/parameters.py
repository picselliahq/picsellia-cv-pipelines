from picsellia.types.schemas import LogDataType
from picsellia_cv_engine.core.parameters import Parameters


class ProcessingParameters(Parameters):
    def __init__(self, log_data: LogDataType):
        super().__init__(log_data=log_data)

        # Name of the model version file holding the PyTorch checkpoint written by the
        # UNet training pipeline (the `checkpoint-latest` artifact).
        self.model_file_name = self.extract_parameter(
            ["model_file_name"], expected_type=str, default="checkpoint-latest"
        )
        # "cuda" (or "cuda:1") fails when no GPU is available: there is no silent CPU
        # fallback. Set "cpu" explicitly to run on the CPU.
        self.device = self.extract_parameter(
            ["device"], expected_type=str, default="cuda"
        )
        # A pixel whose best class probability is below this value is background.
        # 0 keeps the plain argmax, which is what the training evaluation scores.
        self.confidence_threshold = self.extract_parameter(
            ["confidence_threshold"], expected_type=float, default=0.0
        )
        # Smallest class mask (in pixels) that is kept.
        self.min_mask_pixels = self.extract_parameter(
            ["min_mask_pixels"], expected_type=int, default=16
        )
        # What to do with the assets that already have annotations:
        # "keep" (skip them), "replace" (overwrite) or "concatenate" (add).
        self.annotation_mode = self.extract_parameter(
            ["annotation_mode"], expected_type=str, default="keep"
        )
