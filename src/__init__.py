"""AuraShield: 3-seed LFCC ensemble for deepfake audio detection."""

from .config import DEVICE, FIXED_THRESHOLD, SAMPLE_RATE, TARGET_LENGTH, N_LFCC, MODEL_PATHS
from .model import AuraNet, load_ensemble_models
from .preprocessing import preprocess_clip
from .inference import predict, get_confidence_score

__version__ = "1.0.0"
__all__ = [
    "AuraNet",
    "load_ensemble_models",
    "preprocess_clip",
    "predict",
    "get_confidence_score",
    "DEVICE",
    "FIXED_THRESHOLD",
]
