"""Configuration constants for AuraShield deepfake detector."""

import torch

# Audio processing
SAMPLE_RATE = 16000
TARGET_LENGTH = int(SAMPLE_RATE * 4.0)  # 4 seconds
N_LFCC = 60
TRIM_DB = 30

# Model inference
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FIXED_THRESHOLD = 0.06  # Prior-median decision threshold
NUM_MODELS = 3  # 3-seed ensemble

# Model paths (relative to project root)
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATHS = [os.path.join(PROJECT_ROOT, f"models/ens_seed{i}.pt") for i in range(NUM_MODELS)]

# LFCC feature extraction
LFCC_CONFIG = {
    "sample_rate": SAMPLE_RATE,
    "n_lfcc": N_LFCC,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160
}
