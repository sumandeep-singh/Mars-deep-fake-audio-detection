"""Inference pipeline: run ensemble and produce predictions."""

import numpy as np
import torch

from .config import DEVICE, FIXED_THRESHOLD
from .preprocessing import preprocess_clip


@torch.no_grad()
def predict(audio_path, models, threshold=FIXED_THRESHOLD):
    """
    Run inference on an audio clip using the 3-seed ensemble.
    
    Pipeline:
    1. Load and preprocess audio
    2. Forward through each model
    3. Apply sigmoid and average P(fake) across seeds
    4. Compare to threshold
    
    Args:
        audio_path: path to audio file
        models: list of AuraNet models (loaded and in eval mode)
        threshold: decision threshold for fake/real (default: 0.06)
        
    Returns:
        label: "REAL (human)" or "FAKE (AI-generated)"
        p_fake: ensemble average P(fake) ∈ [0, 1]
        per_model_scores: list of per-model P(fake) values
    """
    # Preprocess
    y = preprocess_clip(audio_path)
    
    # Convert to tensor on device
    x = torch.from_numpy(y[None]).to(DEVICE)  # (1, 64000)
    
    # Get per-model predictions
    per_model_scores = []
    for model in models:
        logit = model(x)  # (1,)
        p_fake = float(torch.sigmoid(logit).item())
        per_model_scores.append(p_fake)
    
    # Ensemble: average across seeds
    p_fake_ensemble = float(np.mean(per_model_scores))
    
    # Make decision
    label = "FAKE (AI-generated)" if p_fake_ensemble >= threshold else "REAL (human)"
    
    return label, p_fake_ensemble, per_model_scores


def get_confidence_score(p_fake, threshold=FIXED_THRESHOLD):
    """
    Map P(fake) to confidence ∈ [0, 1].
    
    - If p_fake >= threshold: confidence = how far into fake region (0.5 → 1.0)
    - If p_fake < threshold: confidence = how far into real region (0.5 → 1.0)
    
    Args:
        p_fake: predicted P(fake) from ensemble
        threshold: decision boundary
        
    Returns:
        confidence: value in [0, 1]
    """
    if p_fake >= threshold:
        # Distance into fake region [threshold, 1.0]
        conf = 0.5 + 0.5 * ((p_fake - threshold) / max(1e-6, 1 - threshold))
    else:
        # Distance into real region [0, threshold]
        conf = 0.5 + 0.5 * ((threshold - p_fake) / max(1e-6, threshold))
    
    return float(np.clip(conf, 0.0, 1.0))
