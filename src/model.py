"""AuraNet: 3-seed LFCC ensemble for deepfake audio detection."""

import torch
import torch.nn as nn
import torchaudio

from .config import SAMPLE_RATE, N_LFCC, LFCC_CONFIG, DEVICE


class AuraNet(nn.Module):
    """
    Compact CNN classifier for deepfake audio detection.
    
    Architecture:
    - LFCC feature extraction (artefact-focused)
    - Delta and delta-delta features
    - 4 convolutional blocks with batch norm and max pooling
    - Global max pooling + dropout
    - Binary classification head
    """
    
    def __init__(self, n_lfcc=N_LFCC):
        super().__init__()
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=SAMPLE_RATE,
            n_lfcc=n_lfcc,
            speckwargs={
                "n_fft": LFCC_CONFIG["n_fft"],
                "win_length": LFCC_CONFIG["win_length"],
                "hop_length": LFCC_CONFIG["hop_length"]
            }
        )
        self.bn0 = nn.BatchNorm2d(3)
        
        def conv_block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            )
        
        self.body = nn.Sequential(
            conv_block(3, 16),
            conv_block(16, 32),
            conv_block(32, 64),
            conv_block(64, 128)
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)
    
    def forward(self, wave):
        """
        Forward pass: wave -> LFCC+deltas -> CNN -> P(fake).
        
        Args:
            wave: (batch, n_samples) audio waveform
            
        Returns:
            logits: (batch,) pre-sigmoid scores
        """
        x = self.lfcc(wave)
        
        # Compute delta and delta-delta
        d1 = torchaudio.functional.compute_deltas(x)
        d2 = torchaudio.functional.compute_deltas(d1)
        
        # Stack into 3-channel feature map
        x = torch.stack([x, d1, d2], dim=1)
        x = self.bn0(x)
        
        # CNN backbone
        x = self.body(x)
        
        # Global max pooling + dropout
        x = torch.amax(x, dim=(2, 3))
        x = self.dropout(x)
        
        # Binary classification
        return self.fc(x).squeeze(1)


def load_ensemble_models(model_paths, device=DEVICE):
    """
    Load a 3-seed ensemble of trained models.
    
    Args:
        model_paths: list of paths to .pt checkpoints
        device: torch device (cuda/cpu)
        
    Returns:
        list of AuraNet models in eval mode
    """
    models = []
    for path in model_paths:
        model = AuraNet()
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint)
        model.eval().to(device)
        models.append(model)
    return models
