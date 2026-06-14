"""Audio preprocessing pipeline: load, normalize, and tile clips to 4 seconds."""

import numpy as np
import torch
import torchaudio
import librosa
import soundfile as sf

from .config import SAMPLE_RATE, TARGET_LENGTH, TRIM_DB


def load_audio_file(path):
    """
    Load audio from disk (supports .wav, .flac, .mp3).
    
    Args:
        path: file path
        
    Returns:
        wav: (n_samples,) audio waveform at 16 kHz, mono
        sr: sample rate
    """
    try:
        wav, sr = torchaudio.load(path)
    except Exception:
        # Fallback for unsupported formats
        y, sr = sf.read(path)
        wav = torch.tensor(
            np.asarray(y).T if np.ndim(y) > 1 else y
        ).float()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
    
    return wav, sr


def preprocess_clip(path, target_len=TARGET_LENGTH, sr=SAMPLE_RATE, trim_db=TRIM_DB):
    """
    Preprocess audio clip for inference:
    1. Load and resample to 16 kHz
    2. Convert to mono
    3. Trim silence
    4. Tile/crop to 4 seconds (removes duration/loudness data leakage)
    5. Peak normalize
    
    Args:
        path: audio file path
        target_len: target length in samples (default: 64,000 = 4 s at 16 kHz)
        sr: target sample rate (default: 16,000 Hz)
        trim_db: silence threshold in dB (default: 30)
        
    Returns:
        y: (target_len,) normalized, fixed-length audio array
    """
    # Load and convert to mono
    wav, fsr = load_audio_file(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    
    # Resample if needed
    if fsr != sr:
        wav = torchaudio.functional.resample(wav, fsr, sr)
    
    # Convert to numpy
    y = wav.squeeze(0).numpy().astype(np.float32)
    
    # Trim silence
    yt, _ = librosa.effects.trim(y, top_db=trim_db)
    
    # If trimmed clip is too short, use original
    if yt.size < sr * 0.25:
        yt = y
    
    # Tile (repeat) if shorter than target, else center-crop
    if yt.size < target_len:
        yt = np.tile(yt, int(np.ceil(target_len / yt.size)))
    
    # Center-crop to target length
    start = (yt.size - target_len) // 2
    yt = yt[start : start + target_len]
    
    # Peak normalize
    max_val = np.max(np.abs(yt))
    yt = yt / max_val if max_val > 0 else yt
    
    return yt.astype(np.float32)
