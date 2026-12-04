"""Shared configuration, deterministic seeding, and device utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

DEFAULT_BASE_MODEL = "KB/bert-base-swedish-cased"
ALT_MODERNBERT_MODEL = "AI-Sweden-Models/ModernBERT-base"


def set_seed(seed: int = SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    """Select the fastest available accelerator (CUDA, Apple MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
