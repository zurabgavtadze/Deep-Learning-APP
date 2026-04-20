"""Utility helpers."""

import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Choose GPU if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
