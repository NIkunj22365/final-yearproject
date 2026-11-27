"""
StockVision AI — Chronological Sequence Builder for Recurrent Deep Learning
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Constructs 3D sequential tensors [samples, lookback, features] strictly preserving
chronological order with zero future lookahead.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd


def create_chronological_sequences(
    feature_matrix: np.ndarray,
    target_vector: np.ndarray,
    lookback: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Constructs backward-looking 3D feature sequences and aligned target values.

    Args:
        feature_matrix: 2D numpy array [n_timesteps, n_features].
        target_vector: 1D numpy array [n_timesteps] representing target at horizon h.
        lookback: Number of past trading sessions per sequence window.

    Returns:
        X_seq: 3D tensor of shape [n_samples, lookback, n_features]
        y_seq: 1D vector of shape [n_samples]
    """
    n_timesteps, n_features = feature_matrix.shape
    if n_timesteps < lookback:
        raise ValueError(
            f"Insufficient timesteps ({n_timesteps}) for lookback window of {lookback}."
        )

    # Number of valid sequences
    n_samples = n_timesteps - lookback + 1

    X_seq = np.empty((n_samples, lookback, n_features), dtype=np.float32)
    y_seq = np.empty((n_samples,), dtype=np.float32)

    for i in range(n_samples):
        # Window covers bars from i to i + lookback (strictly past bars)
        X_seq[i] = feature_matrix[i : i + lookback]
        # Target associated with the forecast origin at i + lookback - 1
        y_seq[i] = target_vector[i + lookback - 1]

    return X_seq, y_seq
