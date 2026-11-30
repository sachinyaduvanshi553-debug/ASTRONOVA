"""
XGBoost Forecaster with Scientifically Derived Temporal Summary Features.
Extracts mean, std, min, max, delta, and linear slope over the 24-hour sequence.
"""

import os
import pickle
import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

logger = logging.getLogger(__name__)


def extract_temporal_summary_features(X_seq: np.ndarray, feature_names: List[str]) -> np.ndarray:
    """
    Transforms (N, 24, 16) sequence tensor into summary features:
    - Mean over 24h
    - Std over 24h
    - Min & Max over 24h
    - Final value at t
    - Delta (final - start)
    - Trend (slope proxy)
    Returns: (N, 16 * 7) feature matrix.
    """
    N, T, F = X_seq.shape
    means = np.mean(X_seq, axis=1)
    stds = np.std(X_seq, axis=1)
    mins = np.min(X_seq, axis=1)
    maxs = np.max(X_seq, axis=1)
    finals = X_seq[:, -1, :]
    deltas = finals - X_seq[:, 0, :]
    # Linear slope proxy: (mean of last 6h - mean of first 6h) / 18
    first_6h = np.mean(X_seq[:, :6, :], axis=1)
    last_6h = np.mean(X_seq[:, -6:, :], axis=1)
    slopes = (last_6h - first_6h) / 18.0

    summaries = np.concatenate([means, stds, mins, maxs, finals, deltas, slopes], axis=1)
    return summaries.astype(np.float32)


class SolarXGBoostForecaster:
    """
    Gradient Boosting Forecaster on Temporal Summary Statistics.
    """

    def __init__(
        self,
        feature_names: Optional[List[str]] = None,
        max_iter: int = 150,
        learning_rate: float = 0.05,
        max_depth: int = 6,
        class_weight: str = "balanced",
        random_state: int = 42,
    ):
        self.feature_names = feature_names or []
        self.model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_depth=max_depth,
            class_weight=class_weight,
            random_state=random_state,
        )
        self.is_fitted = False

    def fit(self, X_seq: np.ndarray, y: np.ndarray) -> "SolarXGBoostForecaster":
        """
        Fits on 24h temporal sequences.
        """
        X_flat = extract_temporal_summary_features(X_seq, self.feature_names)
        self.model.fit(X_flat, y.ravel())
        self.is_fitted = True
        logger.info("Fitted SolarXGBoostForecaster on %d samples.", len(X_flat))
        return self

    def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
        """
        Returns probability of positive flare class.
        """
        X_flat = extract_temporal_summary_features(X_seq, self.feature_names)
        probs = self.model.predict_proba(X_flat)[:, 1]
        return probs.astype(np.float32)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str) -> "SolarXGBoostForecaster":
        with open(filepath, "rb") as f:
            return pickle.load(f)
