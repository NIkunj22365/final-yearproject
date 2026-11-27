"""
StockVision AI — Common Forecasting Model Interface
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Defines the abstract base model class and metadata schema to guarantee
a uniform interface across ARIMA, Random Forest, XGBoost, and neural models.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

import config


@dataclass
class ModelMetadata:
    """Standardized metadata tracked for every trained model artifact."""
    model_name: str
    ticker: str
    horizon: int
    target_col: str
    train_start_date: str
    train_end_date: str
    feature_names: List[str]
    hyperparameters: Dict[str, Any]
    training_timestamp: str
    software_versions: Dict[str, str]
    artifact_path: Optional[str] = None
    scaler_path: Optional[str] = None
    train_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def resolve_artifact_path(self, fallback_dir: Optional[Path] = None) -> Optional[Path]:
        """Resolves artifact path portably across Windows, Linux, and Colab."""
        if not self.artifact_path:
            return None
        pth = Path(self.artifact_path)
        candidates = [
            pth,
            config.PROJECT_ROOT / pth,
            (fallback_dir or config.MODELS_DIR) / pth.name,
        ]
        for c in candidates:
            if c.exists():
                return c
        return (fallback_dir or config.MODELS_DIR) / pth.name

    def resolve_scaler_path(self, fallback_dir: Optional[Path] = None) -> Optional[Path]:
        """Resolves scaler path portably across Windows, Linux, and Colab."""
        if not self.scaler_path:
            return None
        pth = Path(self.scaler_path)
        candidates = [
            pth,
            config.PROJECT_ROOT / pth,
            (fallback_dir or config.SCALERS_DIR) / pth.name,
        ]
        for c in candidates:
            if c.exists():
                return c
        return (fallback_dir or config.SCALERS_DIR) / pth.name

    def save(self, path: Path) -> None:
        d = self.to_dict()
        if d.get("artifact_path"):
            try:
                p = Path(d["artifact_path"])
                if p.is_absolute() and config.PROJECT_ROOT in p.parents:
                    d["artifact_path"] = p.relative_to(config.PROJECT_ROOT).as_posix()
                elif p.is_absolute():
                    d["artifact_path"] = f"artifacts/models/{p.name}"
            except Exception:
                pass
        if d.get("scaler_path"):
            try:
                p = Path(d["scaler_path"])
                if p.is_absolute() and config.PROJECT_ROOT in p.parents:
                    d["scaler_path"] = p.relative_to(config.PROJECT_ROOT).as_posix()
                elif p.is_absolute():
                    d["scaler_path"] = f"artifacts/scalers/{p.name}"
            except Exception:
                pass
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> ModelMetadata:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


class BaseForecastModel(ABC):
    """
    Abstract Base Class for all forecasting models in StockVision AI.
    """

    def __init__(self, ticker: str, horizon: int, model_name: str) -> None:
        self.ticker = ticker
        self.horizon = horizon
        self.model_name = model_name
        self.metadata: Optional[ModelMetadata] = None
        self.is_fitted: bool = False

    @abstractmethod
    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        **kwargs: Any,
    ) -> BaseForecastModel:
        """
        Fit the model on chronological training data.
        Must strictly fit any preprocessing/scalers on train_df only.
        """
        pass

    @abstractmethod
    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """
        Produce predictions on new observations.
        Returns 1D numpy array of predicted target values.
        """
        pass

    @abstractmethod
    def save(self, directory: Path) -> Path:
        """
        Persist model weights and fitted scalers.
        Returns the path to the saved artifact.
        """
        pass

    @classmethod
    @abstractmethod
    def load(cls, artifact_path: Path) -> BaseForecastModel:
        """
        Load a serialized model and its accompanying scaler/metadata.
        """
        pass

    def get_metadata(self) -> Optional[ModelMetadata]:
        return self.metadata
