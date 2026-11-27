"""
StockVision AI — Recurrent Deep Learning Forecasting Models (LSTM & GRU)
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Implements LSTM and GRU neural architectures using TensorFlow/Keras.
Features strictly chronological 3D tensor sequences, train-only feature & target scaling,
early stopping on validation data, and comprehensive artifact serialization.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

import config
from src.models.base import BaseForecastModel, ModelMetadata
from src.models.sequence_utils import create_chronological_sequences

logger = logging.getLogger(__name__)


def build_keras_recurrent_network(
    model_type: str,
    lookback: int,
    n_features: int,
    units: int = 32,
    dropout: float = 0.2,
    learning_rate: float = 0.001,
) -> Any:
    """Builds and compiles an LSTM or GRU Keras Sequential network."""
    import tensorflow as tf
    from tensorflow.keras import layers, models, optimizers

    tf.random.set_seed(config.RANDOM_SEED)

    model = models.Sequential()
    model.add(layers.Input(shape=(lookback, n_features)))

    if model_type.upper() == "LSTM":
        model.add(layers.LSTM(units=units, return_sequences=False))
    elif model_type.upper() == "GRU":
        model.add(layers.GRU(units=units, return_sequences=False))
    else:
        raise ValueError(f"Unsupported recurrent model type: {model_type}")

    model.add(layers.Dropout(dropout))
    model.add(layers.Dense(16, activation="relu"))
    model.add(layers.Dense(1))

    opt = optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=opt, loss="mse", metrics=["mae"])
    return model


class BaseRecurrentForecastModel(BaseForecastModel):
    """Base class for LSTM and GRU forecasting models."""

    def __init__(
        self,
        ticker: str,
        horizon: int,
        model_name: str,
        lookback: int = 20,
        units: int = 32,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        epochs: int = 25,
        batch_size: int = 32,
    ) -> None:
        super().__init__(ticker=ticker, horizon=horizon, model_name=model_name)
        self.lookback = lookback
        self.units = units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size

        self.keras_model: Optional[Any] = None
        self.feature_scaler: Optional[StandardScaler] = None
        self.target_scaler: Optional[StandardScaler] = None
        self.feature_cols: List[str] = []
        self.target_col: str = f"target_price_{horizon}d"
        self.training_history: Dict[str, List[float]] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: Optional[str] = None,
        val_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> BaseRecurrentForecastModel:
        """
        Fit feature scaler, target scaler, and recurrent network.
        """
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping

        if train_df.empty:
            raise ValueError(f"Training dataset is empty for {self.ticker}.")

        self.feature_cols = feature_cols
        self.target_col = target_col or f"target_price_{self.horizon}d"

        # Drop NaNs
        clean_train = train_df.dropna(subset=self.feature_cols + [self.target_col]).copy()
        if len(clean_train) <= self.lookback:
            raise ValueError(
                f"Insufficient training observations ({len(clean_train)}) for lookback {self.lookback}."
            )

        X_train_raw = clean_train[self.feature_cols].values
        y_train_raw = clean_train[[self.target_col]].values

        # 1. Fit Scalers STRICTLY on training data
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        X_train_scaled = self.feature_scaler.fit_transform(X_train_raw)
        y_train_scaled = self.target_scaler.fit_transform(y_train_raw).ravel()

        # 2. Build 3D Chronological Sequences
        X_train_seq, y_train_seq = create_chronological_sequences(
            feature_matrix=X_train_scaled,
            target_vector=y_train_scaled,
            lookback=self.lookback,
        )

        validation_data = None
        callbacks = []

        if val_df is not None and not val_df.empty:
            clean_val = val_df.dropna(subset=self.feature_cols + [self.target_col]).copy()
            if len(clean_val) > self.lookback:
                # Transform validation data using pre-fitted scalers
                X_val_scaled = self.feature_scaler.transform(clean_val[self.feature_cols].values)
                y_val_scaled = self.target_scaler.transform(clean_val[[self.target_col]].values).ravel()
                X_val_seq, y_val_seq = create_chronological_sequences(
                    feature_matrix=X_val_scaled,
                    target_vector=y_val_scaled,
                    lookback=self.lookback,
                )
                validation_data = (X_val_seq, y_val_seq)
                callbacks.append(EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True))

        # 3. Build & Train Keras Model
        self.keras_model = build_keras_recurrent_network(
            model_type=self.model_name,
            lookback=self.lookback,
            n_features=len(self.feature_cols),
            units=self.units,
            dropout=self.dropout,
            learning_rate=self.learning_rate,
        )

        logger.info(
            f"Training {self.model_name} for {self.ticker} horizon {self.horizon}d "
            f"({len(X_train_seq)} sequence samples, lookback={self.lookback})..."
        )

        hist = self.keras_model.fit(
            X_train_seq,
            y_train_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=0,
            shuffle=False,  # Preserve sequential order
        )

        self.training_history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
        self.is_fitted = True

        # In-sample evaluation
        train_preds_scaled = self.keras_model.predict(X_train_seq, verbose=0)
        train_preds = self.target_scaler.inverse_transform(train_preds_scaled).ravel()
        actual_targets = self.target_scaler.inverse_transform(y_train_seq.reshape(-1, 1)).ravel()
        train_mae = float(np.mean(np.abs(train_preds - actual_targets)))

        # Metadata logging
        train_start = str(clean_train["Date"].iloc[0])
        train_end = str(clean_train["Date"].iloc[-1])
        now_utc = datetime.now(timezone.utc).isoformat()

        self.metadata = ModelMetadata(
            model_name=self.model_name,
            ticker=self.ticker,
            horizon=self.horizon,
            target_col=self.target_col,
            train_start_date=train_start,
            train_end_date=train_end,
            feature_names=self.feature_cols,
            hyperparameters={
                "lookback": self.lookback,
                "units": self.units,
                "dropout": self.dropout,
                "learning_rate": self.learning_rate,
                "epochs": self.epochs,
                "batch_size": self.batch_size,
                "actual_epochs": len(self.training_history.get("loss", [])),
            },
            training_timestamp=now_utc,
            software_versions={"tensorflow": tf.__version__},
            train_metrics={"in_sample_mae": train_mae},
        )
        return self

    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions for the input DataFrame.
        Constructs sequential 3D tensor from lookback window.
        """
        if not self.is_fitted or self.keras_model is None or self.feature_scaler is None:
            raise RuntimeError("Model and preprocessors must be fitted before predict().")

        if input_df.empty:
            return np.array([])

        clean_input = input_df[self.feature_cols].copy().ffill().bfill().fillna(0.0).values
        n_input = len(clean_input)

        if n_input < self.lookback:
            # Pad with first available row if input has fewer rows than lookback
            pad_len = self.lookback - n_input
            pad_rows = np.repeat(clean_input[:1], pad_len, axis=0)
            clean_input = np.vstack([pad_rows, clean_input])

        # Scale features
        scaled_input = self.feature_scaler.transform(clean_input)

        # Build sequence for the final window
        window = scaled_input[-self.lookback :]
        X_seq = np.expand_dims(window, axis=0)  # Shape: (1, lookback, n_features)

        scaled_pred = self.keras_model.predict(X_seq, verbose=0)
        pred_price = self.target_scaler.inverse_transform(scaled_pred).ravel()

        # If multiple points requested, return repeated point forecast
        if n_input > 1:
            return np.full(n_input, float(pred_price[0]))
        return pred_price

    def save(self, directory: Path) -> Path:
        """Persist model, scalers, and metadata."""
        directory.mkdir(parents=True, exist_ok=True)
        config.SCALERS_DIR.mkdir(parents=True, exist_ok=True)

        clean_name = self.ticker.replace(".", "_")
        model_file = directory / f"{self.model_name.lower()}_{clean_name}_{self.horizon}d.keras"
        feat_scaler_file = config.SCALERS_DIR / f"scaler_feat_{self.model_name.lower()}_{clean_name}_{self.horizon}d.joblib"
        targ_scaler_file = config.SCALERS_DIR / f"scaler_targ_{self.model_name.lower()}_{clean_name}_{self.horizon}d.joblib"
        meta_file = directory / f"{self.model_name.lower()}_{clean_name}_{self.horizon}d_meta.json"

        # Save Keras model & scalers
        self.keras_model.save(model_file)
        joblib.dump(self.feature_scaler, feat_scaler_file)
        joblib.dump(self.target_scaler, targ_scaler_file)

        if self.metadata:
            self.metadata.artifact_path = str(model_file)
            self.metadata.scaler_path = str(feat_scaler_file)
            self.metadata.save(meta_file)

        return model_file

    @classmethod
    def load(cls, artifact_path: Path) -> BaseRecurrentForecastModel:
        """Load Keras model, scalers, and metadata."""
        import tensorflow as tf

        meta_file = artifact_path.parent / artifact_path.name.replace(".keras", "_meta.json")
        if not meta_file.exists():
            raise FileNotFoundError(f"Metadata file missing for {artifact_path}")

        meta = ModelMetadata.load(meta_file)
        model = cls(
            ticker=meta.ticker,
            horizon=meta.horizon,
            lookback=meta.hyperparameters.get("lookback", 20),
            units=meta.hyperparameters.get("units", 32),
            dropout=meta.hyperparameters.get("dropout", 0.2),
            learning_rate=meta.hyperparameters.get("learning_rate", 0.001),
        )
        model.feature_cols = meta.feature_names
        model.target_col = meta.target_col
        model.keras_model = tf.keras.models.load_model(artifact_path)

        clean_name = meta.ticker.replace(".", "_")
        feat_scaler_file = config.SCALERS_DIR / f"scaler_feat_{meta.model_name.lower()}_{clean_name}_{meta.horizon}d.joblib"
        targ_scaler_file = config.SCALERS_DIR / f"scaler_targ_{meta.model_name.lower()}_{clean_name}_{meta.horizon}d.joblib"

        if feat_scaler_file.exists() and targ_scaler_file.exists():
            model.feature_scaler = joblib.load(feat_scaler_file)
            model.target_scaler = joblib.load(targ_scaler_file)
        else:
            raise FileNotFoundError(f"Fitted scalers missing for {artifact_path}")

        model.is_fitted = True
        model.metadata = meta
        return model


class LSTMForecastModel(BaseRecurrentForecastModel):
    """LSTM recurrent neural network for time-series forecasting."""

    def __init__(
        self,
        ticker: str,
        horizon: int,
        lookback: int = 20,
        units: int = 32,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        epochs: int = 25,
        batch_size: int = 32,
    ) -> None:
        super().__init__(
            ticker=ticker,
            horizon=horizon,
            model_name="LSTM",
            lookback=lookback,
            units=units,
            dropout=dropout,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
        )


class GRUForecastModel(BaseRecurrentForecastModel):
    """Gated Recurrent Unit (GRU) neural network for time-series forecasting."""

    def __init__(
        self,
        ticker: str,
        horizon: int,
        lookback: int = 20,
        units: int = 32,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        epochs: int = 25,
        batch_size: int = 32,
    ) -> None:
        super().__init__(
            ticker=ticker,
            horizon=horizon,
            model_name="GRU",
            lookback=lookback,
            units=units,
            dropout=dropout,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
        )
