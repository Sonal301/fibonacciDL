"""
LSTM Neural Network Architecture, Training, and Autoregressive Prediction Module.
Built with TensorFlow/Keras for sequence learning.
"""

import os
import json
import numpy as np
from typing import Tuple, List, Dict, Any, Optional, Callable
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Input, Dropout
from tensorflow.keras.callbacks import EarlyStopping, Callback
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.data_generator import DynamicWindowScaler


def build_lstm_model(
    window_size: int = 10,
    lstm1_units: int = 64,
    lstm2_units: int = 32,
    dense_units: int = 32,
    learning_rate: float = 0.001
) -> Sequential:
    """
    Construct the specified 2-layer LSTM deep learning architecture:
    - Input layer: (window_size, 1)
    - LSTM layer 1: 64 units (return_sequences=True)
    - LSTM layer 2: 32 units (return_sequences=False)
    - Dense layer: 32 units with ReLU activation
    - Output layer: 1 unit (Linear activation for continuous regression)
    Compiled with Adam optimizer and Mean Squared Error (MSE) loss.
    """
    model = Sequential([
        Input(shape=(window_size, 1), name="sequence_input"),
        LSTM(lstm1_units, return_sequences=True, name="lstm_layer_1"),
        LSTM(lstm2_units, return_sequences=False, name="lstm_layer_2"),
        Dense(dense_units, activation="relu", name="dense_hidden"),
        Dense(1, activation="linear", name="output_prediction")
    ], name="Fibonacci_LSTM_Predictor")
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])
    return model


class StreamlitTrainingCallback(Callback):
    """
    Custom Keras callback to pipe live training metrics (epoch, loss, val_loss)
    to a Streamlit UI progress bar and status element.
    """
    def __init__(self, total_epochs: int, progress_fn: Optional[Callable[[int, int, float, float], None]] = None):
        super().__init__()
        self.total_epochs = total_epochs
        self.progress_fn = progress_fn

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None):
        logs = logs or {}
        loss = logs.get("loss", 0.0)
        val_loss = logs.get("val_loss", 0.0)
        if self.progress_fn:
            self.progress_fn(epoch + 1, self.total_epochs, loss, val_loss)


def train_lstm_model(
    model: Sequential,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 80,
    batch_size: int = 8,
    patience: int = 15,
    progress_fn: Optional[Callable[[int, int, float, float], None]] = None
) -> Dict[str, Any]:
    """
    Train the LSTM model using training and validation splits.
    Applies early stopping to prevent overfitting.
    Returns the training history dict.
    """
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=0
        )
    ]
    if progress_fn is not None:
        callbacks.append(StreamlitTrainingCallback(total_epochs=epochs, progress_fn=progress_fn))

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0
    )
    
    return {
        "loss": [float(x) for x in history.history.get("loss", [])],
        "val_loss": [float(x) for x in history.history.get("val_loss", [])],
        "mae": [float(x) for x in history.history.get("mae", [])],
        "val_mae": [float(x) for x in history.history.get("val_mae", [])],
        "epochs_trained": len(history.history.get("loss", []))
    }


def evaluate_model(
    model: Sequential,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scales_test: np.ndarray,
    y_test_raw: np.ndarray
) -> Dict[str, float]:
    """
    Perform rigorous evaluation on the unseen test set.
    Computes:
    - Normalized MSE & MAE (in recurrence ratio space)
    - Scaled/Real MAE, MSE, and RMSE (in actual Fibonacci numerical values)
    """
    # 1. Evaluate in normalized ratio space
    preds_norm = model.predict(X_test, verbose=0).flatten()
    norm_mse = float(mean_squared_error(y_test, preds_norm))
    norm_mae = float(mean_absolute_error(y_test, preds_norm))
    
    # 2. Invert to real magnitude predictions
    preds_real = preds_norm * scales_test
    real_mae = float(mean_absolute_error(y_test_raw, preds_real))
    real_mse = float(mean_squared_error(y_test_raw, preds_real))
    real_rmse = float(np.sqrt(real_mse))
    
    # Relative percentage error
    with np.errstate(divide='ignore', invalid='ignore'):
        non_zero = y_test_raw != 0
        mape = float(np.mean(np.abs((y_test_raw[non_zero] - preds_real[non_zero]) / y_test_raw[non_zero])) * 100.0) if np.any(non_zero) else 0.0

    return {
        "norm_mse": norm_mse,
        "norm_mae": norm_mae,
        "real_mae": real_mae,
        "real_mse": real_mse,
        "real_rmse": real_rmse,
        "mape": mape,
        "test_samples": len(y_test)
    }


def predict_autoregressive(
    model: Sequential,
    input_sequence: List[float],
    n_steps: int = 5,
    window_size: int = 10
) -> Dict[str, Any]:
    """
    Perform autoregressive multi-step prediction using the trained LSTM model:
    For step in range(n_steps):
        1. Extract the most recent window of length `window_size`
        2. Normalize via DynamicWindowScaler
        3. Predict next ratio with LSTM
        4. Invert scaling to obtain predicted number
        5. Append predicted number to working sequence
        6. Repeat
    
    Returns:
        - original_sequence: List[float]
        - predicted_sequence: List[float] (exact continuous predictions)
        - predicted_rounded: List[int] (rounded to nearest integer)
        - combined_sequence: List[float]
        - steps_detail: List[Dict] with step-by-step breakdown
    """
    seq = list(input_sequence)
    
    # If input sequence has fewer terms than window_size, pad using recurrence or zeros
    if len(seq) < window_size:
        pad_needed = window_size - len(seq)
        padded_prefix = [0.0] * pad_needed
        working_seq = padded_prefix + seq
    else:
        working_seq = list(seq)
        
    predictions_float = []
    predictions_rounded = []
    steps_detail = []
    
    for step in range(1, n_steps + 1):
        current_window = np.array(working_seq[-window_size:], dtype=np.float64)
        norm_window, scale = DynamicWindowScaler.scale_window(current_window)
        
        # Reshape to (1, window_size, 1) for LSTM
        X_in = norm_window.reshape(1, window_size, 1).astype(np.float32)
        pred_ratio = float(model.predict(X_in, verbose=0)[0, 0])
        
        pred_val = DynamicWindowScaler.inverse_scale(pred_ratio, scale)
        rounded_val = int(round(pred_val))
        
        predictions_float.append(pred_val)
        predictions_rounded.append(rounded_val)
        
        # Detail log for pedagogical explanation in Streamlit
        steps_detail.append({
            "step": step,
            "window_input": current_window.tolist(),
            "scale_factor": scale,
            "predicted_ratio": pred_ratio,
            "predicted_continuous": pred_val,
            "predicted_rounded": rounded_val
        })
        
        # Append to working sequence for next autoregressive iteration
        working_seq.append(pred_val)
        
    return {
        "original_sequence": seq,
        "predicted_sequence": predictions_float,
        "predicted_rounded": predictions_rounded,
        "combined_sequence": seq + predictions_float,
        "steps_detail": steps_detail
    }


def save_model_artifacts(
    model: Sequential,
    history: Dict[str, Any],
    eval_metrics: Dict[str, float],
    directory: str = "models"
) -> None:
    """Save trained model and metrics to disk."""
    os.makedirs(directory, exist_ok=True)
    model_path = os.path.join(directory, "fibonacci_lstm.keras")
    model.save(model_path)
    
    metadata_path = os.path.join(directory, "metadata.json")
    meta = {
        "history": history,
        "eval_metrics": eval_metrics
    }
    with open(metadata_path, "w") as f:
        json.dump(meta, f, indent=2)


def load_model_artifacts(
    directory: str = "models"
) -> Tuple[Optional[Sequential], Optional[Dict[str, Any]], Optional[Dict[str, float]]]:
    """Load model and metrics from disk if available."""
    model_path = os.path.join(directory, "fibonacci_lstm.keras")
    metadata_path = os.path.join(directory, "metadata.json")
    
    if not os.path.exists(model_path):
        return None, None, None
        
    try:
        model = load_model(model_path)
        history, eval_metrics = {}, {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r") as f:
                meta = json.load(f)
                history = meta.get("history", {})
                eval_metrics = meta.get("eval_metrics", {})
        return model, history, eval_metrics
    except Exception as e:
        print(f"Error loading model artifacts: {e}")
        return None, None, None
