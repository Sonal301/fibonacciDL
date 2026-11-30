"""
Offline Pre-training Script.
Pre-trains the Fibonacci LSTM model, generates real evaluation metrics,
and saves the artifacts in the 'models/' folder.
"""

import os
import sys
import numpy as np
import tensorflow as tf

# Ensure root directory is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_generator import build_full_dataset
from src.model import build_lstm_model, train_lstm_model, evaluate_model, predict_autoregressive, save_model_artifacts


def main():
    print("=" * 60)
    print("Pre-training LSTM Model for Fibonacci Sequence Prediction")
    print("=" * 60)
    
    # 1. Dataset Generation
    print("[1/5] Generating Fibonacci dataset (200+ terms with sliding windows)...")
    dataset = build_full_dataset(window_size=10, fib_length=200, include_generalized_seeds=True)
    print(f"      Total samples generated: {dataset['n_samples_total']}")
    print(f"      Training samples:   {len(dataset['X_train'])}")
    print(f"      Validation samples: {len(dataset['X_val'])}")
    print(f"      Test samples:       {len(dataset['X_test'])}")
    
    # 2. Build LSTM Model
    print("[2/5] Building 2-Layer LSTM Model Architecture...")
    model = build_lstm_model(window_size=10, lstm1_units=64, lstm2_units=32, dense_units=32)
    model.summary()
    
    # 3. Train Model
    print("[3/5] Training model with Early Stopping (epochs=100, batch_size=8)...")
    history = train_lstm_model(
        model=model,
        X_train=dataset["X_train"],
        y_train=dataset["y_train"],
        X_val=dataset["X_val"],
        y_val=dataset["y_val"],
        epochs=100,
        batch_size=8,
        patience=15
    )
    print(f"      Training completed in {history['epochs_trained']} epochs.")
    print(f"      Final Training Loss:   {history['loss'][-1]:.6f}")
    print(f"      Final Validation Loss: {history['val_loss'][-1]:.6f}")
    
    # 4. Evaluate Model on Unseen Test Split
    print("[4/5] Evaluating model on strictly unseen test partition...")
    eval_metrics = evaluate_model(
        model=model,
        X_test=dataset["X_test"],
        y_test=dataset["y_test"],
        scales_test=dataset["scales_test"],
        y_test_raw=dataset["y_test_raw"]
    )
    print(f"      Test Ratio MSE:  {eval_metrics['norm_mse']:.6f}")
    print(f"      Test Ratio MAE:  {eval_metrics['norm_mae']:.6f}")
    print(f"      Mean Abs Error (MAE):  {eval_metrics['real_mae']:.4f}")
    print(f"      Root Mean Sq Error (RMSE): {eval_metrics['real_rmse']:.4f}")
    
    # 5. Verify Autoregressive Prediction on Sample Sequence
    print("[5/5] Testing 5-step Autoregressive Prediction on standard sequence:")
    sample = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
    preds = predict_autoregressive(model, sample, n_steps=5, window_size=10)
    print("      Input:    ", sample)
    print("      Expected:  [55, 89, 144, 233, 377]")
    print("      Continuous:", [round(x, 2) for x in preds["predicted_sequence"]])
    print("      Rounded:   ", preds["predicted_rounded"])
    
    # Save artifacts
    save_model_artifacts(model, history, eval_metrics, directory="models")
    print("\nModel and metrics successfully saved to 'models/' directory!")
    print("=" * 60)


if __name__ == "__main__":
    main()
