"""
Fibonacci Data Generator & Preprocessing Module.
Handles programmatic sequence generation, sliding window extraction,
and scale-invariant normalization to prevent numerical overflow and data leakage.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Dict, Any


def generate_fibonacci_sequence(n: int = 200) -> List[int]:
    """
    Generate the first n terms of the standard Fibonacci sequence.
    F(0) = 0, F(1) = 1, F(n) = F(n-1) + F(n-2)
    """
    if n <= 0:
        return []
    if n == 1:
        return [0]
    
    seq = [0, 1]
    for _ in range(2, n):
        seq.append(seq[-1] + seq[-2])
    return seq


def generate_generalized_fibonacci(seed_a: int = 0, seed_b: int = 1, length: int = 40) -> List[int]:
    """
    Generate generalized Fibonacci sequence starting with seeds (seed_a, seed_b)
    following the recurrence S(n) = S(n-1) + S(n-2).
    For example: (2, 1) generates the famous Lucas sequence.
    """
    if length <= 0:
        return []
    if length == 1:
        return [seed_a]
    
    seq = [seed_a, seed_b]
    for _ in range(2, length):
        seq.append(seq[-1] + seq[-2])
    return seq


def create_sliding_windows(
    sequence: List[int],
    window_size: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract sliding window samples from a sequence:
    Input: [x_i, x_{i+1}, ..., x_{i+window_size-1}]
    Target: x_{i+window_size}
    """
    X, y = [], []
    for i in range(len(sequence) - window_size):
        X.append(sequence[i : i + window_size])
        y.append(sequence[i + window_size])
    return np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)


class DynamicWindowScaler:
    """
    Instance/Window-Relative Normalization Scaler.
    
    Fibonacci grows exponentially (F_n ~ phi^n / sqrt(5)), so a global min-max
    scaler across 200 terms scales early numbers to 1e-40 (underflow to 0.0)
    and causes severe data leakage when testing out-of-distribution values.
    
    DynamicWindowScaler normalizes each sliding window [x_0, ..., x_{w-1}]
    by its terminal reference value x_{w-1} (or max(W)):
        W_norm = W / scale
        y_ratio = target / scale
    
    This preserves the Golden Ratio recurrence relationship (y/x_{w-1} -> phi ~ 1.618)
    in a strictly bounded numerical range [0, 2], preventing overflow/underflow
    and ensuring zero data leakage across train/validation/test sets.
    """
    
    @staticmethod
    def scale_window(window: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Scale a 1D window array by its reference scale.
        Returns normalized window and the scale factor.
        """
        window = np.array(window, dtype=np.float64)
        # Use last positive element or max element for scale
        last_val = window[-1] if len(window) > 0 else 1.0
        if last_val > 0:
            scale = float(last_val)
        else:
            max_val = np.max(window) if len(window) > 0 else 1.0
            scale = float(max_val) if max_val > 0 else 1.0
            
        normalized = window / scale
        return normalized, scale

    @staticmethod
    def inverse_scale(predicted_ratio: float, scale: float) -> float:
        """
        Convert predicted ratio back to actual numerical value.
        """
        return float(predicted_ratio * scale)

    @classmethod
    def transform_dataset(
        cls,
        X_raw: np.ndarray,
        y_raw: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Transform 2D arrays X_raw (N, window_size) and 1D y_raw (N) into normalized
        samples where each row is scaled by its own window reference.
        Returns:
            X_norm: shape (N, window_size, 1)
            y_norm: shape (N,)
            scales: shape (N,)
        """
        n_samples, window_size = X_raw.shape
        X_norm = np.zeros((n_samples, window_size, 1), dtype=np.float32)
        y_norm = np.zeros(n_samples, dtype=np.float32)
        scales = np.zeros(n_samples, dtype=np.float64)
        
        for i in range(n_samples):
            norm_win, sc = cls.scale_window(X_raw[i])
            X_norm[i, :, 0] = norm_win
            y_norm[i] = y_raw[i] / sc
            scales[i] = sc
            
        return X_norm, y_norm, scales


def build_full_dataset(
    window_size: int = 10,
    fib_length: int = 200,
    include_generalized_seeds: bool = True
) -> Dict[str, Any]:
    """
    Generate dataset with at least 200 terms of Fibonacci sequence,
    extract sliding windows, and split into train (70%), validation (15%),
    and test (15%) partitions chronologically to prevent data leakage.
    """
    # 1. Primary Fibonacci sequence of 200+ terms
    primary_fib = generate_fibonacci_sequence(fib_length)
    
    # 2. Extract primary sliding windows
    X_primary, y_primary = create_sliding_windows(primary_fib, window_size=window_size)
    
    # 3. Augment with diverse generalized Fibonacci seeds if requested
    # (Lucas numbers, varied seeds to reinforce the recurrence across scales)
    all_X = [X_primary]
    all_y = [y_primary]
    
    if include_generalized_seeds:
        seeds = [
            (2, 1),   # Lucas sequence
            (1, 3),   # Generalized 1
            (1, 4),   # Generalized 2
            (3, 4),   # Generalized 3
            (0, 2),   # Scaled Fib
            (2, 3),   # Generalized 4
            (5, 8),   # Subsequence
            (1, 2)    # Fibonacci variant
        ]
        for a, b in seeds:
            seq = generate_generalized_fibonacci(a, b, length=45)
            X_s, y_s = create_sliding_windows(seq, window_size=window_size)
            if len(X_s) > 0:
                all_X.append(X_s)
                all_y.append(y_s)
                
    X_raw = np.vstack(all_X)
    y_raw = np.concatenate(all_y)
    
    # Shuffle generalized samples together or partition sequentially
    # To prevent leakage, we partition primary test set strictly from unseen Fibonacci terms!
    # Chronological split on primary sequence for realistic evaluation:
    n_primary = len(X_primary)
    train_end = int(n_primary * 0.70)
    val_end = int(n_primary * 0.85)
    
    X_train_raw = np.vstack([X_primary[:train_end]] + all_X[1:])
    y_train_raw = np.concatenate([y_primary[:train_end]] + all_y[1:])
    
    # Shuffle training set for optimal gradient descent
    indices = np.random.RandomState(42).permutation(len(X_train_raw))
    X_train_raw = X_train_raw[indices]
    y_train_raw = y_train_raw[indices]
    
    X_val_raw = X_primary[train_end:val_end]
    y_val_raw = y_primary[train_end:val_end]
    
    X_test_raw = X_primary[val_end:]
    y_test_raw = y_primary[val_end:]
    
    # Normalize with DynamicWindowScaler
    scaler = DynamicWindowScaler()
    X_train, y_train, scales_train = scaler.transform_dataset(X_train_raw, y_train_raw)
    X_val, y_val, scales_val = scaler.transform_dataset(X_val_raw, y_val_raw)
    X_test, y_test, scales_test = scaler.transform_dataset(X_test_raw, y_test_raw)
    
    return {
        "primary_sequence": primary_fib,
        "window_size": window_size,
        "X_train": X_train,
        "y_train": y_train,
        "scales_train": scales_train,
        "X_val": X_val,
        "y_val": y_val,
        "scales_val": scales_val,
        "X_test": X_test,
        "y_test": y_test,
        "scales_test": scales_test,
        "X_test_raw": X_test_raw,
        "y_test_raw": y_test_raw,
        "n_samples_total": len(X_raw),
        "n_primary_terms": len(primary_fib)
    }


def parse_user_sequence(input_str: str) -> Tuple[bool, Any, str]:
    """
    Validate and parse user comma-separated sequence input.
    Returns: (is_valid, parsed_list_of_floats, error_or_success_message)
    """
    if not input_str or not input_str.strip():
        return False, [], "Sequence input field cannot be empty. Please enter numbers separated by commas."
    
    tokens = [t.strip() for t in input_str.split(",") if t.strip()]
    if not tokens:
        return False, [], "No valid numbers found in input. Please enter numbers separated by commas."
    
    numbers = []
    for idx, tok in enumerate(tokens):
        try:
            val = float(tok)
            # Check for infinity or NaN
            if np.isnan(val) or np.isinf(val):
                return False, [], f"Token '{tok}' at position {idx+1} is invalid (NaN or Infinite)."
            numbers.append(val)
        except ValueError:
            return False, [], f"Invalid value '{tok}' at position {idx+1}. All entries must be numeric."
            
    if len(numbers) < 2:
        return False, numbers, f"Sequence has only {len(numbers)} numbers. Please provide at least 2 numbers."
        
    return True, numbers, f"Successfully parsed {len(numbers)} numbers."
