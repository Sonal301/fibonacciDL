"""
Unit and Integration Test Suite for Fibonacci LSTM Project.
Validates dataset creation, model inference, autoregression, and plotting routines.
"""

import os
import sys
import unittest
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_generator import (
    generate_fibonacci_sequence,
    generate_generalized_fibonacci,
    create_sliding_windows,
    DynamicWindowScaler,
    build_full_dataset,
    parse_user_sequence
)
from src.model import (
    load_model_artifacts,
    predict_autoregressive,
    build_lstm_model
)
from src.visualization import (
    plot_sequence_prediction,
    plot_actual_vs_predicted,
    plot_training_loss
)


class TestFibonacciPipeline(unittest.TestCase):
    
    def test_fibonacci_generation(self):
        fib = generate_fibonacci_sequence(15)
        expected = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377]
        self.assertEqual(fib, expected)
        self.assertEqual(len(generate_fibonacci_sequence(200)), 200)

    def test_generalized_fibonacci(self):
        lucas = generate_generalized_fibonacci(2, 1, 10)
        expected_lucas = [2, 1, 3, 4, 7, 11, 18, 29, 47, 76]
        self.assertEqual(lucas, expected_lucas)

    def test_sliding_windows(self):
        seq = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
        X, y = create_sliding_windows(seq, window_size=10)
        self.assertEqual(len(X), 2)
        np.testing.assert_array_equal(X[0], [0, 1, 1, 2, 3, 5, 8, 13, 21, 34])
        self.assertEqual(y[0], 55)
        np.testing.assert_array_equal(X[1], [1, 1, 2, 3, 5, 8, 13, 21, 34, 55])
        self.assertEqual(y[1], 89)

    def test_dynamic_window_scaler(self):
        win = np.array([0, 1, 1, 2, 3, 5, 8, 13, 21, 34], dtype=np.float64)
        norm_win, scale = DynamicWindowScaler.scale_window(win)
        self.assertEqual(scale, 34.0)
        self.assertEqual(norm_win[-1], 1.0)
        self.assertAlmostEqual(norm_win[-2], 21.0 / 34.0)
        
        # Invert scale test
        inv = DynamicWindowScaler.inverse_scale(1.618034, 34.0)
        self.assertAlmostEqual(round(inv), 55)

    def test_input_parser(self):
        # Valid input
        valid, nums, msg = parse_user_sequence("0, 1, 1, 2, 3, 5, 8, 13, 21, 34")
        self.assertTrue(valid)
        self.assertEqual(len(nums), 10)
        
        # Invalid empty
        valid, nums, msg = parse_user_sequence("")
        self.assertFalse(valid)
        
        # Invalid text
        valid, nums, msg = parse_user_sequence("0, 1, abc, 3")
        self.assertFalse(valid)
        self.assertIn("abc", msg)

    def test_model_loading_and_prediction(self):
        model, hist, metrics = load_model_artifacts("models")
        self.assertIsNotNone(model, "Model should be pre-trained and available in models/")
        
        # Test 5-step prediction
        sample = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
        res = predict_autoregressive(model, sample, n_steps=5, window_size=10)
        
        self.assertEqual(len(res["predicted_rounded"]), 5)
        expected_rounded = [55, 89, 144, 233, 377]
        self.assertEqual(res["predicted_rounded"], expected_rounded)

    def test_custom_sequence_prediction(self):
        model, _, _ = load_model_artifacts("models")
        # Lucas sequence: 2, 1, 3, 4, 7, 11, 18, 29, 47, 76 -> next is 123
        sample = [2, 1, 3, 4, 7, 11, 18, 29, 47, 76]
        res = predict_autoregressive(model, sample, n_steps=3, window_size=10)
        self.assertEqual(len(res["predicted_rounded"]), 3)
        self.assertEqual(res["predicted_rounded"][0], 123)

    def test_visualization_generation(self):
        in_seq = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
        pr_seq = [55.0, 89.0, 144.0]
        fig1 = plot_sequence_prediction(in_seq, pr_seq)
        self.assertIsNotNone(fig1)
        
        hist = {"loss": [0.1, 0.05, 0.01], "val_loss": [0.12, 0.06, 0.015]}
        fig2 = plot_training_loss(hist)
        self.assertIsNotNone(fig2)


if __name__ == "__main__":
    unittest.main()
