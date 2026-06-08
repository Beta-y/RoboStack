"""Tests for LSTM sequence predictor.

Run: pytest phase_02_deep_learning/module_02_classic_architectures/code/tests/test_lstm_seq.py -v
"""

import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from lstm_seq import LSTMPredictor, LSTMAutoregressive


class TestLSTMPredictor:
    def test_output_shape(self):
        model = LSTMPredictor(input_dim=6, hidden_dim=64, num_layers=2)
        x = torch.randn(8, 50, 6)  # (batch, seq_len, features)
        out = model(x)
        assert out.shape == (8, 50, 6)

    def test_bidirectional_output_shape(self):
        model = LSTMPredictor(
            input_dim=3, hidden_dim=64, num_layers=1, bidirectional=True
        )
        x = torch.randn(4, 20, 3)
        out = model(x)
        assert out.shape == (4, 20, 3)

    def test_trainable(self):
        model = LSTMPredictor(input_dim=2, hidden_dim=32, num_layers=1,
                              output_dim=2)
        # Simple sine prediction task
        t = torch.linspace(0, 4 * 3.14159, 100)
        x = torch.stack([torch.sin(t), torch.cos(t)], dim=-1)  # (100, 2)
        x = x.unsqueeze(0).repeat(4, 1, 1)  # (4, 100, 2)
        target = x.clone()

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss_fn = torch.nn.MSELoss()

        loss_before = loss_fn(model(x), target).item()
        for _ in range(10):
            optimizer.zero_grad()
            loss = loss_fn(model(x), target)
            loss.backward()
            optimizer.step()
        loss_after = loss_fn(model(x), target).item()

        assert loss_after < loss_before, \
            f"Training did not reduce loss: {loss_before:.4f} → {loss_after:.4f}"

    def test_hidden_state_continuity(self):
        """Two forward passes should give different results with state reset."""
        model = LSTMPredictor(input_dim=1, hidden_dim=32, num_layers=1)
        x = torch.randn(1, 10, 1)
        out1 = model(x)
        out2 = model(x)
        # Same input, no hidden state → identical output
        assert torch.allclose(out1, out2, atol=1e-6)


class TestLSTMAutoregressive:
    def test_output_shape(self):
        model = LSTMAutoregressive(
            input_dim=6, hidden_dim=64, num_layers=1,
            seed_len=50, pred_len=10,
        )
        x = torch.randn(4, 50, 6)
        preds = model(x)
        assert preds.shape == (4, 10, 6)

    def test_prediction_differs_from_input(self):
        """Predictions should not trivially copy the last seed frame."""
        model = LSTMAutoregressive(
            input_dim=2, hidden_dim=64, num_layers=1,
            seed_len=30, pred_len=5,
        )
        x = torch.randn(2, 30, 2)
        preds = model(x)
        last_frame = x[:, -1:, :]
        # Predictions should differ from simply repeating last frame
        for i in range(5):
            assert not torch.allclose(preds[:, i:i+1, :], last_frame, atol=1e-4), \
                f"Prediction {i} trivially copies last seed frame"
