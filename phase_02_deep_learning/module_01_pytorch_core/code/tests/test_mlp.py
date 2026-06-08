"""Tests for MLP model and training utilities.

Run: pytest phase_02_deep_learning/module_01_pytorch_core/code/tests/
"""

import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from mlp import MLP


class TestMLP:
    def test_output_shape_4d_input(self):
        model = MLP()
        x = torch.randn(8, 1, 28, 28)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (8, 10)

    def test_output_shape_2d_input(self):
        model = MLP()
        x = torch.randn(16, 784)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (16, 10)

    def test_parameter_count(self):
        model = MLP(input_dim=784, hidden1=256, hidden2=128, num_classes=10)
        n_params = sum(p.numel() for p in model.parameters())
        expected = (784 * 256 + 256) + (256 * 128 + 128) + (128 * 10 + 10)
        assert n_params == expected, f"Expected {expected}, got {n_params}"

    def test_trainable(self):
        model = MLP()
        x = torch.randn(4, 1, 28, 28)
        target = torch.randint(0, 10, (4,))
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        loss_before = criterion(model(x), target).item()
        optimizer.zero_grad()
        loss = criterion(model(x), target)
        loss.backward()
        optimizer.step()
        loss_after = criterion(model(x), target).item()

        # Loss should decrease after one SGD step
        assert loss_after < loss_before, "Training step did not reduce loss"

    def test_state_dict_roundtrip(self):
        model = MLP()
        state = model.state_dict()
        model2 = MLP()
        model2.load_state_dict(state)
        for p1, p2 in zip(model.parameters(), model2.parameters()):
            assert torch.equal(p1, p2)
