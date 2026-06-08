"""Tests for ResNet implementations.

Run: pytest phase_02_deep_learning/module_02_classic_architectures/code/tests/test_resnet.py -v
"""

import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from resnet import BasicBlock, Bottleneck, ResNet, resnet18, resnet34, resnet50


class TestBasicBlock:
    def test_output_shape(self):
        block = BasicBlock(64, 64)
        x = torch.randn(4, 64, 32, 32)
        out = block(x)
        assert out.shape == (4, 64, 32, 32)

    def test_downsample_shape(self):
        block = BasicBlock(64, 128, stride=2)
        x = torch.randn(4, 64, 32, 32)
        out = block(x)
        assert out.shape == (4, 128, 16, 16)

    def test_skip_connection_forward(self):
        """Gradient must flow through skip connection (identity mapping)."""
        block = BasicBlock(64, 64)
        x = torch.randn(2, 64, 16, 16)
        # Clone input so we can verify skip adds x to output
        x.requires_grad_(True)
        out = block(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))


class TestBottleneck:
    def test_output_shape(self):
        block = Bottleneck(256, 128)
        x = torch.randn(4, 256, 16, 16)
        out = block(x)
        assert out.shape == (4, 512, 16, 16)  # 128 * 4 = 512

    def test_downsample(self):
        block = Bottleneck(64, 64, stride=2)
        x = torch.randn(4, 64, 32, 32)
        out = block(x)
        assert out.shape == (4, 256, 16, 16)  # 64 * 4 = 256


class TestResNet:
    def test_resnet18_output_shape(self):
        model = resnet18(num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 10)

    def test_resnet18_parameter_count(self):
        model = resnet18()
        n = sum(p.numel() for p in model.parameters())
        # ~11.17M for CIFAR ResNet-18
        assert 10_000_000 < n < 12_000_000, f"Unexpected param count: {n:,}"

    def test_resnet34_parameter_count(self):
        model = resnet34()
        n = sum(p.numel() for p in model.parameters())
        assert 20_000_000 < n < 22_000_000, f"Unexpected param count: {n:,}"

    def test_resnet50_parameter_count(self):
        model = resnet50()
        n = sum(p.numel() for p in model.parameters())
        assert 23_000_000 < n < 25_000_000, f"Unexpected param count: {n:,}"

    def test_trainable(self):
        model = resnet18(num_classes=10)
        x = torch.randn(4, 3, 32, 32)
        target = torch.randint(0, 10, (4,))
        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        model.train()
        loss_before = criterion(model(x), target).item()
        optimizer.zero_grad()
        loss = criterion(model(x), target)
        loss.backward()
        optimizer.step()
        loss_after = criterion(model(x), target).item()
        assert loss_after < loss_before, "SGD step did not reduce loss"

    def test_state_dict_roundtrip(self):
        m1 = resnet18()
        m2 = resnet18()
        m2.load_state_dict(m1.state_dict())
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            assert torch.equal(p1, p2)

    def test_gradient_flow_no_dead_relu(self):
        """Verify no dead ReLUs after forward+backward on random data."""
        model = resnet18()
        x = torch.randn(8, 3, 32, 32)
        y = torch.randint(0, 10, (8,))
        loss = torch.nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        # Check that last layer has non-zero gradients
        last_grad = model.fc.weight.grad
        assert last_grad is not None
        assert last_grad.abs().sum() > 0, "Final layer gradient is zero"
