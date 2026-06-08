"""Tests for export utilities and benchmarking.

Run: pytest phase_02_deep_learning/module_04_model_deployment/code/tests/ -v
"""

import torch
import torch.nn as nn
import numpy as np
import pytest
import sys
import tempfile
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from export_utils import export_torchscript, load_torchscript, export_onnx
from benchmark import benchmark_latency, benchmark_throughput


class TinyModel(nn.Module):
    """Minimal model for fast tests."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(8 * 8 * 8, 10)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = x.view(x.size(0), -1)
        return self.fc(x)


@pytest.fixture
def model():
    return TinyModel().eval()


@pytest.fixture
def example_input():
    return torch.randn(1, 3, 8, 8)


class TestTorchScriptExport:
    def test_trace_export(self, model, example_input):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            traced = export_torchscript(model, example_input, path, method="trace")
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0

            # Verify we can load and run
            loaded = load_torchscript(path)
            with torch.no_grad():
                out_traced = traced(example_input)
                out_loaded = loaded(example_input)
            assert out_traced.shape == (1, 10)
            assert torch.allclose(out_traced, out_loaded, atol=1e-5)
        finally:
            os.unlink(path)

    def test_trace_output_matches_original(self, model, example_input):
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            with torch.no_grad():
                out_orig = model(example_input)

            traced = export_torchscript(model, example_input, path)
            with torch.no_grad():
                out_traced = traced(example_input)

            assert torch.allclose(out_orig, out_traced, atol=1e-5)
        finally:
            os.unlink(path)


class TestONNXExport:
    def test_onnx_export(self, model, example_input):
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            path = f.name
        try:
            export_onnx(model, example_input, path, opset_version=17)
            assert os.path.exists(path)
            assert os.path.getsize(path) > 0
        finally:
            os.unlink(path)

    def test_onnx_export_with_dynamic_batch(self, model, example_input):
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
            path = f.name
        try:
            export_onnx(model, example_input, path, dynamic_batch=True)
            # Load and verify basic structure
            try:
                import onnx
                onnx_model = onnx.load(path)
                onnx.checker.check_model(onnx_model)
            except ImportError:
                pass  # onnx not installed
        finally:
            os.unlink(path)


class TestBenchmark:
    def test_latency_benchmark_runs(self, model, example_input):
        stats = benchmark_latency(
            lambda x: model(x), example_input, warmup=5, iterations=20
        )
        assert "mean_ms" in stats
        assert stats["mean_ms"] > 0
        assert stats["median_ms"] > 0
        assert 0 < stats["p95_ms"] < stats["max_ms"] + 1

    def test_throughput_benchmark_runs(self, model):
        batch_input = torch.randn(8, 3, 8, 8)
        stats = benchmark_throughput(
            lambda x: model(x), batch_input, warmup=3, iterations=20
        )
        assert stats["samples_per_sec"] > 0
        assert stats["batch_size"] == 8

    def test_latency_reasonable(self, model, example_input):
        """Tiny model on CPU should have <100ms latency."""
        stats = benchmark_latency(
            lambda x: model(x), example_input, warmup=10, iterations=50
        )
        assert stats["mean_ms"] < 100, f"Mean latency {stats['mean_ms']:.2f} ms too high for tiny model"
