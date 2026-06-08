"""Model quantization utilities for deployment.

Covers PyTorch's three quantization approaches:
1. Dynamic quantization   — weights INT8, activations FP32 (easiest, modest speedup)
2. Static quantization    — weights + activations INT8 (needs calibration data)
3. Quantization-aware training (QAT) — simulate quantization during training (best accuracy)

For robotics deployment on Jetson/edge devices, INT8 quantization is often
the difference between "runs at 5 fps" and "runs at 30 fps".
"""

import torch
import torch.nn as nn
import torch.quantization as quant
from typing import Optional
import copy


def quantize_dynamic(
    model: nn.Module,
    dtype: torch.dtype = torch.qint8,
    layers_to_quantize: Optional[set[type]] = None,
) -> nn.Module:
    """Apply dynamic quantization (weights quantized, activations remain FP32).

    Best for: LSTM, Transformer (large weight matrices, activation patterns vary).
    Speedup: typically 1.5–2× on CPU.

    Args:
        model: Trained FP32 model.
        dtype: Target quantized dtype (qint8 or float16).
        layers_to_quantize: Set of layer types to quantize (default: {nn.Linear, nn.LSTM}).

    Returns:
        Quantized model.

    Note:
        Dynamic quantization does NOT need calibration data — it determines
        activation ranges dynamically at inference time.
    """
    if layers_to_quantize is None:
        layers_to_quantize = {nn.Linear, nn.LSTM, nn.GRU}

    model_q = copy.deepcopy(model).cpu().eval()
    model_q = quant.quantize_dynamic(
        model_q,
        layers_to_quantize,
        dtype=dtype,
    )
    return model_q


def prepare_for_static_quantization(model: nn.Module) -> nn.Module:
    """Add QuantStub/DeQuantStub and fuse modules for static quantization.

    Static quantization flow:
    1. Fuse Conv+BN+ReLU → single fused op
    2. Insert QuantStub (input) and DeQuantStub (output)
    3. Calibrate with representative data (~100 batches)
    4. Convert to INT8

    Call this BEFORE calibration, then call convert_static_quantization() after.
    """
    model.eval()

    # Fuse common patterns: Conv+BN, Conv+BN+ReLU, Linear+ReLU
    model = copy.deepcopy(model).cpu()
    model = quant.fuse_modules(model, [["conv", "bn", "relu"]]) if _has_named(model, "conv") else model

    # Insert observers
    model.qconfig = quant.get_default_qconfig("fbgemm")  # x86 optimized
    model = quant.prepare(model, inplace=False)

    return model


def calibrate_static_quantization(
    model: nn.Module,
    calibration_loader: torch.utils.data.DataLoader,
    device: torch.device = torch.device("cpu"),
    num_batches: int = 100,
) -> None:
    """Run calibration batches to collect activation statistics for static quantization.

    Args:
        model: Model prepared with prepare_for_static_quantization().
        calibration_loader: DataLoader with representative data.
        device: CPU (quantized inference is primarily CPU-optimized).
        num_batches: Number of calibration batches to run.
    """
    model.eval()
    model.to(device)

    with torch.no_grad():
        for i, (data, _) in enumerate(calibration_loader):
            if i >= num_batches:
                break
            data = data.to(device)
            _ = model(data)


def convert_static_quantization(model: nn.Module) -> nn.Module:
    """Convert a calibrated model to INT8 static quantization.

    Call this AFTER calibrate_static_quantization().
    """
    model.cpu()
    model_q = quant.convert(model, inplace=False)
    return model_q


def get_model_size_mb(model: nn.Module) -> float:
    """Estimate model size in MB from state_dict."""
    total = 0
    for p in model.state_dict().values():
        total += p.numel() * p.element_size()
    return total / (1024 * 1024)


def compare_size_and_accuracy(
    fp32_model: nn.Module,
    quantized_model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Compare FP32 vs quantized model: size reduction and accuracy."""
    size_fp32 = get_model_size_mb(fp32_model)
    size_q = get_model_size_mb(quantized_model)

    # Validate accuracy (simplified — assumes classification)
    def evaluate(model):
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                # Quantized models may return tuple for some ops
                out = model(data)
                if isinstance(out, tuple):
                    out = out[0]
                correct += out.argmax(1).eq(target).sum().item()
                total += data.size(0)
        return 100.0 * correct / total if total > 0 else 0.0

    acc_fp32 = evaluate(fp32_model)
    acc_q = evaluate(quantized_model)

    return {
        "fp32_size_mb": size_fp32,
        "quantized_size_mb": size_q,
        "size_reduction_pct": 100 * (1 - size_q / size_fp32) if size_fp32 > 0 else 0,
        "fp32_accuracy": acc_fp32,
        "quantized_accuracy": acc_q,
        "accuracy_drop_pct": acc_fp32 - acc_q,
    }


def _has_named(model: nn.Module, name: str) -> bool:
    """Check if any submodule name contains the given string."""
    for n, _ in model.named_modules():
        if name in n:
            return True
    return False
