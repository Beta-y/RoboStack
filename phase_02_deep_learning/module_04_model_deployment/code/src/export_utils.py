"""Model export utilities: TorchScript, ONNX, ONNX Runtime inference.

Reference implementation for Module 2.4. Covers the full deployment pipeline:
PyTorch eager → TorchScript → ONNX → ONNX Runtime (→ TensorRT conceptually).

Typical inference latency progression (ResNet-18 on A100):
  PyTorch eager:     ~3.0 ms
  TorchScript:       ~2.0 ms  (graph optimization, operator fusion)
  ONNX Runtime:      ~1.5 ms  (additional backend optimizations)
  TensorRT FP16:     ~0.8 ms  (kernel auto-tuning + reduced precision)
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


# ─── TorchScript Export ──────────────────────────────────────────────────

def export_torchscript(
    model: nn.Module,
    example_input: torch.Tensor,
    save_path: str | Path,
    method: str = "trace",
) -> torch.jit.ScriptModule:
    """Export model to TorchScript.

    Args:
        model: Trained PyTorch model in eval mode.
        example_input: Representative input tensor (batch=1 recommended).
        save_path: Output .pt or .ts file path.
        method: "trace" (follows one execution path) or "script" (parses Python AST).

    Returns:
        The traced/scripted TorchScript module.

    Note:
        - `trace` is simpler but misses control flow (if/for that depends on data).
        - `script` handles control flow but may fail on unsupported Python constructs.
        - For most CNN/ResNet/ViT models, `trace` works perfectly.
    """
    model.eval()
    example_input = example_input.to(next(model.parameters()).device)

    if method == "trace":
        with torch.no_grad():
            traced = torch.jit.trace(model, example_input)
    elif method == "script":
        traced = torch.jit.script(model)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'trace' or 'script'.")

    # Optimize for inference
    traced = torch.jit.freeze(traced)  # inlines submodules, folds constants
    traced = torch.jit.optimize_for_inference(traced)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced, str(save_path))
    logger.info(f"TorchScript model saved to {save_path} ({method} method)")

    return traced


def load_torchscript(path: str | Path) -> torch.jit.ScriptModule:
    """Load a TorchScript model."""
    return torch.jit.load(str(path))


# ─── ONNX Export ─────────────────────────────────────────────────────────

def export_onnx(
    model: nn.Module,
    example_input: torch.Tensor,
    save_path: str | Path,
    input_names: Optional[list[str]] = None,
    output_names: Optional[list[str]] = None,
    opset_version: int = 17,
    dynamic_batch: bool = True,
) -> None:
    """Export model to ONNX format.

    Args:
        model: Trained PyTorch model in eval mode.
        example_input: Representative input (single sample or batch).
        save_path: Output .onnx file path.
        input_names: Names for input tensors (e.g., ["image"]).
        output_names: Names for output tensors (e.g., ["logits"]).
        opset_version: ONNX opset version (17+ recommended for good PyTorch support).
        dynamic_batch: If True, first dim (batch) is dynamic.

    Note:
        ONNX Runtime (`pip install onnxruntime-gpu`) provides cross-platform
        inference with additional optimizations beyond TorchScript.
    """
    model.eval()
    device = next(model.parameters()).device
    example_input = example_input.to(device)

    if input_names is None:
        input_names = ["input"]
    if output_names is None:
        output_names = ["output"]

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {name: {0: "batch_size"} for name in input_names}
        dynamic_axes.update({name: {0: "batch_size"} for name in output_names})

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            model,
            example_input,
            str(save_path),
            export_params=True,            # store trained weights in the model
            opset_version=opset_version,
            do_constant_folding=True,       # precompute constant subgraphs
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
        )

    logger.info(f"ONNX model saved to {save_path} (opset {opset_version})")


def verify_onnx(onnx_path: str | Path) -> bool:
    """Verify ONNX model structure with onnx.checker."""
    try:
        import onnx
        model = onnx.load(str(onnx_path))
        onnx.checker.check_model(model)
        logger.info(f"ONNX model {onnx_path} verified OK")
        return True
    except ImportError:
        logger.warning("onnx not installed; skipping verification")
        return True
    except Exception as e:
        logger.error(f"ONNX verification failed: {e}")
        return False


# ─── ONNX Runtime Inference ──────────────────────────────────────────────

class ONNXInferenceModel:
    """Wrapper for ONNX Runtime inference with NumPy I/O.

    Usage:
        model = ONNXInferenceModel("resnet18.onnx")
        outputs = model.run(input_numpy_array)
    """

    def __init__(self, onnx_path: str | Path):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime not installed. Run: pip install onnxruntime-gpu"
            )

        # Try CUDA first, fall back to CPU
        providers = [
            ("CUDAExecutionProvider", {"device_id": 0}),
            "CPUExecutionProvider",
        ]

        self.session = ort.InferenceSession(
            str(onnx_path), providers=providers
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        logger.info(
            f"ONNX Runtime session created with {self.session.get_providers()[0]}"
        )

    def run(self, input_array: "np.ndarray") -> list["np.ndarray"]:
        """Run inference. Input must be float32 NumPy array."""
        return self.session.run(
            self.output_names, {self.input_name: input_array}
        )

    def __call__(self, input_array: "np.ndarray") -> list["np.ndarray"]:
        return self.run(input_array)


# ─── Model size comparison ────────────────────────────────────────────────

def get_model_size(path: str | Path) -> float:
    """Return model file size in MB."""
    return Path(path).stat().st_size / (1024 * 1024)
