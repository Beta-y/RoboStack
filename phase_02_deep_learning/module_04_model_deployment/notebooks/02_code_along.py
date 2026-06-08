# %% [markdown]
# # Module 2.4 — 跟练：全链路模型导出与 Benchmark
#
# ## 学习目标
#
# 本 notebook 带你**亲手走完**从 PyTorch 模型到部署格式的完整链路：
#
# 1. **TorchScript 导出**: trace vs script 对比
# 2. **ONNX 导出**: 验证 + ONNX Runtime 推理
# 3. **Benchmark**: 测量延迟分布 (p50/p95/p99) 和吞吐量
# 4. **量化**: 动态量化 + 精度-大小权衡分析
#
# > ⚡ 看到 🔮 先预测，看到 TODO 先自己写，看到 🧪 刻意破坏。

# %%
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import time
import os
import tempfile
from pathlib import Path

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


# %% [markdown]
# ---
#
# ## Step 1: 准备模型
#
# 先用一个简单的 CNN 做实验对象（替换为 ResNet-18 只需改一行）。

# %%
class DemoCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(32, num_classes)
    
    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.flatten(1))

model = DemoCNN().eval().to(device)
example_input = torch.randn(1, 3, 32, 32).to(device)

with torch.no_grad():
    out = model(example_input)

n_params = sum(p.numel() for p in model.parameters())
print(f"Model: {n_params:,} params, output shape: {out.shape}")


# %% [markdown]
# ---
#
# ## Step 2: TorchScript 导出

# %% [markdown]
# ### 🔮 预测 1
#
# 对一个纯前馈 CNN（没有 if/for），`torch.jit.trace()` 和 `torch.jit.script()` 的导出结果：
# 1. 推理速度会有差别吗？为什么？
# 2. 文件大小会有差别吗？
# 3. 哪种方式更容易遇到导出错误？

# %%
# TODO: 导出 TorchScript（trace 方式）

def export_trace(model, example_input, save_path):
    """用 trace 导出 TorchScript 并优化"""
    model.eval()
    
    # Step 1: trace
    with torch.no_grad():
        traced = torch.jit.trace(model, example_input)
    
    # Step 2: freeze (inline submodules, fold constants)
    # TODO: traced = torch.jit.freeze(traced)
    
    # Step 3: optimize for inference
    # TODO: traced = torch.jit.optimize_for_inference(traced)
    
    # Step 4: save
    # TODO: torch.jit.save(traced, save_path)
    
    return traced

# Export
ts_path = Path(tempfile.gettempdir()) / "demo_cnn_trace.pt"
ts_model = export_trace(model, example_input, ts_path)
file_size_mb = ts_path.stat().st_size / (1024 * 1024)

print(f"TorchScript model saved: {ts_path}")
print(f"File size: {file_size_mb:.2f} MB")

# Verify output matches
with torch.no_grad():
    out_orig = model(example_input)
    out_ts = ts_model(example_input)
    max_diff = (out_orig - out_ts).abs().max().item()
    print(f"Max output difference: {max_diff:.2e}  ← should be ~0")

# %% [markdown]
# <details>
# <summary>🔒 提示 — export_trace</summary>
#
# ```python
# traced = torch.jit.freeze(traced)
# traced = torch.jit.optimize_for_inference(traced)
# torch.jit.save(traced, save_path)
# ```
# </details>

# %% [markdown]
# ---
#
# ## Step 3: ONNX 导出 + ONNX Runtime 推理

# %%
# TODO: 导出 ONNX 并验证

onnx_path = Path(tempfile.gettempdir()) / "demo_cnn.onnx"

# Step 1: 导出
torch.onnx.export(
    model, example_input, str(onnx_path),
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=['image'],
    output_names=['logits'],
    dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}},
)
print(f"ONNX exported: {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")

# Step 2: 验证 ONNX 结构
try:
    import onnx
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX model structure verified")
except ImportError:
    print("⚠️  onnx not installed; skipping structural verification.")
    print("   pip install onnx")
except Exception as e:
    print(f"❌ ONNX verification failed: {e}")

# %%
# TODO: ONNX Runtime 推理

try:
    import onnxruntime as ort
    
    # Create session
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device.type == 'cuda' else ['CPUExecutionProvider']
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    print(f"ONNX Runtime using: {session.get_providers()[0]}")
    
    # Run inference
    input_name = session.get_inputs()[0].name
    ort_outputs = session.run(None, {input_name: example_input.cpu().numpy()})
    
    # Compare with PyTorch output
    ort_out = torch.from_numpy(ort_outputs[0])
    with torch.no_grad():
        pt_out = model(example_input.cpu())
    max_diff = (pt_out - ort_out).abs().max().item()
    print(f"Max diff (PyTorch vs ONNX Runtime): {max_diff:.2e}")
    
except ImportError:
    print("⚠️  onnxruntime not installed.")
    print("   pip install onnxruntime  # CPU only")
    print("   pip install onnxruntime-gpu  # with CUDA support")


# %% [markdown]
# ### 🔮 预测 2
#
# 1. ONNX Runtime 的输出和 PyTorch 的输出应该完全一致吗？（考虑浮点运算的 non-determinism）
# 2. 为什么在多平台上部署（训练用 NVIDIA、推理用 Intel CPU），ONNX 比 TorchScript 更合适？

# %% [markdown]
# ---
#
# ## Step 4: Benchmark 对比

# %%
# TODO: 实现延迟 benchmark

def benchmark_inference(inference_fn, input_tensor, warmup=50, iterations=200):
    """测量单样本推理延迟，返回 stats dict"""
    # Warmup
    for _ in range(warmup):
        _ = inference_fn(input_tensor)
    
    # Measure
    timings = []
    if input_tensor.device.type == 'cuda':
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(iterations):
            start.record()
            _ = inference_fn(input_tensor)
            end.record()
            torch.cuda.synchronize()
            timings.append(start.elapsed_time(end))  # ms
    else:
        for _ in range(iterations):
            t0 = time.perf_counter()
            _ = inference_fn(input_tensor)
            timings.append((time.perf_counter() - t0) * 1000)
    
    timings = np.array(timings)
    return {
        'mean_ms': np.mean(timings),
        'median_ms': np.median(timings),
        'p95_ms': np.percentile(timings, 95),
        'p99_ms': np.percentile(timings, 99),
        'std_ms': np.std(timings),
    }

# Benchmark all backends
print("Benchmarking inference backends...")
print(f"{'Backend':<20} {'Mean (ms)':>10} {'P95 (ms)':>10} {'P99 (ms)':>10}")
print("-" * 55)

results = {}

# 1. PyTorch eager
def pytorch_fn(x):
    with torch.no_grad():
        return model(x)

results['PyTorch'] = benchmark_inference(pytorch_fn, example_input)

# 2. TorchScript
def ts_fn(x):
    return ts_model(x)

results['TorchScript'] = benchmark_inference(ts_fn, example_input)

# 3. ONNX Runtime (if available)
try:
    import onnxruntime as ort
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_np = example_input.cpu().numpy()
    
    def ort_fn(x):
        return torch.from_numpy(session.run(None, {input_name: x.cpu().numpy()})[0])
    
    results['ONNX Runtime'] = benchmark_inference(ort_fn, example_input)
except (ImportError, NameError):
    results['ONNX Runtime'] = {'mean_ms': float('nan'), 'p95_ms': float('nan'), 'p99_ms': float('nan')}

for name, r in results.items():
    print(f"{name:<20} {r['mean_ms']:10.3f} {r['p95_ms']:10.3f} {r['p99_ms']:10.3f}")

# Plot latency distribution
fig, ax = plt.subplots(figsize=(10, 5))
names = list(results.keys())
means = [r['mean_ms'] for r in results.values()]
p95s = [r['p95_ms'] for r in results.values()]
p99s = [r['p99_ms'] for r in results.values()]

x = np.arange(len(names))
width = 0.25
ax.bar(x - width, means, width, label='Mean', color='steelblue')
ax.bar(x, p95s, width, label='P95', color='orange')
ax.bar(x + width, p99s, width, label='P99', color='red')
ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel('Latency (ms)')
ax.set_title('Inference Latency: Backend Comparison', fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

print("\n观察 P95/P99 vs Mean:")
print("- 如果 P99 >> Mean → 有偶发的大延迟 (jitter)——实时控制的天敌")
print("- 如果 P99 ≈ Mean → 延迟稳定，适合控制回路")

# %% [markdown]
# ---
#
# ## Step 5: 动态量化
#
# ### 🔮 预测 3
#
# 对 DemoCNN (包含 Conv+BatchNorm+ReLU+Linear)：
# 1. 动态量化哪些层？为什么不是所有层？
# 2. 文件大小大约缩小多少？
# 3. CPU 推理会加速吗？GPU 推理呢？

# %%
# TODO: 动态量化

model_cpu = DemoCNN().eval().cpu()  # 量化需要在 CPU 上

# 动态量化
model_q = torch.quantization.quantize_dynamic(
    model_cpu,
    {nn.Linear},  # 量化哪些层类型
    dtype=torch.qint8,
)

# 比较大小和输出
def model_size(model):
    total = sum(p.numel() * p.element_size() for p in model.state_dict().values())
    return total / (1024 * 1024)

def get_output(model, x):
    with torch.no_grad():
        out = model(x)
    return out[0] if isinstance(out, tuple) else out

size_fp32 = model_size(model_cpu)
size_int8 = model_size(model_q)

x_cpu = example_input.cpu()
out_fp32 = get_output(model_cpu, x_cpu)
out_int8 = get_output(model_q, x_cpu)

max_diff = (out_fp32 - out_int8).abs().max().item()

print(f"FP32 size: {size_fp32:.3f} MB")
print(f"INT8 size: {size_int8:.3f} MB")
print(f"Size reduction: {(1 - size_int8/size_fp32)*100:.1f}%")
print(f"Max output diff: {max_diff:.4f}  ← 量化引入的精度损失")

# %% [markdown]
# ### 🧪 实验区
#
# | 实验 | 操作 | 观察 |
# |------|------|------|
# | Trace 含 if 的模型 | 写一个 forward 中有 `if self.training` 的模型 | 切换到 train 后 trace 的行为 |
# | Opset 降级 | 用 `opset_version=11` 导出 | 有警告吗？推理正常吗？ |
# | 量化 Linear+Conv | 量化所有 `{nn.Linear, nn.Conv2d}` | 和只量化 Linear 差别多大？ |

# %% [markdown]
# ---
#
# ## 本课小结
#
# - [ ] 我**亲手走完**了 PyTorch → TorchScript → ONNX → ONNX Runtime 的全链路
# - [ ] 我**测量过**至少 2 个 backend 的延迟分布（mean + p95 + p99）
# - [ ] 我**能解释**为什么 trace 不适用于有数据相关控制流的模型
# - [ ] 我**运行过**动态量化并对比了精度损失
# - [ ] 我**知道**在 Jetson 上部署时该选 TensorRT 而不是 PyTorch 量化
#
# > 下一课: [03_exercise.ipynb](./03_exercise.ipynb) — 完整部署 Benchmark + 部署就绪检查清单
