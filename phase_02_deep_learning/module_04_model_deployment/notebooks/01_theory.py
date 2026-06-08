# %% [markdown]
# # Module 2.4 — 模型部署基础：交互式理论
#
# ## 学习目标
#
# 训练好的模型只在 Jupyter 里跑是没用的——必须部署到机器人上。本 notebook 覆盖从 PyTorch 模型到推理引擎的完整知识链：
#
# 1. **TorchScript**: trace vs script、graph optimization、frozen model
# 2. **ONNX**: 开放标准、opset 版本、ONNX Runtime 推理
# 3. **TensorRT**: kernel auto-tuning、layer fusion、FP16/INT8 精度
# 4. **量化**: 动态/静态量化、QAT、精度-速度权衡
# 5. **实时推理**: 延迟预算、jitter 控制、batch=1 优化
#
# > 预计有效课时：1.5 小时

# %%
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import time
import os

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
has_cuda = torch.cuda.is_available()
print(f"Device: {device}, CUDA: {has_cuda}")


# %% [markdown]
# ---
#
# ## 1. TorchScript — Python → 高性能图 IR
#
# ### 1.1 为什么需要 TorchScript？
#
# PyTorch eager mode（你平时写的那种）是**解释执行**的：每个 Python 操作都触发一次 CUDA kernel launch。
# 对于大模型，kernel launch overhead 可能比计算本身还大。
#
# TorchScript 将 Python 代码编译为**静态计算图**——多个操作可以融合为一个 kernel，大幅减少 launch 次数。
#
# ### 1.2 trace vs script
#
# | 维度 | `torch.jit.trace()` | `torch.jit.script()` |
# |------|---------------------|----------------------|
# | 原理 | 记录一次前向的 tensor 操作序列 | 解析 Python AST 转为 TorchScript IR |
# | 控制流 | ❌ 看不见 if/for (与数据相关的) | ✅ 完整保留 |
# | 动态 shape | ❌ 固定第一次看到的 shape | ✅ 支持 (需类型标注) |
# | 适用场景 | CNN/ResNet/ViT (前馈网络) | 含 if 分支、可变长度循环的模型 |
# | 易用性 | 简单——给一个 example 即可 | 可能需要修改代码 (去掉 `**kwargs` 等) |
#
# **机器人场景推荐**: 视觉 backbone → `trace`；策略网络含 if → `script`

# %%
# 演示：trace 的陷阱——控制流被"冻结"

class ControlFlowModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch_a = nn.Linear(10, 5)
        self.branch_b = nn.Linear(10, 5)
    
    def forward(self, x):
        # 训练模式走 branch_a，推理走 branch_b
        if self.training:
            return self.branch_a(x)
        else:
            return self.branch_b(x)

model = ControlFlowModel()

# trace: 在 eval 模式下 trace → 只看到 branch_b
model.eval()
traced = torch.jit.trace(model, torch.randn(1, 10))

# 现在"切换到 train 模式"，看看 traced 会怎样
traced.train()  # 修改 training flag
x = torch.randn(1, 10)
out_trace = traced(x)
out_original = model.train()(x)  # 原始模型在 train 模式

print(f"Traced (should be branch_a after .train()): {out_trace[0,:3]}")
print(f"Original train mode (branch_a):              {out_original[0,:3]}")
print(f"Are they == ? {torch.allclose(out_trace, out_original)}")
print("\n→ trace 的 if 被冻结为 False（trace 时 self.training=False）")
print("→ 即使后来 .train() 也没用——控制流已经是静态的了")

# %% [markdown]
# ### 1.3 图优化
#
# `torch.jit.freeze()` 和 `torch.jit.optimize_for_inference()` 做了哪些优化？
#
# 1. **Constant folding**: `3*5` → `15`（预计算常量表达式）
# 2. **Dead code elimination**: 移除 inference 时不需要的 dropout/bn training 分支
# 3. **Operator fusion**: Conv+BN → fused Conv（减少 kernel launch + 省显存）
# 4. **Inlining**: 内联小函数减少调用开销
#
# ```python
# traced = torch.jit.trace(model, example_input)
# traced = torch.jit.freeze(traced)                     # inline + fold
# traced = torch.jit.optimize_for_inference(traced)      # fuse + eliminate
# ```

# %% [markdown]
# ---
#
# ## 2. ONNX — 跨框架的开放标准
#
# ### 2.1 为什么需要 ONNX？
#
# PyTorch 训练 → TensorRT 推理需要中间格式。ONNX (Open Neural Network Exchange) 就是这个"通用语言"。
#
# ```
# PyTorch → ONNX → ONNX Runtime (跨平台 CPU/GPU)
#                 → TensorRT (NVIDIA GPU 最优)
#                 → OpenVINO (Intel CPU/VPU)
#                 → CoreML (Apple)
#                 → tflite (mobile)
# ```
#
# ### 2.2 Opset 版本
#
# ONNX 的算子集 (opset) 定义了支持哪些操作。版本越高支持的操作越多，但需要 runtime 也支持。
#
# - **Opset 11**: 基础算子 (2019)，广泛兼容
# - **Opset 14**: 加入 `Trilu` 等，适合大多数模型
# - **Opset 17**: 最新稳定版 (2023)，更好的 attention 支持
#
# **规则**: 用 runtime 支持的最高 opset。TensorRT 8.6 支持到 opset 17。
#
# ### 2.3 Dynamic Batch
#
# 默认导出时 batch size 是固定的。设置 `dynamic_axes={'input': {0: 'batch'}}` 可以让 ONNX 接受任意 batch size——对于机器人应用（有时 batch=1，有时 batch=16）至关重要。

# %%
# ONNX 导出演示（生成但不实际运行——需要 ONNX Runtime 环境）
print("ONNX 导出标准流程（伪代码）:")
print("""
# Step 1: 准备模型和示例输入
model = ResNet18().eval()
example = torch.randn(1, 3, 224, 224)

# Step 2: 导出
torch.onnx.export(
    model, example, 'resnet18.onnx',
    export_params=True,        # 将权重嵌入模型文件
    opset_version=17,
    do_constant_folding=True,  # 预计算常量
    input_names=['image'],
    output_names=['logits'],
    dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}}
)

# Step 3: 验证
import onnx
onnx_model = onnx.load('resnet18.onnx')
onnx.checker.check_model(onnx_model)  # 结构验证

# Step 4: ONNX Runtime 推理
import onnxruntime as ort
session = ort.InferenceSession('resnet18.onnx')
outputs = session.run(None, {'image': example.numpy()})
""")
print("关键优势: ONNX Runtime 通常比 TorchScript 快 20-30%（更多 operator fusion）")

# %% [markdown]
# ---
#
# ## 3. TensorRT — NVIDIA GPU 推理引擎
#
# ### 3.1 TensorRT 的三个优化层次
#
# | 优化 | 原理 | 典型加速 |
# |------|------|---------|
# | **Layer Fusion** | Conv+BN+ReLU → 单一 CBR kernel | 20-30% |
# | **Kernel Auto-Tuning** | 针对具体 GPU 架构 (SM) 选择最优 kernel | 10-20% |
# | **Precision Reduction** | FP32 → FP16 / INT8 | 2-4× |
# | **Tensor Memory** | 复用显存、消除 concat/transpose | 10-15% (显存) |
#
# ### 3.2 TensorRT 在机器人中的应用
#
# ```
# Jetson Orin 上的部署管线:
# PyTorch 模型 → ONNX → trtexec → TensorRT engine (.engine)
#                                   → FP16: 2× 加速, ~0.1% 精度损失
#                                   → INT8: 4× 加速, ~1% 精度损失 (需校准)
# ```
#
# TensorRT 的代价是**首次构建引擎需要几分钟**（kernel auto-tuning）。离线做好 engine，在线直接加载。
#
# **思考**: 如果你的机器人视觉 pipeline 需要 <10ms 推理延迟（120Hz 控制频率），你会选择哪个精度？

# %%
# TensorRT engine 构建流程（概念性）
print("TensorRT 标准构建流程 (trtexec CLI):")
print("""
# 方式 1: 从 ONNX 构建
trtexec --onnx=resnet18.onnx \\
        --saveEngine=resnet18_fp16.engine \\
        --fp16 \\
        --workspace=2048

# 方式 2: INT8 (需要校准数据)
trtexec --onnx=resnet18.onnx \\
        --saveEngine=resnet18_int8.engine \\
        --int8 \\
        --calib=calibration_cache.cache

# 方式 3: Python API (torch-tensorrt 或 tensorrt 包)
import torch_tensorrt
trt_model = torch_tensorrt.compile(model,
    inputs=[torch_tensorrt.Input((1,3,224,224))],
    enabled_precisions={torch.float, torch.half},
)
""")
print("\n如果没有 TensorRT 环境，本课程重点掌握 TorchScript + ONNX Runtime。")

# %% [markdown]
# ---
#
# ## 4. 量化 — 让模型"瘦身"
#
# ### 4.1 三种量化方法
#
# | 方法 | 权重精度 | 激活精度 | 需要校准数据 | 典型精度损失 | 加速 |
# |------|---------|---------|-------------|-------------|------|
# | **动态量化** | INT8 | FP32 | ❌ 不需要 | 1-2% | 1.5-2× (CPU) |
# | **静态量化** | INT8 | INT8 | ✅ 100-200 batch | 2-5% | 2-4× (CPU) |
# | **QAT** | INT8 | INT8 | ✅ 训练时校准 | 0.5-1% | 2-4× (CPU) |
#
# **机器人场景**: 
# - Jetson 部署 (GPU) → 优先用 TensorRT FP16/INT8，不用 PyTorch 量化
# - 树莓派 / 无 GPU 边缘设备 → PyTorch 静态量化到 INT8

# %%
# 动态量化演示
print("动态量化一行代码:")
print("  model_q = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)")

# 展示量化前后的大小差异
class DemoBigLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(1024, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.fc3 = nn.Linear(1024, 10)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

model_fp32 = DemoBigLinear()
model_int8 = torch.quantization.quantize_dynamic(
    model_fp32, {nn.Linear}, dtype=torch.qint8
)

# 比较参数量
def model_size_mb(model):
    total = sum(p.numel() * p.element_size() for p in model.state_dict().values())
    return total / (1024 * 1024)

print(f"FP32 model size: {model_size_mb(model_fp32):.2f} MB")
print(f"INT8 model size: {model_size_mb(model_int8):.2f} MB")
print(f"\n→ INT8 理论上可以将 Linear 层缩小 4× (32bit → 8bit)")


# %% [markdown]
# ---
#
# ## 5. 实时推理约束
#
# ### 5.1 延迟预算
#
# 机器人控制频率与推理延迟的关系：
#
# | 控制频率 | 周期 | 最大推理延迟 | 典型应用 |
# |---------|------|------------|---------|
# | 1000 Hz | 1 ms | < 0.5 ms | 电流环控制 |
# | 200 Hz | 5 ms | < 2 ms | 关节扭矩控制 |
# | 50 Hz | 20 ms | < 10 ms | 视觉伺服 |
# | 10 Hz | 100 ms | < 50 ms | VLA 任务规划 |
#
# **关键**: p99 延迟比平均延迟更重要——偶尔一次的 50ms spike 可能导致机器人抖动。
#
# ### 5.2 Batch=1 的特殊性
#
# 在线推理通常是 batch=1（一次处理一个样本）。大部分 GPU kernel 在 batch=1 时利用率极低。
#
# 优化技巧：
# 1. 用 TensorRT 的 kernel auto-tuning 针对 batch=1 优化
# 2. 考虑用 CPU 做 batch=1 推理（没有 kernel launch overhead）
# 3. Batch 复用：如果多个 camera 同时推理，合并为一个 batch

# %%
# 演示：batch size 对 latency 的影响

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, 10)
    
    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))

model = SimpleCNN().to(device).eval()

batch_sizes = [1, 2, 4, 8, 16, 32]
latency_per_sample = []

for bs in batch_sizes:
    x = torch.randn(bs, 3, 32, 32).to(device)
    
    # Warmup
    for _ in range(20):
        _ = model(x)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    t0 = time.perf_counter()
    for _ in range(100):
        _ = model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    elapsed = (time.perf_counter() - t0) * 1000 / 100  # ms per batch
    latency_per_sample.append(elapsed / bs)  # ms per sample
    print(f"Batch={bs:2d}: {elapsed:8.3f} ms/batch, {elapsed/bs:8.3f} ms/sample")

# Plot
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(batch_sizes, latency_per_sample, 'bo-', markersize=8)
ax.set_xlabel('Batch Size'); ax.set_ylabel('Latency per Sample (ms)')
ax.set_title('Batch Size vs Per-Sample Latency', fontweight='bold')
ax.grid(True, alpha=0.3)
plt.show()

print("\n关键洞察: batch=1 时 GPU 利用率最低 → 延迟/sample 最高。")
print("但在线推理不能等——必须 batch=1。这就是 TensorRT 优化的价值所在。")

# %% [markdown]
# ---
#
# ## 6. 本课小结
#
# | 技术 | 延迟 (相对 PyTorch) | 复杂度 | 适用 |
# |------|-------------------|--------|------|
# | PyTorch eager | 1.0× (baseline) | 零 | 训练、实验 |
# | TorchScript | 0.5-0.7× | 低 | Python-free 部署 |
# | ONNX Runtime | 0.4-0.6× | 中 | 跨平台、跨框架 |
# | TensorRT FP16 | 0.2-0.3× | 高 | Jetson/NVIDIA 最优 |
# | INT8 量化 | 0.1-0.25× | 中-高 | 边缘设备 |
#
# ### 部署决策树
#
# ```
# 部署平台?
# ├── NVIDIA GPU (Jetson/服务器)
# │   └── TensorRT FP16/INT8 (最优)
# ├── 跨平台 (Windows/Linux/Mac)
# │   └── ONNX Runtime
# ├── 树莓派 / 无 GPU
# │   └── PyTorch 静态量化 → INT8
# └── 快速原型 / 非性能敏感
#     └── TorchScript
# ```
#
# ### 自我检测
#
# 1. `torch.jit.trace()` 和 `torch.jit.script()` 的核心区别是什么？各举一个不适用对方的场景。
# 2. ONNX 的 opset version 是什么？如果 opset 太低会怎样？
# 3. 动态量化和静态量化的核心区别？为什么静态量化需要校准数据？
# 4. 在 Jetson Orin 上部署视觉模型，你选 TensorRT 还是 PyTorch 量化？为什么？
# 5. 机器人控制频率 200Hz，你的推理 pipeline 需要多低的延迟？p99 和 mean 哪个更重要？
#
# > 下一课: [02_code_along.ipynb](./02_code_along.ipynb) — 全链路导出：TorchScript → ONNX → ONNX Runtime 对比
