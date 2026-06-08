# %% [markdown]
# # Module 2.3 — 训练工程化：交互式理论
#
# ## 学习目标
#
# 本 notebook 覆盖将模型从"能跑"提升到"生产级"的五大工程支柱：
#
# 1. **DataLoader 工程**: num_workers, pin_memory, prefetch_factor, collate_fn
# 2. **混合精度训练 (AMP)**: FP16/BF16, GradScaler, loss scaling 原理
# 3. **分布式训练 (DDP)**: Ring-AllReduce, gradient sync, process groups
# 4. **实验管理**: WandB hyperparameter tracking, TensorBoard, config logging
# 5. **训练诊断**: loss landscape, gradient norm, overfitting detection, LR finder
#
# > 预计有效课时：1.5 小时（含演示与互动）

# %%
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import numpy as np
import time
import math

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
has_cuda = torch.cuda.is_available()
print(f"Device: {device}")
print(f"CUDA available: {has_cuda}")
if has_cuda:
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# %% [markdown]
# ---
#
# ## 1. DataLoader — GPU 喂不饱 = 算力浪费
#
# ### 1.1 数据管线的瓶颈
#
# 训练循环中，GPU 空闲时间的主要来源是 **CPU→GPU 数据传输**。一张 A100 可以在 1ms 内完成一个 batch 的前向+后向，但如果 CPU 花 5ms 才准备好下一个 batch，GPU 利用率只有 16%。
#
# ```
# 低效:  GPU ████░░░░░░░░░░░░░░░░░░░░  ← 大量空闲
#         CPU ░░░░████████░░░░████████  ← 数据加载是瓶颈
#
# 高效:  GPU ██████████████████████████  ← 持续计算
#         CPU ██████████████████████████  ← prefetch 提前准备
# ```
#
# **关键参数**:
# - `num_workers > 0`: 用子进程异步加载（主进程不阻塞）
# - `pin_memory=True`: 将数据锁页在 CPU RAM → GPU 拷贝更快（DMA 直接传输）
# - `prefetch_factor`: 每个 worker 提前准备的 batch 数
# - `persistent_workers=True`: worker 进程复用（省去每次 fork 的开销）

# %%
# Benchmark: DataLoader num_workers 对 throughput 的影响
# 模拟一个"轻量计算"场景（GPU 很快完成前向）

class DummyDataset(torch.utils.data.Dataset):
    """模拟图像数据集：返回随机 tensor + 标签"""
    def __init__(self, n=10000, size=(3, 224, 224)):
        self.n = n
        self.size = size
    def __len__(self):
        return self.n
    def __getitem__(self, idx):
        # 模拟 I/O: 读取并解码图像（约 5ms）
        time.sleep(0.003)
        return torch.randn(self.size), idx % 10

def benchmark_workers(num_workers_list, batch_size=32, epochs=1):
    results = {}
    dataset = DummyDataset(1000)
    
    for nw in num_workers_list:
        loader = DataLoader(dataset, batch_size=batch_size, 
                           shuffle=True, num_workers=nw,
                           pin_memory=False)
        
        t0 = time.perf_counter()
        batches = 0
        for data, target in loader:
            batches += 1
        elapsed = time.perf_counter() - t0
        results[nw] = elapsed
        print(f"  num_workers={nw:2d}: {elapsed:.2f}s ({batches} batches)")
    
    return results

print("DataLoader num_workers benchmark (模拟 I/O 密集型场景):")
worker_list = [0, 1, 2, 4]
results = benchmark_workers(worker_list)

# Plot
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(range(len(results)), list(results.values()), 
       tick_label=[f'{w}' for w in results.keys()])
ax.set_xlabel('num_workers'); ax.set_ylabel('Elapsed (s)')
ax.set_title('DataLoader Throughput vs num_workers', fontweight='bold')
ax.grid(axis='y', alpha=0.3)
plt.show()

print("\n关键洞察: num_workers=0 时主进程自己加载数据，GPU 在等待。")
print("num_workers >= 2 通常是最优区间（取决于 CPU 核心数）。")

# %% [markdown]
# ### 1.2 collate_fn — 自定义 batch 组装
#
# 在机器人数据集中，每个样本可能包含不同长度的轨迹、多模态数据（RGB + depth + joint angles）。
# `collate_fn` 让你自定义如何将 N 个样本组合成 batch。
#
# ```python
# def robot_collate(batch):
#     """Batch 组装：处理变长序列 + 多模态数据"""
#     rgbs = [item['rgb'] for item in batch]
#     joints = [item['joints'] for item in batch]  # 不同长度！
#     
#     # Pad 变长序列
#     joints_padded = torch.nn.utils.rnn.pad_sequence(joints, batch_first=True)
#     # 创建 mask 标记哪些是 padding
#     lengths = torch.tensor([len(j) for j in joints])
#     
#     return {
#         'rgb': torch.stack(rgbs),
#         'joints': joints_padded,
#         'lengths': lengths,
#     }
# ```
#
# **思考**: 为什么变长序列的 batch 需要 padding？如果不 padding，DataLoader 的 `default_collate` 会报什么错？

# %% [markdown]
# ---
#
# ## 2. 混合精度训练 (AMP)
#
# ### 2.1 FP16 的原理与陷阱
#
# 混合精度训练 = 大部分计算用 FP16（快 2-3×）+ 关键部分保留 FP32（master weights, 某些归约）。
#
# **为什么需要 GradScaler？** FP16 的表示范围很窄（最小正数 ≈ 6×10⁻⁸）。很多梯度值比这还小，直接转为 FP16 会变成 0（下溢），导致参数永远不更新。
#
# GradScaler 的做法：
# 1. 前向计算：FP16
# 2. Loss × Scale Factor（如 2¹⁶）→ 放大 loss
# 3. 反向传播：FP16（梯度也被放大了）
# 4. 优化器更新前：梯度 ÷ Scale Factor → 恢复真实梯度
# 5. 动态调整 Scale Factor（如果溢出则减小）
#
# ```python
# scaler = torch.cuda.amp.GradScaler()
#
# with torch.cuda.amp.autocast():
#     output = model(data)
#     loss = criterion(output, target)
#
# scaler.scale(loss).backward()      # 替代 loss.backward()
# scaler.step(optimizer)             # 替代 optimizer.step()
# scaler.update()                    # 更新 scale factor
# ```

# %%
# 演示 FP16 vs FP32 的精度差异

# 创建一个有极端值范围的 tensor
x = torch.tensor([1e-05, 1e-06, 1e-07, 1e-08, 1e-09, 1e-10], dtype=torch.float32)

print("FP32 vs FP16 表示能力对比:")
print(f"{'Value':>12} {'FP32':>12} {'FP16':>12} {'FP16==0?':>10}")
print("-" * 50)

for val in x.numpy():
    fp32_val = torch.tensor([val], dtype=torch.float32).item()
    fp16_val = torch.tensor([val], dtype=torch.float16).item()
    is_zero = fp16_val == 0.0
    print(f"{val:12.0e} {fp32_val:12.6e} {fp16_val:12.6e} {'⚠️ YES' if is_zero else 'no':>10}")

print(f"\nFP16 最小正数: {torch.finfo(torch.float16).smallest_normal:.2e}")
print(f"FP16 最大数:   {torch.finfo(torch.float16).max:.2e}")
print("\n→ 梯度值如果 < 6e-8，在 FP16 中直接变成 0 —— GradScaler 解决了这个问题。")

# %% [markdown]
# ---
#
# ## 3. 分布式训练 (DDP)
#
# ### 3.1 DataParallel vs DistributedDataParallel
#
# | 维度 | `nn.DataParallel` | `DistributedDataParallel` |
# |------|-------------------|--------------------------|
# | 实现方式 | 单进程多线程 | 多进程（每个 GPU 一个进程） |
# | 通信 | 主 GPU 收集所有梯度 | Ring-AllReduce（对等通信） |
# | GPU 利用率 | 主 GPU 负载高（瓶颈） | 所有 GPU 均匀负载 |
# | 速度 | 慢（Python GIL + scatter/gather 开销） | 快（NCCL backend，GPU 直连） |
# | 鲁棒性 | fork 模式有死锁风险 | 生产级 |
#
# **结论**: 永远用 DDP，不要用 DataParallel。
#
# ### 3.2 Ring-AllReduce
#
# DDP 的核心通信算法。N 个 GPU 排成逻辑环，梯度聚合分两步：
#
# 1. **Scatter-Reduce**: 每个 GPU 发送一部分梯度给下一个 GPU，同时接收上一 GPU 的部分和。经过 N-1 步后，每个 GPU 持有 1/N 的全局梯度总和。
# 2. **AllGather**: 每个 GPU 将自己的部分广播给所有其他 GPU。经过 N-1 步后，所有 GPU 拥有完整的全局梯度。
#
# 总通信量: $2(N-1)/N \cdot \text{grad\_size}$，与 GPU 数量几乎无关——几乎线性扩展！

# %%
# DDP 启动示例（概念性，不实际运行——需要多 GPU）
print("DDP 标准启动模式（伪代码）:")
print("""
# train_ddp.py
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

def main():
    # 1. 初始化进程组
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    
    # 2. 模型 + DDP wrapper
    model = MyModel().to(local_rank)
    model = DDP(model, device_ids=[local_rank])
    
    # 3. DistributedSampler: 每个 GPU 看到不同的数据
    sampler = DistributedSampler(dataset, shuffle=True)
    loader = DataLoader(dataset, batch_size=32, sampler=sampler)
    
    # 4. 训练循环（与单 GPU 几乎相同——魔法在 DDP wrapper 里）
    for epoch in range(100):
        sampler.set_epoch(epoch)  # 确保每个 epoch shuffle 不同
        for data, target in loader:
            loss = criterion(model(data), target)
            loss.backward()  # DDP 自动做 allreduce！
            optimizer.step()
            optimizer.zero_grad()

# 启动命令:
# torchrun --nproc_per_node=4 train_ddp.py
""")
print("关键: loss.backward() 之后，DDP 自动触发 gradient allreduce。")
print("你不需要手动写任何通信代码——PyTorch 的 hook 机制在 backward 中完成了同步。")


# %% [markdown]
# ---
#
# ## 4. 实验管理与训练诊断
#
# ### 4.1 WandB vs TensorBoard
#
# | 特性 | TensorBoard | WandB |
# |------|------------|-------|
# | 部署 | 本地 (localhost:6006) | 云端 + 本地 |
# | 实验对比 | 手动选择 | 自动表格 + 筛选 |
# | 超参搜索 | 需要插件 | 内置 Sweep |
# | 协作分享 | 需要端口转发 | URL 链接 |
# | 离线使用 | 支持 | 支持 (offline mode) |
#
# **机器人项目推荐**: WandB for 云端实验跟踪（与合作者分享），TensorBoard for 本地快速调试。

# %% [markdown]
# ### 4.2 训练诊断 Checklist
#
# 训练不收敛时，按以下顺序排查：
#
# 1. **Loss 曲线** — 是否下降？是否震荡？
#    - Loss 不下降 → LR 太小、梯度消失、数据没归一化
#    - Loss 剧烈震荡 → LR 太大、batch size 太小
#    - Loss 突然 NaN → LR 爆炸、除零、log(0)
# 2. **梯度范数** — 是否正常范围 (1e-4 ~ 1e2)？
#    - 梯度 → 0 → 梯度消失（深度过深、激活函数饱和）
#    - 梯度 → infinity → 梯度爆炸（需要 gradient clipping）
# 3. **Train/Val Gap** — 是否过大？
#    - Gap 大 + Val 不降 → 过拟合（加 regularization / 数据增强）
#    - Gap 小 + 两者都不降 → 欠拟合（增大模型 / 更多训练）
# 4. **参数更新比例** — `|update| / |param|` 应约 1e-3
#    - 太小 → LR 不足
#    - 太大 → LR 过大，可能发散

# %%
# 监控梯度范数 — 训练中的关键诊断指标

def compute_grad_stats(model):
    """计算所有参数的梯度范数统计"""
    total_norm = 0.0
    layer_norms = {}
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2).item()
            total_norm += param_norm ** 2
            # 只记录最上层名称（简化显示）
            layer_name = name.split('.')[0]
            layer_norms[layer_name] = layer_norms.get(layer_name, 0) + param_norm ** 2
    
    total_norm = total_norm ** 0.5
    for k in layer_norms:
        layer_norms[k] = layer_norms[k] ** 0.5
    
    return total_norm, layer_norms

# 演示：用一个小网络跑几步，看梯度变化
demo_model = nn.Sequential(
    nn.Linear(20, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 3),
)

X = torch.randn(32, 20)
y = torch.randint(0, 3, (32,))
criterion = nn.CrossEntropyLoss()

print("Gradient norm evolution over first 5 steps:")
for step in range(5):
    out = demo_model(X)
    loss = criterion(out, y)
    if step == 0:
        demo_model.zero_grad()
        loss.backward()
    else:
        # Without zero_grad — show accumulation
        loss.backward()
    
    total_norm, layer_norms = compute_grad_stats(demo_model)
    print(f"  Step {step}: total ||grad|| = {total_norm:.4f}")

print("\n注意 Step 0→1: 梯度增加——因为没调 zero_grad，梯度累积了！")
print("这就是 gradient accumulation 的原理：多个 batch 的梯度加在一起再更新。")


# %% [markdown]
# ### 4.3 学习率调度策略
#
# 过去十年最常用的三种调度曲线：
#
# - **Step Decay**: 每隔 N 个 epoch 把 LR 减半。简单但粗暴——在"刚好"需要更小 LR 的时候可能已经衰减太多次。
# - **Cosine Annealing**: $\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})(1 + \cos(\frac{t}{T}\pi))$。平滑衰减，现代默认选择。
# - **Warmup + Cosine**: 前 $W$ 步线性增加 LR → 然后 cosine 衰减。训练 LLM/VLA 的事实标准。
#
# **为什么需要 warmup？** 训练开始时，参数是随机的，梯度的方向和大小极不稳定。直接用大学习率可能在第一步就把模型"炸飞"。Warmup 给优化器时间建立 Adam 的动量/方差统计。

# %%
# 可视化各种 LR 调度策略

def cosine_schedule(t, T_max, eta_max=0.1, eta_min=0.0):
    return eta_min + 0.5 * (eta_max - eta_min) * (1 + math.cos(math.pi * t / T_max))

def step_schedule(t, step_size=30, gamma=0.1, eta_max=0.1):
    return eta_max * (gamma ** (t // step_size))

def warmup_cosine(t, T_max, warmup=5, eta_max=0.1, eta_min=0.0):
    if t < warmup:
        return eta_max * t / warmup
    return cosine_schedule(t - warmup, T_max - warmup, eta_max, eta_min)

T = 100
ts = range(T)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Linear plot
axes[0].plot(ts, [step_schedule(t) for t in ts], label='Step (γ=0.1, step=30)')
axes[0].plot(ts, [cosine_schedule(t, T) for t in ts], label='Cosine')
axes[0].plot(ts, [warmup_cosine(t, T) for t in ts], label='Warmup + Cosine (warmup=5)')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('LR')
axes[0].set_title('Learning Rate Schedules (linear)', fontweight='bold')
axes[0].legend(); axes[0].grid(True, alpha=0.3)

# Log plot
axes[1].plot(ts, [step_schedule(t) for t in ts], label='Step')
axes[1].plot(ts, [cosine_schedule(t, T) for t in ts], label='Cosine')
axes[1].plot(ts, [warmup_cosine(t, T) for t in ts], label='Warmup + Cosine')
axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('LR (log)')
axes[1].set_yscale('log')
axes[1].set_title('Learning Rate Schedules (log scale)', fontweight='bold')
axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("Step vs Cosine 的关键区别:")
print("- Step: 突变 → 可能在衰减点附近震荡")
print("- Cosine: 连续 → 每个 epoch 的 LR 都略不同，探索更平滑")

# %% [markdown]
# ---
#
# ## 5. 本课小结
#
# | 主题 | 核心理解 | 机器人应用 |
# |------|---------|-----------|
# | **DataLoader** | num_workers + pin_memory = 喂饱 GPU | 多模态机器人数据（RGB+深度+关节）的异步加载 |
# | **AMP** | FP16 计算 + GradScaler 防下溢 | 训练 VLA 模型时节省 50% 显存，同显存下 batch 翻倍 |
# | **DDP** | Ring-AllReduce + hook 自动同步 | 多卡训练 RT-2/Octo 级模型 |
# | **LR Schedule** | Warmup + Cosine = 现代标配 | VLA 微调（Phase 9）的标准调度 |
# | **诊断** | Loss 曲线 + 梯度范数 → 快速定位问题 | 训练发散时不再盲目调参 |
#
# ### 自我检测
#
# 1. `num_workers=0` 和 `num_workers=4` 的区别是什么？为什么 0 会让 GPU 空闲？
# 2. 如果训练 loss 在第 1000 步突然变成 NaN，最可能的原因是什么？应该如何定位？
# 3. 为什么 AMP 需要 GradScaler？BF16 训练也需要吗？为什么？
# 4. DDP 的 `loss.backward()` 中发生了什么？为什么不用手动写 allreduce？
# 5. 你的训练曲线 train acc 99% / val acc 75%，gap 巨大。列出三个你可能尝试的修复方案。
#
# > 答案不必写出来——在心里过一遍，确保每个问题都能用一句话回答。
#
# > 下一课: [02_code_along.ipynb](./02_code_along.ipynb) — 从零搭建完整 Training Pipeline
