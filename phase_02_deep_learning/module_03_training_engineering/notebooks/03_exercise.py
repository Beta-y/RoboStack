# %% [markdown]
# # Module 2.3 — 独立练习：Debug 训练管线 + 高级训练技巧
#
# ## 问题陈述
#
# 真实世界的训练代码很少一次写对。本练习包含三个任务，从调 Bug 到实现高级训练技巧。
#
# ### Part A: Debug 训练循环 (30 分)
#
# 下面的训练代码包含 **5 个 Bug**。有些会导致不收敛，有些会导致错误的结果，有些是效率问题。
# 找出所有 Bug 并修复。
#
# ### Part B: 实现 Gradient Accumulation (35 分)
#
# 当 GPU 显存放不下想要的 batch size 时，gradient accumulation 让你用多个小 batch 模拟一个大批量。
#
# ### Part C: LR Range Test + Early Stopping (35 分)
#
# 在真实数据上跑 LR Finder，为 ResNet-18 找到最优 LR。实现 Early Stopping 并验证它能提前终止训练。
#
# > 预计完成时间：1.5 小时

# %%
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torch.cuda.amp import GradScaler, autocast
from dataclasses import dataclass
import matplotlib.pyplot as plt
import numpy as np
import math
import copy

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


# %% [markdown]
# ---
#
# ## Part A: Debug 训练循环 (30 分)
#
# ### 说明
#
# 下面的训练代码包含 **5 个 Bug**。仔细观察每个步骤：数据流、AMP 使用、梯度管理、验证模式。
#
# ### 提示
#
# Bug 分布在：
# - 梯度清零的时机
# - AMP scaler 的调用顺序
# - 验证模式下的行为
# - optimizer.step() 的调用条件
# - 一个性能 bug
#
# 在下方 cell 中标注 Bug 位置并写出修复后的代码。

# %%
# 🐛 这段代码包含 5 个 Bug。找出它们。

class BuggyTrainer:
    def __init__(self, model, optimizer, criterion, scaler, device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scaler = scaler
        self.device = device
    
    def train_epoch_buggy(self, loader):
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # Bug 1: zero_grad 放在了 backward 之后? 还是之前?
            
            with autocast('cuda'):
                output = self.model(data)
                loss = self.criterion(output, target)
            
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            
            # Bug 2: 梯度裁剪应该在 unscale 之前还是之后?
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.unscale_(self.optimizer)
            
            # Bug 3: scaler.step 和 scaler.update 的顺序?
            self.scaler.update()
            self.scaler.step(self.optimizer)
            
            total_loss += loss.item() * data.size(0)
        
        return total_loss / len(loader.dataset)
    
    @torch.no_grad()
    def validate_buggy(self, loader):
        self.model.train()  # Bug 4: 验证时应该用什么 mode?
        total_loss = 0.0
        
        for data, target in loader:
            data, target = data.to(self.device), target.to(self.device)
            
            # Bug 5: autocast 在验证时有必要吗?
            with autocast('cuda'):
                output = self.model(data)
                loss = self.criterion(output, target)
            
            total_loss += loss.item() * data.size(0)
        
        return total_loss / len(loader.dataset)

print("Review the code above. Each comment marks a potential bug location.")


# %%
# TODO: 写出修复后的版本

class FixedTrainer:
    def __init__(self, model, optimizer, criterion, scaler, device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.scaler = scaler
        self.device = device
    
    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        
        for data, target in loader:
            data, target = data.to(self.device), target.to(self.device)
            
            # FIXED: ___________________
            pass
        
        return total_loss / len(loader.dataset)
    
    @torch.no_grad()
    def validate(self, loader):
        # FIXED: ___________________
        total_loss = 0.0
        
        for data, target in loader:
            data, target = data.to(self.device), target.to(self.device)
            # FIXED: ___________________
            pass
        
        return total_loss / len(loader.dataset)

print("Implement your fixed version above.")


# %% [markdown]
# ---
#
# ## Part B: Gradient Accumulation (35 分)
#
# ### 背景
#
# 假设你想用 `batch_size=512` 训练，但 GPU 显存只够 `batch_size=64`。
# Gradient Accumulation = 用 8 个 step 的梯度累加后一次更新, 等效 batch_size=512。
#
# ### 关键：loss 的缩放
#
# 标准训练: 每个 batch `loss.backward()` 一次。
# Gradient Accumulation: `loss/accum_steps` 的 backward 累计 accum_steps 次，然后 `optimizer.step()`。
#
# ```
# Step 1: loss1/8 → backward (梯度累积)
# Step 2: loss2/8 → backward (梯度累积)
# ...
# Step 8: loss8/8 → backward (梯度累积) → optimizer.step() → zero_grad()
# ```
#
# **为什么除以 accum_steps?** 如果不除以，梯度会被放大 accum_steps 倍，相当于 LR 被放大了 accum_steps 倍。
#
# ### 要求
#
# 实现 `train_epoch_with_ga`，支持任意 `gradient_accumulation_steps`。

# %%
# TODO: 实现支持 Gradient Accumulation 的 train_epoch

def train_epoch_with_ga(model, loader, criterion, optimizer, scaler,
                        device, accum_steps=4):
    """
    支持梯度累积的训练 epoch。
    
    Args:
        accum_steps: 累积 N 个 batch 的梯度后才 step 一次。
    
    Returns:
        avg_loss
    """
    model.train()
    total_loss = 0.0
    n_samples = 0
    
    optimizer.zero_grad()  # 在 epoch 开始时清零（不在每个 batch）
    
    for batch_idx, (data, target) in enumerate(loader):
        data, target = data.to(device), target.to(device)
        
        # TODO: autocast → forward → loss / accum_steps → scaler.scale → backward
        # TODO: 只有 (batch_idx + 1) % accum_steps == 0 时才 scaler.step
        # TODO: 注意：scaler.step 后需要 zero_grad
        pass
    
    # 处理最后几个不完整的 accumulation batch
    # TODO: 如果 (batch_idx + 1) % accum_steps != 0, 也要 step
    
    return total_loss / n_samples

# 验证
print("Train with GA function defined.")

# %% [markdown]
# ---
#
# ## Part C: LR Range Test + Early Stopping (35 分)
#
# ### C.1 — 运行 LR Range Test (15 分)
#
# 用你在 02_code_along 中实现的 `LRFinder`（或从 `code/src/lr_finder.py` 导入），为 ResNet-18 on CIFAR-10 找到最优初始 LR。
#
# 输出：
# 1. LR vs Loss 的 log-scale 图
# 2. 建议的初始 LR 值
# 3. 一句话解释为什么选择这个 LR

# %%
# TODO: LR Range Test on CIFAR-10 + ResNet-18

# 1. 加载数据（小批量即可）
# 2. 初始化模型和优化器（optimizer 的 lr 设一个极小值）
# 3. 运行 LRFinder.range_test()
# 4. 绘制 loss vs LR 图
# 5. 调用 suggest() 获取建议 LR

# You may import from the reference implementation:
import sys
from pathlib import Path
sys.path.insert(0, str(Path('.').resolve().parent.parent / 'module_03_training_engineering' / 'code' / 'src'))
# sys.path.insert(0, '../code/src')  # or relative path

try:
    from lr_finder import LRFinder
    print("Imported LRFinder from reference code")
except ImportError:
    print("Paste your LRFinder implementation from 02_code_along here")
    # ... your LRFinder class ...

# --- Your code here ---

print("\nRun LR finder and report the suggested initial LR.")


# %% [markdown]
# ### C.2 — 实现并测试 Early Stopping (20 分)
#
# 实现 `EarlyStopping` 类（与 02_code_along 中类似），并在 CIFAR-10 训练中验证：
# 1. 设置 `patience=5`
# 2. 训练最多 50 个 epoch
# 3. 验证 EarlyStopping 能否在 val_acc 停滞 5 个 epoch 后自动终止
# 4. 打印 EarlyStopping 触发的 epoch 和当时的 val_acc

# %%
# TODO: 实现并测试 EarlyStopping

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001, mode='max'):
        # TODO
        pass
    
    def __call__(self, score):
        """返回 True 表示应该停止"""
        # TODO
        pass

# --- Test EarlyStopping in a training loop ---
# Train your model with EarlyStopping and report:
# - At what epoch did it stop?
# - What was the val_acc at that epoch?
# - How many epochs without improvement triggered the stop?

print("Implement and test EarlyStopping above.")

# %% [markdown]
# ---
#
# ## 评分标准
#
# | 部分 | 分值 | 通过条件 |
# |------|------|---------|
# | A — 找到 Bug 1-3 | 15 | 正确识别 `zero_grad` 位置、`clip_grad_norm` + `unscale_` 顺序、`update` + `step` 顺序 |
# | A — 找到 Bug 4-5 | 15 | 正确识别 `model.train()` → `model.eval()`、验证时可禁用 autocast |
# | B — GA 实现 | 20 | 正确处理 loss/accum_steps、仅在 accum_steps 倍数时 step、处理尾部余数 |
# | B — GA 正确性 | 15 | 用 GA 训练的 loss 曲线与等效大 batch 一致（验证对比） |
# | C — LR Range Test | 15 | 成功运行、绘制 log-scale 图、输出合理建议 LR |
# | C — Early Stopping | 20 | 正确实现 patience/min_delta 逻辑、成功提前终止训练 |
# | **总计** | **100** | |
#
# > 完成本练习后，你应该能自信地回答："如果我的训练不收敛，我能系统性地诊断并修复。"
