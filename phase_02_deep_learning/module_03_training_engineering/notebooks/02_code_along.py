# %% [markdown]
# # Module 2.3 — 跟练：从零搭建 Training Pipeline
#
# ## 学习目标
#
# 本 notebook 带你**亲手搭建**一个生产级训练管线：
#
# 1. **Config 管理**: dataclass 统一管理所有超参数
# 2. **Trainer 类**: 封装 train/validate/checkpoint/logging
# 3. **AMP**: 集成混合精度（GradScaler + autocast）
# 4. **学习率 Finder**: 自动找到最优初始 LR
# 5. **Early Stopping**: 防止过拟合 + 节省算力
#
# > ⚡ 看到 🔮 先预测，看到 TODO 先自己写，看到 🧪 刻意破坏。

# %%
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torch.cuda.amp import GradScaler, autocast
from dataclasses import dataclass, field
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import math
import time
import copy

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
has_amp = torch.cuda.is_available()
print(f"Device: {device}, AMP available: {has_amp}")


# %% [markdown]
# ---
#
# ## Step 1: TrainingConfig — 超参数的"真理之源"
#
# 散落在各处的魔法数字是 bug 的温床。**所有超参数必须集中在同一个地方**。

# %% [markdown]
# ### 🔮 预测 1
#
# 如果 `learning_rate` 在 3 个不同文件中各出现一次（optimizer 初始化、scheduler 初始化、日志打印），修改时会发生什么？
# 你之前遇到过因为改漏了一个 LR 而导致"调参无效"的情况吗？
#
# **写下你的答案。**

# %%
# TODO: 补全 TrainingConfig dataclass

@dataclass
class TrainingConfig:
    """训练配置的单一真理来源"""
    
    # Model
    model_name: str = "resnet18"
    num_classes: int = 10
    
    # Data
    batch_size: int = 128
    num_workers: int = 2
    
    # Optimizer
    # TODO: 添加 optimizer (默认 "sgd"), learning_rate (0.1), weight_decay (5e-4)
    
    # Scheduler
    # TODO: 添加 scheduler (默认 "cosine"), warmup_epochs (5)
    
    # Training loop
    num_epochs: int = 50
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 10
    
    # Mixed Precision
    use_amp: bool = True
    
    # Logging
    experiment_name: str = "baseline"
    checkpoint_dir: str = "./checkpoints"

# 验证
cfg = TrainingConfig()
print(f"Config loaded: lr={cfg.learning_rate}, batch={cfg.batch_size}, epochs={cfg.num_epochs}")
print(f"Early stopping patience: {cfg.early_stopping_patience}")


# %% [markdown]
# <details>
# <summary>🔒 提示 — 补充字段</summary>
#
# ```python
# optimizer: str = "sgd"
# learning_rate: float = 0.1
# weight_decay: float = 5e-4
# scheduler: str = "cosine"
# warmup_epochs: int = 5
# ```
# </details>

# %% [markdown]
# ---
#
# ## Step 2: 基础 Trainer 类
#
# ### 🔮 预测 2 — 训练循环 5 步
#
# 在注释中写出标准训练循环的 5 步（按正确顺序）：
# ```
# 1. _______
# 2. _______
# 3. _______
# 4. _______
# 5. _______
# ```
# AMP 版本多了哪两个额外步骤？

# %%
# TODO: 实现基础 Trainer 类（不含 AMP、不含 checkpoint）

class Trainer:
    def __init__(self, config, model, train_loader, val_loader, 
                 optimizer, scheduler, device):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        
        # Tracking
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.history = {'train_loss': [], 'train_acc': [],
                        'val_loss': [], 'val_acc': [], 'lr': []}
    
    def train_epoch(self):
        """单 epoch 训练，返回 (avg_loss, accuracy%)"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        n_samples = 0
        
        for data, target in self.train_loader:
            data, target = data.to(self.device), target.to(self.device)
            
            # TODO: 标准 5 步训练循环
            # 1. zero_grad
            # 2. forward
            # 3. loss
            # 4. backward
            # 5. step
            pass
        
        return total_loss / n_samples, 100.0 * correct / n_samples
    
    @torch.no_grad()
    def validate(self):
        """验证 epoch，返回 (avg_loss, accuracy%)"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        n_samples = 0
        
        for data, target in self.val_loader:
            data, target = data.to(self.device), target.to(self.device)
            # TODO: forward only + 统计
            pass
        
        return total_loss / n_samples, 100.0 * correct / n_samples
    
    def fit(self):
        """完整训练循环"""
        for epoch in range(self.config.num_epochs):
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            # TODO: 记录 history
            # TODO: 打印 epoch 日志
            # TODO: 跟踪 best model
            pass
        
        return self.history


# %% [markdown]
# <details>
# <summary>🔒 提示 1/2 — train_epoch 骨架</summary>
#
# ```python
# def train_epoch(self):
#     self.model.train()
#     total_loss = 0.0
#     correct = 0
#     n_samples = 0
#     
#     for data, target in self.train_loader:
#         data, target = data.to(self.device), target.to(self.device)
#         
#         self.optimizer.zero_grad()
#         output = self.model(data)
#         loss = self.criterion(output, target)
#         loss.backward()
#         self.optimizer.step()
#         
#         total_loss += loss.item() * data.size(0)
#         correct += output.argmax(1).eq(target).sum().item()
#         n_samples += data.size(0)
#     
#     return total_loss / n_samples, 100.0 * correct / n_samples
# ```
# </details>

# %% [markdown]
# ---
#
# ## Step 3: 混合精度 (AMP)
#
# ### 🔮 预测 3
#
# 在 AMP 中：
# 1. `autocast()` 包裹了什么？——前向还是反向？
# 2. `scaler.scale(loss).backward()` 和普通的 `loss.backward()` 有什么区别？
# 3. 为什么 `scaler.step(optimizer)` 替代 `optimizer.step()`？

# %%
# TODO: 在 train_epoch 中加入 AMP 支持

class TrainerAMP(Trainer):
    """在基础 Trainer 上加入混合精度"""
    
    def __init__(self, config, model, train_loader, val_loader,
                 optimizer, scheduler, device):
        super().__init__(config, model, train_loader, val_loader,
                        optimizer, scheduler, device)
        self.scaler = GradScaler('cuda', enabled=config.use_amp and device.type == 'cuda')
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        correct = 0
        n_samples = 0
        
        for data, target in self.train_loader:
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            
            # TODO: 用 autocast 包裹前向 + loss
            with autocast('cuda', enabled=self.scaler.is_enabled()):
                output = self.model(data)
                loss = self.criterion(output, target)
            
            # TODO: scaler.scale(loss).backward() 替代 loss.backward()
            # TODO: scaler.step(optimizer) 替代 optimizer.step()
            # TODO: scaler.update()
            pass
        
        return total_loss / n_samples, 100.0 * correct / n_samples

print("AMP Trainer skeleton defined. Uncomment to test with GPU.")


# %% [markdown]
# <details>
# <summary>🔒 提示 — AMP train_epoch</summary>
#
# ```python
# with autocast('cuda', enabled=self.scaler.is_enabled()):
#     output = self.model(data)
#     loss = self.criterion(output, target)
#
# self.scaler.scale(loss).backward()
# self.scaler.step(self.optimizer)
# self.scaler.update()
# ```
# </details>

# %% [markdown]
# ### 🧪 实验区：AMP 精度对比
#
# 在有 GPU 的机器上，对比：
# 1. `use_amp=True` vs `use_amp=False` — 训练速度差多少？
# 2. 显存占用差多少？（用 `nvidia-smi` 或 `torch.cuda.memory_allocated()`）
# 3. 最终 test accuracy 有差异吗？（理论上 AMP 不应降精度）

# %% [markdown]
# ---
#
# ## Step 4: Checkpoint 管理

# %%
# TODO: 实现 save_checkpoint 和 load_checkpoint

def save_checkpoint(path, model, optimizer, scaler, scheduler,
                    epoch, best_val_acc, history, config):
    """保存完整训练状态"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_acc': best_val_acc,
        'history': history,
        'config': config,
    }
    # TODO: 加入 scaler state_dict (if available)
    # TODO: 加入 scheduler state_dict (if available)
    # TODO: torch.save
    pass


def load_checkpoint(path, model, optimizer, scaler, scheduler, device):
    """加载 checkpoint，返回 (epoch, best_val_acc, history)"""
    # TODO: torch.load (with weights_only=False for scaler/scheduler)
    # TODO: 恢复 model, optimizer, scaler, scheduler 的 state_dict
    pass

print("Checkpoint functions defined.")


# %% [markdown]
# <details>
# <summary>🔒 提示 — save/load checkpoint</summary>
#
# ```python
# def save_checkpoint(path, model, optimizer, scaler, scheduler,
#                     epoch, best_val_acc, history, config):
#     ckpt = {
#         'epoch': epoch,
#         'model_state_dict': model.state_dict(),
#         'optimizer_state_dict': optimizer.state_dict(),
#         'best_val_acc': best_val_acc,
#         'history': history,
#         'config': config,
#     }
#     if scaler is not None:
#         ckpt['scaler_state_dict'] = scaler.state_dict()
#     if scheduler is not None:
#         ckpt['scheduler_state_dict'] = scheduler.state_dict()
#     torch.save(ckpt, path)
# ```
# </details>

# %% [markdown]
# ---
#
# ## Step 5: Learning Rate Finder
#
# LR Finder 的核心思想：用一个 epoch，让 LR 从极小值指数增加到极大值。观察 loss 曲线——loss 下降最快的点就是最优初始 LR（除以 10 作为安全边际）。

# %%
# TODO: 实现 LRFinder

class LRFinder:
    """学习率范围测试"""
    
    def __init__(self, model, optimizer, criterion, device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.history = {'lr': [], 'loss': []}
        
        # Save initial state for reset
        self.model_state = copy.deepcopy(model.state_dict())
        self.optimizer_state = copy.deepcopy(optimizer.state_dict())
    
    def range_test(self, train_loader, end_lr=10.0, num_iter=200):
        """指数增长 LR，记录 loss"""
        # TODO: 计算 growth_factor = (end_lr / start_lr) ^ (1/num_iter)
        # TODO: 循环 num_iter 次，每次指数增长 LR
        # TODO: 用 EMA 平滑 loss（smooth_f=0.05）
        # TODO: 如果 loss > 4 * best_loss，提前终止（已发散）
        pass
    
    def plot(self):
        """绘制 loss vs LR（log scale）"""
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(self.history['lr'], self.history['loss'])
        ax.set_xscale('log')
        ax.set_xlabel('Learning Rate'); ax.set_ylabel('Loss')
        ax.set_title('LR Range Test', fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.show()
    
    def suggest(self):
        """建议 LR = 最小 loss 位置 / 10"""
        # TODO
        pass
    
    def reset(self):
        """恢复训练前状态"""
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)

print("LRFinder class defined.")


# %% [markdown]
# <details>
# <summary>🔒 提示 — LRFinder range_test</summary>
#
# ```python
# def range_test(self, train_loader, end_lr=10.0, num_iter=200):
#     start_lr = end_lr / 1000
#     growth_factor = (end_lr / start_lr) ** (1.0 / num_iter)
#     
#     self.model.train()
#     lr = start_lr
#     running_loss = 0.0
#     best_loss = float('inf')
#     data_iter = iter(train_loader)
#     smooth_f = 0.05
#     
#     for step in range(num_iter):
#         for pg in self.optimizer.param_groups:
#             pg['lr'] = lr
#         
#         try:
#             data, target = next(data_iter)
#         except StopIteration:
#             data_iter = iter(train_loader)
#             data, target = next(data_iter)
#         
#         data, target = data.to(self.device), target.to(self.device)
#         self.optimizer.zero_grad()
#         loss = self.criterion(self.model(data), target)
#         loss.backward()
#         self.optimizer.step()
#         
#         running_loss = (1 - smooth_f) * running_loss + smooth_f * loss.item()
#         smoothed = running_loss / (1 - (1 - smooth_f) ** (step + 1))
#         
#         self.history['lr'].append(lr)
#         self.history['loss'].append(smoothed)
#         best_loss = min(best_loss, smoothed)
#         
#         if step > 10 and smoothed > 4 * best_loss:
#             break
#         lr *= growth_factor
# ```
# </details>

# %% [markdown]
# ---
#
# ## Step 6: Early Stopping

# %%
# TODO: 实现 EarlyStopping

class EarlyStopping:
    """当 validation metric 不再改善时停止训练"""
    
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score):
        """返回 True 表示应该停止"""
        if self.best_score is None:
            self.best_score = score
            return False
        
        # TODO: 如果 score 改善 → reset counter
        # TODO: 如果 score 没有改善 → counter += 1
        # TODO: 如果 counter >= patience → self.early_stop = True
        pass
    
    def should_stop(self):
        return self.early_stop

print("EarlyStopping class defined.")

# %% [markdown]
# ---
#
# ## Step 7: 完整训练 CIFAR-10
#
# 将以上所有组件组装起来，跑一个完整的训练。

# %%
# 组装完整 Pipeline（使用前面定义的 TrainerAMP）

# 数据准备
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

full_train = datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
test_set = datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)
train_subset = Subset(full_train, range(5000))

train_loader = DataLoader(train_subset, batch_size=128, shuffle=True, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=500, shuffle=False, num_workers=2, pin_memory=True)
print(f"Train: {len(train_subset)}, Test: {len(test_set)}")

# %%
# 导入 ResNet-18 并训练
# 注意：如果 ResNet 没在 path 中，从这里直接复制 BasicBlock + ResNet 类

import sys
sys.path.insert(0, str(Path().cwd().parent.parent / 'module_02_classic_architectures' / 'code' / 'src'))

try:
    from resnet import BasicBlock, ResNet
    print("Imported ResNet from module 2.2")
except ImportError:
    print("ResNet not available — define a simple CNN for testing")
    # Simple fallback CNN
    class SimpleCNN(nn.Module):
        def __init__(self, num_classes=10):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            )
            self.fc = nn.Linear(128, num_classes)
        
        def forward(self, x):
            return self.fc(self.conv(x).flatten(1))
    
    ResNet = SimpleCNN
    BasicBlock = None

# 初始化
model = ResNet(num_classes=10).to(device) if BasicBlock else SimpleCNN().to(device)
cfg = TrainingConfig(
    num_epochs=15,
    batch_size=128,
    learning_rate=0.05,
    early_stopping_patience=0,  # disable for demo
)
optimizer = torch.optim.SGD(model.parameters(), lr=cfg.learning_rate,
                            momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.num_epochs)

# Train
trainer = TrainerAMP(cfg, model, train_loader, test_loader,
                     optimizer, scheduler, device)

t0 = time.time()
history = trainer.fit()
elapsed = time.time() - t0

print(f"\nTraining complete in {elapsed:.1f}s")
print(f"Best val acc: {max(history['val_acc']):.2f}%")

# %% [markdown]
# ### 🧪 实验区：诊断训练
#
# | 实验 | 操作 | 观察 |
# |------|------|------|
# | 不用 AMP | `use_amp=False` | 速度差多少？ |
# | 去掉 warmup | `scheduler = CosineAnnealingLR` 直接练 | 前几个 epoch loss 震荡吗？ |
# | Early stopping | `patience=5` | 第几 epoch 停止？acc 多少？ |
# | 超大 LR | `lr=1.0` | Loss 变 NaN 还是震荡？ |

# %% [markdown]
# ---
#
# ## 本课小结
#
# 对照以下清单检查你的理解：
#
# - [ ] 我能**不看答案**写出 `TrainingConfig` dataclass 的完整字段
# - [ ] 我能**说出** AMP 训练循环与普通循环的 3 个不同点
# - [ ] 我能**解释** LR Finder 为什么用指数增长而不是线性增长
# - [ ] 我能**实现** `save_checkpoint` 和 `load_checkpoint`（含 AMP + scheduler state）
# - [ ] 我**亲手运行过** LR Finder 并为 CIFAR-10 找到了合适的初始 LR
# - [ ] 我能**诊断** train acc 高 val acc 低的过拟合问题
#
# > 下一课: [03_exercise.ipynb](./03_exercise.ipynb) — Debug 训练管线 + 实现 Gradient Accumulation
