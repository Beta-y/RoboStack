# %% [markdown]
# # Module 2.2 — 跟练：从零构建 ResNet + Transformer + LSTM
#
# ## 学习目标
#
# 本 notebook 带你**亲手实现**三种经典架构并训练它们：
#
# 1. **ResNet**: 从 BasicBlock 到完整 ResNet-18，在 CIFAR-10 上训练
# 2. **Transformer Encoder**: Scaled Dot Attention → Multi-Head → Encoder Layer
# 3. **LSTM 关节轨迹预测器**: 给定历史关节角度，预测未来轨迹
#
# > 预计有效课时：2 小时
#
# ---
#
# ## ⚡ 如何使用这个 Notebook
#
# ```
# ┌─────────────────────────────────────────────────────────────────┐
# │  三步学习法                                                       │
# │                                                                 │
# │  1. 🔮 遇到预测框 → 停下来，在注释里写下你的判断再运行             │
# │  2. ✍️  遇到 TODO  → 先自己写，写不出来再展开渐进提示               │
# │  3. 🧪 遇到实验区 → 刻意"弄坏"代码，观察会发生什么                  │
# └─────────────────────────────────────────────────────────────────┘
# ```
#
# > 💡 **建议**：在 JupyterLab 中用 Split View 右侧打开一个空白 scratch notebook。

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import math
from pathlib import Path

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# %% [markdown]
# ---
#
# ## Part 1: ResNet — 残差网络
#
# ### Step 1.1 — 实现 BasicBlock
#
# BasicBlock 是 ResNet-18/34 的构建单元：两个 3×3 卷积 + 残差连接。
#
# $$\text{out} = \text{ReLU}(\text{BN}(\text{Conv2}(\text{ReLU}(\text{BN}(\text{Conv1}(x))))) + \text{shortcut}(x))$$

# %% [markdown]
# ### 🔮 预测 1
#
# 在 BasicBlock 中，当 `stride=2` 且 `in_planes ≠ out_planes` 时，shortcut 需要做什么？
# 为什么不能直接用 `+` 把 shortcut 加到 main path 的输出上？
#
# **写下你的答案再运行下面的代码。**

# %% [markdown]
# ### EXERCISE 1.1 — 实现 BasicBlock
#
# 补全 `__init__` 和 `forward`。如果卡住，按顺序展开下面的渐进提示。

# %% [markdown]
# <details>
# <summary>🔒 提示 1/3 — 方向指引</summary>
#
# - `__init__` 需要两个 `nn.Conv2d`（都 3×3）+ 两个 `nn.BatchNorm2d`
# - shortcut：当 stride≠1 或通道数不匹配时，需要 1×1 conv + BN 来对齐维度
# - `forward`: conv1 → bn1 → relu → conv2 → bn2 → + shortcut → relu
# - 卷积用 `bias=False`（BN 后面跟 bias 是浪费）
# </details>

# %% [markdown]
# <details>
# <summary>🔒 提示 2/3 — 函数签名</summary>
#
# ```python
# class BasicBlock(nn.Module):
#     expansion = 1  # 输出通道 = planes * expansion
#     
#     def __init__(self, in_planes, planes, stride=1):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
#                                stride=stride, padding=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(planes)
#         self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
#                                stride=1, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(planes)
#         
#         # shortcut: 维度不匹配时需要 1×1 conv
#         self.shortcut = nn.Sequential()
#         if stride != 1 or in_planes != planes:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(________, ________, kernel_size=1,
#                           stride=________, bias=False),
#                 nn.BatchNorm2d(________),
#             )
# ```
# </details>

# %% [markdown]
# <details>
# <summary>🔒 提示 3/3 — 完整答案</summary>
#
# ```python
# class BasicBlock(nn.Module):
#     expansion = 1
#     
#     def __init__(self, in_planes, planes, stride=1):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
#                                stride=stride, padding=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(planes)
#         self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
#                                stride=1, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(planes)
#         
#         self.shortcut = nn.Sequential()
#         if stride != 1 or in_planes != planes:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(in_planes, planes, kernel_size=1,
#                           stride=stride, bias=False),
#                 nn.BatchNorm2d(planes),
#             )
#     
#     def forward(self, x):
#         out = F.relu(self.bn1(self.conv1(x)))
#         out = self.bn2(self.conv2(out))
#         out += self.shortcut(x)
#         out = F.relu(out)
#         return out
# ```
# </details>

# %%
# TODO: 实现 BasicBlock
class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        # TODO: conv1, bn1, conv2, bn2, shortcut
        pass
    
    def forward(self, x):
        # TODO: conv1→bn1→relu→conv2→bn2→+shortcut→relu
        pass

# 快速验证
block = BasicBlock(64, 64)
x = torch.randn(4, 64, 32, 32)
out = block(x)
print(f"Input:  {x.shape}")
print(f"Output: {out.shape}  ← 应该和输入相同")

block_down = BasicBlock(64, 128, stride=2)
out_down = block_down(x)
print(f"Downsample output: {out_down.shape}  ← 空间尺寸减半，通道翻倍")


# %% [markdown]
# ### 🧪 实验区：破坏残差连接
#
# 在 scratch notebook 中尝试：
# 1. **注释掉 `out += self.shortcut(x)`** — 训练 10 层网络，loss 能下降吗？
# 2. **把 ReLU 换成 Sigmoid** — 深层网络会发生什么？
# 3. **把 shortcut 的 1×1 conv 换成 3×3 conv** — 参数量变化？性能变化？
#
# **规则：至少破坏一项并解释发生了什么，再进入下一节。**

# %% [markdown]
# ### Step 1.2 — 组装 ResNet-18

# %% [markdown]
# ### 🔮 预测 2
#
# ResNet-18 有 4 个 stage，每个 stage 包含 [2, 2, 2, 2] 个 BasicBlock。
#
# 在纸上（或注释里）推理：
# 1. 输入 (3, 32, 32) → conv1(64, 3×3, stride=1) → 输出 shape?
# 2. layer1(stage=0, planes=64, stride=1) → 输出 shape? 通道数?
# 3. layer2(stage=1, planes=128, stride=2) → 输出 shape?
# 4. 最后 avgpool + fc 的输入 shape? Params of fc?
#
# **写出你的推理，然后验证。**

# %%
# TODO: 实现 _make_layer 方法
class ResNet(nn.Module):
    """ResNet for CIFAR-10 sized images"""
    
    def __init__(self, block, num_blocks, num_classes=10, in_planes=64):
        super().__init__()
        self.in_planes = in_planes
        
        # CIFAR-10: 3×3 conv, stride=1 (保持 32×32 分辨率)
        self.conv1 = nn.Conv2d(3, in_planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_planes)
        
        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
    
    def _make_layer(self, block, planes, num_blocks, stride):
        """构建一个 ResNet stage。
        
        只有第一个 block 可能改变空间尺寸（stride），
        后续 block 保持 stride=1。
        """
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion  # 更新 in_planes
        return nn.Sequential(*layers)
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out

# 构建 ResNet-18 并验证
resnet18 = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=10)

x_test = torch.randn(2, 3, 32, 32)
with torch.no_grad():
    y_test = resnet18(x_test)

n_params = sum(p.numel() for p in resnet18.parameters())
print(f"ResNet-18 output shape: {y_test.shape}")
print(f"Total parameters: {n_params:,}")

# 验证你的预测
print(f"\nShape trace:")
x_tmp = x_test
print(f"  input:     {list(x_tmp.shape)}")
x_tmp = resnet18.bn1(resnet18.conv1(x_tmp))
print(f"  after conv1+bn: {list(x_tmp.shape)}")
x_tmp = resnet18.layer1(x_tmp)
print(f"  after layer1:   {list(x_tmp.shape)}")
x_tmp = resnet18.layer2(x_tmp)
print(f"  after layer2:   {list(x_tmp.shape)}")
x_tmp = resnet18.layer3(x_tmp)
print(f"  after layer3:   {list(x_tmp.shape)}")
x_tmp = resnet18.layer4(x_tmp)
print(f"  after layer4:   {list(x_tmp.shape)}")
print(f"  after avgpool:   {list(resnet18.avgpool(x_tmp).shape)}")
print(f"  fc weight shape: {list(resnet18.fc.weight.shape)}")

# %% [markdown]
# ### Step 1.3 — 训练 ResNet-18 on CIFAR-10
#
# 为节省时间，我们用 CIFAR-10 的前 5000 张训练+完整测试集。

# %%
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

train_loader = DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=0)
test_loader = DataLoader(test_set, batch_size=500, shuffle=False, num_workers=0)
print(f"Train: {len(train_subset)}, Test: {len(test_set)}")


# %%
# 训练 + 验证工具函数（复用 Module 2.1 的模式）
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct = 0.0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data), target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.size(0)
        correct += model(data).argmax(1).eq(target).sum().item()
    return total_loss / len(loader.dataset), 100.0 * correct / len(loader.dataset)

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0.0, 0
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        loss = criterion(model(data), target)
        total_loss += loss.item() * data.size(0)
        correct += model(data).argmax(1).eq(target).sum().item()
    return total_loss / len(loader.dataset), 100.0 * correct / len(loader.dataset)

# 训练 ResNet-18
model = ResNet(BasicBlock, [2, 2, 2, 2]).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

print(f"{'Epoch':>5} {'Train Loss':>12} {'Train Acc':>10} {'Test Loss':>12} {'Test Acc':>10}")
print("-" * 55)

for epoch in range(15):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    scheduler.step()
    print(f"{epoch+1:5d} {train_loss:12.4f} {train_acc:9.2f}% {test_loss:12.4f} {test_acc:9.2f}%")

print(f"\nFinal test accuracy: {test_acc:.2f}%")
print("注意: CIFAR-10 随机猜 = 10%。50% 以上说明 ResNet 确实在学。")


# %% [markdown]
# ---
#
# ## Part 2: Transformer Encoder
#
# ### Step 2.1 — Scaled Dot-Product Attention

# %% [markdown]
# ### 🔮 预测 3
#
# $Q$ shape: `(batch, seq_len, d_k)`, $K$ shape: `(batch, seq_len, d_k)`
#
# 1. $QK^T$ 的 shape 是什么？每个元素代表什么含义？
# 2. 为什么 `K.transpose(-2, -1)` 而不是 `K.t()`？
# 3. Softmax 在哪个维度上做？为什么是那个维度？
#
# **先写答案，再看提示。**

# %%
# TODO: 实现 ScaledDotAttention
class ScaledDotAttention(nn.Module):
    """Scaled Dot-Product Attention"""
    
    def __init__(self, d_k, dropout=0.1):
        super().__init__()
        self.d_k = d_k
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, q, k, v, mask=None):
        """
        q, k, v: (batch, ..., seq_len, d_k)
        mask: (batch, ..., seq_len, seq_len), 1=allow, 0=block
        Returns: (output, attn_weights)
        """
        # TODO: scores = QK^T / sqrt(d_k)
        # TODO: if mask is not None, fill -inf where mask==0
        # TODO: attn_weights = softmax(scores, dim=-1)
        # TODO: output = attn_weights @ V
        pass


# %% [markdown]
# <details>
# <summary>🔒 提示 — ScaledDotAttention</summary>
#
# ```python
# def forward(self, q, k, v, mask=None):
#     scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
#     if mask is not None:
#         scores = scores.masked_fill(mask == 0, float('-inf'))
#     attn_weights = F.softmax(scores, dim=-1)
#     attn_weights = self.dropout(attn_weights)
#     output = torch.matmul(attn_weights, v)
#     return output, attn_weights
# ```
# </details>

# %% [markdown]
# ### Step 2.2 — Multi-Head Attention
#
# 将 embedding 分成 `num_heads` 个 head，每个 head 做独立的 attention，最后拼接。
#
# 关键操作：
# 1. **split**: `(batch, seq, d_model)` → `(batch, num_heads, seq, d_k)`
# 2. 每个 head 独立做 ScaledDotAttention
# 3. **combine**: `(batch, num_heads, seq, d_k)` → `(batch, seq, d_model)`

# %%
# TODO: 实现 MultiHeadAttention
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=256, num_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # TODO: W_qkv (combined Q,K,V projection), W_o (output projection)
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model)
        self.attention = ScaledDotAttention(self.d_k, dropout)
        self.dropout = nn.Dropout(dropout)
    
    def _split_heads(self, x):
        """(batch, seq, d_model) → (batch, num_heads, seq, d_k)"""
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.d_k)
        return x.transpose(1, 2)
    
    def _combine_heads(self, x):
        """(batch, num_heads, seq, d_k) → (batch, seq, d_model)"""
        batch, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, self.d_model)
    
    def forward(self, x, mask=None):
        # TODO: QKV projection → chunk(3) → split heads → attention → combine → output projection
        pass


# %% [markdown]
# <details>
# <summary>🔒 提示 — MultiHeadAttention forward</summary>
#
# ```python
# def forward(self, x, mask=None):
#     batch, seq_len, d_model = x.shape
#     qkv = self.W_qkv(x)  # (batch, seq, 3*d_model)
#     q, k, v = qkv.chunk(3, dim=-1)
#     
#     q = self._split_heads(q)
#     k = self._split_heads(k)
#     v = self._split_heads(v)
#     
#     if mask is not None:
#         mask = mask.unsqueeze(1)  # add head dim
#     
#     attn_out, attn_weights = self.attention(q, k, v, mask)
#     out = self._combine_heads(attn_out)
#     out = self.W_o(out)
#     return self.dropout(out), attn_weights
# ```
# </details>

# %% [markdown]
# ### 🧪 实验区: 探索注意力
#
# 在 scratch notebook 中：
# 1. 去掉 `math.sqrt(self.d_k)` 的缩放 — attention weights 变成什么样？
# 2. 把 num_heads 从 8 改成 1 — 参数量变化？
# 3. 打印 Q, K, V 的 weight 矩阵，训练前后有什么变化？

# %% [markdown]
# ### Step 2.3 — Transformer Encoder Layer + Positional Encoding
#
# 一个完整的 encoder layer = pre-norm self-attention + pre-norm FFN，每个 sub-layer 都有残差连接。

# %%
# TODO: 实现 PositionalEncoding + TransformerEncoderLayer

class PositionalEncoding(nn.Module):
    """正弦位置编码"""
    def __init__(self, d_model, max_len=1000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float)
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)
    
    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=256, num_heads=8, d_ff=1024, dropout=0.1):
        super().__init__()
        # TODO: self_attn, ffn (Linear→GELU→Dropout→Linear→Dropout), norm1, norm2
        pass
    
    def forward(self, x, mask=None):
        # TODO: pre-norm + self-attention + residual
        # TODO: pre-norm + ffn + residual
        pass


# %% [markdown]
# <details>
# <summary>🔒 提示 — EncoderLayer 骨架</summary>
#
# ```python
# class TransformerEncoderLayer(nn.Module):
#     def __init__(self, d_model=256, num_heads=8, d_ff=1024, dropout=0.1):
#         super().__init__()
#         self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
#         self.ffn = nn.Sequential(
#             nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
#             nn.Linear(d_ff, d_model), nn.Dropout(dropout),
#         )
#         self.norm1 = nn.LayerNorm(d_model)
#         self.norm2 = nn.LayerNorm(d_model)
#     
#     def forward(self, x, mask=None):
#         attn_out, _ = self.self_attn(self.norm1(x), mask)
#         x = x + attn_out
#         x = x + self.ffn(self.norm2(x))
#         return x
# ```
# </details>

# %% [markdown]
# ---
#
# ## Part 3: LSTM 关节轨迹预测器

# %% [markdown]
# ### 🔮 预测 4
#
# 一个 6-DOF 机械臂在 50 个时间步 (100Hz 采样 = 0.5s) 的历史关节角度序列：
# - Input shape: `(batch=32, seq_len=50, features=6)`
# - 单层 LSTM(hidden=128) 的输出 shape: `(32, 50, ?)`
#
# 1. 问号处应该是多少？
# 2. 如果 `bidirectional=True`，输出 shape 会变吗？
# 3. 预测未来 10 帧时，为什么 autoregressive 方式（每次预测 1 帧再喂回去）比一次输出 10 帧好？

# %%
# TODO: 实现 LSTM 轨迹预测器

class LSTMPredictor(nn.Module):
    """LSTM for joint angle sequence prediction"""
    
    def __init__(self, input_dim=6, hidden_dim=128, num_layers=2,
                 output_dim=None, dropout=0.2):
        super().__init__()
        if output_dim is None:
            output_dim = input_dim
        
        # TODO: nn.LSTM (batch_first=True!) + fc layer
        pass
    
    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        # TODO: lstm → fc → return
        pass

# 快速测试
pred = LSTMPredictor(input_dim=6, hidden_dim=64, num_layers=1)
x_test = torch.randn(8, 50, 6)  # 8 条轨迹，各 50 步，6 关节
out_test = pred(x_test)
print(f"Input:  {x_test.shape}")
print(f"Output: {out_test.shape}  ← 应该和输入 shape 相同")


# %% [markdown]
# ### Step 3.2 — 在合成正弦轨迹上训练
#
# 模拟多关节的正弦运动（常见于工业机器人），训练 LSTM 预测下一步的角度。

# %%
# 生成合成轨迹数据
def generate_trajectories(n_samples=500, seq_len=50, n_joints=6, noise=0.02):
    """生成多频率正弦轨迹 — 模拟关节运动"""
    t = torch.linspace(0, 4 * math.pi, seq_len).unsqueeze(1)  # (seq_len, 1)
    
    trajectories = []
    for _ in range(n_samples):
        # 每个关节有随机频率和振幅
        amps = 0.5 + 0.5 * torch.rand(n_joints)  # 随机振幅 0.5~1.0
        freqs = 1.0 + 2.0 * torch.rand(n_joints)  # 随机频率 1~3 Hz
        phases = 2 * math.pi * torch.rand(n_joints)  # 随机相位
        
        traj = amps * torch.sin(freqs * t + phases)  # (seq_len, n_joints)
        traj += noise * torch.randn(seq_len, n_joints)
        trajectories.append(traj)
    
    return torch.stack(trajectories)  # (n_samples, seq_len, n_joints)

data = generate_trajectories(500, 50, 6)
print(f"Trajectory data: {data.shape}")

# 可视化一条样本
fig, ax = plt.subplots(figsize=(12, 3))
for j in range(6):
    ax.plot(data[0, :, j].numpy(), label=f'Joint {j+1}', alpha=0.8)
ax.set_xlabel('Time step'); ax.set_ylabel('Joint angle (rad)')
ax.set_title('Synthetic Joint Trajectory — input to LSTM', fontweight='bold')
ax.legend(ncol=6, fontsize=8); ax.grid(True, alpha=0.3)
plt.show()

# %%
# 训练 LSTM 预测下一步角度
# 任务: 给定前 49 步，预测第 2-50 步的关节角度（one-step prediction）

# Split into train/val
n_train = 400
train_data = data[:n_train]
val_data = data[n_train:]

# Input: all steps except last; Target: all steps except first (shifted by 1)
X_train, y_train = train_data[:, :-1, :], train_data[:, 1:, :]
X_val, y_val = val_data[:, :-1, :], val_data[:, 1:, :]

model = LSTMPredictor(input_dim=6, hidden_dim=64, num_layers=2, dropout=0.2)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

batch_size = 32
n_epochs = 30

for epoch in range(n_epochs):
    model.train()
    perm = torch.randperm(n_train)
    total_loss = 0.0
    
    for i in range(0, n_train, batch_size):
        idx = perm[i:i+batch_size]
        x_batch, y_batch = X_train[idx], y_train[idx]
        
        optimizer.zero_grad()
        loss = criterion(model(x_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    # Validation
    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_val), y_val).item()
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:3d}/{n_epochs} | Train Loss: {total_loss/len(range(0,n_train,batch_size)):.6f} | Val Loss: {val_loss:.6f}")

# 可视化预测 vs 真实
model.eval()
with torch.no_grad():
    preds = model(X_val[:1])  # 第一条验证轨迹

fig, axes = plt.subplots(2, 3, figsize=(14, 6))
for j, ax in enumerate(axes.flat):
    ax.plot(y_val[0, :, j].numpy(), 'b-', label='Ground Truth', alpha=0.7)
    ax.plot(preds[0, :, j].numpy(), 'r--', label='Prediction', alpha=0.7)
    ax.set_title(f'Joint {j+1}')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
plt.suptitle('LSTM Trajectory Prediction — One-Step Ahead', fontweight='bold')
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 🧪 实验区：破坏 LSTM
#
# 在 scratch notebook 中逐个尝试：
#
# | 破坏什么 | 怎么做 | 观察什么 |
# |---------|--------|---------|
# | 换成 RNN | `nn.RNN(6, 64, 2, batch_first=True)` | 长序列 (>100步) 的 loss 能收敛吗？ |
# | 去掉 noise 的轨迹训练 | `noise=0` | 测试时加 noise — 过拟合了吗？ |
# | sequence 反序 | 用 `torch.flip` 翻转时间轴 | LSTM 还能预测吗？|

# %% [markdown]
# ---
#
# ## 本课小结
#
# 对照以下清单检查你的理解：
#
# - [ ] 我能**不看答案**手写 `BasicBlock`（含 shortcut 维度适配）
# - [ ] 我能**画出** Multi-Head Attention 的 split→attend→combine 数据流
# - [ ] 我能**解释**为什么 Transformer Encoder 用 pre-norm 而不是 post-norm
# - [ ] 我能**说出** LSTM 的 forget gate 在机器人关节预测中的具体作用
# - [ ] 我**亲手破坏过**至少 2 个架构组件并理解了后果
#
# > 如果上面有一项做不到——回到对应的 Step 重新做，不要跳过。
#
# > 下一课: [03_exercise.ipynb](./03_exercise.ipynb) — 独立实现 Transformer Encoder + ViT-Lite
