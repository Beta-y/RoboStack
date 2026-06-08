# %% [markdown]
# # Module 2.2 — 经典网络架构：交互式理论
#
# ## 学习目标
#
# 本 notebook 覆盖机器人感知与序列建模中最核心的四大架构，完成学习后你将能够：
#
# 1. **CNN & ResNet**: 理解卷积操作、感受野、残差连接如何解决梯度消失
# 2. **RNN / LSTM / GRU**: 掌握门控机制、隐藏状态传递、双向序列建模
# 3. **Transformer**: 从 Q/K/V 出发理解 Self-Attention、Multi-Head Attention、位置编码
# 4. **Vision Transformer (ViT)**: 理解 Patch Embedding、Class Token、Transformer 如何"看"图像
#
# > 预计有效课时：1.5 小时（含演示与互动）

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import math

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %% [markdown]
# ---
#
# ## 1. CNN：从卷积到残差
#
# ### 1.1 卷积的数学本质
#
# 卷积层在位置 $(i,j)$ 的输出是 kernel 与局部 patch 的点积：
#
# $$y_{i,j} = \sum_{c=0}^{C_{in}-1} \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} x_{i+u, j+v, c} \cdot w_{u, v, c} + b$$
#
# 两个核心特性让 CNN 统治视觉领域二十年：
# - **平移等变性**: 物体在图像中平移 → 特征图也平移
# - **局部连接 + 参数共享**: 相比全连接层，参数量从 $O(H^2W^2)$ 降到 $O(k^2)$
#
# **感受野 (Receptive Field)** 计算公式（递推）：
#
# $$r_{l} = r_{l-1} + (k_l - 1) \cdot \prod_{i=1}^{l-1} s_i$$
#
# 其中 $r_l$ 是第 $l$ 层的感受野，$k_l$ 是 kernel size，$s_i$ 是 stride。
#
# **思考**: ResNet-18 最后一个 conv 层的感受野有多大？（提示：四个 stage，每个有 stride 变化）

# %%
# 可视化：不同卷积核的效果
from PIL import Image
import requests
from io import BytesIO

# 创建一个简单的测试图案：有边缘的方块
test_img = torch.zeros(1, 1, 32, 32)
test_img[:, :, 8:24, 8:24] = 1.0  # 白色方块在黑色背景上

# 定义几个经典 kernel
kernels = {
    'Horizontal Edge': torch.tensor([[[[-1., -1., -1.], [0., 0., 0.], [1., 1., 1.]]]]),
    'Vertical Edge':   torch.tensor([[[[-1., 0., 1.], [-1., 0., 1.], [-1., 0., 1.]]]]),
    'Sharpen':         torch.tensor([[[[0., -1., 0.], [-1., 5., -1.], [0., -1., 0.]]]]),
    'Gaussian Blur':   torch.tensor([[[[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]]]) / 16.0,
}

fig, axes = plt.subplots(1, 5, figsize=(16, 4))
axes[0].imshow(test_img[0, 0], cmap='gray')
axes[0].set_title('Original')

for ax, (name, kernel) in zip(axes[1:], kernels.items()):
    filtered = F.conv2d(test_img, kernel, padding=1)
    ax.imshow(filtered[0, 0], cmap='gray')
    ax.set_title(name)

for ax in axes:
    ax.axis('off')
plt.suptitle('Conv2D Kernel Visualization — 卷积核就是在"找图案"', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n关键洞察: 卷积层学到的不是"这是猫"，而是"这是边缘/纹理/角点"。")
print("深层网络 = 将这些低级特征逐步组合成语义概念。")


# %% [markdown]
# ### 1.2 ResNet：为什么残差连接能训练 152 层？
#
# **问题**: 2015 年之前，20 层以上的网络训练效果反而**比浅层更差**——不是过拟合，是**优化困难**。
#
# **ResNet 的洞察**: 与其让网络学 $H(x)$，不如让它学 $F(x) = H(x) - x$（残差），然后输出 $H(x) = F(x) + x$。
#
# $$
# \mathbf{y} = \mathcal{F}(\mathbf{x}, \{W_i\}) + \mathbf{x}
# $$
#
# **梯度流动分析**: 残差连接的梯度是两项之和：
#
# $$\frac{\partial L}{\partial \mathbf{x}} = \frac{\partial L}{\partial \mathbf{y}} \cdot \frac{\partial \mathcal{F}}{\partial \mathbf{x}} + \frac{\partial L}{\partial \mathbf{y}}$$
#
# 第二项 $\frac{\partial L}{\partial \mathbf{y}}$ 是"梯度高速公路"——即使 $\frac{\partial \mathcal{F}}{\partial \mathbf{x}}$ 趋近于 0，梯度仍能无损传播。
#
# **在机器人中**: 残差连接不仅用于视觉 backbone，还出现在 State Estimation 的 EKF 更新和 VLA 的 cross-attention 融合中。

# %%
# 实验：残差连接如何保护梯度
# 比较 10 层"直筒"网络 vs 10 个残差块

class PlainNet(nn.Module):
    """10 层不带残差的 conv 网络"""
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(16, 16, 3, padding=1) for _ in range(10)])
    
    def forward(self, x):
        for conv in self.convs:
            x = F.relu(conv(x))
        return x

class ResNet10(nn.Module):
    """10 个带残差连接的 conv 块"""
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(16, 16, 3, padding=1) for _ in range(10)])
    
    def forward(self, x):
        for conv in self.convs:
            x = F.relu(conv(x) + x)  # ← 关键: +x (skip connection)
        return x

# 测量第一层的梯度范数
def measure_grad_norm(model, name):
    x = torch.randn(4, 16, 8, 8, requires_grad=True)
    out = model(x)
    loss = out.sum()
    loss.backward()
    grad_norm = x.grad.norm().item()
    print(f"{name:15s}: ||dx|| = {grad_norm:.6f}")
    return grad_norm

plain_grad = measure_grad_norm(PlainNet(), 'Plain (no skip)')
res_grad = measure_grad_norm(ResNet10(), 'Residual')
print(f"\n残差网络的梯度是直筒网络的 {res_grad / max(plain_grad, 1e-8):.0f}x")
print("→ 残差连接让梯度不会在传播中消失")

# %% [markdown]
# ### 1.3 EfficientNet：复合缩放
#
# EfficientNet 的核心思想：**同时**缩放深度 (d)、宽度 (w) 和分辨率 (r)：
#
# $$\text{depth: } d = \alpha^\phi, \quad \text{width: } w = \beta^\phi, \quad \text{resolution: } r = \gamma^\phi$$
#
# 约束: $\alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$（每提升一个 $\phi$，FLOPs 翻倍）
#
# 在机器人场景中，EfficientNet 系列特别适合**嵌入式部署**（Jetson Orin, Xavier），因为它在精度/速度之间取得了优异平衡。
#
# **思考**: 为什么单独增加深度或宽度不如复合缩放有效？

# %% [markdown]
# ---
#
# ## 2. RNN / LSTM / GRU — 序列建模
#
# ### 2.1 从 RNN 到 LSTM
#
# **朴素 RNN 的核心问题——梯度消失**:
#
# $$h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t)$$
#
# 反向传播时，梯度连乘 $\prod_{t} W_{hh}$——如果 $W_{hh}$ 的特征值 < 1，梯度指数衰减。
#
# **LSTM 的解决方案——门控机制**:
#
# $$
# \begin{aligned}
# f_t &= \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) &&\text{遗忘门：丢弃哪些旧记忆}\\
# i_t &= \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) &&\text{输入门：写入哪些新信息}\\
# \tilde{C}_t &= \tanh(W_C \cdot [h_{t-1}, x_t] + b_C) &&\text{候选记忆}\\
# C_t &= f_t \odot C_{t-1} + i_t \odot \tilde{C}_t &&\text{细胞状态更新}\\
# o_t &= \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) &&\text{输出门}\\
# h_t &= o_t \odot \tanh(C_t) &&\text{隐藏状态}
# \end{aligned}
# $$
#
# **关键洞察**: $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$ 中的 **加法**（而不是乘法）让梯度可以无损流过细胞状态——LSTM 的"高速公路"。

# %%
# 可视化 LSTM 门控行为
# 输入一个带有"脉冲"的信号，观察各门如何响应

# 生成信号：大部分时间为 0，中间有一个脉冲
seq_len = 100
signal = torch.zeros(seq_len, 1)
signal[40:60] = torch.sin(torch.linspace(0, math.pi, 20)).unsqueeze(1)  # 脉冲

# PyTorch LSTM (内置)
lstm = nn.LSTM(input_size=1, hidden_size=32, num_layers=1, batch_first=True)

with torch.no_grad():
    output, (h_n, c_n) = lstm(signal.unsqueeze(0))  # (1, seq_len, 1)

fig, axes = plt.subplots(2, 1, figsize=(14, 5), sharex=True)

axes[0].plot(signal.numpy(), 'b-', linewidth=2, label='Input signal')
axes[0].set_ylabel('Input')
axes[0].legend(loc='upper right')
axes[0].grid(True, alpha=0.3)
axes[0].set_title('LSTM 对脉冲信号的响应', fontweight='bold')

# 绘制 LSTM 输出的前 4 个通道
for i in range(4):
    axes[1].plot(output[0, :, i].numpy(), label=f'LSTM hidden[{i}]', alpha=0.8)
axes[1].set_xlabel('Time step')
axes[1].set_ylabel('Hidden state activation')
axes[1].legend(loc='upper right', fontsize=8)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("观察: 脉冲结束后，隐藏状态仍然保留了脉冲的"记忆"——这是门控机制的核心价值。")
print("对于机器人关节轨迹预测，LSTM 能记住远处的历史姿态信息。")


# %% [markdown]
# ### 2.2 GRU vs LSTM
#
# GRU (Gated Recurrent Unit) 是 LSTM 的精简版——合并细胞状态和隐藏状态，用两个门（reset + update）替代三个门：
#
# | 特性 | LSTM | GRU |
# |------|------|-----|
# | 门数量 | 3 (f/i/o) | 2 (r/z) |
# | 状态数量 | 2 (h, C) | 1 (h) |
# | 参数量 | 4 × hidden² | 3 × hidden² |
# | 长序列 | 更稳定 | 略逊 |
# | 小数据 | 容易过拟合 | 泛化更好 |
#
# **机器人场景选择**: 
# - 离线轨迹预测 (大批量数据) → LSTM
# - 在线实时推理 (Jetson, 低延迟) → GRU
# - 当前工业界趋势：大量场景已被 Transformer 替代

# %% [markdown]
# ---
#
# ## 3. Transformer — 序列建模的新范式
#
# ### 3.1 Self-Attention: 从 Q/K/V 出发
#
# Self-Attention 的核心公式只有一行：
#
# $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$
#
# **直观理解**:
# - **Q (Query)**: "我在找什么？"——当前位置的"需求"
# - **K (Key)**: "我有什么？"——所有位置的"索引标签"
# - **V (Value)**: "我的内容是什么？"——所有位置的实际信息
# - $QK^T$: 计算每个 query 与所有 key 的**匹配度**
# - $\sqrt{d_k}$: **尺度缩放**——防止点积过大导致 softmax 梯度消失
# - softmax: 将匹配度归一化为**注意力权重**（和为 1）
# - × V: 按权重聚合 value
#
# **为什么除以 $\sqrt{d_k}$？** 当 $d_k$ 很大时，点积的方差 ≈ $d_k$，softmax 会退化为 one-hot——除以 $\sqrt{d_k}$ 将方差归一化到 1。

# %%
# Self-Attention 从零实现（教学版，不优化）
def self_attention_scratch(x, d_k=None):
    """
    x: (batch, seq_len, d_model)
    为简化，使用 x 本身作为 Q, K, V (self-attention)
    """
    batch, seq_len, d_model = x.shape
    if d_k is None:
        d_k = d_model
    
    # 线性投影（简化：用单位矩阵代替）
    Q = x  # 实际应用中: Q = x @ W_q
    K = x
    V = x
    
    # Step 1: 计算注意力分数
    scores = torch.matmul(Q, K.transpose(-2, -1))  # (batch, seq, seq)
    
    # Step 2: 缩放
    scores = scores / math.sqrt(d_k)
    
    # Step 3: Softmax
    attn_weights = F.softmax(scores, dim=-1)
    
    # Step 4: 加权聚合
    output = torch.matmul(attn_weights, V)
    
    return output, attn_weights

# 演示
x = torch.randn(2, 8, 64)  # 2 个序列，每个 8 个 token，64 维
out, weights = self_attention_scratch(x, d_k=64)

print(f"Input shape:  {x.shape}")
print(f"Output shape: {out.shape}")
print(f"Attention weights shape: {weights.shape}")
print(f"\n每个 token 的 attention 权重和: {weights.sum(dim=-1)[0]}")  # 应该全是 1.0

# 可视化注意力矩阵
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(weights[0].detach().numpy(), cmap='Blues', aspect='auto')
ax.set_xlabel('Key position'); ax.set_ylabel('Query position')
ax.set_title('Self-Attention Weights (batch 0)', fontweight='bold')
plt.colorbar(im, ax=ax)
plt.show()

print("注意: 这是未训练的随机 attention——每个 token 几乎均匀地关注所有其他 token。")
print("训练后，attention 会学会"关注相关的 token"（如语法关系、空间邻近性）。")


# %% [markdown]
# ### 3.2 Multi-Head Attention
#
# 单头注意力的局限：只能学习一种"关联模式"。多头注意力允许模型同时关注不同子空间：
#
# $$\text{MultiHead}(Q,K,V) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W^O$$
#
# $$\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$
#
# 每个 head 在 $d_k = d_{model} / h$ 的子空间中独立计算注意力。
#
# - Head 1 可能学会关注"空间邻近的 patch"
# - Head 2 可能学会关注"颜色相似的 patch"
# - Head 3 可能学会关注"语义相关的对象"
#
# ### 3.3 位置编码
#
# Attention 本身是**排列不变**的——它不知道 token 的顺序。位置编码注入序列位置信息：
#
# $$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$
#
# **为什么用正弦/余弦？** 因为 $PE_{pos+k}$ 可以表示为 $PE_{pos}$ 的线性函数——模型可以学会关注相对位置。
#
# **思考**: 在机器人关节角度序列中，位置编码为什么特别重要？如果不加位置编码，self-attention 能看到"角度=30° → 角度=45°"的时序因果关系吗？

# %% [markdown]
# ---
#
# ## 4. Vision Transformer (ViT)
#
# ### 4.1 如何让 Transformer "看"图像？
#
# CNN 的归纳偏置（局部连接 + 平移等变）既是优势也是限制。ViT 把图像当成**token 序列**处理：
#
# ```
# 图像 (224×224×3) → Patch Embedding → [CLS] + Patch Tokens + Pos Encoding → Transformer Encoder → MLP Head
# ```
#
# **关键操作**:
# 1. **Patch Embedding**: 将图像切分成 $N$ 个 $P \times P$ 的 patch，每个 patch 线性投影到 $d_{model}$ 维
# 2. **Class Token [CLS]**: 在序列前追加一个可学习的 token，它的最终输出用于分类
# 3. **位置编码**: 加到每个 patch token 上，让 Transformer 知道 patch 的位置
#
# $$N = \left(\frac{H}{P}\right) \times \left(\frac{W}{P}\right)$$
#
# 例如 224×224 图像，patch=16 → 14×14 = 196 个 patch token。
#
# **在机器人中**: ViT 特别适合处理"图像 + 指令"的多模态融合——可以把 instruction token 和 image patch token 拼接在一起送入 Transformer。

# %%
# ViT Patch Embedding 演示

class PatchEmbed(nn.Module):
    """将图像切分为 patch 并线性投影"""
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        # 一个 Conv2d 等价于滑动窗口 patch embedding
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        # x: (batch, 3, 224, 224)
        x = self.proj(x)            # (batch, embed_dim, 14, 14)
        x = x.flatten(2)            # (batch, embed_dim, 196)
        x = x.transpose(1, 2)       # (batch, 196, embed_dim)
        return x

# 小规模演示：用 32×32 图像，patch=8
demo_embed = PatchEmbed(img_size=32, patch_size=8, embed_dim=128)
demo_img = torch.randn(2, 3, 32, 32)
tokens = demo_embed(demo_img)

print(f"Input image:  {demo_img.shape}  ← (batch, 3, 32, 32)")
print(f"Patch tokens: {tokens.shape}  ← (batch, {(32//8)**2}, 128)")
print(f"\n→ 一个 32×32 图像变成了 {(32//8)**2} 个 '视觉 token'，")
print(f"  每个 token 是 8×8×3 小块的 128 维嵌入。")
print(f"→ Transformer 像处理文字一样处理这些视觉 token。")

# %% [markdown]
# ### 4.2 CNN vs ViT — 归纳偏置之争
#
# | 维度 | CNN (ResNet) | ViT |
# |------|-------------|-----|
# | **归纳偏置** | 强（局部性、平移等变） | 弱（仅 patch 结构 + 位置编码） |
# | **数据需求** | 中等（~10K 样本） | 大（~1M+ 样本，或强数据增强） |
# | **全局信息** | 需要堆很多层才能扩大感受野 | 第一层就是全局 self-attention |
# | **计算复杂度** | $O(k^2 \cdot HWC_{in}C_{out})$ per layer | $O(N^2 \cdot d)$ per attention layer |
# | **机器人适用** | 小数据集、实时推理 | 大规模预训练、多模态融合 |
#
# **趋势**: 机器人社区正从 CNN 主导 → CNN+Transformer 混合 → 全 Transformer (RT-2, Octo, π₀)。

# %% [markdown]
# ---
#
# ## 5. 本课小结
#
# | 架构 | 核心机制 | 机器人应用 |
# |------|---------|-----------|
# | **CNN / ResNet** | 局部卷积 + 残差梯度高速路 | 视觉感知 backbone、目标检测 |
# | **LSTM / GRU** | 门控 + 细胞状态加法传递 | 关节轨迹预测、IMU 序列处理 |
# | **Transformer** | Self-Attention + Multi-Head + 位置编码 | VLA 多模态融合、动作序列生成 |
# | **ViT** | Patch 嵌入 + Transformer Encoder | 场景理解、任务规划视觉前端 |
#
# ### 自我检测
#
# 1. 残差连接解决的根本问题是什么？画出 PlainNet vs ResNet 的梯度反向传播路径。
# 2. LSTM 的三个门各自解决什么问题？为什么 $C_t$ 用加法更新而不是乘法？
# 3. Self-Attention 中 $\sqrt{d_k}$ 的作用是什么？如果去掉它，在 $d_k=512$ 时会发生什么？
# 4. ViT 的 Patch Embedding 为什么可以用 `Conv2d(kernel_size=patch_size, stride=patch_size)` 实现？
# 5. 在机器人视角的目标分类任务中，你会选 ResNet-18 还是 ViT-Tiny？理由是什么？
#
# > 答案不必写出来——在心里过一遍，确保每个问题都能用一句话回答。
#
# > 下一课: [02_code_along.ipynb](./02_code_along.ipynb) — 从零实现 Transformer Encoder + ResNet + LSTM
