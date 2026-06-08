# %% [markdown]
# # Module 2.2 — 独立练习：从零实现 Transformer Encoder + ViT-Lite
#
# ## 问题陈述
#
# 你已经看过了 ResNet、Transformer 和 LSTM 的原理，也在 02_code_along 中跟练了实现。现在是**独立编程**的时候。
#
# ### Part A: Transformer Encoder (35 分)
#
# 从零实现 `ScaledDotAttention` → `MultiHeadAttention` → `TransformerEncoderLayer` → `TransformerEncoder`。
# **不能使用 `nn.MultiheadAttention` 或 `nn.TransformerEncoderLayer`——必须自己写。**
#
# ### Part B: Vision Transformer Lite (40 分)
#
# 实现一个最小 ViT，在 CIFAR-10 上达到 >50% test accuracy（仅用 5000 训练样本，patch_size=4, d_model=128, num_heads=4, num_layers=4）。
#
# ### Part C: 架构对比分析 (25 分)
#
# 对比 ResNet vs ViT vs LSTM 在三个维度上的表现：参数量、训练速度、最终精度。
#
# > 预计完成时间：1.5 小时

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import math

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# %% [markdown]
# ---
#
# ## Part A: Transformer Encoder (35 分)
#
# ### 要求
#
# 实现以下类，每个类的接口签名已给出：
#
# 1. **`ScaledDotAttention(d_k, dropout)`** — 支持可选的因果 mask
# 2. **`MultiHeadAttention(d_model, num_heads, dropout)`** — 用 combined QKV projection
# 3. **`PositionalEncoding(d_model, max_len, dropout)`** — 正弦位置编码, `register_buffer`
# 4. **`TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)`** — pre-norm + residual
#
# ### 约束
#
# - 不能使用 `nn.MultiheadAttention` 或 `nn.TransformerEncoderLayer`
# - 可以使用 `nn.Linear`, `nn.LayerNorm`, `nn.Dropout` 等基础层
# - 所有 forward 必须支持 `(batch, seq_len, d_model)` 输入格式
# - 注意力的 softmax 必须在正确的维度上
#
# ### 测试
#
# 通过以下 3 个测试后，Part A 计分。

# %%
# ========== YOUR CODE HERE ==========

class ScaledDotAttention(nn.Module):
    def __init__(self, d_k, dropout=0.1):
        super().__init__()
        # TODO
        pass
    
    def forward(self, q, k, v, mask=None):
        # TODO: scores → scale → mask → softmax → dropout → output
        pass


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=256, num_heads=8, dropout=0.1):
        super().__init__()
        # TODO
        pass
    
    def _split_heads(self, x):
        # TODO: (batch, seq, d_model) → (batch, num_heads, seq, d_k)
        pass
    
    def _combine_heads(self, x):
        # TODO: reverse of _split_heads
        pass
    
    def forward(self, x, mask=None):
        # TODO: W_qkv → chunk → split → attention → combine → W_o
        pass


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000, dropout=0.1):
        super().__init__()
        # TODO: create sin/cos PE and register as buffer
        pass
    
    def forward(self, x):
        # TODO: x + pe → dropout
        pass


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model=256, num_heads=8, d_ff=1024, dropout=0.1):
        super().__init__()
        # TODO: self_attn, ffn (2 linear + GELU), norm1, norm2
        pass
    
    def forward(self, x, mask=None):
        # TODO: pre-norm attention + residual, pre-norm ffn + residual
        pass


# ========== END YOUR CODE ==========

print("Classes defined. Running tests...\n")


# %%
# Hidden tests — run these after implementing the classes

def test_attention_shapes():
    """Test 1: ScaledDotAttention output shapes"""
    attn = ScaledDotAttention(d_k=64)
    q = torch.randn(2, 10, 64)
    k = torch.randn(2, 10, 64)
    v = torch.randn(2, 10, 32)
    out, weights = attn(q, k, v)
    assert out.shape == (2, 10, 32), f"Wrong output shape: {out.shape}"
    assert weights.shape == (2, 10, 10), f"Wrong weights shape: {weights.shape}"
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 10), atol=1e-5), \
        "Attention weights don't sum to 1"
    print("✅ Test 1 passed: ScaledDotAttention shapes correct")


def test_mha_output():
    """Test 2: MultiHeadAttention output shape"""
    mha = MultiHeadAttention(d_model=256, num_heads=4)
    x = torch.randn(2, 15, 256)
    out, weights = mha(x)
    assert out.shape == (2, 15, 256), f"Wrong output shape: {out.shape}"
    assert weights.shape == (2, 4, 15, 15), f"Attention weights should be (batch, heads, seq, seq), got {weights.shape}"
    print("✅ Test 2 passed: MultiHeadAttention shapes correct")


def test_encoder_layer_gradient():
    """Test 3: EncoderLayer gradient flows through all parameters"""
    layer = TransformerEncoderLayer(d_model=128, num_heads=4, d_ff=512)
    x = torch.randn(2, 20, 128, requires_grad=True)
    out, _ = layer.self_attn(layer.norm1(x))  # partial test: check attn works
    out = layer(x)
    loss = out.sum()
    loss.backward()
    
    # Check that gradients exist and are non-zero for key params
    assert x.grad is not None and x.grad.abs().sum() > 0, "No gradient to input"
    for name, p in layer.named_parameters():
        assert p.grad is not None, f"No gradient for {name}"
        assert p.grad.abs().sum() > 0, f"Zero gradient for {name}"
    print("✅ Test 3 passed: EncoderLayer gradients flow correctly")


# Run tests
test_attention_shapes()
test_mha_output()
test_encoder_layer_gradient()
print("\n🎉 Part A complete — all 3 tests passed!")


# %% [markdown]
# ---
#
# ## Part B: Vision Transformer Lite (40 分)
#
# ### 任务
#
# 实现一个最小 ViT，在 CIFAR-10 上训练。
#
# ### 架构规格
#
# ```
# ViT-Lite(
#   patch_embed: Conv2d(3, 128, kernel=4, stride=4)   # 32×32 → 8×8 = 64 patches
#   cls_token:   Parameter(1, 1, 128)
#   pos_embed:   Parameter(1, 65, 128)                 # 64 patches + 1 CLS
#   encoder:     TransformerEncoderLayer × 4
#   norm:        LayerNorm(128)
#   head:        Linear(128, 10)
# )
# ```
#
# ### 约束
#
# - 使用你在 Part A 实现的 `TransformerEncoderLayer`
# - 使用 `nn.Conv2d(kernel_size=patch_size, stride=patch_size)` 做 patch embedding
# - CLS token 的输出用于分类
# - 只能使用 `nn.LayerNorm`, `nn.Linear`, `nn.GELU` 等基础层
#
# ### 通过标准
#
# 在 5000 CIFAR-10 训练样本上，15 epoch 内达到 **>50% test accuracy**。

# %%
# ========== YOUR CODE HERE ==========

class ViTLite(nn.Module):
    """Vision Transformer Lite for CIFAR-10 (32×32 images)."""
    
    def __init__(self, img_size=32, patch_size=4, in_chans=3,
                 num_classes=10, d_model=128, num_heads=4,
                 num_layers=4, d_ff=512, dropout=0.1):
        super().__init__()
        
        # 1. Patch Embedding: Conv2d with stride=patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(in_chans, d_model,
                                      kernel_size=patch_size,
                                      stride=patch_size)
        
        # 2. CLS token + Position Embedding
        # TODO: create cls_token (1, 1, d_model) and pos_embed (1, n_patches+1, d_model)
        # Remember to use nn.Parameter for learnable embeddings!
        self.cls_token = None  # TODO
        self.pos_embed = None  # TODO
        self.dropout = nn.Dropout(dropout)
        
        # 3. Transformer Encoder — reusing YOUR TransformerEncoderLayer
        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # 4. Classification Head
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)
    
    def forward(self, x):
        # x: (batch, 3, 32, 32)
        batch = x.size(0)
        
        # Patch embedding
        x = self.patch_embed(x)              # (batch, d_model, 8, 8)
        x = x.flatten(2).transpose(1, 2)     # (batch, 64, d_model)
        
        # Prepend CLS token
        # TODO: cls_tokens = self.cls_token.expand(batch, -1, -1)
        # TODO: x = torch.cat([cls_tokens, x], dim=1)
        
        # Add position embedding
        # TODO: x = x + self.pos_embed
        # TODO: x = self.dropout(x)
        
        # Transformer encoder
        for layer in self.encoder_layers:
            x = layer(x)
        
        # Classification: use CLS token output only
        x = self.norm(x[:, 0])  # (batch, d_model)
        x = self.head(x)        # (batch, num_classes)
        return x


# ========== END YOUR CODE ==========

# Quick shape check
try:
    vit = ViTLite()
    x_test = torch.randn(2, 3, 32, 32)
    out_test = vit(x_test)
    n_params = sum(p.numel() for p in vit.parameters())
    print(f"ViT-Lite output: {out_test.shape}  ← expect (2, 10)")
    print(f"Parameters: {n_params:,}")
except Exception as e:
    print(f"Shape check failed: {e}")

# %%
# Training ViT-Lite on CIFAR-10 (5000 subset)
# Uncomment and run after implementing ViTLite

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

# Initialize
model = ViTLite().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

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

best_acc = 0.0
for epoch in range(15):
    model.train()
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = criterion(model(data), target)
        loss.backward()
        optimizer.step()
    
    _, train_acc = validate(model, train_loader, criterion, device)
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    scheduler.step()
    
    if test_acc > best_acc:
        best_acc = test_acc
    
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1:2d} | Train Acc: {train_acc:.1f}% | Test Acc: {test_acc:.1f}%")

print(f"\n🏆 Best test accuracy: {best_acc:.1f}%")
if best_acc >= 50.0:
    print("✅ Part B passed! ViT-Lite exceeds 50% on CIFAR-10.")
else:
    print(f"⚠️  Need >50% (got {best_acc:.1f}%). Try: more epochs, higher d_model, or tune learning rate.")

# %% [markdown]
# ---
#
# ## Part C: 架构对比分析 (25 分)
#
# ### 任务
#
# 在同一个表格中对比你实现的 ResNet-18、ViT-Lite 和 LSTM Predictor（可复用 notebook 02 中的实现）在以下维度：
#
# 1. **参数量** — `sum(p.numel() for p in model.parameters())`
# 2. **单次 forward 时间** — 用 `%timeit` 或在循环中测 100 次取平均
# 3. **训练 15 epoch 后的 test accuracy**（ResNet/ViT on CIFAR-10）或 **validation MSE**（LSTM on trajectory）
# 4. **你的主观判断**: 对于机器人视觉伺服任务（需要 <5ms 推理延迟），你会选哪个？对于离线轨迹分析（精度优先），你会选哪个？
#
# 在下方 cell 中完成对比。

# %%
# TODO: 架构对比分析

import time

# 在这里实现你的对比实验
# 提示：可以用 sys.path 导入 code/src/ 里的参考实现

# Example structure:
# models = {
#     'ResNet-18': ResNet(BasicBlock, [2,2,2,2]),
#     'ViT-Lite': ViTLite(),
#     'LSTM-Predictor': LSTMPredictor(6, 128, 2),
# }
# 
# for name, model in models.items():
#     n_params = sum(p.numel() for p in model.parameters())
#     # measure forward time
#     # run training/evaluation
#     print(f"{name}: {n_params:,} params, ...")

print("\n### 对比表 ###")
print(f"{'Architecture':<20} {'Params':>10} {'Forward(ms)':>12} {'Metric':>12}")
print("-" * 58)
# Fill in your results here

print("\n### 主观判断 ###")
print("1. 机器人视觉伺服 (需 <5ms 推理): 我选 ______ 因为 ______")
print("2. 离线轨迹分析 (精度优先): 我选 ______ 因为 ______")
print("3. 多模态 VLA (图像+指令+关节): 我选 ______ 因为 ______")

# %% [markdown]
# ---
#
# ## 评分标准
#
# | 部分 | 分值 | 通过条件 |
# |------|------|---------|
# | A — ScaledDotAttention | 10 | Test 1: shapes correct + weights sum to 1 |
# | A — MultiHeadAttention | 10 | Test 2: output shape + weights shape correct |
# | A — EncoderLayer | 15 | Test 3: gradient flows through all params |
# | B — ViT-Lite 实现 | 20 | Correct architecture, forward pass runs |
# | B — ViT-Lite 训练 | 20 | >50% test acc on CIFAR-10 (5K subset, 15 epochs) |
# | C — 参数量对比 | 5 | Three architectures compared |
# | C — 速度对比 | 5 | Forward time measured for all three |
# | C — 精度对比 | 5 | Accuracy/MSE reported |
# | C — 主观判断 | 10 | Reasoned architecture selection for 3 scenarios |
# | **总计** | **100** | |
#
# > 完成本练习后，你应该能自信地回答："给一个机器人任务，我知道该选哪个架构，以及为什么。"
