# %% [markdown]
# # Module 2.1 — 跟练：从零构建 MLP 训练 MNIST
#
# ## 学习目标
#
# 本 notebook 带你**从头编写**一个完整的训练流水线。
#
# 你将实现：
# 1. 自定义 `nn.Module`（MLP 分类器）
# 2. 训练循环（含梯度清零、反向传播、参数更新）
# 3. 验证循环与最佳模型保存
#
# > 预计有效课时：1.5 小时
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
# > 💡 **建议**：在 JupyterLab 中用 Split View 右侧打开一个空白 scratch notebook，
# > 把你想试的变体代码丢进去随便折腾，保持这个 notebook 干净可回滚。

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from pathlib import Path

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# %% [markdown]
# ---
#
# ## Step 1: 数据加载
#
# MNIST 是 28×28 灰度手写数字图片，共 10 类（0-9）。

# %%
transform = transforms.Compose([
    transforms.ToTensor(),           # PIL → Tensor, 值域 [0, 1]
    transforms.Normalize((0.1307,), (0.3081,))  # MNIST 的全局均值和标准差
])

train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
test_dataset  = datasets.MNIST('./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
test_loader  = DataLoader(test_dataset,  batch_size=1000, shuffle=False, num_workers=0)

print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

# 看一眼数据
samples, labels = next(iter(train_loader))
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(samples[i][0], cmap='gray')
    ax.set_title(f'Label: {labels[i].item()}')
    ax.axis('off')
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 🔮 预测 1 (运行前先回答)
#
# 1. `samples` 的 shape 是什么？为什么 shape 有 4 个维度？
# 2. 如果不做 Normalize（注释掉那一行），训练会怎样？
# 3. `batch_size=64` 和 `batch_size=1` 各有什么利弊？
#
# **在下方写下你的答案，然后运行上面的 cell 验证。**

# %%
# 验证你的预测
print(f"samples shape: {samples.shape}  ← (batch, channel, height, width)")
print(f"samples value range: [{samples.min().item():.3f}, {samples.max().item():.3f}]")

# %% [markdown]
# ### 🧪 实验区：弄坏它
#
# 在 scratch notebook 中（或下面新 cell）尝试：
# - 把 `batch_size` 改成 1 再改成 1024，观察数据迭代器的行为
# - 把 `Normalize` 注释掉，看 loss 曲线有什么不同
# - 把 `shuffle=True` 改成 `False`，训练效果会变差吗？
#
# **规则：至少破坏一项并解释发生了什么，再进入下一节。**

# %% [markdown]
# ---
#
# ## Step 2: 定义 MLP 模型
#
# ### 🔮 预测 2
#
# 一个三层 MLP — `输入(784) → 隐藏层1(256) → 隐藏层2(128) → 输出(10)` — 有多少个可训练参数？
#
# **手动算**（纸笔或注释里）：
# ```
# fc1: 784 × 256 + 256 (bias) = _______
# fc2: 256 × 128 + 128 (bias) = _______
# fc3: 128 × 10  + 10  (bias) = _______
# Total: ___________________________
# ```

# %%
# 验证你的计算
quick_model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
total_params = sum(p.numel() for p in quick_model.parameters())
for name, p in quick_model.named_parameters():
    print(f"{name}: {p.numel():>7,} params, shape={list(p.shape)}")
print(f"\nTotal: {total_params:,}  ← 与你手算结果一致吗？")


# %% [markdown]
# ### EXERCISE 2.1 — 手写 MLP 类
#
# 用 `nn.Module` 重新实现上述 MLP。要求返回 **未经 softmax 的 logits**。
#
# > 提示对你说：**先自己写。写不出来时，按顺序展开以下折叠提示——每展开一级，意味着你少了一次自己挣扎的机会。**

# %% [markdown]
# <details>
# <summary>🔒 提示 1/3 — 方向指引 (先尝试自己写！)</summary>
#
# 需要在 `__init__` 中定义三层 `nn.Linear`，在 `forward` 中先 flatten 再依次调用。
#
# - `nn.Linear(in_features, out_features)` 创建一个全连接层
# - Flatten 可以用 `x.view(x.size(0), -1)` 或 `nn.Flatten()`
# - 激活函数用 `F.relu()`
#
# </details>

# %% [markdown]
# <details>
# <summary>🔒 提示 2/3 — 函数签名</summary>
#
# ```python
# class MLP(nn.Module):
#     def __init__(self, input_dim=784, hidden1=256, hidden2=128, num_classes=10):
#         super().__init__()
#         self.fc1 = nn.Linear(input_dim, hidden1)
#         self.fc2 = nn.Linear(_________, _________)
#         self.fc3 = nn.Linear(_________, _________)
#     
#     def forward(self, x):
#         x = x.view(x.size(0), -1)  # flatten
#         x = _________(self.fc1(x))  # 激活
#         x = _________(self.fc2(x))  # 激活
#         x = self.fc3(x)             # 输出层：不激活！
#         return x
# ```
# </details>

# %% [markdown]
# <details>
# <summary>🔒 提示 3/3 — 完整答案（确认自己写完之后再看）</summary>
#
# ```python
# class MLP(nn.Module):
#     def __init__(self, input_dim=784, hidden1=256, hidden2=128, num_classes=10):
#         super().__init__()
#         self.fc1 = nn.Linear(input_dim, hidden1)
#         self.fc2 = nn.Linear(hidden1, hidden2)
#         self.fc3 = nn.Linear(hidden2, num_classes)
#     
#     def forward(self, x):
#         x = x.view(x.size(0), -1)
#         x = F.relu(self.fc1(x))
#         x = F.relu(self.fc2(x))
#         x = self.fc3(x)
#         return x
# ```
# </details>

# %%
# TODO: 实现 MLP 类
class MLP(nn.Module):
    """三层 MLP 用于 MNIST 分类"""
    def __init__(self, input_dim=784, hidden1=256, hidden2=128, num_classes=10):
        super().__init__()
        # TODO: 定义三层全连接网络
        pass  # 替换这行
    
    def forward(self, x):
        # x shape: (batch, 1, 28, 28) — 需要先 flatten
        # TODO: flatten → fc1 → relu → fc2 → relu → fc3 → return logits
        pass  # 替换这行

# 测试
model = MLP().to(device)
with torch.no_grad():
    dummy_input = torch.randn(4, 1, 28, 28).to(device)
    dummy_output = model(dummy_input)
    assert dummy_output.shape == (4, 10), f"Expected (4,10), got {dummy_output.shape}"
print(f"✅ MLP output shape: {dummy_output.shape} — 正确！")
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")


# %% [markdown]
# ### 🧪 实验区
#
# 在继续之前，至少尝试一项：
# - 把 ReLU 换成 Sigmoid/Tanh，看训练速度有何变化
# - 把 hidden dim 改成 [512, 256] 或 [64, 32]，对比参数量和最终精度
# - 在 `forward` 的最后加上 `F.softmax(x, dim=1)`，观察 loss 会变成什么
#
# > 最后一个实验特别重要——它能让你真正理解为什么 CrossEntropyLoss 自己不做 softmax。

# %% [markdown]
# ---
#
# ## Step 3: 训练循环
#
# ### 🔮 预测 3
#
# 训练循环有标准的 5 步。**请在运行任何代码前，尝试自己排出正确顺序**：
#
# ```
# A. loss.backward()       — 反向传播，计算梯度
# B. optimizer.step()      — 根据梯度更新参数
# C. output = model(data)  — 前向传播
# D. loss = criterion(output, target) — 计算损失
# E. optimizer.zero_grad() — 清零上一步的梯度
#
# 正确顺序: ___ → ___ → ___ → ___ → ___
# ```
#
# **思考**：如果把 E (zero_grad) 移到 B (step) 之后，会发生什么？

# %% [markdown]
# ### EXERCISE 3.1 — 单 epoch 训练函数
#
# 补全 `train_epoch()`。如果卡住，展开下面的渐进提示。

# %% [markdown]
# <details>
# <summary>🔒 提示 1/3 — 方向</summary>
#
# 在 for 循环中依次做：zero_grad → forward → compute loss → backward → step。
# 用 `pred = output.argmax(dim=1)` 获取预测类别，用 `pred.eq(target).sum().item()` 统计正确数。
#
# </details>

# %% [markdown]
# <details>
# <summary>🔒 提示 2/3 — 骨架</summary>
#
# ```python
# def train_epoch(model, loader, criterion, optimizer, device):
#     model.train()
#     total_loss = 0.0
#     correct = 0
#     
#     for data, target in loader:
#         data, target = data.to(device), target.to(device)
#         
#         optimizer.zero_grad()
#         output = model(data)
#         loss = criterion(output, target)
#         loss.backward()
#         optimizer.step()
#         
#         total_loss += _____________  # 该怎么累积？
#         pred = _____________        # 从 output 获取预测类别
#         correct += _____________    # 统计正确的数量
#     
#     return total_loss / len(loader.dataset), 100.0 * correct / len(loader.dataset)
# ```
# </details>

# %% [markdown]
# <details>
# <summary>🔒 提示 3/3 — 完整答案</summary>
#
# ```python
# def train_epoch(model, loader, criterion, optimizer, device):
#     model.train()
#     total_loss = 0.0
#     correct = 0
#     
#     for data, target in loader:
#         data, target = data.to(device), target.to(device)
#         
#         optimizer.zero_grad()
#         output = model(data)
#         loss = criterion(output, target)
#         loss.backward()
#         optimizer.step()
#         
#         total_loss += loss.item() * data.size(0)
#         pred = output.argmax(dim=1)
#         correct += pred.eq(target).sum().item()
#     
#     return total_loss / len(loader.dataset), 100.0 * correct / len(loader.dataset)
# ```
# </details>

# %%
def train_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch，返回平均 loss 和准确率"""
    model.train()
    total_loss = 0.0
    correct = 0
    
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        
        # TODO: 实现训练 5 步
        pass  # 替换这行
        
        # TODO: 累积 loss — 注意 loss.item() 返回的是 batch 平均还是 sum？
        total_loss += 0
        # TODO: 计算正确预测数
        correct += 0
    
    return total_loss / len(loader.dataset), 100.0 * correct / len(loader.dataset)


# %% [markdown]
# ### EXERCISE 3.2 — 验证函数
#
# 补全 `validate()`。与训练循环的关键区别你清楚吗？如果卡住，展开下面的提示。

# %% [markdown]
# <details>
# <summary>🔒 提示 — 验证函数要点</summary>
#
# 1. 用 `model.eval()` 而不是 `model.train()` — 影响 Dropout 和 BatchNorm
# 2. 用 `with torch.no_grad():` 包裹 — 不构建计算图，省显存+更快
# 3. 没有 `zero_grad()` / `backward()` / `step()` — 我们不更新参数
# 4. 其余逻辑和 train_epoch 相同
#
# </details>

# %%
def validate(model, loader, criterion, device):
    """验证/测试一个 epoch，返回平均 loss 和准确率"""
    model.eval()
    total_loss = 0.0
    correct = 0
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            # TODO: forward → loss → 统计（仿照 train_epoch，去掉梯度相关步骤）
            pass  # 替换这行
    
    return total_loss / len(loader.dataset), 100.0 * correct / len(loader.dataset)


# %% [markdown]
# ### 🧪 实验区：破坏训练循环
#
# **这是整个 notebook 最重要的实验。** 在 scratch notebook 中依次尝试：
#
# | 破坏什么 | 怎么做 | 观察什么 |
# |---------|--------|---------|
# | 不归零梯度 | 注释掉 `zero_grad()` | 梯度如何变化？loss 能下降吗？ |
# | 调换 backward/step | 先 `step()` 再 `backward()` | 参数会更新吗？报什么错？ |
# | 巨大学习率 | `lr=10.0` | loss 变成 NaN 还是震荡？ |
# | 验证时开 train | `model.train()` 在 validate 里 | 结果有什么不同？ |
#
# **每个破坏至少理解"为什么会这样"再继续。**

# %% [markdown]
# ---
#
# ## Step 4: 完整训练流水线
#
# ### 🔮 预测 4
#
# 在运行训练之前，先预测：
# 1. 10 个 epoch 后，train accuracy 大概能到多少？test accuracy 呢？
# 2. train loss 和 test loss 之间会有 gap 吗？如果有，gap 大概多大？
# 3. `CosineAnnealingLR` 的学习率在 10 个 epoch 中会如何变化？

# %%
# 初始化
model = MLP().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

# 训练
num_epochs = 10
best_acc = 0.0
history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

for epoch in range(num_epochs):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    scheduler.step()
    
    if test_acc > best_acc:
        best_acc = test_acc
        torch.save(model.state_dict(), 'best_mnist_model.pt')
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['test_loss'].append(test_loss)
    history['test_acc'].append(test_acc)
    
    print(f"Epoch {epoch+1:2d}/{num_epochs} | "
          f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
          f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%")

print(f"\n✅ Best test accuracy: {best_acc:.2f}%")

# 可视化
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history['train_loss'], 'b-o', label='Train', markersize=4)
ax1.plot(history['test_loss'], 'r-o', label='Test', markersize=4)
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.set_title('Loss Curves'); ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(history['train_acc'], 'b-o', label='Train', markersize=4)
ax2.plot(history['test_acc'], 'r-o', label='Test', markersize=4)
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Accuracy Curves'); ax2.legend(); ax2.grid(True, alpha=0.3)

plt.suptitle('Baseline MLP Training', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# 对照你的预测
print(f"Final train-test accuracy gap: {history['train_acc'][-1] - history['test_acc'][-1]:.1f}%")
print("这与你预测的 gap 一致吗？如果测试准确率远低于训练 → 过拟合的信号。")


# %% [markdown]
# ---
#
# ## Step 5: 诊断与修复
#
# ### 🔮 预测 5
#
# 在实验之前，**对以下三种抗过拟合方法按效果从好到坏排序**，并写下你的理由：
#
# 1. 增加 Dropout (`p=0.5`)
# 2. 增加 Weight Decay (`weight_decay=0.01`)
# 3. 减小模型容量 (`hidden: [64, 32]`)
#
# ```
# 我的预测排序: ___ > ___ > ___
# 理由:
# ```

# %%
# TODO: 实验三种抗过拟合方法，对比 train/test gap
# 提示：复用上面的训练代码，每次改变一个变量

def experiment(name, model, lr=0.001, wd=1e-4):
    """快速实验包装器，返回最终的 train/test acc"""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    
    for epoch in range(10):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = validate(model, test_loader, criterion, device)
    
    gap = train_acc - test_acc
    print(f"{name:20s} | Train: {train_acc:.2f}% | Test: {test_acc:.2f}% | Gap: {gap:.1f}%")
    return train_acc, test_acc, gap

# Baseline (repeat for fair comparison)
b_train, b_test, b_gap = experiment("Baseline", MLP())

# TODO: 实验 1 — 增加 Dropout
# class MLP_Dropout(nn.Module):
#     ...  # 在 fc1 和 fc2 之后加入 nn.Dropout(0.5)
# experiment("+Dropout(0.5)", MLP_Dropout())

# TODO: 实验 2 — 减小模型容量  
# experiment("Small[64,32]", MLP(hidden1=64, hidden2=32))

# TODO: 实验 3 — 增大 Weight Decay
# experiment("+WD=0.01", MLP(), wd=0.01)

print(f"\nBaseline gap: {b_gap:.1f}% — 你的方法能把 gap 缩小多少？")

# %% [markdown]
# ### 🧪 实验区：极限破坏
#
# 如果你完成了上面三项，试试更极端的操作：
# - **完全不使用激活函数**（线性 MLP）→ accuracy 能到多少？为什么不会完全崩掉？
# - **把 784 个像素随机打乱**（用 `torch.randperm`）再训练 → CNN 会崩，MLP 会吗？
# - **不归一化输入**（去掉 Normalize）→ 训练速度和最终精度差多少？

# %% [markdown]
# ---
#
# ## 本课小结
#
# 对照以下清单检查你的理解：
#
# - [ ] 我能**不看答案**手写 `MLP` 类（nn.Module, forward）
# - [ ] 我能**说出**训练循环 5 步的正确顺序和每步的作用
# - [ ] 我能**解释** `zero_grad()` 放在 `backward()` 之后会发生什么
# - [ ] 我能**区分** `model.train()` / `model.eval()` 和 `no_grad()` 各自的作用
# - [ ] 我**亲手破坏过**训练循环中的至少 3 件事并理解了后果
# - [ ] 我**对比过**至少两种抗过拟合方法的效果
#
# > 如果上面有一项做不到——回到对应的 Step 重新做，不要跳过。
#
# > 下一课：[03_exercise.ipynb](./03_exercise.ipynb) — 独立实现梯度检查工具
