# %% [markdown]
# # Module 2.1 — PyTorch 核心基础：交互式理论
#
# ## 学习目标
#
# 本 notebook 涵盖 PyTorch 最核心的四个概念，完成学习后你将能够：
#
# 1. **Tensor & Operations**: 理解 Tensor 的存储布局、Broadcasting 语义、Device 管理
# 2. **Autograd**: 理解计算图构建与自动微分的底层原理
# 3. **nn.Module**: 掌握 Parameter / Buffer / forward() / state_dict 体系
# 4. **Optimization**: 理解 SGD/Adam/AdamW 的内部状态与学习率调度
#
# > 预计有效课时：2 小时（含演示与互动）

# %% [markdown]
# ---
#
# ## 1. Tensor：PyTorch 的核心数据结构
#
# ### 1.1 Tensor vs NumPy ndarray
#
# Tensor 是 PyTorch 的多维数组，与 NumPy ndarray 高度相似但有两个关键区别：
#
# - **GPU 支持**: `.to('cuda')` 将计算搬到 GPU
# - **自动微分**: `.requires_grad_(True)` 让 tensor 参与梯度计算
#
# #### Broadcasting 语义
#
# PyTorch 的 broadcasting 规则与 NumPy 一致：从最后一维开始向前比较，维度为 1 的会被"拉伸"。
#
# **思考**: 下面哪些 shapes 可以 broadcast？

# %%
import torch
import numpy as np

# Broadcasting 示例
a = torch.randn(3, 1)    # shape (3, 1)
b = torch.randn(1, 4)    # shape (1, 4)
c = a + b                 # shape (3, 4) — 自动 broadcast

print(f"a shape: {a.shape}")
print(f"b shape: {b.shape}")
print(f"c shape: {c.shape}  ← (3,1) + (1,4) → (3,4)")

# 快速检验 — 下面哪些组合会报错？
# (5, 3) + (3,)      → ?
# (5, 3) + (5, 1)     → ?
# (5, 3) + (4, 3)     → ?
# 写出你的判断，然后取消注释下一行验证：
# print((torch.randn(5,3) + torch.randn(4,3)).shape)

# %% [markdown]
# ### 1.2 Tensor 的存储布局
#
# Tensor 的底层数据是连续存储的 `Storage`。理解 `stride` 对性能优化（尤其是仿真中的批量 FK/动力学）至关重要。
#
# **关键 API**: `view()` (共享存储), `reshape()` (可能拷贝), `contiguous()` (强制连续)

# %%
# 探索 tensor 的内存布局
x = torch.randn(3, 4)

print(f"shape:  {x.shape}")
print(f"stride: {x.stride()}")   # 每维的"步长"（跨越多少个元素）
print(f"dtype:  {x.dtype}")
print(f"device: {x.device}")

# view vs reshape
x_flat = x.view(-1)        # 返回 view — 与原 tensor 共享存储
x_flat[0] = 999.0
print(f"\nAfter modifying view, x[0,0] = {x[0,0]:.1f}  ← 原 tensor 也被修改！")

# Stride 对性能的影响 (高级)
x_t = x.t()  # 转置 — 不拷贝数据，只改变 stride
print(f"\nx.t() stride: {x_t.stride()} (vs original {x.stride()})")
print(f"x.t() is contiguous: {x_t.is_contiguous()}")  # False!

# %% [markdown]
# #### 思考
#
# 在机器人控制中，我们经常需要批量计算雅可比矩阵。以下两种写法哪种更快？为什么？
#
# ```python
# # 写法 A: 循环
# for i in range(batch_size):
#     J[i] = compute_jacobian(q[i])
#
# # 写法 B: 向量化
# J = vmap(compute_jacobian)(q)
# ```

# %% [markdown]
# ---
#
# ## 2. Autograd — 自动微分的魔法
#
# ### 2.1 计算图
#
# Autograd 的核心是**动态计算图**。每次前向传播时，PyTorch 在后台记录所有操作，构建一个有向无环图。调用 `.backward()` 时，沿图反向传播，链式法则求梯度。
#
# $$
# \frac{\partial L}{\partial w} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial w}
# $$

# %%
# 手动实现 backward vs autograd 对比
# 目标：计算 f(x) = x·sin(x²) 在 x=2.0 处的导数

import math

# 方法 1: 手动解析求导
def f_manual(x):
    return x * math.sin(x**2)

def df_manual(x):
    # f'(x) = sin(x²) + x · cos(x²) · 2x
    return math.sin(x**2) + 2 * x**2 * math.cos(x**2)

x_val = 2.0
print(f"Manual:  f({x_val}) = {f_manual(x_val):.6f}, f'({x_val}) = {df_manual(x_val):.6f}")

# 方法 2: PyTorch autograd
x = torch.tensor(2.0, requires_grad=True)
y = x * torch.sin(x**2)
y.backward()
print(f"Autograd: f({x_val}) = {y.item():.6f}, f'({x_val}) = {x.grad.item():.6f}")

# %% [markdown]
# ### 2.2 梯度累积与 zero_grad
#
# PyTorch **默认累积梯度**（而非覆盖）。这对 RNN/RL 很有用，但忘记 `zero_grad()` 是最常见的 bug 之一。

# %%
# 演示梯度累积
w = torch.tensor([2.0], requires_grad=True)

for i in range(3):
    loss = w**2  # L = w², dL/dw = 2w
    loss.backward()
    print(f"Step {i}: w.grad = {w.grad.item():.1f} (should be {2*w.item():.1f} without accumulation)")
    # 注意：我们没有调用 w.grad.zero_()！

print(f"\nFinal accumulated grad: {w.grad.item():.1f} — 是期望值的 3 倍！")

# %% [markdown]
# ### 2.3 detach() 与 no_grad()
#
# 在机器人控制中，我们经常需要：
# - 用训练好的策略网络做推理（不需要梯度）→ `torch.no_grad()`
# - 截断梯度流（如 VLA 的 visual encoder 冻结）→ `.detach()`
#
# #### 思考
#
# 在做 PPO 训练时，为什么我们需要 `old_policy` 的 action log_prob 使用 `.detach()`？如果在计算 importance sampling ratio 时保留了梯度流，会发生什么？

# %% [markdown]
# ---
#
# ## 3. nn.Module — 一切模型的基础
#
# ### 3.1 Parameter vs Buffer vs 普通属性
#
# | 类型 | 是否训练 | state_dict | .to(device) |
# |------|---------|------------|-------------|
# | `nn.Parameter` | ✅ | ✅ | ✅ |
# | Buffer (`register_buffer`) | ❌ | ✅ | ✅ |
# | 普通 Python 属性 | ❌ | ❌ | ❌ |

# %%
import torch.nn as nn

class DemoModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))     # 可学习参数
        self.register_buffer('running_mean', torch.zeros(4))  # 不可学习但需保存
        self.normal_attr = torch.randn(10)                 # 不会被 model.to() 移动！
    
    def forward(self, x):
        return x @ self.weight + self.running_mean

model = DemoModule()
print("Parameters:", [n for n, _ in model.named_parameters()])
print("Buffers:", [n for n, _ in model.named_buffers()])
print("\nstate_dict keys:", list(model.state_dict().keys()))

# 注意：normal_attr 不在 state_dict 中
# 这意味着 model.save/load 会丢失它！

# %% [markdown]
# ### 3.2 forward() 的模式
#
# 在机器人/VLA 模型中，常见的 forward 模式：
#
# ```python
# def forward(self, obs, cmd, return_feat=False):
#     vis_feat = self.visual_encoder(obs['rgb'])     # (B, T, C, H, W) → (B, D)
#     lang_feat = self.lang_encoder(cmd)              # str → (B, D)
#     fused = self.fusion(vis_feat, lang_feat)       # cross-attention
#     action = self.action_head(fused)               # (B, D) → (B, action_dim)
#     if return_feat:
#         return action, fused
#     return action
# ```

# %% [markdown]
# ---
#
# ## 4. Optimizer & Scheduler
#
# ### 4.1 Adam vs AdamW
#
# $$
# \text{Adam:  } \theta_{t+1} = \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
# $$
#
# $$
# \text{AdamW: } \theta_{t+1} = \theta_t - \eta \left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_t\right)
# $$
#
# 关键区别：**AdamW 将 weight decay 从自适应学习率中解耦**，放在参数更新末尾而非梯度计算中。这在实际训练中几乎总是更好。

# %%
# 可视化不同优化器的收敛行为
import matplotlib.pyplot as plt

def rosenbrock(x, y):
    """Rosenbrock 函数 — 优化器测试的经典 benchmark"""
    return (1 - x)**2 + 100 * (y - x**2)**2

def optimize_2d(opt_class, lr=0.01, steps=200):
    x = torch.tensor([-1.5, 0.5], requires_grad=True)
    opt = opt_class([x], lr=lr)
    path = []
    for _ in range(steps):
        opt.zero_grad()
        loss = rosenbrock(x[0], x[1])
        loss.backward()
        opt.step()
        path.append(x.detach().clone().numpy())
    return np.array(path)

# 对比 SGD vs Adam
path_sgd = optimize_2d(torch.optim.SGD, lr=0.001)
path_adam = optimize_2d(torch.optim.Adam, lr=0.05)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Contour plot
xs = np.linspace(-2, 2, 200)
ys = np.linspace(-1, 3, 200)
X, Y = np.meshgrid(xs, ys)
Z = rosenbrock(X, Y)

for ax, path, name in [(ax1, path_sgd, 'SGD'), (ax2, path_adam, 'Adam')]:
    ax.contour(X, Y, np.log(Z + 1), levels=20, cmap='viridis', alpha=0.6)
    ax.plot(path[:, 0], path[:, 1], 'r.-', markersize=2, linewidth=0.8)
    ax.plot(1, 1, 'g*', markersize=15, label='Global minimum (1,1)')
    ax.plot(path[0, 0], path[0, 1], 'b*', markersize=10, label='Start')
    ax.set_title(f'{name} on Rosenbrock')
    ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.legend()

plt.suptitle('Optimizer Convergence Comparison', fontsize=14)
plt.tight_layout()
plt.show()

print("观察: Adam 收敛更快，但可能震荡；SGD 慢但平滑。")
print("在实际训练 VLA/RL 中，几乎总是选 AdamW。")

# %% [markdown]
# ### 4.2 学习率调度
#
# 训练 VLA/RL 模型时常用的调度策略：
#
# - **CosineAnnealing**: 平滑衰减，适合 SFT 微调
# - **ReduceLROnPlateau**: 当 loss 停滞时降 LR，适合 RL（不稳定收敛）
# - **Linear Warmup + Cosine Decay**: 训练 LLM/VLA 的事实标准
#
# #### 思考
#
# 在 VLA 训练中，前几轮通常用 warmup（线性增加 LR），为什么？如果直接用大学习率训练，分布不稳定的 action head 会发生什么？

# %% [markdown]
# ---
#
# ## 5. 本课小结
#
# | 概念 | 核心理解 | 机器人应用场景 |
# |------|---------|---------------|
# | **Tensor stride** | view 共享存储，contiguous 确保内存连续 | 批量 FK/Jacobian 性能优化 |
# | **Autograd** | 动态图 + 梯度累积 + zero_grad | 自定义 RL loss、PINN 物理约束 |
# | **nn.Module** | Parameter/Buffer 区别，state_dict 管理 | 模型保存/加载，跨设备迁移 |
# | **AdamW** | decoupled weight decay | RL/VLA 训练的默认选择 |
# | **Scheduler** | warmup + cosine 是训练 LLM 的标配 | VLA 微调（Phase 9） |
#
# ### 自我检测
#
# 1. 为什么 `.t()` 转置后的 tensor 不是 contiguous 的？
# 2. 如果忘记 `zero_grad()`，梯度会怎样？在什么场景下这是**有意为之**？
# 3. `nn.Buffer` 和 `nn.Parameter` 的核心区别是什么？各举一个机器人中的例子。
# 4. Adam 和 AdamW 的 weight decay 公式区别在哪里？
#
# > 答案不必写出来——在心里过一遍，确保每个问题都能用一句话回答。
