# %% [markdown]
# # Module 2.5 — 生成模型入门：交互式理论
#
# ## 学习目标
#
# 生成模型是 VLA (Phase 9) 中 action generation 的核心——扩散策略 (Diffusion Policy)、ACT (Action Chunking Transformer) 都基于这些基础。
#
# 本 notebook 覆盖三大生成范式：
#
# 1. **VAE**: 重参数化技巧、ELBO、隐空间插值
# 2. **Diffusion Model**: DDPM 加噪/去噪、噪声调度、DDIM 加速采样
# 3. **Flow Matching**: 最优传输 (OT) 路径、向量场预测、ODE 积分
#
# > 预计: 1.5 h

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import math

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


# %% [markdown]
# ---
#
# ## 1. VAE — 隐变量生成模型
#
# ### 1.1 核心思想
#
# VAE 学一个**概率编码器** $q_\phi(z|x)$ 和**概率解码器** $p_\theta(x|z)$。
#
# **ELBO (Evidence Lower BOund)**:
#
# $$\mathcal{L} = \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)] - D_{KL}(q_\phi(z|x) \| p(z))$$
#
# 第一项 = 重建质量（想让解码器生成的数据接近原输入）  
# 第二项 = 正则化（想让隐分布接近标准正态）
#
# ### 1.2 重参数化技巧 (Reparameterization Trick)
#
# 直接从 $\mathcal{N}(\mu, \sigma^2)$ 采样是不可导的——梯度无法流过随机采样操作。
#
# **解决方案**: $z = \mu + \sigma \odot \epsilon$, where $\epsilon \sim \mathcal{N}(0, I)$
#
# 随机性被隔离到 $\epsilon$（不依赖参数），梯度可以流过 $\mu$ 和 $\sigma$。
#
# **思考**: 在机器人轨迹生成中，为什么 VAE 的隐空间插值很有用？

# %%
# 演示：重参数化技巧
def reparameterize_demo():
    mu = torch.tensor([2.0], requires_grad=True)
    logvar = torch.tensor([0.0], requires_grad=True)  # sigma = 1
    
    # 方法 1: 直接采样 (不可导)
    z_direct = torch.normal(mu, torch.exp(0.5 * logvar))
    print(f"Direct sample: z={z_direct.item():.3f}, grad={mu.grad}")
    
    # 方法 2: 重参数化 (可导)
    mu.grad = None
    logvar.grad = None
    eps = torch.randn(1)
    z_reparam = mu + torch.exp(0.5 * logvar) * eps
    (z_reparam ** 2).backward()  # loss = z^2 → grad = 2z
    print(f"Reparameterized: z={z_reparam.item():.3f}, dL/dmu={mu.grad.item():.3f}")
    print("→ 梯度流畅地通过了采样操作！")

reparameterize_demo()


# %% [markdown]
# ---
#
# ## 2. Diffusion Model — 从噪声中"雕刻"数据
#
# ### 2.1 两个过程
#
# **前向过程 (加噪)**: $x_t = \sqrt{\bar{\alpha}_t} \cdot x_0 + \sqrt{1 - \bar{\alpha}_t} \cdot \epsilon$
#
# 从真实数据开始，逐步添加高斯噪声，直到变成纯噪声。**不需要学习**——这是固定的。
#
# **反向过程 (去噪)**: 训练一个网络 $\epsilon_\theta(x_t, t)$ 预测加入的噪声 $\epsilon$。
#
# **训练目标**（Ho et al. 2020 简化版）:
#
# $$\mathcal{L}_{simple} = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$
#
# 只需预测噪声——极其简单！
#
# ### 2.2 噪声调度
#
# $\beta_t$ (每步添加的噪声量) 的选择至关重要：
# - **线性调度**: $\beta_t$ 从 $10^{-4}$ 线性增到 $0.02$
# - **余弦调度**: 更平滑，对图像的末端细节更好

# %%
# 可视化前向扩散过程
def forward_diffusion_demo(x0, betas, timesteps_to_show):
    """x0: 2D 数据点，betas: 噪声调度，展示关键时间步的样本"""
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)
    
    fig, axes = plt.subplots(1, len(timesteps_to_show), figsize=(14, 3))
    
    for ax, t in zip(axes, timesteps_to_show):
        noise = torch.randn(1000, 2)
        alpha_bar_t = alphas_bar[t]
        xt = math.sqrt(alpha_bar_t) * x0 + math.sqrt(1 - alpha_bar_t) * noise
        ax.scatter(xt[:, 0], xt[:, 1], s=2, alpha=0.5, c='steelblue')
        ax.set_title(f't={t}\nᾱ={alpha_bar_t:.3f}', fontsize=10)
        ax.set_xlim(-4, 4); ax.set_ylim(-4, 4)
        ax.set_aspect('equal')
    
    plt.suptitle('Forward Diffusion: Data → Noise', fontweight='bold')
    plt.tight_layout()
    plt.show()

# 创建 toy 数据：两个高斯簇
x0 = torch.cat([
    torch.randn(1000, 2) * 0.5 + torch.tensor([2.0, 0.0]),
    torch.randn(1000, 2) * 0.5 + torch.tensor([-2.0, 0.0]),
])

T = 1000
betas = torch.linspace(1e-4, 0.02, T)
forward_diffusion_demo(x0, betas, [0, 50, 200, 500, 999])

print("观察: t=0 时能看到两个簇（原始数据），t=999 时完全变成高斯噪声。")
print("DDPM 的本质: 学习一个从噪声'走回'数据的反向过程。")

# %% [markdown]
# ### 2.3 DDIM — 为什么要 1000 步？能不能 10 步？
#
# 原始 DDPM 需要 1000 步采样的原因是马尔可夫假设——它假设反向过程也是逐步的高斯转移。
#
# DDIM 的关键洞察: 反向过程可以是非马尔可夫的。这意味着可以"跳步"——从 t=900 直接到 t=800。
#
# $$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}} \cdot \hat{x}_0 + \sqrt{1 - \bar{\alpha}_{t-1} - \sigma^2} \cdot \epsilon_\theta + \sigma \cdot \epsilon$$
#
# - $\sigma = 0$ → 确定性 DDIM（相同噪声 → 相同输出）
# - $\sigma = \sqrt{\beta_t}$ → 等价于 DDPM
#
# **实际效果**: DDIM 用 20 步就能达到 DDPM 1000 步的质量——这是 Diffusion Policy 能实时运行的关键。

# %%
# 概念：DDIM 跳步示意图
print("DDPM vs DDIM 采样步数对比:")
print(f"{'Method':<12} {'Steps':>8} {'Time (V100)':>12}")
print("-" * 35)
for method, steps, time_ms in [("DDPM", 1000, 5000), ("DDIM", 100, 500), ("DDIM", 20, 100), ("DDIM", 10, 50)]:
    print(f"{method:<12} {steps:>8} {time_ms:>10} ms")
print("\n→ 20 步 DDIM 在机器人控制 (50Hz) 中勉强可用; 10 步是实时部署的目标。")
print("→ Flow Matching 进一步将有效步数压缩到 5-10 步。")

# %% [markdown]
# ---
#
# ## 3. Flow Matching — 生成模型的新范式
#
# ### 3.1 与 Diffusion 的核心区别
#
# | 维度 | Diffusion (DDPM) | Flow Matching |
# |------|-----------------|---------------|
# | **路径** | 随机 (SDE)——$x_t$ 的路径是随机的 | 确定性 (ODE)——$x_t$ 沿直线从 $x_0$ 到 $x_1$ |
# | **目标** | 预测噪声 $\epsilon$ | 预测向量场 $v_t = x_1 - x_0$ (直线的方向) |
# | **采样** | 迭代去噪 (需要仔细调度) | Euler 积分 ODE (简单的 dt 步进) |
# | **步数** | 10-50 (DDIM) | 5-10 (直线路径更短) |
# | **训练稳定性** | 良好 | 更好 (没有噪声调度调参) |
#
# ### 3.2 OT (Optimal Transport) 路径
#
# OT 路径 = 从 $x_0$ 到 $x_1$ 的**直线**:
#
# $$x_t = (1-t) \cdot x_0 + t \cdot x_1$$
#
# $$v_t = x_1 - x_0 \quad \text{(向量场 = 直线的切线)}$$
#
# **为什么直线最好？** 更直的路径 = 更少的曲率 = 更容易用数值积分跟随 = 可以用更少的步数。
#
# 这就是为什么 Flow Matching 在 VLA 的实时 action 生成中展现出巨大潜力——5 步采样即可获得高质量的动作序列。

# %%
# 可视化 Diffusion vs Flow Matching 的路径
print("概率路径对比:")
print("""
Diffusion (SDE path):
  x_0 (data) ──曲折漫游──→ x_T (noise)
  
Flow Matching (OT path):
  x_0 (noise) ────直线────→ x_1 (data)
""")

# 画图对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Diffusion: simulate a Brownian-like path
np.random.seed(42)
T = 100
x_diff = np.zeros((T, 2))
for i in range(1, T):
    x_diff[i] = x_diff[i-1] + np.random.randn(2) * 0.3 - x_diff[i-1] * 0.05

ax1.plot(x_diff[:, 0], x_diff[:, 1], alpha=0.7, linewidth=1)
ax1.scatter(0, 0, c='green', s=100, marker='*', label='Start (noise)', zorder=5)
ax1.scatter(x_diff[-1, 0], x_diff[-1, 1], c='red', s=100, marker='o', label='End (data)', zorder=5)
ax1.set_title('Diffusion (SDE) — Winding Path', fontweight='bold')
ax1.legend(fontsize=8)
ax1.set_aspect('equal')

# Flow Matching: straight line
start = np.array([0.0, 0.0])
end = np.array([-1.5, 2.0])
t = np.linspace(0, 1, T).reshape(-1, 1)
x_fm = (1 - t) * start + t * end

ax2.plot(x_fm[:, 0], x_fm[:, 1], alpha=0.7, linewidth=2, c='orange')
ax2.scatter(*start, c='green', s=100, marker='*', label='Start (noise)', zorder=5)
ax2.scatter(*end, c='red', s=100, marker='o', label='End (data)', zorder=5)
ax2.set_title('Flow Matching (OT) — Straight Line', fontweight='bold')
ax2.legend(fontsize=8)
ax2.set_aspect('equal')

plt.suptitle('Probability Path Comparison', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("OT 路径更短 → 需要更少的积分步数 → 更适合实时机器人控制。")

# %% [markdown]
# ---
#
# ## 4. 生成模型在机器人中的应用
#
# | 模型 | 机器人应用 | 代表工作 |
# |------|-----------|---------|
# | VAE | 隐式技能编码、轨迹先验 | DALL-E-Bot, Skill Embedding |
# | DDPM | 抓取位姿生成、离线 RL 的 action 采样 | Diffuser, Decision Diffuser |
# | DDIM | 实时扩散策略 | Diffusion Policy (Chi et al. 2023) |
# | Flow Matching | 高速 VLA action 生成 | π₀ (Physical Intelligence) |
#
# ### 关键趋势
#
# 2023-2024 年，扩散策略 (Diffusion Policy) 成为模仿学习的新 SOTA——用 DDIM 在 16 步内生成机器人动作序列。
# 2025 年，Flow Matching 开始取代扩散——因为它更快（5-10 步）、更稳定（直线路径）。

# %% [markdown]
# ---
#
# ## 5. 本课小结
#
# | 概念 | 核心公式 | 一句话 |
# |------|---------|--------|
# | VAE 重参数化 | $z = \mu + \sigma \odot \epsilon$ | 让采样可导的 trick |
# | DDPM 加噪 | $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$ | 数据→噪声，闭式解 |
# | DDPM 训练 | $\mathcal{L} = \|\epsilon - \epsilon_\theta(x_t, t)\|^2$ | 只需预测噪声！ |
# | DDIM 加速 | 非马尔可夫跳步 | 1000 步 → 20 步 |
# | Flow Matching | $v_t = x_1 - x_0$ (OT 直线) | 5-10 步，更稳定 |
#
# ### 自我检测
#
# 1. VAE 的重参数化技巧解决了什么问题？如果不用它，ELBO 能用 SGD 优化吗？
# 2. DDPM 的前向过程不需要学习——为什么？$x_t$ 的分布可以直接写出来吗？
# 3. DDIM 为什么能"跳步"？它牺牲了什么（相比 DDPM）？
# 4. Flow Matching 的 OT 路径为什么比扩散路径"短"？这对实时推理意味着什么？
# 5. 如果你要在 50Hz 的机器人控制回路中部署 Diffusion Policy，你会选择 DDIM 还是 Flow Matching？为什么？
#
# > 下一课: [02_code_along.ipynb](./02_code_along.ipynb) — 从零实现 VAE + DDPM + 在 toy data 上可视化训练过程
