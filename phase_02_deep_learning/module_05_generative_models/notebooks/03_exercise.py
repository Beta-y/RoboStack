# %% [markdown]
# # Module 2.5 — 独立练习：Flow Matching + 轨迹条件生成
#
# ## 问题陈述
#
# 你现在理解了 VAE 和 DDPM/DDIM。本练习让你实现最新的**Flow Matching**范式，并应用到机器人轨迹生成场景。
#
# ### Part A: 实现 Flow Matching (40 分)
#
# 从零实现 Flow Matching with OT path。使用你在 02_code_along 中的 DenoiserMLP 作为向量场预测网络。
#
# ### Part B: DDIM 加速对比 (30 分)
#
# 完整实现 DDIM sampler，对比 step=5/10/20/50 的采样质量和速度。
#
# ### Part C: 轨迹条件生成 (30 分)
#
# 扩展 Flow Matching 支持条件生成：给定前 10 帧关节角度，生成后 20 帧的预测轨迹。
#
# > 预计: 1.5 h

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import math
import time

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")


# %% [markdown]
# ---
#
# ## Part A: Flow Matching with OT Path (40 分)
#
# ### 要求
#
# 1. 实现 OT 路径: `x_t = (1-t)*x0 + t*x1`
# 2. 目标向量场: `v_target = x1 - x0` (直线切线)
# 3. 训练网络 `v_theta(x_t, t)` 预测向量场
# 4. 通过 Euler 积分采样: `x_{t+dt} = x_t + v_theta(x_t, t) * dt`
# 5. 对比不同积分步数 (5/10/20/50) 的采样质量
#
# ### 提示
#
# 复用 02_code_along 中的 `DenoiserMLP`——对于 Flow Matching，网络预测的是向量场而不是噪声，但架构完全一样。

# %%
# TODO: Flow Matching 实现

class FlowMatching:
    def __init__(self, model, sigma=0.0, device=device):
        self.model = model
        self.sigma = sigma
        self.device = device
    
    def training_loss(self, x1):
        """TODO: Flow Matching loss"""
        batch = x1.size(0)
        # 1. t ~ U[0,1]
        # 2. x0 ~ N(0,I)
        # 3. x_t = (1-t)*x0 + t*x1 + sigma*noise
        # 4. v_target = x1 - x0
        # 5. v_pred = model(x_t, t)
        # 6. return MSE(v_pred, v_target)
        pass
    
    @torch.no_grad()
    def sample(self, n_samples, data_dim, n_steps=20):
        """TODO: Euler integration of dx/dt = v_theta(t,x)"""
        self.model.eval()
        x = torch.randn(n_samples, data_dim, device=self.device)
        dt = 1.0 / n_steps
        # for step in range(n_steps):
        #     t = step * dt
        #     v = model(x, t)
        #     x = x + v * dt
        return x

print("FlowMatching class skeleton defined.")


# %% [markdown]
# ---
#
# ## Part B: DDIM 采样完整对比 (30 分)
#
# ### 要求
#
# 1. 完整实现 DDIM sampler（支持 `eta` 参数：0=确定性, 1=DDPM）
# 2. 对 `steps=[5, 10, 20, 50, 100]` 分别测量采样时间和样本质量
# 3. 绘制 steps vs sample quality 的对比图
# 4. 解释为什么 20 steps DDIM 已经基本收敛

# %%
# TODO: DDIM 完整实现 + 多步数对比

@torch.no_grad()
def ddim_sample_full(model, T, betas, n_samples, data_dim, steps, eta=0.0):
    """
    完整 DDIM sampler
    
    Args:
        model: 训练好的降噪网络
        T: 原始 DDPM 步数
        betas: 噪声调度
        steps: DDIM 采样步数
        eta: 0=deterministic, 1=DDPM-like stochastic
    """
    alphas = 1.0 - betas
    alphas_bar = torch.cumprod(alphas, dim=0)
    
    # Subsample timesteps
    times = torch.linspace(T-1, 0, steps, device=model.device).long()
    x = torch.randn(n_samples, data_dim, device=model.device)
    
    for i in range(steps - 1):
        t = times[i]
        t_next = times[i+1]
        # TODO: DDIM update formula
        pass
    
    return x

# Benchmark
print("DDIM steps vs quality benchmark:")
for steps in [5, 10, 20, 50]:
    t0 = time.time()
    # samples = ddim_sample_full(..., steps=steps)
    elapsed = time.time() - t0
    print(f"  steps={steps:3d}: {elapsed*1000:.1f} ms (add quality metric)")

print("\n结论: 20 步是 quality/speed 的 sweet spot。")


# %% [markdown]
# ---
#
# ## Part C: 轨迹条件生成 (30 分)
#
# ### 场景
#
# 一个 6-DOF 机械臂在移动。已知前 10 帧 (0.1s 历史) 关节角度，你需要生成后 20 帧的预测轨迹。
#
# ### 要求
#
# 1. 生成合成轨迹数据（多频率正弦 + 噪声，类似 Module 2.2 Part 3）
# 2. 扩展 Flow Matching 支持条件: `v_theta(x_t, t, condition)`
# 3. 训练条件 Flow Matching 模型
# 4. 可视化: 给定条件 → 生成多条可能的未来轨迹
#
# ### 提示
#
# 条件可以简单地拼接在输入 x_t 后面，或者在时间嵌入中加入条件信息。

# %%
# TODO: 条件轨迹生成

def generate_trajectory_data(n_samples=500, total_len=30, cond_len=10, n_joints=6):
    """生成合成轨迹。返回 (condition, target_future)"""
    # 生成完整轨迹: (n_samples, total_len, n_joints)
    t = torch.linspace(0, 2*math.pi, total_len).unsqueeze(1)
    amps = 0.5 + 0.5 * torch.rand(n_samples, 1, n_joints)
    freqs = 1.0 + 2.0 * torch.rand(n_samples, 1, n_joints)
    phases = 2 * math.pi * torch.rand(n_samples, 1, n_joints)
    
    traj = amps * torch.sin(freqs * t + phases) + 0.05 * torch.randn(n_samples, total_len, n_joints)
    
    condition = traj[:, :cond_len, :].reshape(n_samples, -1)  # (batch, cond_len*n_joints)
    target = traj[:, cond_len:, :].reshape(n_samples, -1)     # (batch, (total_len-cond_len)*n_joints)
    
    return condition, target, traj

cond, target, full_traj = generate_trajectory_data(200)
print(f"Condition shape: {cond.shape}  ← (batch, {10*6})")
print(f"Target shape: {target.shape}  ← (batch, {20*6})")
print(f"\n任务: 给定 cond，用 Flow Matching 生成 target 的分布。")

# TODO: ConditionalFlowMatching
class ConditionalFlowMatching:
    def __init__(self, model, device=device):
        self.model = model
        self.device = device
    
    def training_loss(self, x1, condition):
        """训练损失 — 模型需要同时看到 x_t, t, condition"""
        batch = x1.size(0)
        t = torch.rand(batch, 1, device=self.device)
        x0 = torch.randn_like(x1)
        x_t = (1 - t) * x0 + t * x1
        v_target = x1 - x0
        # TODO: model input = concat(x_t, condition) or similar
        # v_pred = self.model(x_t, t, condition)
        # return MSE(v_pred, v_target)
        pass
    
    @torch.no_grad()
    def sample(self, condition, n_steps=20):
        """给定条件，采样多个可能的未来轨迹"""
        batch = condition.size(0)
        data_dim = 120  # 20*6
        x = torch.randn(batch, data_dim, device=self.device)
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t = step * dt
            # v = self.model(x, t, condition)
            # x = x + v * dt
            pass
        return x

print("ConditionalFlowMatching skeleton defined.")
print("\nBonus: visualize multiple sampled trajectories for the same condition.")
print("This shows the model's uncertainty about the future.")

# %% [markdown]
# ---
#
# ## 评分标准
#
# | 部分 | 分值 | 通过条件 |
# |------|------|---------|
# | A — Flow Matching 实现 | 15 | OT 路径 + 向量场目标正确 |
# | A — Flow Matching 训练 | 15 | Loss 下降, 采样生成合理数据 |
# | A — Euler 积分对比 | 10 | n_steps=5/10/20/50 质量对比图 |
# | B — DDIM 完整实现 | 15 | 支持 eta 参数, 确定性/随机采样均可 |
# | B — Steps 对比 | 15 | 5 个 steps 级别的速度+质量表 |
# | C — 条件生成 | 15 | 条件正确拼接, 训练收敛 |
# | C — 可视化 | 15 | 同一条件下多条采样轨迹的可视化 |
# | **总计** | **100** | |
#
# > 完成本练习后，你应该能回答："Diffusion Policy (C. Chi et al.) 的核心原理是什么？Flow Matching 为什么可能是下一代 VLA 的生成 backbone？"
