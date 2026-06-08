# %% [markdown]
# # Module 2.5 — 跟练：从零实现 VAE + DDPM
#
# ## 学习目标
#
# 本 notebook 带你**亲手实现**两种生成模型并在 toy data 上可视化训练过程：
#
# 1. **VAE**: Encoder + Reparameterize + Decoder + ELBO loss
# 2. **DDPM**: 噪声调度 + 前向过程 + U-Net + 训练循环 + 采样可视化
# 3. **DDIM**: 加速采样对比 (10/20/50 steps)
#
# > ⚡ 看到 🔮 先预测，看到 TODO 先自己写

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import math
from pathlib import Path

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Toy data: mixture of 2 Gaussians
def make_toy_data(n=1000):
    x1 = torch.randn(n//2, 2) * 0.5 + torch.tensor([2.0, 0.0])
    x2 = torch.randn(n//2, 2) * 0.5 + torch.tensor([-2.0, 0.0])
    return torch.cat([x1, x2])

data = make_toy_data(2000)
plt.figure(figsize=(5, 5))
plt.scatter(data[:500, 0], data[:500, 1], s=3, alpha=0.5, c='steelblue')
plt.title('Toy Data: Mixture of 2 Gaussians', fontweight='bold')
plt.axis('equal'); plt.show()


# %% [markdown]
# ---
#
# ## Part 1: VAE — 从头实现

# %% [markdown]
# ### 🔮 预测 1
#
# 1. 如果 VAE 的 encoder 不输出 logvar，而是输出 sigma 直接，会发生什么问题？
# 2. KL 散度项 $D_{KL}(q\|p)$ 对训练有什么作用？如果把 KL 权重设为 0，模型会变成什么？

# %%
# TODO: 实现 VAE

class VAE(nn.Module):
    def __init__(self, input_dim=2, latent_dim=2, hidden_dim=128):
        super().__init__()
        # Encoder: x -> mu, logvar
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        
        # Decoder: z -> reconstructed x
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )
    
    def reparameterize(self, mu, logvar):
        """TODO: 实现重参数化技巧"""
        # std = exp(0.5 * logvar)
        # eps = randn_like(std)
        # return mu + std * eps
        pass
    
    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


def vae_loss(recon, x, mu, logvar):
    """TODO: VAE ELBO = recon_loss + kl_loss"""
    batch = x.size(0)
    # recon_loss = MSE(recon, x) (mean over batch)
    # kl_loss = -0.5 * sum(1 + logvar - mu^2 - exp(logvar)) / batch
    pass

# Quick test
vae = VAE(input_dim=2, latent_dim=2).to(device)
x_test = make_toy_data(8).to(device)
recon, mu, logvar = vae(x_test)
print(f"Input: {x_test.shape}, Recon: {recon.shape}, mu: {mu.shape}")

# %% [markdown]
# <details>
# <summary>🔒 提示 — VAE 关键代码</summary>
#
# ```python
# def reparameterize(self, mu, logvar):
#     std = torch.exp(0.5 * logvar)
#     eps = torch.randn_like(std)
#     return mu + std * eps
#
# def vae_loss(recon, x, mu, logvar):
#     batch = x.size(0)
#     recon_loss = F.mse_loss(recon, x, reduction='sum') / batch
#     kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch
#     return recon_loss + kl_loss
# ```
# </details>

# %%
# 训练 VAE 并可视化
vae = VAE(input_dim=2, latent_dim=2).to(device)
optimizer = torch.optim.Adam(vae.parameters(), lr=0.001)
train_data = make_toy_data(2000).to(device)

losses = []
for epoch in range(200):
    vae.train()
    recon, mu, logvar = vae(train_data)
    loss = vae_loss(recon, train_data, mu, logvar)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

# Visualize: original vs reconstructed
vae.eval()
with torch.no_grad():
    recon_all, _, _ = vae(train_data[:500])
    samples = vae.decoder(torch.randn(500, 2, device=device)).cpu()

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].scatter(train_data[:500, 0].cpu(), train_data[:500, 1].cpu(), s=3, alpha=0.5, c='steelblue')
axes[0].set_title('Original Data')
axes[1].scatter(recon_all[:, 0].cpu(), recon_all[:, 1].cpu(), s=3, alpha=0.5, c='darkorange')
axes[1].set_title('VAE Reconstruction')
axes[2].scatter(samples[:, 0], samples[:, 1], s=3, alpha=0.5, c='forestgreen')
axes[2].set_title('VAE Generated Samples')
for ax in axes: ax.set_aspect('equal')
plt.suptitle('VAE on Toy Data', fontweight='bold')
plt.show()

print("观察: 重建 vs 原始 vs 随机采样。VAE 学会了数据分布的大致形状。")

# %% [markdown]
# ---
#
# ## Part 2: DDPM — 扩散模型

# %% [markdown]
# ### 🔮 预测 2
#
# 1. 前向过程 $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$ 中，$t=0$ 时 $\bar{\alpha}_0 = ?$, $t=T$ 时 $\bar{\alpha}_T \approx ?$
# 2. 反向过程中，网络预测的是 $\epsilon$ (噪声) 而不是 $x_0$ (数据)。为什么这样更好？

# %%
# Step 1: 噪声调度
T = 200  # 减少步数用于快速实验
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1.0 - betas
alphas_bar = torch.cumprod(alphas, dim=0)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(betas.numpy(), label='β_t (noise per step)')
axes[0].set_xlabel('t'); axes[0].set_ylabel('β_t')
axes[0].set_title('Noise Schedule (Linear)'); axes[0].legend()
axes[1].plot(alphas_bar.numpy(), label='ᾱ_t')
axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.3)
axes[1].set_xlabel('t'); axes[1].set_ylabel('ᾱ_t')
axes[1].set_title('Cumulative Signal Retention'); axes[1].legend()
plt.tight_layout(); plt.show()

print(f"ᾱ_0 = {alphas_bar[0]:.4f} (almost pure data)")
print(f"ᾱ_T = {alphas_bar[-1]:.6f} (almost pure noise)")


# %%
# Step 2: 定义 U-Net（时间条件 MLP）

class TimeEmbedding(nn.Module):
    """正弦时间嵌入"""
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        # t: (batch,) -> (batch, dim)
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class DenoiserMLP(nn.Module):
    """TODO: 时间条件降噪网络"""
    def __init__(self, data_dim=2, hidden=128, time_dim=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            TimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim), nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )
        # TODO: 定义网络主体 (data_dim -> hidden -> hidden -> hidden -> data_dim)
        # TODO: 定义 FiLM layers (time -> scale + shift for each hidden layer)
        pass
    
    def forward(self, x, t):
        # t_emb = self.time_mlp(t)
        # h = first_linear(x)
        # h = h * (1 + scale(t_emb)) + shift(t_emb)
        # ... continue through layers
        # return predicted_noise
        pass

print("DenoiserMLP skeleton defined. Fill in the TODOs.")

# %% [markdown]
# <details>
# <summary>🔒 提示 — DenoiserMLP</summary>
#
# ```python
# self.net = nn.Sequential(
#     nn.Linear(data_dim, hidden), nn.GELU(),
#     nn.Linear(hidden, hidden), nn.GELU(),
#     nn.Linear(hidden, hidden), nn.GELU(),
#     nn.Linear(hidden, data_dim),
# )
# # FiLM layers inject time info after first activation
# self.scale1 = nn.Linear(time_dim, hidden)
# self.shift1 = nn.Linear(time_dim, hidden)
# self.scale2 = nn.Linear(time_dim, hidden)
# self.shift2 = nn.Linear(time_dim, hidden)
# ```
# </details>

# %%
# Step 3: DDPM 训练循环

denoiser = DenoiserMLP(data_dim=2).to(device)
optimizer = torch.optim.Adam(denoiser.parameters(), lr=0.001)
train_data = make_toy_data(2000).to(device)

def train_step(x0):
    """TODO: 单步 DDPM 训练"""
    batch = x0.size(0)
    # 1. 随机采样时间步 t
    t = torch.randint(0, T, (batch,), device=device)
    # 2. 采样噪声
    noise = torch.randn_like(x0)
    # 3. 加噪: x_t = sqrt(ᾱ_t)*x_0 + sqrt(1-ᾱ_t)*noise
    # alpha_bar_t = alphas_bar[t].view(-1, 1)
    # x_t = ...
    # 4. 预测噪声
    # pred_noise = denoiser(x_t, t)
    # 5. MSE loss
    # return F.mse_loss(pred_noise, noise)
    pass

# Training
losses_ddpm = []
for step in range(500):
    loss = train_step(train_data)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses_ddpm.append(loss.item())
    if (step + 1) % 100 == 0:
        print(f"Step {step+1:4d}/500 | Loss: {loss.item():.4f}")


# %%
# Step 4: 采样（反向过程）

@torch.no_grad()
def ddpm_sample(n_samples):
    """TODO: 从纯噪声迭代去噪生成样本"""
    denoiser.eval()
    x = torch.randn(n_samples, 2, device=device)
    
    for t in reversed(range(T)):
        t_batch = torch.full((n_samples,), t, device=device, dtype=torch.long)
        pred_noise = denoiser(x, t_batch)
        
        alpha_t = alphas[t]
        alpha_bar_t = alphas_bar[t]
        beta_t = betas[t]
        
        # x_{t-1} = 1/√α_t * (x_t - (β_t/√(1-ᾱ_t)) * ε_θ) + √β_t * z (if t>0)
        # TODO: implement one reverse step
        pass
    
    return x

# Generate and visualize
samples_ddpm = ddpm_sample(500).cpu()

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].scatter(train_data[:500, 0].cpu(), train_data[:500, 1].cpu(), s=3, alpha=0.5, c='steelblue')
axes[0].set_title('Training Data')
axes[1].scatter(samples_ddpm[:, 0], samples_ddpm[:, 1], s=3, alpha=0.5, c='crimson')
axes[1].set_title('DDPM Generated Samples')
for ax in axes: ax.set_aspect('equal')
plt.suptitle('DDPM on Toy Data', fontweight='bold')
plt.show()


# %% [markdown]
# ### 🧪 实验区
#
# | 实验 | 操作 | 观察 |
# |------|------|------|
# | VAE: KL=0 | 把 kl_loss 的系数设为 0 | latent space 还是 structured 吗？ |
# | DDPM: 步数减半 | `T=50` vs `T=200` | 采样质量差多少？ |
# | DDPM: 线性 vs 余弦调度 | 换 `cosine_beta_schedule` | loss 曲线和最终样本质量 |
# | VAE vs DDPM | 两个模型在同一个数据上对比 | 谁的样本更多样？谁的更"干净"？ |

# %% [markdown]
# ---
#
# ## Part 3: DDIM — 加速采样 (Bonus)

# %%
@torch.no_grad()
def ddim_sample(n_samples, steps=20, eta=0.0):
    """TODO: DDIM 加速采样
    
    DDIM 更新公式:
    x_{t-1} = √ᾱ_{t-1} * x̂_0 + √(1-ᾱ_{t-1}-σ²) * ε_θ + σ * ε
    其中 x̂_0 = (x_t - √(1-ᾱ_t)*ε_θ) / √ᾱ_t
    """
    denoiser.eval()
    # 均匀取 steps 个时间点
    times = torch.linspace(T-1, 0, steps, device=device).long()
    x = torch.randn(n_samples, 2, device=device)
    
    for i in range(steps - 1):
        t = times[i]
        t_next = times[i+1]
        # TODO: DDIM 更新
        pass
    
    return x

print("DDIM sampler — implement the update formula.")

# %% [markdown]
# ---
#
# ## 本课小结
#
# - [ ] 我亲手实现了 VAE（encoder + reparameterize + decoder + ELBO）
# - [ ] 我亲手实现了 DDPM（噪声调度 + 前向加噪 + 去噪训练 + 反向采样）
# - [ ] 我理解了重参数化技巧为什么让采样可导
# - [ ] 我能解释 DDPM 为什么只需预测噪声（而不是直接预测 x₀）
# - [ ] 我在 toy data 上可视化对比了 VAE 和 DDPM 的生成质量
#
# > 下一课: [03_exercise.ipynb](./03_exercise.ipynb) — 实现 Flow Matching + 轨迹条件生成
