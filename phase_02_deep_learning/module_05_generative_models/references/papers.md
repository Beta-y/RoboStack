# Module 2.5 — 参考文献

## VAE

| 论文 | 说明 |
|------|------|
| Kingma & Welling — *Auto-Encoding Variational Bayes* (ICLR 2014) | VAE 原始论文：ELBO、重参数化技巧 |
| Rezende et al. — *Stochastic Backpropagation and Approximate Inference in Deep Generative Models* (ICML 2014) | 与此同时提出的同思路方法 |

## Diffusion Models

| 论文 | 说明 |
|------|------|
| Ho et al. — *Denoising Diffusion Probabilistic Models* (NeurIPS 2020) | DDPM 原始论文：马尔可夫扩散 + 简化训练目标 |
| Song et al. — *Denoising Diffusion Implicit Models* (ICLR 2021) | DDIM：非马尔可夫采样，10-50 步替代 1000 步 |
| Nichol & Dhariwal — *Improved Denoising Diffusion Probabilistic Models* (ICML 2021) | 改进的噪声调度（余弦调度）+ 学习方差 |
| Song et al. — *Score-Based Generative Modeling through Stochastic Differential Equations* (ICLR 2021) | Score-based SDE 统一视角：DDPM = VP-SDE 的离散化 |

## Flow Matching

| 论文 | 说明 |
|------|------|
| Lipman et al. — *Flow Matching for Generative Modeling* (ICLR 2023) | Flow Matching 原始论文：条件 OT 路径 |
| Liu et al. — *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow* (ICLR 2023) | Rectified Flow：通过 reflow 拉直概率路径 |
| Albergo & Vanden-Eijnden — *Building Normalizing Flows with Stochastic Interpolants* (ICLR 2023) | Stochastic Interpolant：Flow Matching 的数学统一框架 |
| Tong et al. — *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport* (TMLR 2024) | Mini-batch OT：更好的配对策略 |

## 机器人应用

| 论文 | 说明 |
|------|------|
| Chi et al. — *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (IJRR 2024) | ★ Diffusion Policy：扩散模型做模仿学习 |
| Janner et al. — *Planning with Diffusion for Flexible Behavior Synthesis* (ICML 2022) | Diffuser：用扩散模型做轨迹规划 |
| Black et al. — *π₀: A Vision-Language-Action Flow Model for General Robot Control* (2024) | ★ Flow Matching for VLA：下一代 VLA 的生成 backbone |
| Zhao et al. — *Diffusion Policy: Generalizable, Sample-Efficient Robot Learning* (2023) | 扩散策略的系统评估和最佳实践 |
