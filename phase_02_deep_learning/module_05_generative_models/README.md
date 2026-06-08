# Module 2.5 — 生成模型入门

## 概述

生成模型是 VLA (Phase 9) 中 action generation 的数学基础。从 Diffusion Policy (2023) 到 π₀ Flow Model (2024)，扩散模型和 Flow Matching 正在重新定义机器人如何"生成"动作。

本模块覆盖 VAE → DDPM → DDIM → Flow Matching 的完整技术演进，并在 toy data 和合成轨迹数据上动手实现每个模型。

## 学习目标

完成本模块后，你将能够：

1. 理解 VAE 的重参数化技巧，解释为什么它让采样可导
2. 写出 DDPM 的前向加噪公式（闭式解），理解为何只需预测噪声
3. 实现 DDIM 加速采样，对比不同步数的质量-速度权衡
4. 理解 OT 路径为什么比扩散路径"短"，Flow Matching 为何能用更少步数
5. 实现条件生成：给定上下文→生成未来轨迹（Diffusion Policy 的前身）

## 前置知识

- PyTorch nn.Module (Module 2.1)
- 基础概率论（高斯分布、条件概率、贝叶斯定理）
- 基础的 ODE/SDE 直觉（对 Flow Matching 有帮助，但不需要严格证明）

---

## 如何使用本模块

> ⚠️ **不要在 notebook 中一路 Shift+Enter 到底。** 那样你什么也学不到。

### 三步学习法

```
🔮 预测 → ✍️ 动手 → 🧪 破坏
```

| 阶段 | 触发信号 | 你要做什么 |
|------|---------|-----------|
| **预测** | 看到 🔮 标记 | 写下你的判断再运行验证 |
| **动手** | 看到 TODO | 先自己写，写不出来再看渐进提示 |
| **破坏** | 看到 🧪 标记 | 刻意"弄坏"——把 KL 权重设为 0、用 5 步 DDIM、去掉重参数化 |

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | 重参数化演示、前向扩散可视化、扩散 vs 流路径对比、机器人应用综述 | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 从零实现 VAE + DDPM on toy data + 训练可视化 | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | 实现 Flow Matching + DDIM 加速对比 + 条件轨迹生成 | 1.5 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能推导 VAE 的 ELBO（不要求完整数学，但知道两项各代表什么）
- [ ] 能写出 DDPM 的 $x_t = \\sqrt{\\bar{\\alpha}_t}x_0 + \\sqrt{1-\\bar{\\alpha}_t}\\epsilon$ 并解释每项
- [ ] 能画出 DDIM 和 DDPM 采样步数-质量曲线的大致形状
- [ ] 能对比 Diffusion 的 SDE 路径 vs Flow Matching 的 OT 直线路径
- [ ] 能列出 Diffusion Policy 和 Flow-based VLA 的代表论文

### 02_code_along 通关标准

- [ ] 不看答案，能写 `VAE.reparameterize()` 和 `vae_loss()`
- [ ] 不看答案，能写 DDPM 的 `train_step()`（加噪 + 预测噪声 + MSE）
- [ ] 亲手完成了 DDPM 的迭代采样循环（从噪声到数据）
- [ ] 亲手训练 VAE 和 DDPM 在 toy data 上，可视化对比了生成质量
- [ ] 玩过至少一项破坏实验：KL=0 / T=20 / 线性换余弦调度

### 03_exercise 通关标准

- [ ] Flow Matching 的 `training_loss` 和 `sample` 都正确实现并收敛
- [ ] DDIM 在 5/10/20/50 steps 的对比表完成，能解释 20 步是 sweet spot
- [ ] 条件轨迹生成正确运行：同一条件 → 多条不同的未来采样
- [ ] 能解释条件 Flow Matching 和 Diffusion Policy 的对应关系

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 + 运行 01_theory demo | 45 min | 15% |
| 跟练 02_code_along (实现 VAE + DDPM) | 75 min | 25% |
| 破坏实验 (🧪 区域) | 20 min | 7% |
| 独立练习 03_exercise | 90 min | 30% |
| 训练等待时间 (toy data 很快) | 15 min | 5% |
| 对照清单自检 + 回补盲区 | 30 min | 10% |
| **总计** | **~5.0 h** | — |

---

## 参考实现

- `code/src/vae.py` — VAE (encoder + reparameterize + decoder) + ELBO loss
- `code/src/ddpm.py` — DDPM (cosine/linear schedule + SimpleUNet + forward/reverse + training)
- `code/src/ddim.py` — DDIMSampler (subsampled timesteps + deterministic/stochastic sampling)
- `code/src/flow_matching.py` — FlowMatching (OT path + vector field + Euler integration)
- `code/tests/test_generative.py` — 14 tests: VAE shapes/diff/rep, DDPM schedule/sample/loss, DDIM determinism, Flow Matching

## 参考文献

- [references/papers.md](references/papers.md) — VAE/DDPM/DDIM/Flow Matching/机器人应用论文
