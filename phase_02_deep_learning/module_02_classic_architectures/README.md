# Module 2.2 — 经典网络架构

## 概述

本模块系统讲解机器人感知与序列建模的三大核心架构——CNN/ResNet、Transformer、LSTM——并手写实现每一个。作为 Phase 2 深度学习基础的关键模块，它衔接 PyTorch 基础 (2.1) 与训练工程化 (2.3)，为后续 RL (Phase 8) 和 VLA (Phase 9) 提供架构选型能力。

## 学习目标

完成本模块后，你将能够：

1. 理解卷积操作的感受野计算、残差连接的梯度高速路原理、复合缩放策略
2. 掌握 LSTM 的门控机制（f/i/o gates）及其在轨迹预测中的应用
3. 从 Q/K/V 出发理解 Self-Attention，手写 Multi-Head Attention 和 Transformer Encoder
4. 理解 ViT 的 Patch Embedding + CLS Token 设计，及其与 CNN 的归纳偏置差异
5. 针对机器人任务（视觉感知、关节轨迹预测、多模态融合）做出合理的架构选型

## 前置知识

- PyTorch `nn.Module` 体系 (Module 2.1)
- 基础线性代数（矩阵乘法、softmax）
- 基础的机器人关节空间概念（仅 Part 3 LSTM 轨迹预测需要）

---

## 如何使用本模块

> ⚠️ **不要在 notebook 中一路 Shift+Enter 到底。** 那样你什么也学不到。

### 三步学习法

```
🔮 预测 → ✍️ 动手 → 🧪 破坏
```

| 阶段 | 触发信号 | 你要做什么 |
|------|---------|-----------|
| **预测** | 看到 🔮 标记 | 停下，在注释中写下你的判断，再运行验证 |
| **动手** | 看到 TODO | 先自己写代码，写不出来再看渐进提示（提示分 3 级） |
| **破坏** | 看到 🧪 标记 | 刻意"弄坏"代码——去掉残差连接、调换 QK 维度——观察发生了什么 |

### 建议设置

在 JupyterLab 中：
1. 右击 notebook tab → **Split View** → 右侧打开一个空白 `scratch.ipynb`
2. 左边阅读 + 跟练，右边做破坏性探索
3. 这样始终保持主 notebook 干净可回滚

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | CNN 核可视化、残差梯度对比、Self-Attention 从零推导、ViT Patch 演示 | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 实现 BasicBlock → ResNet-18、ScaledDotAttention → TransformerEncoderLayer、LSTM 轨迹预测器 | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | 从零实现 Transformer Encoder + ViT-Lite → CIFAR-10 训练 → 架构对比分析 | 1.5 h |

---

## 主动学习清单

在每个 notebook 完成后，对照检查你的理解。**诚实回答——如果做不到，回去重做。**

### 01_theory 通关标准

- [ ] 能口算 10 层 3×3 conv (stride=1) 的感受野大小
- [ ] 能画出 ResNet 残差连接的反向传播路径，解释为什么梯度不会消失
- [ ] 能写出 Self-Attention 的 4 步计算（scores → scale → softmax → weighted sum）
- [ ] 能解释 $1/\sqrt{d_k}$ 缩放因子：为什么是 $\sqrt{d_k}$ 而不是 $d_k$ 或 1？
- [ ] 能对比 CNN 和 ViT 的归纳偏置差异，说出各适合什么数据规模

### 02_code_along 通关标准

- [ ] 不看答案，能完整手写 `BasicBlock`（含 stride≠1 时的 shortcut 适配）
- [ ] 不看答案，能写出 `MultiHeadAttention` 的 split→attend→combine 三步
- [ ] 亲手破坏过至少 3 件事：去掉 skip connection、注释掉 scale 因子、把 ReLU 换 Sigmoid
- [ ] 训练 ResNet-18 在 CIFAR-10 (5K 样本) 上达到 >60% test accuracy
- [ ] 训练 LSTM 在正弦轨迹上 MSE < 0.01

### 03_exercise 通关标准

- [ ] Transformer Encoder 通过全部 3 个单元测试
- [ ] ViT-Lite 在 CIFAR-10 (5K 样本) 上达到 >50% test accuracy
- [ ] 完成 ResNet vs ViT vs LSTM 的三维对比表（参数/速度/精度）
- [ ] 为 3 个机器人场景写出有理由的架构选择

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 + 运行 01_theory demo | 45 min | 15% |
| 跟练 02_code_along (写 TODO) | 60 min | 20% |
| 破坏实验 (🧪 区域) | 30 min | 10% |
| 独立练习 03_exercise | 90 min | 30% |
| 训练 ResNet + ViT (等待时间可并行) | 45 min | 15% |
| 对照清单自检 + 回补盲区 | 30 min | 10% |
| **总计** | **~5.0 h** | — |

> 训练时间可以利用：在 ResNet 训练时，切换到 03_exercise 开始实现 Transformer Encoder。

---

## 参考实现

- `code/src/resnet.py` — BasicBlock + Bottleneck + ResNet (ResNet-18/34/50)
- `code/src/transformer.py` — ScaledDotAttention + MultiHeadAttention + TransformerEncoder
- `code/src/lstm_seq.py` — LSTMPredictor + LSTMAutoregressive for joint angle trajectory
- `code/tests/test_resnet.py` — 8 tests: shape, downsample, gradient flow, param count, trainable
- `code/tests/test_transformer.py` — 10 tests: attention weights, mask, MHA params, encoder gradients
- `code/tests/test_lstm_seq.py` — 6 tests: shape, bidirectional, trainable, autoregressive

## 参考文献

- [references/papers.md](references/papers.md) — 核心架构论文 + 机器人应用论文 + 工程资源
