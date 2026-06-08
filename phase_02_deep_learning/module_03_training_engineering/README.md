# Module 2.3 — 训练工程化

## 概述

本模块将训练从"能跑"提升到"生产级"。覆盖 DataLoader 优化、混合精度训练 (AMP)、分布式训练 (DDP)、学习率调度、实验管理 (WandB) 和训练诊断。完成本模块后，你将拥有一个可复用的 `Trainer` 类，可直接用于 Phase 8 (RL) 和 Phase 9 (VLA) 的模型训练。

## 学习目标

完成本模块后，你将能够：

1. 配置高效的 DataLoader pipeline（num_workers, pin_memory, prefetch_factor）
2. 集成混合精度训练 (AMP)，理解 GradScaler 的 loss scaling 原理
3. 理解 DDP 的 Ring-AllReduce 通信模式及启动方式 (torchrun)
4. 使用 WandB 进行实验跟踪和超参数 sweep
5. 实现 Gradient Accumulation 突破 GPU 显存限制
6. 使用 LR Finder 自动找到最优初始学习率
7. 实现 Early Stopping 防止过拟合并节省算力
8. 系统性诊断训练问题（loss NaN、不收敛、过拟合）

## 前置知识

- PyTorch `nn.Module` 体系 (Module 2.1)
- CNN/ResNet 架构 (Module 2.2)
- 基础训练循环写法
- CUDA 基本概念（显存、核函数）

---

## 如何使用本模块

> ⚠️ **不要在 notebook 中一路 Shift+Enter 到底。** 那样你什么也学不到。

### 三步学习法

```
🔮 预测 → ✍️ 动手 → 🧪 破坏
```

| 阶段 | 触发信号 | 你要做什么 |
|------|---------|-----------|
| **预测** | 看到 🔮 标记 | 停下，在注释中写下你的判断再运行验证 |
| **动手** | 看到 TODO | 先自己写代码，写不出来再看渐进提示 |
| **破坏** | 看到 🧪 标记 | 故意弄坏——关掉 AMP、设超大 LR、颠倒 scaler 步骤 |

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | DataLoader benchmark、FP16 精度演示、LR schedule 对比、梯度范数监控 | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 从零搭建 Trainer 类 (config → AMP → checkpoint → LR finder → early stopping) | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | Debug 5 个训练 Bug、实现 Gradient Accumulation、LR Range Test + Early Stopping | 1.5 h |

---

## 主动学习清单

在每个 notebook 完成后，对照检查你的理解。

### 01_theory 通关标准

- [ ] 能解释为什么 `num_workers=0` 会让 GPU 利用率低于 50%
- [ ] 能用一张图画出 GradScaler 的 scale → backward → unscale → step 流程
- [ ] 能说出 DDP 和 DataParallel 的三个核心区别
- [ ] 能画出 Cosine + Warmup 的 LR 曲线并解释 warmup 的必要性
- [ ] 能列出训练不收敛时的 5 步诊断流程

### 02_code_along 通关标准

- [ ] 不看答案，能写出 `TrainingConfig` dataclass 的完整字段定义
- [ ] 不看答案，能写出 `train_epoch`（含 AMP: autocast + scaler.scale + scaler.step + scaler.update）
- [ ] 不看答案，能写出 `save_checkpoint`（含 model + optimizer + scaler + scheduler 全部 state_dict）
- [ ] 亲手运行过 LR Finder 并为 CIFAR-10 找到了初始 LR
- [ ] 亲手破坏过至少一项：注释掉 `scaler.update()` 或调换 `update/step` 顺序

### 03_exercise 通关标准

- [ ] 找出并修复了全部 5 个 Bug（标注原因）
- [ ] `train_epoch_with_ga` 正确处理了 loss/accum_steps 和尾部余数
- [ ] LR Range Test 成功运行并输出了合理的建议 LR
- [ ] Early Stopping 在 val_acc 停滞 5 epoch 后成功提前终止

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 + 运行 01_theory demo | 45 min | 15% |
| 跟练 02_code_along (写 Trainer) | 75 min | 25% |
| 破坏实验 (🧪 区域) | 20 min | 7% |
| 独立练习 03_exercise | 90 min | 30% |
| 训练 ResNet (等待时可做其他) | 40 min | 13% |
| 对照清单自检 + 回补盲区 | 30 min | 10% |
| **总计** | **~5.0 h** | — |

---

## 参考实现

- `code/src/config.py` — TrainingConfig dataclass（30+ 字段，分组清晰）
- `code/src/trainer.py` — 完整 Trainer 类（AMP + checkpoint + WandB + early stopping）
- `code/src/lr_finder.py` — LRFinder（指数增长 LR + EMA 平滑 + reset）
- `code/tests/test_trainer.py` — 9 tests: Config, LRFinder, Trainer epoch/checkpoint/fit

## 参考文献

- [references/papers.md](references/papers.md) — 混合精度、分布式训练、LR 优化、实验管理、机器人训练管线
