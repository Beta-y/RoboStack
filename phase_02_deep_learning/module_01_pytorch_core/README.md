# Module 2.1 — PyTorch 核心基础

## 概述

本模块是 PyTorch 深度学习框架的系统入门，覆盖从 Tensor 操作到完整训练流水线的核心技能。作为 Phase 2 的第一个模块，它为后续所有深度学习、强化学习和 VLA 大模型模块提供 PyTorch 技术底座。

## 学习目标

完成本模块后，你将能够：

1. 理解 Tensor 的存储布局 (stride/contiguous)、Broadcasting 语义和 Device 管理
2. 掌握 Autograd 计算图原理，理解 `backward()` / `zero_grad()` / `no_grad()` / `detach()` 的正确用法
3. 熟练使用 `nn.Module` 体系：`Parameter` vs `Buffer` vs 普通属性，以及 `state_dict` 的保存/加载
4. 理解 Adam/AdamW 的内部状态与学习率调度器的配合
5. 独立构建完整的 PyTorch 训练流水线（data → model → train → eval → checkpoint）

## 前置知识

- Python 3.10+ 基础
- NumPy 基本操作
- 本科水平的微积分（链式法则）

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
| **动手** | 看到 TODO | 先自己写代码，写不出来再看渐进提示（提示分 3 级，每展开一级 = 少一次挣扎机会） |
| **破坏** | 看到 🧪 标记 | 刻意"弄坏"代码——改参数、注释掉关键行——观察发生了什么 |

### 建议设置

在 JupyterLab 中：
1. 右击 notebook tab → **Split View** → 右侧打开一个空白 `scratch.ipynb`
2. 左边阅读 + 跟练，右边做实验区里的破坏性探索
3. 这样始终保持主 notebook 干净可回滚

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | Tensor、Autograd、nn.Module、Optimizer — 概念 + 微型 demo + 思考题 | 1.0 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 从零构建 MLP 训练 MNIST — 预测框 + TODO + 渐进提示 + 破坏实验 | 1.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | 实现梯度检查工具 + 5 个测试用例 + eps 精度分析 | 0.75 h |

---

## 主动学习清单

在每个 notebook 完成后，对照检查你的理解。**诚实回答——如果做不到，回去重做。**

### 01_theory 通关标准

- [ ] 能口头解释 `view()` 和 `reshape()` 的区别：什么时候 view 会失败？
- [ ] 能画出 autograd 的计算图：`y = x * sin(x²)` 包含哪些节点？
- [ ] 能说出三种导致梯度累积的 bug 场景及解决方案
- [ ] 能区分 `nn.Parameter`、`nn.Buffer` 和普通属性的保存/加载行为
- [ ] 能在白板上写出 Adam 和 AdamW 的 weight decay 公式差异

### 02_code_along 通关标准

- [ ] 不看答案，能完整手写 MLP 类（`__init__` + `forward`）
- [ ] 不看答案，能写出训练循环的 5 步（正确顺序）
- [ ] 亲手破坏过至少 3 件事：不归零梯度、巨大学习率、验证时开 train 模式——并能解释后果
- [ ] 对比过至少 2 种抗过拟合方法，记录了 train/test gap
- [ ] 能解释为什么 `CrossEntropyLoss` 期望的是未经过 softmax 的 logits

### 03_exercise 通关标准

- [ ] `gradient_check` 函数通过全部 5 个测试用例
- [ ] 能解释 eps 太小/太大分别导致什么误差（截断误差 vs 舍入误差）
- [ ] 能写出 O(1) 随机投影梯度检查的核心公式

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 + 运行 01_theory demo | 30 min | 18% |
| 跟练 02_code_along (写 TODO) | 35 min | 21% |
| 破坏实验 (🧪 区域) | 25 min | 15% |
| 独立练习 03_exercise | 45 min | 27% |
| 对照清单自检 + 回补盲区 | 15 min | 9% |
| **总计** | **~2.5 h** | — |

> 破坏实验的 25 分钟是 ROI 最高的时间——"弄坏然后修好"的记忆强度远超被动阅读。

---

## 参考实现

- `code/src/mlp.py` — MLP 分类器参考实现
- `code/tests/test_mlp.py` — 训练流水线测试

## 参考文献

- [PyTorch Documentation — Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html)
- [Adam: A Method for Stochastic Optimization (Kingma & Ba, 2014)](https://arxiv.org/abs/1412.6980)
- [Decoupled Weight Decay Regularization (Loshchilov & Hutter, 2019)](https://arxiv.org/abs/1711.05101)
