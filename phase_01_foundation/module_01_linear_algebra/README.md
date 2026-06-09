# Module 1.1 — 线性代数精要

## 概述

本模块是机器人工程师数学基础的第一站。我们不讲"抽象线性代数"——每一个概念都有一个直接的机器人应用锚点。从 SVD 分解到伪逆，从 QR 到 Cholesky，你会在本模块中理解**为什么这些工具是运动学、动力学和控制的数学语言**。

### 问题 → 工具速查

在机器人工程中，你总会遇到需要解线性系统的问题。关键不是知道多少种分解，而是**遇到什么问题该选什么工具**：

| 你在做什么 | 矩阵特点 | 推荐工具 | 为什么选它 |
|-----------|---------|---------|-----------|
| **IK 求解** (Jacobian 求逆) | 矩形，可能秩亏 | **SVD + 伪逆** | 处理任意形状，奇异值直接反映可操作度，截断/阻尼自动处理奇异点 |
| **QP / WBC 在线求解** | 对称正定 (Hessian) | **Cholesky** | 比 LU 快 2×，省一半存储，1 kHz 控制循环中每微秒都很重要 |
| **传感器标定 / 超定拟合** | 高矩阵 (行 > 列) | **QR** | 比正规方程 $(A^TA)^{-1}A^Tb$ 数值更稳定，不需要显式求逆 |
| **可操作度 / 灵巧度分析** | 任意形状 | **SVD (奇异值)** | $\sigma_{\min}/\sigma_{\max}$ 直接度量远离奇异点的程度 |
| **优化收敛性 / Hessian 分析** | 对称方阵 | **特征值分解** | 特征值符号决定局部曲率：全正=最小值，有正有负=鞍点 |
| **一般线性系统 $Ax=b$** | 方阵，良态 | **LU** (或直接 solve) | 通用兜底方案，无特殊结构时的默认选择 |

> 💡 **学完本模块后，你会得到一个决策框架：看一眼矩阵，就知道用什么分解。**

## 学习目标

完成本模块后，你将能够：

1. 理解 SVD 分解的几何意义，并能用 NumPy 实现简化版 SVD
2. 掌握 QR 分解和 Cholesky 分解的适用场景及计算特性
3. 理解特征值/特征向量的物理含义，能解释 Hessian 矩阵的正定性
4. 掌握 Moore-Penrose 伪逆的三种计算方式及其数值稳定性差异
5. 将上述工具应用于机器人场景：Jacobian 伪逆求解 IK、Hessian 分析、QP 快速求解
6. **能根据矩阵结构，独立选择正确的分解工具**

## 前置知识

- 本科工科线性代数（矩阵乘法、行列式、秩、线性方程组）
- Python + NumPy 基本操作
- 无 C++ 基础要求（C++ Eigen 实操在 Module 1.3 专门处理）

---

## 如何使用本模块

```
🔮 预测 → ✍️ 动手 → 🧪 破坏
```

本模块的数学密度高于平均值。关键原则：**每个公式旁边都有一个 NumPy cell——不要只读，要调参数跑起来看。**

> 💡 **建议**：在 JupyterLab 右侧 Split View 打开 scratch notebook，遇到任何"如果改这个参数会怎样"的好奇心，立刻去试。

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | **问题驱动**：每个工具从机器人场景出发 → 数学 → 演示 | 1.0 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 手写 SVD（幂迭代）+ 伪逆三种实现 → **导入 code/src 参考实现** | 1.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | Jacobian 伪逆求解 2-DOF IK + 奇异点分析 + DLS 交互调参 | 0.75 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能口头解释 SVD 的几何含义：$A = U\Sigma V^T$ 中 U、Σ、V 各做什么
- [ ] 能说出 QR、Cholesky、SVD 分别适用于什么矩阵（是否要求满秩、对称、正定）
- [ ] 亲手调过 SVD 奇异值的阈值，观察伪逆从稳定到发散的过程
- [ ] 能解释为什么 Cholesky 比 LU 快（计算量和存储量各约一半）
- [ ] **★ 能看场景选工具：给你一个机器人问题，你能选出正确的分解**

### 02_code_along 通关标准

- [ ] 不看答案，能写出幂迭代法求最大奇异值的伪代码
- [ ] 能区分三种伪逆计算方式（SVD 截断、满 SVD、直接公式）的数值行为差异
- [ ] 亲手破坏过至少 2 件事：用奇异矩阵求伪逆、用非正定矩阵做 Cholesky
- [ ] **★ 能导入 code/src 中的参考实现，理解 notebook 代码如何提取为可复用模块**

### 03_exercise 通关标准

- [ ] 能推导 2-DOF 平面机械臂的 Jacobian 矩阵 $J(q)$
- [ ] 用 Jacobian 伪逆实现 IK 求解器，从不同初始位姿收敛到目标
- [ ] 能解释当机械臂接近奇异位型时，伪逆解发生了什么
- [ ] **★ 能调 DLS 阻尼系数，感受正则化对奇异点行为的影响**

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 + 运行 01_theory demo | 35 min | 23% |
| 跟练 02_code_along (写 SVD + 伪逆) | 35 min | 23% |
| 破坏实验 | 20 min | 13% |
| 独立练习 03_exercise (IK 求解器) | 45 min | 30% |
| 对照清单自检 | 15 min | 10% |
| **总计** | **~2.5 h** | — |

---

## 参考实现

| 文件 | 说明 |
|------|------|
| `code/src/svd_power.py` | 幂迭代法 + 紧缩法完整 SVD 参考实现 |
| `code/src/pseudoinverse.py` | 伪逆 4 种实现：满 SVD、截断 SVD、直接公式、DLS |
| `code/tests/test_pseudoinverse.py` | 伪逆实现的 Moore-Penrose 条件验证 |
| `code/tests/test_svd_power.py` | 幂迭代精度 + 紧缩法重建测试 |

> 💡 **如何使用参考代码**：先在 notebook 中自己手写，完成后导入 code/src 中的实现对比——这正是真实项目中"prototype in notebook → extract to module"的流程。

## 参考文献

- [Trefethen & Bau — Numerical Linear Algebra (1997)](https://people.maths.ox.ac.uk/trefethen/text.html) — 第 4-5 章（SVD）、第 11 章（QR）
- [Golub & Van Loan — Matrix Computations (2013)](https://jhupbooks.press.jhu.edu/title/matrix-computations) — 第 2.5 节（SVD）、第 5.2 节（伪逆）
- [Buss — Introduction to Inverse Kinematics with Jacobian (2009)](https://www.math.ucsd.edu/~sbuss/ResearchWeb/ikmethods/iksurvey.pdf) — Jacobian 伪逆在 IK 中的应用
