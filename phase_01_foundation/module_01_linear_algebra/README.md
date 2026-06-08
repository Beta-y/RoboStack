# Module 1.1 — 线性代数精要

## 概述

本模块是机器人工程师数学基础的第一站。我们不讲"抽象线性代数"——每一个概念都有一个直接的机器人应用锚点。从 SVD 分解到伪逆，从 QR 到 Cholesky，你会在本模块中理解**为什么这些工具是运动学、动力学和控制的数学语言**。

## 学习目标

完成本模块后，你将能够：

1. 理解 SVD 分解的几何意义，并能用 NumPy 实现简化版 SVD
2. 掌握 QR 分解和 Cholesky 分解的适用场景及计算特性
3. 理解特征值/特征向量的物理含义，能解释 Hessian 矩阵的正定性
4. 掌握 Moore-Penrose 伪逆的三种计算方式及其数值稳定性差异
5. 将上述工具应用于机器人场景：Jacobian 伪逆求解 IK、Hessian 分析、QP 快速求解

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
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | 矩阵分解几何直觉 + 数值实验 | 1.0 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 手写 SVD（幂迭代）+ 伪逆三种实现 | 1.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | Jacobian 伪逆求解 2-DOF IK + 奇异点分析 | 0.75 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能口头解释 SVD 的几何含义：$A = U\Sigma V^T$ 中 U、Σ、V 各做什么
- [ ] 能说出 QR、Cholesky、SVD 分别适用于什么矩阵（是否要求满秩、对称、正定）
- [ ] 亲手调过 SVD 奇异值的阈值，观察伪逆从稳定到发散的过程
- [ ] 能解释为什么 Cholesky 比 LU 快（计算量和存储量各约一半）

### 02_code_along 通关标准

- [ ] 不看答案，能写出幂迭代法求最大奇异值的伪代码
- [ ] 能区分三种伪逆计算方式（SVD 截断、满 SVD、直接公式）的数值行为差异
- [ ] 亲手破坏过至少 2 件事：用奇异矩阵求伪逆、用非正定矩阵做 Cholesky

### 03_exercise 通关标准

- [ ] 能推导 2-DOF 平面机械臂的 Jacobian 矩阵 $J(q)$
- [ ] 用 Jacobian 伪逆实现 IK 求解器，从不同初始位姿收敛到目标
- [ ] 能解释当机械臂接近奇异位型时，伪逆解发生了什么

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

- `code/src/svd_numpy.py` — NumPy 简化版 SVD 参考实现
- `code/tests/test_pseudoinverse.py` — 伪逆计算测试

## 参考文献

- [Trefethen & Bau — Numerical Linear Algebra (1997)](https://people.maths.ox.ac.uk/trefethen/text.html) — 第 4-5 章（SVD）、第 11 章（QR）
- [Golub & Van Loan — Matrix Computations (2013)](https://jhupbooks.press.jhu.edu/title/matrix-computations) — 第 2.5 节（SVD）、第 5.2 节（伪逆）
- [Buss — Introduction to Inverse Kinematics with Jacobian (2009)](https://www.math.ucsd.edu/~sbuss/ResearchWeb/ikmethods/iksurvey.pdf) — Jacobian 伪逆在 IK 中的应用
