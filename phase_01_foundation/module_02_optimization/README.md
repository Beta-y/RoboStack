# Module 1.2 — 优化理论入门

## 概述

控制即优化。从 PID 参数整定到 WBC 的 QP 约束求解，从 MPC 的在线优化到 RL 的策略梯度——优化理论是机器人工程师的"第二数学语言"。本模块聚焦于**有直接机器人应用的优化方法**，不讲泛函分析的抽象理论。

## 学习目标

完成本模块后，你将能够：

1. 判断一个优化问题是凸还是非凸，理解凸性对求解保证的意义
2. 手写梯度下降、Gauss-Newton、Levenberg-Marquardt 三种非线性优化器
3. 理解 KKT 条件的几何含义，能写出简单 QP 的 KKT 系统
4. 用 OSQP 求解约束 QP 问题，理解其与 WBC/MPC 的关系
5. 理解 BFGS 是如何用秩-2 更新逼近 Hessian 的

## 前置知识

- Module 1.1 线性代数（SVD、Cholesky、特征值、伪逆）
- 多元微积分（梯度、Jacobian、Hessian）
- Python + NumPy

---

## 如何使用本模块

```
🔮 预测 → ✍️ 动手 → 🧪 破坏
```

优化算法在 notebook 里是"活的"——调一下步长、改一下初始点，收敛行为完全改变。**用右侧 Split View 的 scratch notebook 去做这件事。**

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | 凸性判断、KKT 条件、梯度下降 vs Newton、QP 几何直觉 | 1.0 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 手写 GN → LM → BFGS；用 OSQP 求解 QP | 1.25 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | 约束 QP 求解简化 WBC 力分配问题 | 0.75 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能判断 Rosenbrock 函数是凸还是非凸，说出依据
- [ ] 能画出 QP 的可行域和等值线，标出 KKT 条件对应的几何点
- [ ] 亲手对比过梯度下降、Newton、GN 在 Rosenbrock 上的收敛路径
- [ ] 能解释为什么 GN 对残差函数是"免费"的二阶方法

### 02_code_along 通关标准

- [ ] 不看答案，能写出 GN 的更新公式 $\\Delta x = -(J^T J)^{-1} J^T r$
- [ ] 能说出 LM 中阻尼参数 $\\lambda$ 的作用：$\\lambda \\to 0$ 和 $\\lambda \\to \\infty$ 分别退化成什么
- [ ] 能用 OSQP 求解一个带不等式约束的 QP
- [ ] 亲手破坏过：用奇异 $J^T J$ 跑 GN（不崩才怪）、调过 LM 的 $\\lambda$ 衰减策略

### 03_exercise 通关标准

- [ ] 能将 WBC 力分配问题形式化为 QP：决策变量、目标函数、约束
- [ ] 用 OSQP 求解并解释 active set（哪些约束是紧的）
- [ ] 对比解析解和 QP 数值解的差异

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 + 运行 01_theory | 35 min | 22% |
| 跟练 02_code_along | 45 min | 28% |
| 破坏实验 | 20 min | 12% |
| 独立练习 03_exercise | 40 min | 25% |
| 对照清单自检 | 15 min | 9% |
| **总计** | **~2.5 h** | — |

---

## 参考实现

- `code/src/optimizers.py` — GN / LM / BFGS 参考实现
- `code/tests/test_optimizers.py` — 优化器收敛性测试

## 参考文献

- [Nocedal & Wright — Numerical Optimization (2nd ed., 2006)](https://link.springer.com/book/10.1007/978-0-387-40065-5) — Ch. 2-4 (无约束优化), Ch. 10 (BFGS), Ch. 12 (约束优化)
- [Boyd & Vandenberghe — Convex Optimization (2004)](https://web.stanford.edu/~boyd/cvxbook/) — Ch. 5 (KKT), Ch. 4 (QP)
- [Stellato et al. — OSQP: An Operator Splitting Solver for Quadratic Programs (2020)](https://arxiv.org/abs/1711.08013)
