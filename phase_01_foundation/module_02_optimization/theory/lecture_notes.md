# Module 1.2 — 优化理论入门：理论讲义

> 本文提供优化方法的严格数学推导。教学 notebook 侧重于"看到它跑起来"，本文提供"为什么它是对的"。

---

## 1. 凸优化基础

### 1.1 凸集与凸函数

**定义 (凸集)**：集合 $C$ 是凸的，若对任意 $x, y \in C$ 和 $\\theta \\in [0, 1]$，有 $\\theta x + (1-\\theta)y \\in C$。

**定义 (凸函数)**：函数 $f: \\mathbb{R}^n \\to \\mathbb{R}$ 是凸的，若其定义域是凸集且对任意 $x, y$ 和 $\\theta \\in [0, 1]$：

$$f(\\theta x + (1-\\theta)y) \\leq \\theta f(x) + (1-\\theta) f(y)$$

**二阶条件**：若 $f$ 二次可微，$f$ 凸当且仅当 $\\nabla^2 f(x) \\succeq 0$（Hessian 处处半正定）。

### 1.2 凸优化的关键性质

- **局部最小值 = 全局最小值**：凸函数没有"假"的局部最小值
- **最优性条件简化**：$\\nabla f(x^*) = 0$ 是全局最优的**充要条件**（无需检查二阶）
- 这解释了为什么 WBC/MPC 选择 QP 形式：**凸 QP 的求解器不会"卡在"局部极小值**

---

## 2. 无约束优化方法

### 2.1 梯度下降

迭代：$x_{k+1} = x_k - \\alpha_k \\nabla f(x_k)$

收敛速率：线性。在最坏情况下，需要 $O(\\log(1/\\epsilon))$ 次迭代达到 $\\epsilon$ 精度的最优值（对强凸函数）。

**局限性**：梯度方向不是指向最小值的最短路径，尤其在 Hessian 条件数大时（Rosenbrock 的窄谷）。

### 2.2 Newton 法

在当前点 $x_k$ 对 $f$ 做二次 Taylor 近似：

$$f(x_k + p) \\approx f(x_k) + \\nabla f(x_k)^T p + \\frac{1}{2} p^T \\nabla^2 f(x_k) p$$

精确求解这个二次近似的最小值：

$$p_k = -[\\nabla^2 f(x_k)]^{-1} \\nabla f(x_k)$$

**收敛速率**：二次（近解时）。每次迭代的有效数字位数翻倍。代价是 $O(n^3)$ 的 Hessian 求逆。

### 2.3 Gauss-Newton

当 $f(x) = \\frac{1}{2}\\|r(x)\\|^2 = \\frac{1}{2}\\sum r_i(x)^2$：

梯度：
$$\\nabla f = J^T r, \\quad J_{ij} = \\frac{\\partial r_i}{\\partial x_j}$$

Hessian：
$$\\nabla^2 f = J^T J + \\sum_i r_i \\nabla^2 r_i$$

GN 丢弃第二项（当残差小时成立或当 $r$ 近似线性时第二项接近 0）：

$$\\nabla^2 f \\approx J^T J$$

更新：$\\Delta x_{GN} = -(J^T J)^{-1} J^T r$

**与 Newton 的对比**：GN 是"免费的"二阶方法——只需要一阶导数 $J$，不需要 Hessian。

### 2.4 Levenberg-Marquardt

$$(J^T J + \\lambda I) \\Delta x = -J^T r$$

**$\\lambda$ 的角色**：
- $\\lambda \\to 0$：退化为 GN（快速但不稳定）
- $\\lambda \\to \\infty$：退化为梯度下降（$\\Delta x \\approx -\\frac{1}{\\lambda} J^T r = -\\frac{1}{\\lambda} \\nabla f$）

**自适应策略**：若新点的 loss 下降，减小 $\\lambda$（更信任二次模型）；若上升，增大 $\\lambda$（更保守）。

---

## 3. BFGS 拟 Newton 法

BFGS 维护一个 Hessian **逆**的近似 $B_k \\approx [\\nabla^2 f(x_k)]^{-1}$，通过秩-2 更新迭代改进：

$$B_{k+1} = (I - \\rho_k s_k y_k^T) B_k (I - \\rho_k y_k s_k^T) + \\rho_k s_k s_k^T$$

其中：
- $s_k = x_{k+1} - x_k$
- $y_k = \\nabla f(x_{k+1}) - \\nabla f(x_k)$
- $\\rho_k = 1 / (y_k^T s_k)$

**关键性质**：若 $B_k$ 正定且 $y_k^T s_k > 0$，则 $B_{k+1}$ 也正定。$y_k^T s_k > 0$ 在 Wolfe 线搜索条件下自动满足。

搜索方向：$p_k = -B_k \\nabla f(x_k)$

---

## 4. KKT 条件

### 4.1 问题形式

$$\\min_x f(x) \\quad \\text{s.t.} \\quad g_i(x) \\leq 0, \\; h_j(x) = 0$$

### 4.2 Lagrangian

$$\\mathcal{L}(x, \\mu, \\lambda) = f(x) + \\sum_i \\mu_i g_i(x) + \\sum_j \\lambda_j h_j(x)$$

### 4.3 KKT 条件 (一阶必要条件)

1. **Stationarity**: $\\nabla_x \\mathcal{L} = \\nabla f(x^*) + \\sum \\mu_i \\nabla g_i(x^*) + \\sum \\lambda_j \\nabla h_j(x^*) = 0$
2. **Primal feasibility**: $g_i(x^*) \\leq 0$, $h_j(x^*) = 0$
3. **Dual feasibility**: $\\mu_i \\geq 0$（不等式乘子非负）
4. **Complementary slackness**: $\\mu_i g_i(x^*) = 0$

互补松弛条件的含义：**若 $g_i(x^*) < 0$（约束不紧），则 $\\mu_i = 0$（该约束不影响最优性）。** 只有"起作用"的约束才有非零乘子。

当 $f$ 凸且约束为线性（即 QP），KKT 条件是全局最优的**充要条件**。

---

## 5. 二次规划 (QP)

### 5.1 标准形式

$$\\min_x \\frac{1}{2} x^T H x + c^T x \\quad \\text{s.t.} \\quad l \\leq Ax \\leq u$$

- $H \\succeq 0$：凸 QP（有多项式时间算法）
- $H$ 不定：非凸 QP（NP-hard）

### 5.2 WBC 中的 QP

WBC 将多个任务（质心跟踪、脚底位姿、关节限位、力矩限值）转化为 QP：

$$\\min_{\\ddot{q}, \\tau, f} \\sum_i w_i \\|J_i \\ddot{q} + \\dot{J}_i \\dot{q} - \\ddot{x}_i^{des}\\|^2$$

约束于运动方程 $M\\ddot{q} + h = S^T\\tau + J_c^T f$、接触约束、关节限位等。

决策变量数量：~30（加速度 + 力矩 + 外力），约束数量：~60+，求解频率：1 kHz。

### 5.3 OSQP 算法

OSQP 使用 **ADMM（交替方向乘子法）** 求解 QP。核心思想是将 QP 分解为两个更简单的子问题交替求解，收敛到原问题的 KKT 点。详细算法见 [Stellato et al. (2020)](https://arxiv.org/abs/1711.08013)。
