# Module 1.1 — 线性代数精要：理论讲义

> 本文是模块的理论参考手册，提供完整推导和定理陈述。教学 notebook 中的交互式内容与本文互补——notebook 侧重于几何直觉和代码验证，本文提供严格的数学基础。

---

## 1. 奇异值分解 (SVD)

### 1.1 定理陈述

**定理 (SVD)**：任意 $A \in \mathbb{R}^{m \times n}$ 可分解为

$$A = U \Sigma V^T$$

其中：
- $U \in \mathbb{R}^{m \times m}$ 是正交矩阵，列是 $A$ 的**左奇异向量**
- $\Sigma \in \mathbb{R}^{m \times n}$ 是对角矩阵，对角线元素 $\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_r > 0$ 是**奇异值**，$r = \mathrm{rank}(A)$
- $V \in \mathbb{R}^{n \times n}$ 是正交矩阵，列是 $A$ 的**右奇异向量**

### 1.2 与特征值分解的关系

- $A^T A$ 的特征值 = $\sigma_i^2$，特征向量 = $V$ 的列
- $A A^T$ 的特征值 = $\sigma_i^2$，特征向量 = $U$ 的列

### 1.3 几何解释

SVD 将线性变换 $A: \mathbb{R}^n \to \mathbb{R}^m$ 分解为三步：

1. $V^T$：在输入空间旋转（将输入映射到主轴方向）
2. $\Sigma$：沿主轴方向缩放（每个方向缩放 $\sigma_i$）
3. $U$：在输出空间旋转（将缩放后的向量旋转到最终方向）

**单位球面** $\{x : \|x\|_2 = 1\}$ 在 $A$ 的作用下变为**超椭球**，其主轴由 $U$ 的列给出，半轴长度为 $\sigma_i$。流程为（左乘顺序）： $V^T$ 旋转 -> 单位球面 -> $\Sigma$ 沿坐标轴伸缩 -> 椭球 -> $U$ 旋转 -> 椭球。

### 1.4 低秩近似 (Eckart-Young 定理)

#### 问题

给定一个大矩阵 $A \in \mathbb{R}^{m \times n}$（比如 $1000 \times 1000$），你希望用一个**秩不超过 $k$** 的矩阵 $\hat{A}$ 来逼近它，同时最小化逼近误差。朴素做法需要枚举所有秩-$k$ 矩阵——这不可能。

**SVD 给出了闭式解。**

#### 定理 (Eckart-Young, 1936)

$$\arg\min_{\mathrm{rank}(\hat{A}) \leq k} \|A - \hat{A}\|_F = U_k \Sigma_k V_k^T$$

其中 $U_k$ 取 $U$ 的前 $k$ 列，$\Sigma_k = \mathrm{diag}(\sigma_1, \ldots, \sigma_k)$，$V_k^T$ 取 $V^T$ 的前 $k$ 行。

换句话说：**只保留最大的 $k$ 个奇异值及其对应的奇异向量，扔掉其余全部，得到的就是 Frobenius 范数下的最优低秩近似。** 这个结论也适用于谱范数（$\|\cdot\|_2$）。

#### 为什么这很重要

低秩近似不是数学游戏——它解决了工程中反复出现的三个问题：

**1. 数据压缩**

$A$ 的完整存储需要 $m \times n$ 个数。秩-$k$ 近似只需要 $k(m + n + 1)$ 个数（$U_k, \Sigma_k, V_k$）：

$$\text{压缩比} = \frac{mn}{k(m + n + 1)}$$

当 $k \ll \min(m, n)$ 时压缩比非常可观。例如 $1000 \times 1000$ 矩阵，$k=10$，压缩比 $\approx 50\times$。

**2. 去噪**

在测量数据中，信号通常集中在最大的几个奇异值，噪声均匀分布在所有奇异值上。截断小奇异值等价于**丢弃噪声主导的维度**：

$$A_{\text{clean}} \approx U_k \Sigma_k V_k^T = \sum_{i=1}^{k} \sigma_i u_i v_i^T$$

被丢弃的 $\sum_{i=k+1}^{r} \sigma_i u_i v_i^T$ 通常是噪声分量。这就是 PCA（主成分分析）的数学本质——PCA 就是数据矩阵的低秩近似。

**3. 伪逆的截断正则化**

这与 §5.2 的截断 SVD 伪逆直接相关——截断式伪逆 $A_k^+ = V_k \Sigma_k^{-1} U_k^T$ 等价于先做低秩近似 $A_k$，再对 $A_k$ 求伪逆。丢弃小奇异值不是在"丢掉信息"，而是在"丢掉不可靠的信息"（那些受噪声和浮点误差主导的维度）。

#### 机器人应用

| 场景 | 数据矩阵 | 低秩近似的含义 |
|------|---------|--------------|
| **运动捕捉数据压缩** | 每行是一个时间帧，每列是一个关节角度 | 前 $k$ 个奇异向量 = 运动基元/协同模式（Synergies）；$k=3\sim 5$ 通常就能解释 ~95% 的抓取动作 |
| **接触力/力矩协方差** | 6×6 力螺旋协方差矩阵 | 低秩近似揭示主要的力/力矩耦合方向 |
| **大规模 Jacobian 压缩** | 人形机器人 $J \in \mathbb{R}^{6 \times 30+}$ | 可操作度椭球的前 $k$ 个主轴方向 |
| **图像/点云特征压缩** | 深度图、点云数据的矩阵化表示 | 用少量奇异向量表示场景结构（与 Eigenfaces 同理） |

#### 与截断 SVD 伪逆的关系

低秩近似回答了"这个矩阵的精华是什么"，而截断伪逆在此基础上回答了"给定这个精华，如何求逆"：

```
完整 SVD 伪逆:  A^+ = V Σ^+ U^T      (所有奇异值, 包括噪声)
截断 SVD 伪逆:  A_k^+ = V_k Σ_k^+ U_k^T  (只用前k个, 丢弃不可靠维度)
```

截断伪逆就是在做低秩近似后再求逆——你只信任前 $k$ 个最可靠的方向。

### 1.5 SVD 的计算方法

SVD 的定理很简洁，但**数值计算 SVD 是数值线性代数中最复杂的问题之一**。不存在"直接公式"——所有方法都是迭代的。本节梳理三种主要方法：幂迭代法（简单但慢）、Golub-Kahan 双对角化（LAPACK 标准）、Jacobi 法（高精度小众）。

#### 方法一：幂迭代法 + 紧缩法

这是 §6 详述的从零实现方法。核心思想：

1. **幂迭代**求最大奇异值：$v_{k+1} = \mathrm{normalize}(A^T A v_k)$，收敛到 $\sigma_1$ 对应的右奇异向量
2. **紧缩**提取下一个：$A' = A - \sigma_1 u_1 v_1^T$，在残差上重复幂迭代
3. 依次得到 $\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_k$

**优点**：概念简单，15 行 NumPy 即可实现，教学价值极高
**缺点**：$O(kmn)$ 每奇异值，且 $\sigma_i/\sigma_{i+1} \approx 1$ 时收敛极慢；数值误差会在紧缩中累积
**适用场景**：理解 SVD 算法本质；只需最大的 1-2 个奇异值时

> 📎 详细推导、收敛性分析、收敛速率 $\propto |\lambda_2/\lambda_1|$ 见 **§6 幂迭代法**。

#### 方法二：Golub-Kahan 双对角化（LAPACK 的 gesdd / gesvd）

这是 NumPy 的 `np.linalg.svd` 实际使用的方法（调用 LAPACK 的 `gesdd` 或 `gesvd`）。分两步：

**第一步：双对角化**

用 Householder 反射将 $A$ 化为上双对角形式 $B$：

$$A = U_1 B V_1^T, \quad B = \begin{bmatrix}
d_1 & e_1 & & \\
& d_2 & e_2 & \\
& & \ddots & e_{n-1} \\
& & & d_n
\end{bmatrix}$$

其中 $U_1, V_1$ 是正交矩阵（Householder 反射的累积），$B$ 只有对角线和上对角线非零。这一步是**直接（非迭代）的**，$O(mn^2)$。

**第二步：双对角 SVD**

对 $B$ 做 SVD：$B = U_2 \Sigma V_2^T$。由于 $B$ 是稀疏的双对角矩阵，这一步可以使用针对性的迭代算法：

- **隐式 QR 迭代**（Golub-Kahan, 1965）：对 $B^T B$ 做隐式对称 QR，每次迭代 $O(n)$
- **分治法**（Gu & Eisenstat, 1995）：将 $B$ 递归分块，每层解一个低秩扰动问题。这是 `gesdd` 使用的方法，速度最快但占用内存较多
- **dqds 迭代**（Fernando & Parlett, 1994）：高精度版本，`gesvd` 使用，比 `gesdd` 慢 ~2× 但内存更省且极端情况下更准确

最终 $A = (U_1 U_2) \Sigma (V_1 V_2)^T = U \Sigma V^T$。

**优点**：生产级速度和精度；对于 $m \gg n$ 的矩阵远优于幂迭代
**缺点**：实现极其复杂（LAPACK 的 `dgesdd` 约 2000 行 Fortran）
**适用场景**：一切实际应用——这条是你 99% 时间在用的

**gesdd vs gesvd 的选择**：

| | gesdd (分治法) | gesvd (QR/dqds) |
|---|---|---|
| 速度 | 快 | 比 gesdd 慢 ~2× |
| 内存 | 较高 ($O(mn)$) | 较低 ($O(m+n)$) |
| 奇异向量精度 | 极好 | 极好 |
| 极小奇异值精度 | 可能丢失 | 更可靠 |
| NumPy 调用 | `np.linalg.svd(A)` 默认 | 需设置 LAPACK driver |

#### 方法三：Jacobi 法

对 $A$ 反复施加双边 Jacobi 旋转 $J_{\ell}^T (\cdots J_2^T (J_1^T A K_1) K_2 \cdots) K_{\ell}$，每次消去一对非对角线元素。当收敛时，$A$ 被对角化。

**优点**：可以计算极小的奇异值到极高的相对精度（比其他任何方法都好）
**缺点**：慢（每次旋转扫 $O(n^3)$），通常用于小矩阵的最终精化
**适用场景**：需要极高精度的小矩阵（如协方差矩阵的正定性验证）

#### 方法对比与选择

| 方法 | 复杂度 | 你的代码量 | 何时用 |
|------|--------|----------|--------|
| 幂迭代 + 紧缩 | $O(kmn)$ | ~15 行 | 学习原理；只需 1-2 个奇异值 |
| Golub-Kahan (LAPACK) | $O(mn^2)$ | `np.linalg.svd(A)` | **一切实际应用** |
| Jacobi | $O(n^3)$ | 几百行 | 极端精度要求 |

> 📎 **02_code_along notebook 的 Step 1-2** 实现了幂迭代 + 紧缩法；Step 4 将其与 NumPy/LAPACK 做了性能对比。

---

## 2. QR 分解

### 2.1 定理陈述

**定理 (QR)**：任意 $A \in \mathbb{R}^{m \times n}$（$m \geq n$）可分解为

$$A = QR$$

其中 $Q \in \mathbb{R}^{m \times n}$ 具有正交列（$Q^T Q = I_n$），$R \in \mathbb{R}^{n \times n}$ 是上三角矩阵。

### 2.2 计算方法

**Gram-Schmidt**（经典）：对 $A$ 的列 $a_1, \ldots, a_n$ 递归正交化：

$$q_k = a_k - \sum_{j=1}^{k-1} (q_j^T a_k) q_j, \quad q_k := q_k / \|q_k\|$$

数值不稳定性修正：使用**改良 Gram-Schmidt**（逐列减去投影）或 **Householder 反射**。

**Householder 反射**（LAPACK 使用的方法）：
$$H = I - 2\frac{vv^T}{v^T v}$$

选择 $v$ 使得 $H a_1 = \pm\|a_1\| e_1$。依次消除每列的下三角部分。

### 2.3 最小二乘应用

超定方程 $Ax = b$ 的最小二乘解：

$$x_{LS} = \arg\min_x \|Ax - b\|_2 = R^{-1} Q^T b$$

因为 $Q^T Q = I$ 使正规方程 $A^T A x = A^T b$ 简化为 $R x = Q^T b$。

---

## 3. Cholesky 分解

### 3.1 定理陈述

**定理 (Cholesky)**：若 $A \in \mathbb{R}^{n \times n}$ 对称正定，则存在唯一的下三角矩阵 $L$（对角线元素 > 0）使得

$$A = L L^T$$

### 3.2 算法

逐列构造 $L$：

$$L_{jj} = \sqrt{A_{jj} - \sum_{k=1}^{j-1} L_{jk}^2}$$

$$L_{ij} = \frac{1}{L_{jj}} \left(A_{ij} - \sum_{k=1}^{j-1} L_{ik} L_{jk}\right), \quad i > j$$

### 3.3 计算复杂度

| 分解 | 浮点运算量 | 存储量 |
|------|-----------|--------|
| LU | $\frac{2}{3}n^3$ | $n^2$ |
| Cholesky | $\frac{1}{3}n^3$ | $\frac{1}{2}n^2$ |
| QR (Householder) | $\frac{4}{3}n^3$ | $n^2$ |

Cholesky 比 LU 快一倍，代价是只适用于对称正定矩阵。

### 3.4 机器人应用

QP（二次规划）的标准形式：

$$\min_x \frac{1}{2} x^T H x + c^T x \quad \text{s.t.} \quad Ax \leq b$$

若 Hessian $H$ 对称正定，用 Cholesky 分解 $H = LL^T$ 可在 $O(n^3/3)$ 内求解内点法的每一步牛顿系统，比 LU 节省约一半时间。在 1 kHz WBC 控制循环中，每次迭代节省的微秒累积可观。

---

## 4. 特征值分解

### 4.1 定义

对于方阵 $A \in \mathbb{R}^{n \times n}$，若存在标量 $\lambda$ 和非零向量 $v$ 使得

$$A v = \lambda v$$

则 $\lambda$ 是特征值，$v$ 是对应的特征向量。

### 4.2 二次型与正定性

二次型 $f(x) = x^T A x$ 的曲率由 $A$ 的特征值决定：

| 条件 | 几何形状 | 优化含义 |
|------|---------|---------|
| 所有 $\lambda_i > 0$ | 椭圆（凸函数） | 唯一全局最小值 |
| 所有 $\lambda_i < 0$ | 倒椭圆（凹函数） | 唯一全局最大值 |
| 有正有负 | 双曲面（鞍点） | 无全局极值 |
| 存在 $\lambda_i = 0$ | 柱面（平方向） | 有无穷多最优解 |

### 4.3 条件数

**条件数 (Condition Number)** 是数值线性代数中最重要的概念之一。它量化了一个矩阵（或线性系统）对输入扰动的敏感度——换句话说，它告诉你"你的问题有多脆弱"。

#### 4.3.1 定义

对于**一般矩阵** $A \in \mathbb{R}^{m \times n}$，条件数由 SVD 的奇异值定义：

$$\kappa(A) = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)}$$

对于**对称矩阵**，条件数可用特征值表示：

$$\kappa(A) = \frac{|\lambda_{\max}|}{|\lambda_{\min}|}$$

**性质**：
- $\kappa(A) \geq 1$（当所有奇异值相等时取等号，即 $A$ 是正交矩阵的标量倍）
- $\kappa(A) = \infty$ 当 $A$ 奇异（$\sigma_{\min} = 0$）
- $\kappa(\alpha A) = \kappa(A)$（缩放不变性）
- $\kappa(Q) = 1$ 对任意正交矩阵 $Q$

常用的条件数范数：$\kappa_2$（谱范数，使用 $\sigma_{\max}/\sigma_{\min}$）和 $\kappa_F$（Frobenius 范数）。一般提到"条件数"，默认指 $\kappa_2$。

#### 4.3.2 几何直觉

从 SVD 的几何视角（见 §1.3），$A$ 将单位球面映射为一个超椭球：
- $\sigma_{\max}$ 是椭球最长半轴的长度
- $\sigma_{\min}$ 是椭球最短半轴的长度
- $\kappa(A) = \sigma_{\max}/\sigma_{\min}$ 即椭球的**长宽比（纵横比）**

**直觉**：
- $\kappa \approx 1$ → 单位球被均匀拉伸/压缩 → 椭球接近球体 → 矩阵行为"各向同性"
- $\kappa \gg 1$ → 单位球被极度拉伸为"薄煎饼"或"细针" → 矩阵在某些方向上极度不敏感
- $\kappa = \infty$ → 单位球被压扁为低维对象（如圆盘） → 矩阵奇异

#### 4.3.3 扰动分析

条件数的核心作用：**量化误差放大**。考虑线性系统 $Ax = b$：

**右端扰动**（$b$ 有误差 $\delta b$）：
$$\frac{\|\delta x\|}{\|x\|} \leq \kappa(A) \cdot \frac{\|\delta b\|}{\|b\|}$$

**矩阵扰动**（$A$ 有误差 $\delta A$）：
$$\frac{\|\delta x\|}{\|x\|} \leq \kappa(A) \cdot \frac{\|\delta A\|}{\|A\|}$$

**推导思路**（右端扰动）：从 $A(x + \delta x) = b + \delta b$ 和 $Ax = b$ 得 $A\delta x = \delta b$，因此 $\delta x = A^{-1}\delta b$。取范数：
$$\|\delta x\| \leq \|A^{-1}\| \cdot \|\delta b\|$$
由 $b = Ax$ 知 $\|b\| \leq \|A\| \cdot \|x\|$，即 $1/\|x\| \leq \|A\|/\|b\|$。两式相乘：
$$\frac{\|\delta x\|}{\|x\|} \leq \|A\| \cdot \|A^{-1}\| \cdot \frac{\|\delta b\|}{\|b\|} = \kappa(A) \cdot \frac{\|\delta b\|}{\|b\|}$$

**核心含义**：输入的相对误差被条件数放大，成为输出的相对误差。如果 $\kappa(A) = 10^6$，那么 $b$ 中 6 位有效数字的精度到 $x$ 中就完全丢失。

#### 4.3.4 条件数的含义：从良态到病态

| $\kappa(A)$ | 类别 | 含义 |
|------------|------|------|
| $1$ | 完美良态 | 正交矩阵、纯旋转/反射。误差不放大。 |
| $1 \sim 10^3$ | 良态 | 大多数工程矩阵。数值计算可靠。 |
| $10^3 \sim 10^6$ | 中等病态 | 需谨慎。SVD/QR 等稳定算法仍可用，正规方程法开始失效。 |
| $10^6 \sim 10^{12}$ | 病态 | 双精度下有效数字几乎全丢失。需要正则化或高精度算术。 |
| $> 10^{12}$ | 严重病态 | 实际不可解。必须重新参数化问题或使用截断/正则化。 |

#### 4.3.5 条件数的传播：正规方程的危险

正规方程 $A^T A x = A^T b$ 看似便捷，但有一个被忽视的陷阱：

$$\kappa(A^T A) = \kappa(A)^2$$

这意味着如果 $A$ 的条件数是 $10^5$（传感器数据常见的级别），$A^T A$ 的条件数就是 $10^{10}$——在双精度下，解的精度从 ~11 位有效数字骤降到 ~1 位。**这就是为什么 QR 分解（避免构造 $A^T A$）比正规方程法更受推荐。**

#### 4.3.6 在机器人学中的意义

**IK 求解**：
- 机械臂 Jacobian $J(q)$ 在接近奇异位型时 $\kappa(J) \gg 1$（$\sigma_{\min} \to 0$）
- 末端位置的小误差 $\|\delta p_{ee}\|$ 被放大为巨大的关节速度 $\|\delta q\|$
- 这就是为什么接近奇异点时关节"狂转"——不是代码问题，是条件数过大

**可操作度**：
- Yoshikawa 可操作度 $w = \sqrt{\det(J J^T)} = \sigma_1 \sigma_2 \cdots \sigma_m$
- 条件数给出**各向同性指数** $\sigma_{\min}/\sigma_{\max} = 1/\kappa$：越接近 1，机械臂在所有方向上越"均匀"
- 运动学优化中常最大化 $\sigma_{\min}/\sigma_{\max}$ 来避免奇异点

**QP 数值稳定性**：
- WBC QP 的 Hessian $H$ 条件数决定了内点法牛顿步的精度
- 病态 $H$ 时需用 Cholesky + 正则化（$\hat{H} = H + \mu I$，等价于降低 $\kappa$）

**传感器标定**：
- 100 个测量值拟合 6 参数 → $A \in \mathbb{R}^{100\times 6}$
- 正规方程 $A^T A$ 条件数 = $\kappa(A)^2$ → 优先使用 QR

#### 4.3.7 条件数与矩阵分解的选择

条件数影响你选择何种分解策略：

| $\kappa$ | 解 $Ax=b$ 策略 | 伪逆策略 |
|---------|---------------|---------|
| $\kappa < 10^3$ | LU / Cholesky / QR 均可 | 满 SVD 或直接公式 |
| $10^3 < \kappa < 10^6$ | 使用 QR（超定）或 SVD | 满 SVD 仍可用，但注意精度 |
| $10^6 < \kappa < 10^{12}$ | 考虑截断 SVD / 正则化 | 截断 SVD 或 DLS（带阻尼） |
| $\kappa > 10^{12}$ | 必须正则化或降维 | 必须截断/DLS，或重新参数化问题 |

---

## 5. Moore-Penrose 伪逆

### 5.1 定义

$A \in \mathbb{R}^{m \times n}$ 的伪逆 $A^+ \in \mathbb{R}^{n \times m}$ 由以下四个条件唯一定义：

1. $A A^+ A = A$
2. $A^+ A A^+ = A^+$
3. $(A A^+)^T = A A^+$
4. $(A^+ A)^T = A^+ A$

### 5.2 SVD 构造

若 $A = U \Sigma V^T$，则 $A^+ = V \Sigma^+ U^T$，其中 $\Sigma^+$ 是将每个非零奇异值 $\sigma_i$ 替换为 $1/\sigma_i$ 后转置。

**截断 SVD**：只对 $\sigma_i > \tau$（$\tau$ 为阈值）的奇异值取倒数，较小的奇异值直接置 0。这等价于在低维子空间中的伪逆，丢弃了噪声主导的维度。

### 5.3 阻尼最小二乘 (DLS)

在机器人 IK 中，纯伪逆在奇异点附近产生巨大的关节速度。DLS 引入阻尼 $\lambda$：

$$J_{DLS}^+ = J^T (J J^T + \lambda^2 I)^{-1}$$

与截断 SVD 的等效关系：DLS 平滑地衰减小奇异值的贡献，而非硬截断。

### 5.4 线性方程组的解

考虑 $Ax = b$：

- 若 $A$ 可逆：$x = A^{-1} b$（唯一解）
- 若 $A$ 列满秩但行数 > 列数：$x = A^+ b = (A^T A)^{-1} A^T b$（最小二乘解）
- 若 $A$ 行满秩但列数 > 行数：$x = A^+ b = A^T (A A^T)^{-1} b$（最小范数解）
- 一般情况：$x = A^+ b$（最小范数最小二乘解）

第三种情况正是机器人 IK 的典型场景——关节数多于任务空间维数（冗余机械臂），伪逆给出满足任务约束的**最小关节速度**解。

---

## 6. 幂迭代法

### 6.1 算法

求 $A$ 的最大奇异值/向量：

1. 随机初始化 $v_0 \in \mathbb{R}^n$，归一化
2. 迭代：$v_{k+1} = A^T A v_k / \|A^T A v_k\|$
3. 收敛时：$\sigma_1 = \|A v\|$，$u_1 = A v / \sigma_1$，$v_1 = v$

### 6.2 收敛性

将 $v_0$ 在 $A^T A$ 的特征向量 $v_1, \ldots, v_n$ 下展开：

$$v_0 = \sum_{i=1}^n c_i v_i \implies (A^T A)^k v_0 = \sum_{i=1}^n c_i \lambda_i^k v_i = \lambda_1^k \sum_{i=1}^n c_i \left(\frac{\lambda_i}{\lambda_1}\right)^k v_i$$

当 $k \to \infty$，$(\lambda_i/\lambda_1)^k \to 0$（$i > 1$），$v$ 收敛到 $v_1$。

收敛速率 $\propto |\lambda_2/\lambda_1|$。

### 6.3 紧缩法 (Deflation)

提取 $(u_1, \sigma_1, v_1)$ 后，从 $A$ 减去秩-1 分量：

$$A' = A - \sigma_1 u_1 v_1^T$$

对 $A'$ 再次执行幂迭代，获得第二组奇异向量，以此类推。

---

## 参考文献

- Trefethen, L. N., & Bau, D. (1997). *Numerical Linear Algebra*. SIAM. Chapters 4-5 (SVD), 6-11 (QR, Eigenvalues).
- Golub, G. H., & Van Loan, C. F. (2013). *Matrix Computations* (4th ed.). Johns Hopkins University Press. Chapters 2.5, 5.2-5.5.
- Siciliano, B., et al. (2009). *Robotics: Modelling, Planning and Control*. Springer. Chapter 3 (Differential Kinematics).
- Buss, S. R. (2009). *Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares methods*. UCSD Technical Report.
