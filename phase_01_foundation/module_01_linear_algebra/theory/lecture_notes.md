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

**单位球面** $\{x : \|x\|_2 = 1\}$ 在 $A$ 的作用下变为**超椭球**，其主轴由 $U$ 的列给出，半轴长度为 $\sigma_i$。

### 1.4 低秩近似 (Eckart-Young 定理)

$$\arg\min_{\mathrm{rank}(\hat{A}) \leq k} \|A - \hat{A}\|_F = U_k \Sigma_k V_k^T$$

截断到前 $k$ 个奇异值给出 Frobenius 范数下的最优低秩近似。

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

$$\kappa(A) = \frac{|\lambda_{\max}|}{|\lambda_{\min}|} \quad (\text{对称矩阵}) = \frac{\sigma_{\max}}{\sigma_{\min}} \quad (\text{一般矩阵})$$

$\kappa$ 衡量线性系统 $Ax = b$ 对输入扰动的敏感度：

$$\frac{\|\delta x\|}{\|x\|} \leq \kappa(A) \cdot \frac{\|\delta b\|}{\|b\|}$$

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
