# %% [markdown]
# # Module 1.1 — 线性代数精要：问题驱动的交互式理论
#
# ## 学习方式
#
# 本 notebook 不讲"抽象数学"。每个矩阵分解都从一个**真实的机器人工程问题**出发：
# 你遇到了一个具体困难 → 需要什么数学工具 → 为什么是这个工具而不是别的。
#
# | 你的问题 | 矩阵特点 | 答案工具 |
# |---------|---------|---------|
# | IK 求解 — Jacobian 可能奇异 | 矩形, 可能秩亏 | **SVD + 伪逆** |
# | WBC QP 在线求解 — Hessian 加速 | 对称正定 | **Cholesky** |
# | 传感器标定 — 超定方程拟合 | 高矩阵 (行>列) | **QR** |
# | 优化诊断 — 局部最小值还是鞍点？ | 对称方阵 | **特征值** |
#
# > 预计有效课时：1.0 小时。学完后你会建立：遇到问题 → 看矩阵结构 → 选工具 的直觉。

# %%
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(42)

print("NumPy ready.")

# %% [markdown]
# ---
#
# ## 1. SVD + 伪逆 — IK 求解的数学核心
#
# ### 🔧 问题锚点
#
# 你正在写一个 2-DOF 平面机械臂的 **IK 求解器**（逆运动学）。末端要移动到目标位置，你需要解：
#
# $$\dot{q} = J(q)^{-1} \, v_{ee}$$
#
# 但问题来了：
# - Jacobian $J$ 通常是**矩形的**（冗余机械臂：关节数 > 任务空间维数）
# - 即使 $J$ 是方的，机械臂伸直时它也会**降秩**（行列式 = 0）
# - 你需要的不是精确逆，而是**"每次都能算出来且结果合理"**的广义逆
#
# **这就是 SVD 和伪逆的战场。** 它们是所有基于 Jacobian 的 IK 方法的数学根基。
#
# ---
#
# ### 数学：SVD — 矩阵的"解剖学"
#
# $$
# A = U \Sigma V^T
# $$
#
# - $U$ ($m \times m$)：左奇异向量 — 输出空间的**旋转**
# - $\Sigma$ ($m \times n$)：奇异值对角矩阵 — 每个维度的**缩放因子**
# - $V^T$ ($n \times n$)：右奇异向量 — 输入空间的**旋转**
#
# **几何直觉**：任何一个线性变换 $A$，本质上都是在做一个**基变换→缩放→基变换**。
#
# **对 IK 的意义**：$\sigma_i$ 告诉你沿第 $i$ 个方向移动末端需要多大的关节速度。$\sigma_i \approx 0$ 意味着沿该方向几乎没法动——机械臂在那条方向上"卡住了"。

# %% [markdown]
# ### 🔮 预测 1
#
# 下面会对一个 2×2 矩阵做 SVD 并可视化。在运行前，回答：
# 1. 奇异值的大小代表什么几何意义？
# 2. 如果一个奇异值为 0，矩阵的秩是多少？
# 3. **条件数** $\kappa = \sigma_{\max}/\sigma_{\min}$ 在机器人 IK 中为什么重要？

# %%
# SVD 可视化 — 观察一个 2×2 矩阵如何变换单位圆
A = np.array([[3.0, 1.0],
              [1.0, 2.0]])
U, S, Vt = np.linalg.svd(A)

print(f"A =\n{A}")
print(f"U =\n{U}")
print(f"Singular values: {S}")
print(f"V^T =\n{Vt}")
print(f"\nCondition number kappa = {S[0]/S[-1]:.2f}")
print(f"Rank = {np.linalg.matrix_rank(A)}")

# 验证：A = U @ diag(S) @ Vt
reconstructed = U @ np.diag(S) @ Vt
print(f"\nReconstruction error: {np.max(np.abs(A - reconstructed)):.2e}")

# %%
# 可视化：SVD 三步 — V^T (旋转) → Σ (缩放) → U (旋转)
theta = np.linspace(0, 2*np.pi, 200)
circle = np.stack([np.cos(theta), np.sin(theta)])  # (2, 200)

step1 = Vt @ circle                      # V^T: 旋转，仍是单位圆
step2 = np.diag(S) @ step1               # Σ: 沿 e₁,e₂ 缩放 → 轴对齐椭圆
step3 = U @ step2                        # U: 再旋转 → 最终 = A @ circle

fig, ax = plt.subplots(1, 1, figsize=(8, 8))
ax.plot(circle[0], circle[1], 'gray', linestyle='--', linewidth=1, alpha=0.5, label='Input unit circle')
ax.plot(step1[0], step1[1], 'b--', linewidth=1, alpha=0.4, label=r'After $V^T$ (still a circle)')
ax.plot(step2[0], step2[1], 'purple', linestyle=':', linewidth=1.5, alpha=0.5, label=r'After $\Sigma$ (axis-aligned ellipse)')
ax.plot(step3[0], step3[1], 'r-', linewidth=2.5, label=r'After $U$ = $A\cdot$circle')

# v₁, v₂ — 右奇异向量 (V^T 的行)
for i, color in [(0, 'green'), (1, 'limegreen')]:
    ax.arrow(0, 0, Vt[i, 0], Vt[i, 1], head_width=0.1, head_length=0.1,
             fc=color, ec=color, linewidth=1.5)
    ax.text(Vt[i, 0]*1.22, Vt[i, 1]*1.22, rf'$v_{i+1}$', fontsize=11, color=color, fontweight='bold')

# σ₁e₁, σ₂e₂ — step2 轴对齐椭圆的主轴 (沿坐标轴)
for i, color in [(0, 'purple'), (1, 'darkviolet')]:
    ax.arrow(0, 0, S[0] if i==0 else 0, 0 if i==0 else S[1], head_width=0.08, head_length=0.08,
             fc=color, ec=color, linewidth=1.5, linestyle=':')

# σ₁u₁, σ₂u₂ — 左奇异向量 × σᵢ = 最终输出主轴
for i, color in [(0, 'red'), (1, 'darkred')]:
    vec = U[:, i] * S[i]
    ax.arrow(0, 0, vec[0], vec[1], head_width=0.1, head_length=0.1,
             fc=color, ec=color, linewidth=1.5)
    ax.text(vec[0]*0.55, vec[1]*0.55, rf'$\sigma_{i+1} u_{i+1}$', fontsize=11, color=color, fontweight='bold')

ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)
ax.set_aspect('equal'); ax.legend(loc='upper right'); ax.grid(True, alpha=0.3)
ax.set_title(r'SVD: $A = U\Sigma V^T$ — $V^T$ rotates → $\Sigma$ scales → $U$ rotates', fontsize=13)
plt.show()

print(f"A =\n{A}")
print(f"σ₁={S[0]:.3f}, σ₂={S[1]:.3f}")
print(f"V^T (right singular vectors) =\n{Vt}")
print(f"U (left singular vectors)    =\n{U}")
print("三步: V^T (旋转绿箭头) → Σ (沿坐标轴拉伸) → U (旋转到红箭头)")

# %% [markdown]
# **为什么紫色椭圆是轴对齐的，不是斜的？**
#
# 直觉上，缩放应该沿 $v_1,v_2$ 方向，产生一个斜椭圆。但实际上两者等价：
#
# $$\Sigma \cdot V^T = V^T \cdot (V \Sigma V^T)$$
#
# - **左边**：先 $V^T$ 旋转，再 $\Sigma$ 沿 $e_1,e_2$ 缩放 → 紫色轴对齐椭圆
# - **右边**：先 $V \Sigma V^T$ 沿 $v_1,v_2$ 缩放，再 $V^T$ 旋转 → 同一个紫色椭圆！
#
# $V \Sigma V^T$ 是一个以 $v_1,v_2$ 为特征向量的矩阵，恰好做"沿 $v_i$ 方向缩放 $\sigma_i$ 倍"。所以 **$\Sigma$ 沿 $e$ 缩放 = 等效于沿 $v$ 缩放后旋转**。SVD 选前者纯粹因为 $\Sigma$ 是对角矩阵——计算最简洁。
#
# 另外注意：所有操作（$V^T$、$\Sigma$、$U$）的输入和输出**都在初始坐标系下**。$V^T x$ 不是"换了一个坐标系"，而是把 $x$ 旋转到了初始坐标系下的新位置。所以才可以把三层椭圆画在同一张图上。

# %% [markdown]
# ### 🧪 实验区
#
# 修改上面的矩阵 A，尝试：
# - `A = [[1, 0], [0, 0.001]]` — 接近奇异，椭圆会变成什么样？条件数多大？
# - `A = [[0, 1], [1, 0]]` — 纯旋转/反射，奇异值是多少？
# - `A = [[2, 0], [0, 2]]` — 纯缩放，U 和 V 是什么？

# %% [markdown]
# ---
#
# ### 从 SVD 到伪逆：当逆矩阵不存在时
#
# 回到 IK 问题：你需要求 $J^+$。SVD 给出了最直接的构造：
#
# $$
# A^+ = V \Sigma^+ U^T
# $$
#
# 其中 $\Sigma^+$ 是将非零奇异值取倒数后转置。
#
# **关键直觉**：
# - $\sigma_i$ 大 → 该方向容易动 → $1/\sigma_i$ 小 → 小的关节速度就能产生大的末端运动 ✅
# - $\sigma_i$ 小 → 该方向难动 → $1/\sigma_i$ 大 → 伪逆会要求**巨大的关节速度** ⚠️
# - $\sigma_i \approx 0$ → 奇异点 → $1/\sigma_i \to \infty$ → 关节速度发散 💥
#
# 这就是为什么接近奇异点时 IK 会"爆炸"——不是算法写错了，是数学本性。

# %% [markdown]
# ### 🔮 预测 2
#
# 1. 当奇异值趋近于 0 时，伪逆解会怎样？
# 2. 为什么 IK 中会用到截断 SVD（只保留足够大的奇异值）？
# 3. 截断 vs 阻尼(λ)：两者有什么区别？各自什么时候用？

# %%
# 对比三种伪逆计算方式
def pinv_full_svd(A):
    """满 SVD 伪逆 — 所有非零奇异值"""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    tol = S.max() * max(A.shape) * np.finfo(S.dtype).eps
    S_inv = np.where(S > tol, 1.0 / S, 0.0)
    return Vt.T @ np.diag(S_inv) @ U.T

def pinv_truncated(A, rcond=1e-2):
    """截断 SVD 伪逆 — 只保留相对大的奇异值"""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    cutoff = rcond * S.max()
    S_inv = np.where(S > cutoff, 1.0 / S, 0.0)
    return Vt.T @ np.diag(S_inv) @ U.T

# 构造一个接近奇异的矩阵
A_near_singular = np.array([[1., 1.],
                            [1., 1.001]])  # 几乎线性相关
U, S, Vt = np.linalg.svd(A_near_singular)
print(f"Singular values: {S}")
print(f"Condition number: {S[0]/S[-1]:.1f}")

A_plus_full = pinv_full_svd(A_near_singular)
A_plus_trunc = pinv_truncated(A_near_singular, rcond=1e-2)
A_plus_np = np.linalg.pinv(A_near_singular)  # NumPy 内置

print(f"\nFull SVD pinv:\n{A_plus_full}")
print(f"\nTruncated SVD pinv:\n{A_plus_trunc}")
print(f"\nNumPy pinv (default rcond):\n{A_plus_np}")

# 验证 Moore-Penrose 条件
print(f"\nA @ A+ @ A ≈ A: {np.allclose(A_near_singular @ A_plus_np @ A_near_singular, A_near_singular)}")
print(f"A+ @ A @ A+ ≈ A+: {np.allclose(A_plus_np @ A_near_singular @ A_plus_np, A_plus_np)}")

# %%
# IK 视角：阻尼最小二乘 (DLS) — 平滑替代截断
# 当 J 接近奇异时，纯伪逆产生巨大关节速度
# DLS: J^+ ≈ J^T (J J^T + λ² I)^{-1}，用阻尼 λ 平滑衰减小奇异值
J_near_sing = np.array([[-0.5, -0.5],   # 2-DOF 机械臂 q≈(0,0) 伸直状态
                         [1.5,  0.5]])

U, S, Vt = np.linalg.svd(J_near_sing)
print(f"J singular values: {S}")
print(f"Condition number: {S[0]/S[-1]:.1f}")

# 纯伪逆
J_pinv = np.linalg.pinv(J_near_sing)
print(f"\nPure pseudoinverse:\n{J_pinv}")
print(f"  Frobenius norm: {np.linalg.norm(J_pinv, 'fro'):.3f}")

# DLS 伪逆
for lam in [0.01, 0.1, 0.5]:
    J_dls = J_near_sing.T @ np.linalg.inv(J_near_sing @ J_near_sing.T + lam**2 * np.eye(2))
    print(f"\nDLS λ={lam:.2f}:")
    print(f"{J_dls}")
    print(f"  Frobenius norm: {np.linalg.norm(J_dls, 'fro'):.3f}")

print("\n→ 阻尼越大，伪逆范数越小（关节速度越温和），但解的精度也越低。")
print("→ 这就是 IK 中 '精度 vs 平滑' 的经典权衡。")

# %% [markdown]
# ### 🧪 实验区
#
# 把上面的 `A_near_singular` 改成不同条件数的矩阵：
# - `[[1, 1], [1, 1.1]]` — 条件数 ~20
# - `[[1, 1], [1, 1.000001]]` — 条件数 ~2×10⁶，伪逆行不行？
# - 对比不同 `rcond` 阈值的截断效果

# %% [markdown]
# ---
#
# ## 2. Cholesky — QP 加速的"半价"LU
#
# ### 🔧 问题锚点
#
# 你在做 **Whole-Body Control (WBC)**，控制循环跑在 **1 kHz**。每个周期要解一个 QP（二次规划）：
#
# $$\min_x \frac{1}{2} x^T H x + c^T x \quad \text{s.t.} \quad Ax \leq b$$
#
# Hessian $H$ 是**对称正定 (SPD)** 的——来自惯性矩阵和任务权重。
#
# 内点法的每一步都要解 $H \Delta x = -g$ 形式的牛顿系统。用通用 `np.linalg.solve`（内部是 LU 分解），每次 $O(2n^3/3)$。
#
# **问题**：你能利用 $H$ 的特殊结构，把求解速度翻倍吗？
#
# **能。用 Cholesky。**

# %% [markdown]
# ---
#
# ### 数学：对称正定矩阵的"半价"分解
#
# $$
# A = LL^T \quad (A \text{ 对称正定})
# $$
#
# - 只存储/计算下三角 $L$，运算量是 LU 分解的一半 ($n^3/3$ vs $2n^3/3$)
# - 存储量也是 LU 的一半
# - **前提**：$A$ 必须对称正定——如果只是普通的对称矩阵（不定），Cholesky 直接报错

# %%
import time

# Cholesky 分解演示
# 构造一个对称正定矩阵：A = M^T M (M 任意满秩)
M = np.array([[3., 1., 0.],
              [1., 2., 1.],
              [0., 1., 2.]])
A_spd = M.T @ M

print(f"A (symmetric positive definite):\n{A_spd}")
print(f"Eigenvalues: {np.linalg.eigvalsh(A_spd)}  ← 全部 > 0 → 正定")

# Cholesky
L = np.linalg.cholesky(A_spd)
print(f"\nL (lower triangular):\n{L}")
print(f"Check A ≈ L @ L^T: {np.allclose(A_spd, L @ L.T)}")

# 应用：快速求解 Ax = b（前代+回代）
b = np.array([1., 2., 3.])
y = np.linalg.solve(L, b)          # 前代 (O(n²))
x = np.linalg.solve(L.T, y)        # 回代 (O(n²))
x_direct = np.linalg.solve(A_spd, b)  # LU 方法
print(f"\nCholesky solution: {x}")
print(f"Direct solution:   {x_direct}")
print(f"Match: {np.allclose(x, x_direct)}")

# %%
# 性能对比：Cholesky vs LU — 分离"分解"和"求解"来公平计时
# 关键：np.linalg.solve 检测到 SPD 会自动用 Cholesky, 不能直接比。
# 用 scipy 的 lu_factor / lu_solve / solve_triangular 精确计时。
from scipy.linalg import lu_factor, lu_solve, solve_triangular

n = 1000
M_big = rng.standard_normal((n, n))
H_big = M_big.T @ M_big  # SPD
b_big = rng.standard_normal(n)

# 预热：LAPACK 首次调用有加载开销
_ = np.linalg.cholesky(H_big[:10, :10])

# --- Cholesky ---
t0 = time.perf_counter()
L = np.linalg.cholesky(H_big)                    # 分解 O(n³/3)
t_chol_factor = time.perf_counter() - t0

t0 = time.perf_counter()
y = solve_triangular(L, b_big, lower=True)       # 前代 O(n²)
x_chol = solve_triangular(L.T, y, lower=False)   # 回代 O(n²)
t_chol_solve = time.perf_counter() - t0

# --- LU ---
t0 = time.perf_counter()
lu, piv = lu_factor(H_big)                       # 分解 O(2n³/3)
t_lu_factor = time.perf_counter() - t0

t0 = time.perf_counter()
x_lu = lu_solve((lu, piv), b_big)                # 求解 O(n²)
t_lu_solve = time.perf_counter() - t0

print(f"{n}×{n} SPD matrix:")
print(f"  Cholesky factor: {t_chol_factor*1000:.2f} ms  (n³/3)")
print(f"  LU factor:       {t_lu_factor*1000:.2f} ms  (2n³/3)")
print(f"  Factor speedup:  {t_lu_factor/t_chol_factor:.1f}×  ← 理论 ~2×")
print(f"  Cholesky solve:  {t_chol_solve*1000:.3f} ms")
print(f"  LU solve:        {t_lu_solve*1000:.3f} ms")
print(f"  Solutions match: {np.allclose(x_chol, x_lu)}")
print(f"\n分解部分 Cholesky 快 ~2×, 求解部分两者都是 O(n²) 差不多。")
print(f"1 kHz WBC 循环中, 每次 QP 迭代省下的分解时间累积可观。")

# %% [markdown]
# ### 🧪 实验区
#
# 在 scratch notebook 中尝试：
# - 对非正定矩阵调用 `np.linalg.cholesky` → 报什么错？
# - 对一个秩亏的"半正定"矩阵（有零特征值）做 Cholesky → 报错
# - 增大 n 到 1000、2000，观察 speedup 是否稳定在 ~2×

# %% [markdown]
# ---
#
# ## 3. QR 分解 — 传感器标定的稳定解法
#
# ### 🔧 问题锚点
#
# 你在标定一个力/力矩传感器。有 100 组测量数据，需要拟合一个 6 参数的线性模型：
#
# $$Ax = b, \quad A \in \mathbb{R}^{100 \times 6}$$
#
# 这是**超定方程组**——行数远大于列数，没有精确解，只能求最小二乘：
#
# $$x_{LS} = \arg\min_x \|Ax - b\|_2$$
#
# "经典"解法是正规方程：$x = (A^TA)^{-1}A^Tb$。但有一个隐蔽陷阱：
# - 构造 $A^TA$ 会把条件数**平方**：$\kappa(A^TA) = \kappa(A)^2$
# - 如果 $A$ 的条件数是 $10^5$（传感器数据常有噪声），$A^TA$ 的条件数是 $10^{10}$——数值上已经废了
#
# **QR 分解绕过这个问题**：利用 $Q$ 的正交性，不需要显式计算 $A^TA$。

# %% [markdown]
# ---
#
# ### 数学：列空间的正交基
#
# $$
# A = QR
# $$
#
# - $Q$：正交矩阵 ($Q^TQ = I$)，列是 $A$ 的列空间的一组标准正交基
# - $R$：上三角矩阵，记录了正交化过程中的系数
#
# 最小二乘解简化为 $x = R^{-1}Q^Tb$——不需要 $A^TA$，数值稳定性好得多。

# %%
# QR 分解对比：正规方程 vs QR — 谁更抗噪声？
m, n = 100, 6
A_well = rng.standard_normal((m, n))
x_true = np.array([1., -2., 3., -4., 5., -6.])
b_clean = A_well @ x_true
b_noisy = b_clean + 1e-4 * rng.standard_normal(m)

# 方法 1: 正规方程 (A^T A)^{-1} A^T b
x_normal = np.linalg.inv(A_well.T @ A_well) @ A_well.T @ b_noisy

# 方法 2: QR
Q, R = np.linalg.qr(A_well)
x_qr = np.linalg.solve(R, Q.T @ b_noisy)

# 方法 3: np.linalg.lstsq (内部用 SVD/gelsd)
x_lstsq = np.linalg.lstsq(A_well, b_noisy, rcond=None)[0]

print(f"True x:       {x_true}")
print(f"Normal eqns:  {x_normal}")
print(f"QR:           {x_qr}")
print(f"lstsq (SVD):  {x_lstsq}")
print(f"\nError ||x - x_true||:")
print(f"  Normal eqns: {np.linalg.norm(x_normal - x_true):.2e}")
print(f"  QR:          {np.linalg.norm(x_qr - x_true):.2e}")
print(f"  lstsq:       {np.linalg.norm(x_lstsq - x_true):.2e}")

# 病态情况
A_ill = A_well.copy()
A_ill[:, -1] = A_ill[:, -2] + 1e-8 * rng.standard_normal(m)  # 最后两列几乎共线
print(f"\nCondition number of A_ill: {np.linalg.cond(A_ill):.1e}")
print(f"Condition number of A^T A: {np.linalg.cond(A_ill.T @ A_ill):.1e}")
print(f"  → 正规方程条件数平方了！QR 不受此影响。")

x_normal_ill = np.linalg.inv(A_ill.T @ A_ill) @ A_ill.T @ b_noisy
Q_ill, R_ill = np.linalg.qr(A_ill)
x_qr_ill = np.linalg.solve(R_ill, Q_ill.T @ b_noisy)

print(f"\nIll-conditioned comparison:")
print(f"  Normal eqns error: {np.linalg.norm(x_normal_ill - x_true):.2e}")
print(f"  QR error:          {np.linalg.norm(x_qr_ill - x_true):.2e}")

# %% [markdown]
# ---
#
# ## 4. 特征值分解 — Hessian 分析与振动模态
#
# ### 🔧 问题锚点
#
# 你在调一个轨迹优化器。算法报告"收敛"了，但你真的在全局最优解吗？
#
# 优化器停在一个点，Hessian $H = \nabla^2 f(x^*)$ 告诉你这里是：
# - **所有特征值 > 0** → 局部最小值（你希望的结果）✅
# - **所有特征值 < 0** → 局部最大值（优化器跑反了）❌
# - **有正有负** → 鞍点（一阶条件满足但不是极值）⚠️
# - **有零特征值** → 有平坦方向（参数不可辨识——数据不够或模型冗余）⚠️
#
# 另一个关键应用：**振动模态分析**。机器人的质量矩阵 $M$ 和刚度矩阵 $K$ 的广义特征值问题 $Kv = \lambda M v$ 给出结构的固有频率和振型。在设计控制器时，你需要确保控制带宽远离这些共振频率。

# %% [markdown]
# ---
#
# ### 数学
#
# $$
# Av = \lambda v
# $$
#
# 特征值 $\lambda$ 代表沿特征向量 $v$ 方向的**伸缩因子**。
#
# 二次型 $f(x) = x^T A x$ 的曲率由 $A$ 的特征值决定——这正是优化中 Hessian 分析的数学基础。

# %%
# 特征值可视化 — 对比正定、不定、半正定矩阵
matrices = {
    'Positive Definite\n(local minimum)': np.array([[2, 1], [1, 2]]),
    'Indefinite\n(saddle point)':        np.array([[2, 3], [3, 1]]),
    'Semi-def (rank 1)\n(flat directions)': np.array([[1, 1], [1, 1]]),
}

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

for ax, (name, M) in zip(axes, matrices.items()):
    evals, evecs = np.linalg.eigh(M)

    # 描画二次型 f(x) = x^T M x 的等高线
    xs = np.linspace(-2, 2, 100)
    X, Y = np.meshgrid(xs, xs)
    Z = M[0,0]*X**2 + 2*M[0,1]*X*Y + M[1,1]*Y**2

    ax.contour(X, Y, Z, levels=20, cmap='coolwarm', alpha=0.6)
    for i in range(2):
        ax.arrow(0, 0, evecs[0,i]*evals[i]*0.3, evecs[1,i]*evals[i]*0.3,
                 head_width=0.1, head_length=0.1, fc='black', ec='black')
    ax.set_title(f'{name}\neigenvalues: {evals}')
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

plt.suptitle('Quadratic Forms: Eigenvalues Determine Curvature', fontsize=13)
plt.tight_layout()
plt.show()

print("黑色箭头 = 特征向量方向 × 特征值大小")
print("左：等高线是椭圆 → 有唯一最小值 (Hessian 正定)")
print("中：等高线是双曲线 → 鞍点 (Hessian 不定)")
print("右：等高线是平行线 → 有无穷多解 (Hessian 半正定, 存在不可辨识参数)")

# %%
# 额外：条件数在优化中的含义
# 使用病态 Hessian 做梯度下降会"zigzag"，收敛极慢
H_bad = np.array([[100., 0.], [0., 0.01]])  # 条件数 10000
print(f"H_bad eigenvalues: {np.linalg.eigvalsh(H_bad)}")
print(f"Condition number: {100/0.01:.0f}")
print("梯度下降在窄谷中 zigzag → 条件数越大收敛越慢")
print("牛顿法用 H^{-1} 做预条件，本质上在消除这个问题——但需要 H 可逆。")

# %% [markdown]
# ---
#
# ## 5. 工具箱速查：如何选择正确的分解？
#
# 你已经学了 5 个工具。这里是决策框架：
#
# ### 决策树
#
# ```
# 你的矩阵 A 是什么样子？
# │
# ├─ A 不是方阵 (m≠n)？
# │   ├─ 需要最小二乘解 (超定 m>n)  → QR (稳定) 或直接 lstsq
# │   └─ 需要最小范数/任意形状       → SVD + 伪逆 (万用但最贵)
# │
# └─ A 是方阵 (m=n)？
#     ├─ A 对称正定？(Hessian, 惯性矩阵, 协方差)
#     │   ├─ 需要反复求解 Ax=b       → Cholesky (最快, O(n³/3))
#     │   └─ 需要分析曲率/特征       → 特征值分解
#     │
#     ├─ A 对称但不定？              → LDL^T 或特征值分解
#     │
#     └─ A 一般方阵                  → LU (pivoted)
#         ├─ 条件数大 (病态)          → 考虑 SVD 分析 + 截断/正则化
#         └─ 条件数 OK                → LU 够了
# ```
#
# ### 计算成本对比
#
# | 分解 | 计算量 | 存储 | 适用条件 |
# |------|--------|------|---------|
# | Cholesky $LL^T$ | $\frac{1}{3}n^3$ | $\frac{1}{2}n^2$ | 仅对称正定 |
# | LU | $\frac{2}{3}n^3$ | $n^2$ | 一般方阵 |
# | QR (Householder) | $\frac{4}{3}n^3$ | $n^2$ | 任意 (m≥n) |
# | SVD | $\sim 4n^3$ | $n^2$ | 任意 (最通用) |
#
# ### 机器人工程中的经验法则
#
# | 场景 | 关键词 | 首选 | 原因 |
# |------|--------|------|------|
# | IK (冗余/非冗余) | Jacobian, 奇异点 | SVD + 截断/阻尼 | 处理秩亏, 给最小范数解 |
# | WBC QP 内点法 | Hessian, SPD | Cholesky | 最快, 适合实时循环 |
# | 传感器标定 | 超定, 噪声 | QR | 不做 AᵀA, 数值稳定 |
# | 可操作度/力椭球 | 灵巧度度量 | SVD (只看奇异值) | σ_min/σ_max 就是一切 |
# | 轨迹优化诊断 | Hessian, 曲率 | 特征值 | 正定性判断局部最优 |
# | 柔顺控制 | 刚度矩阵 | 特征值/向量 | 主刚度方向和大小 |
#
# ---
#
# ## 本课小结
#
# 对照检查你的理解：
#
# - [ ] 能口头解释 SVD 的几何含义（旋转→缩放→旋转）
# - [ ] 能说出 QR / Cholesky / SVD / LU 各自的适用条件和取舍
# - [ ] **★ 能看场景选工具：给你一个矩阵结构 + 问题描述，你能选出正确的分解并解释原因**
# - [ ] 亲手调过条件数，观察伪逆从稳定到发散的过渡
# - [ ] 能解释 Cholesky 比 LU 快一倍的原因（计算量 + 存储量）
# - [ ] 能画出正定/不定/半正定矩阵二次型的等高线，标出特征向量方向
# - [ ] 能用条件数解释为什么正规方程 $(A^TA)^{-1}A^Tb$ 在病态时不如 QR
#
# > 下一课：[02_code_along.ipynb](./02_code_along.ipynb) — 手写 SVD + 三种伪逆实现
