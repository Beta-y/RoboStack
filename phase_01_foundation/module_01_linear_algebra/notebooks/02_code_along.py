# %% [markdown]
# # Module 1.1 — 跟练：手写 SVD 与伪逆
#
# ## 学习目标
#
# 本 notebook 带你从头实现线性代数中最核心的两个工具：
# 1. **幂迭代法求 SVD** — 不需要 `np.linalg.svd`，用约 15 行 NumPy 实现
# 2. **Moore-Penrose 伪逆的三种实现** — 满 SVD、截断 SVD、直接公式
#
# 完成后再对比 `code/src/` 中的**生产级参考实现**，理解 "notebook 原型 → 可复用模块" 的工程流程。
#
# > 预计有效课时：1.0 小时
#
# ---
#
# ## ⚡ 使用方式
#
# ```
# 🔮 预测 → ✍️ 写代码 → 💡 逐级看提示 → 🧪 破坏 → 📦 对比参考实现
# ```
#
# > 💡 右侧 Split View 打开 scratch notebook，实验区的内容丢进去试。

# %%
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)
print("Ready.")


# %% [markdown]
# ---
#
# ## Step 1: 幂迭代法求最大奇异值
#
# ### 原理
#
# $A$ 的最大奇异值 $\sigma_1$ 等于 $A^TA$ 的最大特征值的平方根。而最大特征值可以通过**幂迭代**求解：
#
# $$
# v_{k+1} = \frac{A^TA \, v_k}{\|A^TA \, v_k\|}
# $$
#
# 这个迭代会收敛到最大特征值对应的特征向量 $v_1$（即 $A$ 的右奇异向量），然后：
#
# $$
# \sigma_1 = \|Av_1\|, \quad u_1 = \frac{Av_1}{\sigma_1}
# $$

# %% [markdown]
# ### 🔮 预测 1
#
# 幂迭代为什么一定会收敛到**最大**特征值对应的特征向量，而不是其他特征向量？
# 提示：把初始向量 $v_0$ 用特征向量的线性组合表示，然后看 $k$ 次迭代后的表达式。

# %% [markdown]
# ### EXERCISE 1.1 — 实现 power_iteration()
#
# 补全下面的函数，返回最大奇异值 $\sigma_1$、左奇异向量 $u_1$、右奇异向量 $v_1$。

# %% [markdown]
# <details>
# <summary>🔒 提示 1/3 — 方向</summary>
#
# 1. 随机初始化 $v$（shape = (n,)）
# 2. 循环：$v = A^T @ (A @ v)$ → 归一化
# 3. 收敛后：$\sigma = \|A @ v\|$，$u = (A @ v) / \sigma$
#
# </details>

# %% [markdown]
# <details>
# <summary>🔒 提示 2/3 — 骨架</summary>
#
# ```python
# def power_iteration(A, max_iter=1000, tol=1e-10):
#     n = A.shape[1]
#     v = rng.standard_normal(n)
#     v = v / np.linalg.norm(v)
#     for _ in range(max_iter):
#         v_new = A.T @ (A @ v)
#         v_new = v_new / np.linalg.norm(v_new)
#         if np.linalg.norm(v_new - v) < tol:
#             break
#         v = v_new
#     sigma = np.linalg.norm(_____)
#     u = (_____) / sigma
#     return sigma, u, v
# ```
# </details>

# %% [markdown]
# <details>
# <summary>🔒 提示 3/3 — 完整答案</summary>
#
# ```python
# def power_iteration(A, max_iter=1000, tol=1e-10):
#     n = A.shape[1]
#     v = rng.standard_normal(n)
#     v = v / np.linalg.norm(v)
#     for _ in range(max_iter):
#         v_new = A.T @ (A @ v)
#         v_new = v_new / np.linalg.norm(v_new)
#         if np.linalg.norm(v_new - v) < tol:
#             break
#         v = v_new
#     sigma = np.linalg.norm(A @ v)
#     u = (A @ v) / sigma
#     return sigma, u, v
# ```
# </details>

# %%
def power_iteration(A, max_iter=1000, tol=1e-10):
    """返回最大奇异值 sigma1、左奇异向量 u1、右奇异向量 v1"""
    n = A.shape[1]
    v = rng.standard_normal(n)
    v = v / np.linalg.norm(v)

    for _ in range(max_iter):
        # TODO: v_new = A^T @ A @ v, 然后归一化
        v_new = None  # 替换为: A.T @ (A @ v)
        v_new = v_new / np.linalg.norm(v_new)

        if np.linalg.norm(v_new - v) < tol:
            break
        v = v_new

    # TODO: 计算 sigma 和 u
    sigma = 0.0        # 替换为: np.linalg.norm(A @ v)
    u = None           # 替换为: (A @ v) / sigma
    return sigma, u, v

# 测试 — 只有当你完成了 TODO 后才会 PASS
# A_test = np.array([[3., 1.], [1., 2.], [0., 1.]])
# sigma1, u1, v1 = power_iteration(A_test)
# print(f"Power iteration: sigma1 = {sigma1:.6f}")
# U_true, S_true, Vt_true = np.linalg.svd(A_test, full_matrices=False)
# print(f"NumPy SVD:      sigma1 = {S_true[0]:.6f}")
# print(f"Match: {np.isclose(sigma1, S_true[0], rtol=1e-5)}")

print("✍️ 完成上面的 TODO 后，取消注释测试代码。")
print("   提示：v_new = A.T @ (A @ v)")
print("        sigma = np.linalg.norm(A @ v)")
print("        u = (A @ v) / sigma")


# %% [markdown]
# ### 🧪 实验区
#
# - 测试你的幂迭代在一个奇异值几乎相等的矩阵上（如 $A = [[1,0],[0,1]]$）——收敛速度如何？
# - 测试 $A = [[10,0],[0,1]]$ —— 两个奇异值相差很大，更快还是更慢？
# - 如果初始向量 $v_0$ 恰好**正交**于最大奇异向量，会怎样？（试试构造这个巧合）

# %% [markdown]
# ---
#
# ## Step 2: 从幂迭代到完整 SVD
#
# 有了求最大奇异值/向量的能力，完整 SVD 可以通过**紧缩法 (deflation)** 逐步提取：
#
# $$
# A_1 = A, \quad A_{k+1} = A_k - \sigma_k u_k v_k^T
# $$
#
# 每次减去当前最大秩-1 分量，残余矩阵中的最大奇异值就是下一个奇异值。

# %%
# 完整 SVD 通过紧缩法（先完成 Step 1 的 power_iteration，再取消注释这里的测试）
def svd_deflation(A, k=None):
    """用紧缩幂迭代实现 thin SVD，返回 U, S, Vt"""
    m, n = A.shape
    if k is None:
        k = min(m, n)

    U = np.zeros((m, k))
    S = np.zeros(k)
    Vt = np.zeros((k, n))

    residual = A.copy()
    for i in range(k):
        sigma, u, v = power_iteration(residual)
        if sigma < 1e-12:
            break  # 奇异值已经太小
        U[:, i] = u
        S[i] = sigma
        Vt[i, :] = v
        residual = residual - sigma * np.outer(u, v)

    return U, S, Vt

print("svd_deflation() 已定义。完成 power_iteration 后取消注释测试：")
print("  U, S, Vt = svd_deflation(A_test)")
print("  print(f'Reconstruction error: {np.max(np.abs(A_test - U @ np.diag(S) @ Vt)):.2e}')")


# %% [markdown]
# ---
#
# ## Step 3: Moore-Penrose 伪逆的三种实现
#
# ### EXERCISE 3.1 — 三种方法对比
#
# 分别实现（使用 NumPy SVD，因为我们刚手写了 SVD，这里专注于伪逆的数值行为）：

# %%
def pinv_method1_full(A):
    """方法 1: 满 SVD — 所有非零奇异值取倒数"""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    # TODO: 构造 S^+ (非零奇异值取倒数)，返回 V^T @ S^+ @ U^T
    tol = S.max() * max(A.shape) * np.finfo(float).eps
    S_inv = None  # 替换为: np.where(S > tol, 1.0 / S, 0.0)
    return None   # 替换为: Vt.T @ np.diag(S_inv) @ U.T

def pinv_method2_truncated(A, rcond=1e-2):
    """方法 2: 截断 SVD — 丢弃小于 rcond * sigma_max 的奇异值"""
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    # TODO: 与上面几乎相同，但 cutoff 更大
    cutoff = rcond * S.max()
    S_inv = None  # 替换为: np.where(S > cutoff, 1.0 / S, 0.0)
    return None   # 替换为: Vt.T @ np.diag(S_inv) @ U.T

def pinv_method3_formula(A):
    """方法 3: 直接公式 — A^+ = (A^T A)^(-1) A^T (仅当 A 列满秩时成立)"""
    # TODO: 仅当 A 列满秩时可用，否则会报错
    return None  # 替换为: np.linalg.inv(A.T @ A) @ A.T

print("伪逆函数骨架已定义。完成 TODO 后取消注释测试。")

# %% [markdown]
# <details>
# <summary>💡 参考实现</summary>
#
# ```python
# def pinv_method1_full(A):
#     U, S, Vt = np.linalg.svd(A, full_matrices=False)
#     tol = S.max() * max(A.shape) * np.finfo(float).eps
#     S_inv = np.where(S > tol, 1.0 / S, 0.0)
#     return Vt.T @ np.diag(S_inv) @ U.T
#
# def pinv_method2_truncated(A, rcond=1e-2):
#     U, S, Vt = np.linalg.svd(A, full_matrices=False)
#     cutoff = rcond * S.max()
#     S_inv = np.where(S > cutoff, 1.0 / S, 0.0)
#     return Vt.T @ np.diag(S_inv) @ U.T
#
# def pinv_method3_formula(A):
#     return np.linalg.inv(A.T @ A) @ A.T
# ```
# </details>

# %% [markdown]
# ### 🧪 实验区：数值稳定性对比
#
# 在 scratch notebook 中系统比较三种方法：
#
# 1. 构造条件数从 $10^0$ 到 $10^{12}$ 的一系列 20×5 矩阵
# 2. 分别用三种方法求伪逆，绘制重建误差 $\|A A^+ A - A\|$ vs 条件数
# 3. 找出每种方法"坏掉"的条件数阈值

# %% [markdown]
# ---
#
# ## Step 4: 性能对比 — 手写 SVD vs NumPy
#
# 量化你刚刚实现的东西和 NumPy（LAPACK 的 gesdd 算法）之间的差距。
# **注意**：只有当 power_iteration 完成 TODO 后，svd_deflation 才能正常调用。

# %%
import time

# 生成不同大小的随机矩阵
sizes = [(10, 10), (50, 50), (100, 100)]
results = []

for m, n in sizes:
    A = rng.standard_normal((m, n))

    # 手写 SVD (deflation)
    try:
        t0 = time.perf_counter()
        _, _, _ = svd_deflation(A, k=min(m, n))
        t_deflation = time.perf_counter() - t0
    except (TypeError, ValueError):
        t_deflation = float('nan')
        print(f"  (power_iteration 尚未完成 — 请先填写 TODO)")

    # NumPy SVD
    t0 = time.perf_counter()
    _, _, _ = np.linalg.svd(A, full_matrices=False)
    t_numpy = time.perf_counter() - t0

    results.append((m, n, t_deflation, t_numpy))
    print(f"{m:>3}×{n:<3}: deflation={t_deflation:.4f}s  NumPy={t_numpy:.6f}s")

print("\n差距大约 100-1000× — NumPy 用的是高度优化的 LAPACK Fortran 实现。")
print("但这不影响手写 SVD 的教学价值：你理解了算法本质。")

# %% [markdown]
# ---
#
# ## Step 5: 📦 从 Notebook 到生产代码
#
# 你已经手写了 SVD 和伪逆。在实际项目中，下一步是把经过验证的代码提取为**可复用的模块**。
#
# 本模块的 `code/src/` 目录下就有这样做的结果——干净的、带 docstring 和类型标注的参考实现。

# %%
# 导入参考实现：你在 notebook 中写的代码，经过整理后就是这个样子
import sys
sys.path.insert(0, '../code/src')

from pseudoinverse import pinv_full_svd, pinv_truncated, pinv_direct, damped_least_squares
from svd_power import power_iteration as power_iter_ref, svd_deflation as svd_deflation_ref

print("✅ 成功导入 code/src 中的参考实现")
print("   pseudoinverse.py: pinv_full_svd, pinv_truncated, pinv_direct, damped_least_squares")
print("   svd_power.py:     power_iteration, svd_deflation")

# %%
# 对比：你的实现 vs 参考实现
A_ref = np.array([[3., 1.], [1., 2.], [0., 1.]])

# 参考实现的幂迭代
sigma_ref, u_ref, v_ref = power_iter_ref(A_ref, rng=rng)
U_ref, S_ref, Vt_ref = svd_deflation_ref(A_ref, rng=rng)

U_np, S_np, Vt_np = np.linalg.svd(A_ref, full_matrices=False)

print(f"Reference power_iteration sigma1: {sigma_ref:.6f}")
print(f"NumPy SVD sigma1:                {S_np[0]:.6f}")
print(f"Reference SVD reconstruction:     {np.max(np.abs(A_ref - U_ref @ np.diag(S_ref) @ Vt_ref)):.2e}")
print(f"\n→ 这就是你在 code/src/svd_power.py 中找到的代码。")

# 伪逆对比
A_ill_ref = np.array([[1., 1.], [1., 1.0001]])
print(f"\nFull SVD pinv (ref):\n{pinv_full_svd(A_ill_ref)}")
print(f"\nTruncated pinv (ref, rcond=1e-2):\n{pinv_truncated(A_ill_ref, rcond=1e-2)}")
print(f"\nDLS pinv (ref, damping=0.1):\n{damped_least_squares(A_ill_ref, damping=0.1)}")

# %% [markdown]
# ### Notebook → Module 的工程流程
#
# 真实项目中的典型工作流：
#
# ```
# 1. Notebook 中快速原型 (你刚做的)
#    ├─ 在 cell 中写代码、调试、可视化
#    └─ 验证数学正确性
#
# 2. 提取为 .py 模块 (code/src/pseudoinverse.py)
#    ├─ 复制核心函数
#    ├─ 添加 docstring（Args/Returns/Raises）
#    ├─ 添加类型标注 (NDArray[np.float64])
#    └─ 去除非核心的 print/plot
#
# 3. 写测试 (code/tests/)
#    ├─ 覆盖正常输入、边界情况、错误输入
#    └─ pytest 一键验证
#
# 4. 其他模块/notebook 导入复用
#    └─ from pseudoinverse import pinv_full_svd
# ```
#
# > 💡 **以后的项目中**：先在 notebook 里 prototyping（快速迭代），觉得 OK 了再提取为 `.py` 模块（可复用、可测试）。两种形式各有优势，互补而非互斥。

# %% [markdown]
# ---
#
# ## 本课小结
#
# 对照清单检查你的理解：
#
# - [ ] 能口头解释幂迭代为什么收敛到最大特征向量
# - [ ] 能写出紧缩法 (deflation) 的伪代码
# - [ ] 能区分三种伪逆方法的适用条件和数值风险
# - [ ] **★ 能导入 code/src 中的参考实现，理解 notebook 代码如何提取为可复用模块**
# - [ ] 亲手对比过手写 SVD 和 NumPy 的性能差距
# - [ ] 破坏了至少 2 件事：病态矩阵伪逆、非奇异值相等时的收敛
#
# > 下一课：[03_exercise.ipynb](./03_exercise.ipynb) — Jacobian 伪逆求解 2-DOF 机械臂 IK
