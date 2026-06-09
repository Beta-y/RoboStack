# %% [markdown]
# # Module 1.1 — 独立练习：Jacobian 伪逆求解 2-DOF IK
#
# ## 问题陈述
#
# 你已经掌握了 SVD 和伪逆。现在把它们用在机器人学中最经典的问题上——**用 Jacobian 伪逆迭代求解逆运动学**。
#
# ### 场景
#
# 一个 2-DOF 平面机械臂，连杆长度 $l_1 = l_2 = 1.0$，末端位姿 $\mathbf{p}_{ee} = (x, y)$。
#
# 给定目标位置 $\mathbf{p}_{target}$，用 Jacobian 伪逆迭代求解关节角 $(q_1, q_2)$：
#
# $$
# q_{k+1} = q_k + J^+(q_k) \cdot (\mathbf{p}_{target} - \mathbf{p}_{ee}(q_k))
# $$
#
# ### 你需要完成的任务
#
# 1. **推导** 2-DOF 机械臂的 Jacobian $J(q)$ 公式
# 2. **实现**基于伪逆的 IK 求解器
# 3. **分析**奇异位型附近的数值行为 — 理解**为什么**伪逆在奇异点"爆炸"
#
# > 预计完成时间：45 分钟

# %%
import numpy as np
import matplotlib.pyplot as plt
try:
    import ipywidgets as widgets
    from IPython.display import display
    HAS_WIDGETS = True
except ImportError:
    HAS_WIDGETS = False
    print("(ipywidgets 未安装 — 交互式 slider 不可用，安装: pip install ipywidgets)")

rng = np.random.default_rng(42)
print("Ready.")

# %% [markdown]
# ---
#
# ## Part A: 推导 Jacobian (15 分)
#
# ### A.1 前向运动学 (纸笔推导)
#
# 在下方写出 2-DOF 平面机械臂的前向运动学公式：
#
# $$
# x = l_1 \cos(q_1) + l_2 \cos(q_1 + q_2)
# $$
# $$
# y = l_1 \sin(q_1) + l_2 \sin(q_1 + q_2)
# $$
#
# ### A.2 Jacobian (纸笔推导)
#
# Jacobian $J$ 是末端位置对关节角的偏导数：
#
# $$
# J = \begin{bmatrix}
# \frac{\partial x}{\partial q_1} & \frac{\partial x}{\partial q_2} \\
# \frac{\partial y}{\partial q_1} & \frac{\partial y}{\partial q_2}
# \end{bmatrix}
# $$
#
# **请先在纸上推导 $J$ 的解析式，再填入下方代码。** 用链式法则：$\frac{\partial x}{\partial q_1} = -l_1\sin(q_1) - l_2\sin(q_1+q_2)$，依此类推。

# %%
L1, L2 = 1.0, 1.0  # 连杆长度

def forward_kinematics(q):
    """2-DOF FK: q = [q1, q2] -> p_ee = [x, y]"""
    q1, q2 = q
    x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    y = L1 * np.sin(q1) + L2 * np.sin(q1 + q2)
    return np.array([x, y])

def jacobian(q):
    """2-DOF Jacobian: 返回 2×2 矩阵 J"""
    q1, q2 = q
    # TODO: 填入你推导的偏导数
    J = np.array([
        [0.0, 0.0],  # dX/dq1, dX/dq2 — 替换
        [0.0, 0.0],  # dY/dq1, dY/dq2 — 替换
    ])
    return J

# 验证：数值梯度 vs 解析 Jacobian
q_test = np.array([0.5, 1.0])
J_analytic = jacobian(q_test)
eps = 1e-6
J_numerical = np.zeros((2, 2))
for i in range(2):
    dq = np.zeros(2); dq[i] = eps
    J_numerical[:, i] = (forward_kinematics(q_test + dq) - forward_kinematics(q_test - dq)) / (2*eps)

print(f"Analytic J:\n{J_analytic}")
print(f"Numerical J:\n{J_numerical}")
print(f"Max difference: {np.max(np.abs(J_analytic - J_numerical)):.2e}")
assert np.allclose(J_analytic, J_numerical, atol=1e-5), "Jacobian not yet correct!"
print("\n✅ Jacobian correct!")


# %% [markdown]
# <details>
# <summary>💡 Jacobian 答案（确认自己推导后再看）</summary>
#
# $$
# J = \begin{bmatrix}
# -l_1 \sin(q_1) - l_2 \sin(q_1+q_2) & -l_2 \sin(q_1+q_2) \\
# l_1 \cos(q_1) + l_2 \cos(q_1+q_2) & l_2 \cos(q_1+q_2)
# \end{bmatrix}
# $$
# </details>

# %% [markdown]
# ---
#
# ## Part B: 实现基于伪逆的 IK 求解器 (25 分)
#
# ### 要求
#
# - 从初始关节角 `q0` 开始迭代
# - 每步计算 $J^+$，更新 $q_{k+1} = q_k + \alpha J^+ (p_{target} - p_{ee})$，其中 $\alpha$ 是步长（建议 0.5~1.0）
# - 收敛条件：$\|p_{target} - p_{ee}\| < tol$
# - 返回最终的 $q$ 和迭代次数
#
# ### 提示
#
# - 用 `np.linalg.pinv` 计算伪逆（你之前已经手写过，现在直接调用）
# - 考虑加入阻尼（DLS）：$J^+ \approx J^T (J J^T + \lambda^2 I)^{-1}$，提高奇异点附近的稳定性

# %%
def solve_ik(p_target, q0=None, max_iter=500, tol=1e-6, alpha=0.5, damping=0.0, track=False):
    """
    基于 Jacobian 伪逆求解 2-DOF IK

    Args:
        p_target: 目标位置 [x, y]
        q0: 初始关节角 [q1, q2] (默认随机)
        max_iter: 最大迭代次数
        tol: 位置误差收敛阈值
        alpha: 步长 (0<alpha<=1)
        damping: DLS 阻尼系数 (0=纯伪逆)
        track: 是否追踪每步的奇异值（用于奇异点分析）

    Returns:
        q_solution: 解出的关节角
        n_iter: 迭代次数
        path: 每步的关节角列表
        singular_values: 每步的奇异值列表 (仅当 track=True)
    """
    if q0 is None:
        q0 = np.array([rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi)])

    q = q0.copy()
    path = [q.copy()]
    sv_list = [] if track else None

    for i in range(max_iter):
        p_ee = forward_kinematics(q)
        error = p_target - p_ee

        if np.linalg.norm(error) < tol:
            break

        J = jacobian(q)

        # TODO: 计算 J^+ (伪逆或 DLS 伪逆)
        if damping > 0:
            # DLS: J^+ = J^T (J J^T + damping^2 I)^(-1)
            J_pinv = None  # 替换为: J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(J.shape[0]))
        else:
            J_pinv = None  # 替换为: np.linalg.pinv(J)

        if track:
            S = np.linalg.svd(J, compute_uv=False)
            sv_list.append(S)

        dq = alpha * J_pinv @ error
        q = q + dq
        path.append(q.copy())

    return q, i + 1, np.array(path), sv_list

print("solve_ik 骨架已定义。完成 TODO 后取消注释测试。")

# %% [markdown]
# <details>
# <summary>💡 solve_ik 伪逆计算答案</summary>
#
# ```python
# if damping > 0:
#     J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(J.shape[0]))
# else:
#     J_pinv = np.linalg.pinv(J)
# ```
# </details>

# %%
# 测试你的 IK 求解器
# 取消注释运行（先完成 TODO）:
#
# target = np.array([1.5, 0.5])
# q_sol, n_iter, path, _ = solve_ik(target)
# p_final = forward_kinematics(q_sol)
# print(f"Target: {target}")
# print(f"Solution q: {q_sol}")
# print(f"Reached p: {p_final}")
# print(f"Error: {np.linalg.norm(target - p_final):.2e} in {n_iter} iterations")
#
# 可视化收敛...
print("✍️ 完成 solve_ik 中的 TODO 后，取消注释上方测试代码。")

# %% [markdown]
# ---
#
# ## Part C: 奇异点分析 (10 分)
#
# ### 🔮 预测
#
# 2-DOF 平面机械臂的奇异位型在哪里？**在下方写下你的判断**：
#
# 1. 什么关节配置下 Jacobian 会降秩（行列式为 0）？
# 2. 在这些奇异位型，末端无法沿哪个方向运动？

# %%
# 验证你的奇异点判断
q_range = np.linspace(-np.pi, np.pi, 200)
Q1, Q2 = np.meshgrid(q_range, q_range)
det_J = np.zeros_like(Q1)
cond_J = np.zeros_like(Q1)

for i in range(len(q_range)):
    for j in range(len(q_range)):
        J = jacobian(np.array([Q1[i,j], Q2[i,j]]))
        det_J[i,j] = np.linalg.det(J)
        S = np.linalg.svd(J, compute_uv=False)
        cond_J[i,j] = S[0] / S[-1] if S[-1] > 1e-10 else np.nan

# 绘图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

c1 = ax1.contourf(Q1, Q2, det_J, levels=50, cmap='RdBu_r')
ax1.contour(Q1, Q2, np.abs(det_J) < 0.05, levels=[0.5], colors='black', linewidths=2)
ax1.set_xlabel('q1'); ax1.set_ylabel('q2')
ax1.set_title('det(J) — zero = singularity')
plt.colorbar(c1, ax=ax1)

c2 = ax2.contourf(Q1, Q2, np.log10(cond_J), levels=50, cmap='hot')
ax2.set_xlabel('q1'); ax2.set_ylabel('q2')
ax2.set_title('log10(condition number) — high = near-singular')
plt.colorbar(c2, ax=ax2)

plt.suptitle('2-DOF Arm Singularity Analysis', fontsize=14)
plt.tight_layout()
plt.show()

print("黑色等高线 = det(J) ≈ 0 → 奇异位型")
print("观察：奇异点在 q2 ≈ 0 (手臂伸直) 和 q2 ≈ ±π (手臂折叠) 处。")
print("在奇异点附近，条件数急剧增大——IK 求解器在这里会出问题。")

# %% [markdown]
# ### 为什么伪逆在奇异点"爆炸"？—— 数值追踪
#
# 当 IK 迭代接近奇异位型时，Jacobian 的奇异值 $\sigma_{\min} \to 0$。
# 伪逆中 $1/\sigma_{\min} \to \infty$，导致 $J^+$ 的元素急剧增大，产生巨大的关节速度。

# %%
# 拆解：追踪 IK 迭代中奇异值的变化
target_near_sing = np.array([2.0, 0.0])  # 手臂伸直才能到达 → 在奇异点边界
q0_safe = np.array([0.5, 1.5])  # 远离奇异点

q_sol, n_iter, path, sv_history = solve_ik(target_near_sing, q0=q0_safe, damping=0.0, max_iter=2000, track=True)

if sv_history is not None:
    sv_history = np.array(sv_history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 奇异值
    axes[0].plot(sv_history[:, 0], 'b-', label=r'$\sigma_{\max}$')
    axes[0].plot(sv_history[:, 1], 'r-', label=r'$\sigma_{\min}$')
    axes[0].set_xlabel('Iteration'); axes[0].set_ylabel('Singular value')
    axes[0].set_title('Singular Values During IK')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # 条件数
    cond = sv_history[:, 0] / (sv_history[:, 1] + 1e-15)
    axes[1].semilogy(cond, 'k-')
    axes[1].set_xlabel('Iteration'); axes[1].set_ylabel('Condition number')
    axes[1].set_title('Condition Number κ = σ_max/σ_min')
    axes[1].grid(True, alpha=0.3)

    # 关节速度范数
    dq_norms = [np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1)]
    axes[2].plot(dq_norms, 'm-')
    axes[2].set_xlabel('Iteration'); axes[2].set_ylabel(r'$\|\Delta q\|$')
    axes[2].set_title('Joint Velocity Magnitude')
    axes[2].grid(True, alpha=0.3)

    plt.suptitle(f'IK Near Singularity (target={target_near_sing})', fontsize=14)
    plt.tight_layout()
    plt.show()

    if len(sv_history) > 0:
        print(f"初始条件数: {cond[0]:.1f}")
        print(f"最终条件数: {cond[-1]:.1f}")
        print(f"σ_min 从 {sv_history[0,1]:.4f} 变为 {sv_history[-1,1]:.4f}")
        print("\n→ σ_min 越小，伪逆元素越大，关节速度越狂暴。")
        print("→ 这就是 DLS 要解决的问题——用阻尼 λ 给 1/σ 加个上限。")

# %% [markdown]
# ### 🔧 交互式实验：阻尼 λ 如何影响奇异点行为？
#
# 拖动 slider 调整阻尼系数，观察 IK 在奇异点附近的表现。**核心权衡**：
# - λ 太小 → 接近纯伪逆，精度高但关节速度可能爆炸
# - λ 太大 → 稳定但解不精确（过度阻尼）

# %%
def run_ik_interactive(damping=0.1, target_x=2.0, target_y=0.0):
    """交互式 IK 求解，可视化阻尼效果"""
    target = np.array([target_x, target_y])
    q0 = np.array([0.5, 1.5])

    q_sol, n_iter, path, sv_history = solve_ik(
        target, q0=q0, damping=damping, max_iter=2000, track=True
    )
    p_final = forward_kinematics(q_sol)
    err = np.linalg.norm(target - p_final)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左：末端路径
    for iq, q in enumerate(path[::max(1, len(path)//20)]):
        p = forward_kinematics(q)
        alpha_val = 0.2 + 0.6 * (iq / max(1, len(path)//20 - 1))
        axes[0].plot([0, L1*np.cos(q[0]), p[0]], [0, L1*np.sin(q[0]), p[1]],
                     'o-', markersize=3, alpha=alpha_val, color='blue')
    axes[0].plot(target[0], target[1], 'r*', markersize=15, label='Target')
    axes[0].set_xlim(-2.2, 2.2); axes[0].set_ylim(-2.2, 2.2)
    axes[0].set_aspect('equal'); axes[0].legend(); axes[0].grid(True, alpha=0.3)
    axes[0].set_title(f'End-Effector Path (λ={damping:.2f})')

    # 右：关节速度范数
    dq_norms = [np.linalg.norm(path[i+1] - path[i]) for i in range(len(path)-1)]
    axes[1].plot(dq_norms, 'm-', linewidth=1)
    axes[1].set_xlabel('Iteration'); axes[1].set_ylabel(r'$\|\Delta q\|$')
    axes[1].set_title(f'Joint Velocity (λ={damping:.2f})')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=np.mean(dq_norms), color='r', linestyle='--',
                    label=f'Mean: {np.mean(dq_norms):.4f}')
    axes[1].legend()

    plt.suptitle(f'DLS IK: target={target}, error={err:.2e}, {n_iter} iters')
    plt.tight_layout()
    plt.show()

    print(f"λ={damping:.3f}: error={err:.2e}, {n_iter} iters, mean|dq|={np.mean(dq_norms):.4f}")

# 手动测试几个 λ 值
for lam in [0.0, 0.01, 0.1, 0.5]:
    try:
        q_sol, n_iter, path, _ = solve_ik(np.array([2.0, 0.0]), q0=np.array([0.5, 1.5]),
                                           damping=lam, max_iter=2000)
        err = np.linalg.norm(np.array([2.0, 0.0]) - forward_kinematics(q_sol))
        dq_mean = np.mean([np.linalg.norm(path[i+1]-path[i]) for i in range(len(path)-1)])
        print(f"λ={lam:.3f}: error={err:.2e}, {n_iter:4d} iters, mean|dq|={dq_mean:.4f}")
    except Exception as e:
        print(f"λ={lam:.3f}: FAILED — {str(e)[:60]}")

# %% [markdown]
# ### 🎮 交互式 DLS 调参 (ipywidgets)
#
# 如果安装了 `ipywidgets`，运行下面的 cell 获得交互式 slider：
# - **damping λ**: 拖到 0 看纯伪逆的狂暴，拖到 0.5 看强阻尼的平滑
# - **target x**: 改变目标远近，越远越容易碰到奇异点

# %%
if HAS_WIDGETS:
    widgets.interact(
        run_ik_interactive,
        damping=widgets.FloatSlider(value=0.1, min=0.0, max=1.0, step=0.01,
                                     description='Damping λ'),
        target_x=widgets.FloatSlider(value=2.0, min=0.0, max=2.0, step=0.1,
                                      description='Target X'),
        target_y=widgets.FloatSlider(value=0.0, min=-2.0, max=2.0, step=0.1,
                                      description='Target Y'),
    )
else:
    print("安装 ipywidgets 启用交互式 slider: pip install ipywidgets")

# %% [markdown]
# ---
#
# ## 评分标准
#
# | 部分 | 分值 | 要求 |
# |------|------|------|
# | A — Jacobian 推导 | 15 | 解析表达式与数值梯度一致 (atol=1e-5) |
# | B — IK 求解器 | 25 | 能从随机初始位姿收敛到目标，误差 < 1e-6 |
# | C — 奇异点分析 | 10 | 正确识别奇异位型并对比 DLS 效果 |
#
# ---
#
# ## 🎯 关键收获
#
# 1. **伪逆 IK 是所有基于 Jacobian 的 IK 方法的起点**——Module 3.3 中的 DLS、QP-based IK、层次化 IK 都是在这个基础上发展出来的
# 2. **奇异值 $\sigma_i$ 不是抽象数学**——它直接告诉你"沿这个方向移动末端需要多大的关节速度"
# 3. **DLS 的阻尼 $\lambda$ 是工程权衡**——太大精度低，太小关节速度爆炸。实践中需要根据任务调参
# 4. **可复用的价值**——你在这里实现的 `solve_ik` 在后续模块中会反复出现，从 2-DOF 扩展到 7-DOF
#
# > ⏭ 本模块结束。接下来：Module 1.2（数值优化）— 当 IK 不够时，你需要基于优化的方法。
