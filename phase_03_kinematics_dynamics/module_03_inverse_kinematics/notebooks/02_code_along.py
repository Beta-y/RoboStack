# %% [markdown]
# # Module 3.3 — 跟练：从零实现 IK 求解器
#
# ## 学习目标
#
# 亲手实现：
# 1. **Twist 误差** — $e = \log(T_{des} \cdot T_{cur}^{-1})^\vee$
# 2. **Newton-Raphson IK** — $dq = J^+ \cdot e$
# 3. **DLS IK** — $(J^T J + \lambda^2 I)^{-1} J^T e$
# 4. **零空间投影** — 次级任务
#
# > 看到 🔮 先预测，看到 TODO 先自己写

# %%
import numpy as np, math, sys, os
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', '..', 'module_01_spatial_motion', 'code', 'src'))
from se3 import se3_exp, se3_log, se3_inverse, se3_compose, se3_get_translation
from rotation import rotmat_to_rotation_vector
print('Ready.')


# %% [markdown]
# ---
# ## Part 1: Twist 误差
#
# $$e(T_{cur}, T_{des}) = \log(T_{des} \cdot T_{cur}^{-1})^\vee \in \mathbb{R}^6$$

# %%
# TODO: Twist 误差
def twist_error(T_cur, T_des):
    """e = log(T_des · T_cur^{-1})^vee"""
    # YOUR CODE HERE (~2 lines)
    # T_err = se3_compose(T_des, se3_inverse(T_cur))
    # return se3_log(T_err)
    pass

# Test: identity → should return 0
print('Implement twist_error.')


# %% [markdown]
# ---
# ## Part 2: Newton-Raphson IK
#
# $$q_{k+1} = q_k + \alpha \cdot J^+ e$$

# %%
# TODO: Newton-Raphson IK
def newton_raphson_ik(fk_fn, jac_fn, T_target, q0, n_joints,
                       max_iter=100, tol=1e-4, alpha=1.0):
    """NR IK 迭代"""
    q = np.asarray(q0, dtype=float).ravel().copy()
    for i in range(max_iter):
        T_cur = fk_fn(q)
        # TODO: e = twist_error(T_cur, T_target)
        e = None  # YOUR CODE HERE
        if np.linalg.norm(e) < tol:
            return q, True, i+1
        J = jac_fn(q)
        # TODO: dq = alpha * J^+ e  (use np.linalg.lstsq)
        dq = None  # YOUR CODE HERE
        q = q + dq
    return q, False, max_iter

print('Implement newton_raphson_ik.')


# %% [markdown]
# <details><summary>🔒 提示 — NR 步骤</summary>
#
# ```python
# e = twist_error(T_cur, T_target)
# dq, _, _, _ = np.linalg.lstsq(J, e, rcond=None)
# q = q + alpha * dq
# ```
# </details>

# %% [markdown]
# ---
# ## Part 3: DLS IK
#
# $$dq = (J^T J + \lambda^2 I)^{-1} J^T e$$

# %%
# TODO: DLS IK
def dls_ik(fk_fn, jac_fn, T_target, q0, n_joints,
           max_iter=100, tol=1e-4, lam=0.5):
    """DLS IK 迭代"""
    q = np.asarray(q0, dtype=float).ravel().copy()
    for i in range(max_iter):
        T_cur = fk_fn(q)
        e = twist_error(T_cur, T_target)  # reuse from above
        if np.linalg.norm(e) < tol:
            return q, True, i+1
        J = jac_fn(q)
        m, n = J.shape
        # TODO: 根据 m 和 n 的大小选择效率最高的公式
        if m <= n:
            # dq = J^T · (J·J^T + λ²I)^{-1} · e
            A = J @ J.T + lam**2 * np.eye(m)
            # YOUR CODE HERE
            pass
        else:
            # dq = (J^T·J + λ²I)^{-1} · J^T · e
            A = J.T @ J + lam**2 * np.eye(n)
            # YOUR CODE HERE
            pass
    return q, False, max_iter

print('Implement dls_ik.')


# %% [markdown]
# ---
# ## Part 4: 零空间次级任务
#
# $$dq = J^+ e + N \cdot dq_{sec}$$  $$N = I - J^+ J$$

# %%
# TODO: 零空间投影 + 关节中心吸引
def null_space_project(J, dq_secondary):
    """N = I - J^+·J, 返回 N·dq_sec"""
    m, n = J.shape
    # J_pinv = lstsq(J, I_m)
    J_pinv = np.linalg.lstsq(J, np.eye(m), rcond=None)[0]
    # YOUR CODE HERE: N = I - J_pinv @ J, return N @ dq_sec
    pass


def joint_center_attraction(q, limits, gain=0.1):
    """dq 指向关节范围的中间位置"""
    mid = (limits[:,0] + limits[:,1]) / 2
    rng = limits[:,1] - limits[:,0] + 1e-8
    # YOUR CODE HERE: return -gain * (q - mid) / rng
    pass

print('Implement null_space_project and joint_center_attraction.')

# %% [markdown]
# ### 🧪 实验区
#
# | 实验 | 操作 | 观察 |
# |------|------|------|
# | λ 扫描 | λ=0.01, 0.1, 1.0, 10 | 收敛速度 vs 稳定性 |
# | NR vs DLS at 奇异 | 全伸直臂 → 微小位姿差 | NR 发散, DLS 稳定 |
# | 零空间次级任务 | 关节限位吸引 → n=7 | 主任务不受影响 |
# | 随机初始猜测 | 100 个 q0 → IK success rate | DLS 鲁棒性 |

# %% [markdown]
# ---
# ## 本课小结
#
# - [ ] 我亲手实现了 twist 误差（SE(3) log）
# - [ ] 我亲手实现了 Newton-Raphson IK
# - [ ] 我亲手实现了 DLS IK（两种公式自动选择）
# - [ ] 我亲手实现了零空间投影
# - [ ] 我亲手实现了关节中心吸引
#
# > 下一课: [03_exercise.ipynb](./03_exercise.ipynb) — UR5 IK 完整实现 + 轨迹跟踪
