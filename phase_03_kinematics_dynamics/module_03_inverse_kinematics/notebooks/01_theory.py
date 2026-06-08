# %% [markdown]
# # Module 3.3 — 逆运动学：交互式理论
#
# ## 学习目标
#
# 逆运动学 (IK) 是机器人控制的核心——给定目标位姿，找到对应的关节角。
#
# 1. **数值 IK** — Newton-Raphson, DLS (阻尼最小二乘)
# 2. **解析 IK** — Pieper 准则、几何解耦
# 3. **混合方法** — TRAC-IK 风格
# 4. **冗余与零空间** — 7-DOF 的次级任务
#
# > 预计: 1.5 h

# %%
import numpy as np, math, sys, os
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', 'code', 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', '..', 'module_01_spatial_motion', 'code', 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', '..', 'module_02_forward_kinematics', 'code', 'src'))
from ik_numerical import *
from ik_analytical import ur5_ik
from ik_solver import create_ur5_hybrid_solver
from robot_models import get_ur5_dh_fk, get_ur5_poe_fk, get_iiwa_dh_fk, get_iiwa_poe_fk
from se3 import se3_get_translation, se3_get_rotation, se3_from_rot_trans
from rotation import euler_to_rotmat
print('IK libraries loaded.')

# %% [markdown]
# ---
# ## 1. 数值 IK — 雅可比迭代
#
# $$q_{k+1} = q_k + J^+ \cdot e(q_k)$$
#
# 其中 $e = \log(T_{des} \cdot T_{cur}^{-1})^\vee \in \mathbb{R}^6$（twist 误差）。

# %%
fk_dh = get_ur5_dh_fk()
fk_poe = get_ur5_poe_fk()

# 目标配置 → 目标位姿
q_target = np.radians([30, -45, 60, 15, -30, 45])
T_target = fk_dh.fk(q_target)
print(f'Target: q={np.degrees(q_target).astype(int)} deg')
print(f'  Position: {se3_get_translation(T_target)}')

# DLS IK 求解
solver = DampedLeastSquaresIK(fk_dh.fk, fk_poe.space_jacobian, n_joints=6, damping=0.5)
q_solved, success = solver.solve(T_target, np.zeros(6))

print(f'\nSolved: q={np.degrees(q_solved).round(1)} deg')
print(f'  Iterations: {solver.n_iter}')
print(f'  Final error: {solver.error_history[-1]:.2e}')

# %%
# 可视化误差收敛
plt = __import__('matplotlib.pyplot')
plt.figure(figsize=(10, 4))
plt.semilogy(solver.error_history, 'steelblue', linewidth=2)
plt.xlabel('Iteration'); plt.ylabel('Error (||e||)')
plt.title('DLS IK Convergence', fontweight='bold')
plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()
print('观察: 对数尺度 — DLS 呈近线性收敛。')

# %% [markdown]
# ### 🔮 预测 1
#
# 如果初始猜测 $q_0$ 和目标相差很远（如 $q_0$ 全为 0，但目标需要 $q = [\pi, 0, \dots, 0]$），Newton-Raphson 和 DLS 哪个更有可能成功？为什么？

# %% [markdown]
# ---
# ## 2. DLS vs Newton-Raphson — 奇异位型对比

# %%
# 在奇异位型附近的对比
# 全伸直臂 → 接近奇异
q_singular = np.zeros(6)
T_singular = fk_dh.fk(q_singular)
# 扰动目标位姿（微小位移）
T_sing_target = se3_from_rot_trans(euler_to_rotmat([0,0,0.01]), [0.82, -0.27, -0.11])

for name, solver_cls in [('Newton-Raphson', NewtonRaphsonIK), ('DLS', DampedLeastSquaresIK)]:
    try:
        s = solver_cls(fk_dh.fk, fk_poe.space_jacobian, 6)
        if isinstance(s, DampedLeastSquaresIK):
            s.damping = 1.0
        q, ok = s.solve(T_sing_target, q_singular, max_iter=50, tol_trans=1e-3, tol_rot=1e-3)
        print(f'{name:15s}: success={ok}, iters={s.n_iter}, final_err={s.error_history[-1]:.2e}')
    except Exception as ex:
        print(f'{name:15s}: FAILED — {ex}')

# %% [markdown]
# ---
# ## 3. 解析 IK — 几何解耦
#
# Pieper 准则: 最后 3 个关节轴交于一点（球腕） → 可解耦为位置 + 姿态两步。

# %%
q_orig = np.array([0.3, 0.5, 0.7, 0.2, 0.4, 0.6])
T = fk_dh.fk(q_orig)

solutions = ur5_ik(T, q_ref=q_orig)
print(f'找到 {len(solutions)} 组解析解:\n')
for i, q in enumerate(solutions[:4]):
    print(f'  Solution {i+1}: θ={np.degrees(q).round(1).astype(int)} deg')

print(f'\n→ 解析解可作为 DLS 的初始猜测，加速收敛。')

# %% [markdown]
# ---
# ## 4. 混合 IK — TRAC-IK 风格

# %%
hybrid = create_ur5_hybrid_solver(fk_dh, fk_poe)

print('Hybrid IK: 解析 + 数值并行\n')
for _ in range(3):
    q_target = np.random.uniform(-np.pi, np.pi, 6)
    T_target = fk_dh.fk(q_target)
    q, success, method = hybrid.solve(T_target, np.zeros(6))
    err = np.linalg.norm(se3_get_translation(fk_dh.fk(q)) - se3_get_translation(T_target)) * 1000
    print(f'  Method={method:12s} Position error={err:.2f} mm  Success={success}')

# %% [markdown]
# ---
# ## 5. 冗余臂与零空间 — 7-DOF iiwa

# %%
iiwa_fk = get_iiwa_dh_fk()
iiwa_poe = get_iiwa_poe_fk()

q_target = np.array([0.2, -0.3, 0.4, 0.1, -0.2, 0.3, -0.1])
T_target = iiwa_fk.fk(q_target)

# DLS 自动处理冗余
solver = DampedLeastSquaresIK(iiwa_fk.fk, iiwa_poe.space_jacobian, 7, damping=0.5)
q_solved, success = solver.solve(T_target, np.zeros(7), max_iter=300, tol_trans=1e-3, tol_rot=1e-2)

print(f'7-DOF IK: success={success}, iters={solver.n_iter}')
if success:
    dp = np.linalg.norm(se3_get_translation(iiwa_fk.fk(q_solved)) - se3_get_translation(T_target))
    print(f'  Position error: {dp*1000:.2f} mm')
    print(f'  q_diff: {np.linalg.norm(q_solved - q_target):.3f} rad')

# %% [markdown]
# ### 🔮 预测 2
#
# 对于 7-DOF 冗余臂，当 DLS 求解成功时，解的 $q$ 可能与目标 $q$ 完全不同——为什么这仍然是正确的？这与 6-DOF 非冗余臂有何本质区别？

# %% [markdown]
# ---
# ## 本课小结
#
# | 方法 | 核心公式 | 适用场景 |
# |------|---------|--------|
# | Newton-Raphson | $dq = J^+ e$ | 良好配置、快速收敛 |
# | DLS | $dq = (J^T J + \lambda^2 I)^{-1} J^T e$ | 奇异附近、冗余臂 |
# | 解析 IK | 几何解耦 | 6-DOF 球腕臂 |
# | Hybrid | 解析 + 数值并行 | 生产级 IK |
# | 零空间 | $dq = J^+ e + N \cdot dq_{sec}$ | 冗余臂次级任务 |
#
# ### 自我检测
#
# 1. DLS 的 $\lambda$ 参数起什么作用？$\lambda \to 0$ 和 $\lambda \to \infty$ 时分别退化成什么？
# 2. 为什么解析 IK 通常比数值 IK 快？在什么情况下你仍然需要数值 IK？
# 3. 7-DOF 臂的零空间维度是多少？能容纳几个次级任务？
# 4. 如果雅可比的条件数 > 100，你应该用什么 IK 方法？
#
# > 下一课: [02_code_along.ipynb](./02_code_along.ipynb) — 从零实现 IK 求解器
