# %% [markdown]
# # Module 3.3 — 独立练习：UR5 IK 求解 + 轨迹跟踪
#
# ## 问题陈述
#
# ### Part A: DLS IK 收敛分析 (35 分)
#
# 1. 随机生成 100 个目标位姿（从 UR5 FK 生成）
# 2. 对每个目标从零初始猜测用 DLS 求解
# 3. 绘制：迭代次数直方图、误差收敛曲线、成功率
# 4. 分析失败案例
#
# ### Part B: 笛卡尔直线轨迹跟踪 (30 分)
#
# 1. 在笛卡尔空间中定义一条直线（起点 → 终点）
# 2. 将直线离散化为 50 个路径点
# 3. 用 DLS IK 串行求解每个路径点（以前一个解为初始猜测）
# 4. 可视化关节轨迹 + 位置误差
#
# ### Part C: 零空间避障 (35 分)
#
# 1. 在 7-DOF iiwa 的工作空间中放置一个障碍物
# 2. 实现零空间避障：主任务 = 跟踪直线，次级任务 = 远离障碍物
# 3. 可视化：最短距离 vs 时间
#
# > 预计: 1.5 h

# %%
import numpy as np, math, sys, os
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', 'code', 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', '..', 'module_01_spatial_motion', 'code', 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', '..', 'module_02_forward_kinematics', 'code', 'src'))
from ik_numerical import DampedLeastSquaresIK, null_space_project, joint_center_attraction, pose_error_twist
from robot_models import get_ur5_dh_fk, get_ur5_poe_fk, get_iiwa_dh_fk, get_iiwa_poe_fk
from se3 import se3_get_translation, se3_from_rot_trans, se3_transform_point
print('Ready.')

# %% [markdown]
# ---
# ## Part A: DLS 收敛分析 (35 分)

# %%
fk_dh = get_ur5_dh_fk()
fk_poe = get_ur5_poe_fk()
solver = DampedLeastSquaresIK(fk_dh.fk, fk_poe.space_jacobian, 6, damping=0.5)

# TODO: 100 个随机目标 → IK → 记录迭代次数、误差
np.random.seed(42)
n_trials = 100
iterations = []
errors = []
successes = 0

for trial in range(n_trials):
    q_target = np.random.uniform(-np.pi, np.pi, 6)
    T_target = fk_dh.fk(q_target)
    q_solved, ok = solver.solve(T_target, np.zeros(6), max_iter=200, tol_trans=1e-3, tol_rot=1e-3)
    # YOUR CODE HERE: record iterations, error, success

print(f'Success rate: {successes}/{n_trials}')
print('Implement and complete analysis.')

# %% [markdown]
# ---
# ## Part B: 笛卡尔直线轨迹 (30 分)

# %%
# 定义直线: 从零位 EE 位置平移 20 cm
T_start = fk_dh.fk(np.zeros(6))
p_start = se3_get_translation(T_start)
p_end = p_start + np.array([0.2, 0.0, 0.0])  # +20 cm along X

n_waypoints = 50
q_traj = [np.zeros(6)]  # start at zero config

# TODO: 对每个路径点，用 DLS IK 求解（以前一个解为初始猜测）
for i in range(n_waypoints):
    alpha = (i + 1) / n_waypoints
    p_wp = (1 - alpha) * p_start + alpha * p_end  # linear interpolation
    T_wp = se3_from_rot_trans(T_start[:3,:3], p_wp)  # keep orientation
    # YOUR CODE HERE: solver.solve(T_wp, q_traj[-1])
    pass

print('Implement Cartesian trajectory tracking.')

# %% [markdown]
# ---
# ## Part C: 零空间避障 (35 分)

# %%
# 7-DOF iiwa
iiwa_fk = get_iiwa_dh_fk()
iiwa_poe = get_iiwa_poe_fk()

# 障碍物在 (0.5, 0.2, 0.3)
obs_pos = np.array([0.5, 0.2, 0.3])
obs_radius = 0.1

# TODO: 实现带避障的 DLS IK
# dq_total = J^+ e + N @ dq_avoid
# 其中 dq_avoid 将臂推离障碍物

print('Implement null-space obstacle avoidance.')
print('\nBonus: 绘制最短距离 vs 迭代步数。')

# %% [markdown]
# ---
# ## 评分标准
#
# | 部分 | 分值 | 通过条件 |
# |------|------|---------|
# | A — 收敛统计 | 15 | 成功率 > 80%, 平均迭代 < 50 |
# | A — 可视化 | 10 | 直方图 + 误差曲线 |
# | A — 分析 | 10 | 解释失败原因 |
# | B — 轨迹求解 | 15 | 50 个路径点全部解出 |
# | B — 可视化 | 15 | 关节轨迹 + 位置误差图 |
# | C — 避障实现 | 20 | dq_avoid 投影到零空间 |
# | C — 可视化 | 15 | 距离 vs 时间图 |
# | **总计** | **100** | |
#
# > 完成本练习后，你应该能回答：「为什么 DLS 是通用 IK 的首选方法？什么情况下你需要解析 IK？」
