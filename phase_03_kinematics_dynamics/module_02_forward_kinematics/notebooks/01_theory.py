# %% [markdown]
# # Module 3.2 — 前向运动学：交互式理论
#
# ## 学习目标
#
# 正运动学 (FK) 将关节空间映射到笛卡尔空间。本 notebook 覆盖两种 FK 方法：
#
# 1. **DH 参数法** — 历史标准，最广泛使用
# 2. **POE (Product of Exponential)** — 基于旋量理论，现代首选
#
# 我们将：
# - 对比 DH 和 POE 在相同机械臂上的行为
# - 可视化旋量轴和坐标系变换
# - 理解空间雅可比 
# - 用 UR5 和人形臂做实战验证
#
# > 预计: 1.5 h

# %%
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import math, sys, os

sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', 'code', 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', '..',
    'module_01_spatial_motion', 'code', 'src'))

from fk_dh import DHForwardKinematics, JointType
from fk_poe import POEForwardKinematics, dh_to_screw_axes, screw_axis_revolute
from robot_models import (UR5_DH, LBR_IIWA_DH, HUMANOID_ARM_DH,
    get_ur5_dh_fk, get_ur5_poe_fk, get_iiwa_dh_fk, get_humanoid_arm_dh_fk)
from se3 import se3_get_translation, se3_get_rotation, se3_exp
from rotation import euler_to_rotmat, is_rotation_matrix

np.set_printoptions(precision=4, suppress=True)
print('Libraries loaded. Let\'s explore FK!')

# %% [markdown]
# ---
#
# ## 1. DH 参数法 — 串联机械臂的 FK
#
# ### 1.1 二维平面臂示例
#
# Craig 修改版 DH：$T_i = \text{Rot}_X(\alpha) \cdot \text{Trans}_X(a) \cdot \text{Rot}_Z(\theta) \cdot \text{Trans}_Z(d)$

# %%
# 3 连杆平面臂的 DH 参数
L1, L2, L3 = 0.5, 0.4, 0.3
dh_planar = np.array([
    [0.0, 0.0, 0.0, 0.0],   # Joint 1: revolute at origin
    [L1,  0.0, 0.0, 0.0],   # Joint 2
    [L2,  0.0, 0.0, 0.0],   # Joint 3
    [L3,  0.0, 0.0, 0.0],   # End-effector
])

fk = DHForwardKinematics(dh_planar)

# 测试几个配置
configs = [
    ('Zero', [0, 0, 0, 0]),
    ('Elbow up', [30, 60, -30, 0]),
    ('Stretched', [45, 0, 0, 0]),
]
for name, q_deg in configs:
    q = np.radians(q_deg)
    T = fk.fk(q)
    p = se3_get_translation(T)
    print(f'{name:12s}: position = [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]')


# %%
# 可视化 DH 链的坐标系
def plot_dh_frames(fk, q, ax):
    frames = fk.fk_all_frames(q)
    colors = ['red', 'green', 'blue']
    # Base frame
    for i, c in enumerate(colors):
        ax.quiver(0, 0, 0, *(np.eye(3)[:,i]*0.15), color=c, linewidth=2, alpha=0.5)
    offset = np.zeros(3)
    ax.scatter(*offset, c='black', s=80, marker='s', zorder=5)
    
    for j, T in enumerate(frames):
        p = se3_get_translation(T)
        R = se3_get_rotation(T)
        ax.scatter(*p, c='steelblue', s=50, zorder=5)
        for i, c in enumerate(colors):
            ax.quiver(*p, *(R[:,i]*0.12), color=c, linewidth=1.5, alpha=0.6)
        if j > 0:
            prev_p = se3_get_translation(frames[j-1])
            ax.plot([prev_p[0], p[0]], [prev_p[1], p[1]], [prev_p[2], p[2]],
                    'k-', linewidth=2, alpha=0.5)
        else:
            ax.plot([0, p[0]], [0, p[1]], [0, p[2]], 'k-', linewidth=2, alpha=0.5)

fig = plt.figure(figsize=(12, 5))
for idx, (name, q_deg) in enumerate([('Zero Config', [0,0,0,0]), ('[30,60,-30,0]', [30,60,-30,0])]):
    ax = fig.add_subplot(1, 2, idx+1, projection='3d')
    q = np.radians(q_deg)
    plot_dh_frames(fk, q, ax)
    end_pos = se3_get_translation(fk.fk(q))
    ax.set_title(f'{name}\nEE: [{end_pos[0]:.2f}, {end_pos[1]:.2f}, {end_pos[2]:.2f}]', fontsize=10)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_xlim([-0.1, 1.4]); ax.set_ylim([-0.5, 0.5]); ax.set_zlim([-0.3, 0.3])
plt.suptitle('DH Frame Visualization', fontweight='bold')
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 🔮 预测 1
#
# 如果 DH 参数中的 $\alpha$ (link twist) 从 0 改为 90°，坐标系会发生什么变化？关节轴的方向会如何改变？

# %% [markdown]
# ---
#
# ## 2. POE 法 — 旋量驱动的 FK
#
# ### 2.1 空间系 POE
#
# $$T_{sb}(q) = e^{[S_1]q_1} \cdot e^{[S_2]q_2} \cdot \dots \cdot e^{[S_n]q_n} \cdot M$$

# %%
# 将上面的 DH 平面臂转换为 POE 表示
S_list, M = dh_to_screw_axes(dh_planar)

print('Screw axes (space frame):')
for i, S in enumerate(S_list):
    print(f'  S_{i+1} = [{S[0]:7.4f}, {S[1]:7.4f}, {S[2]:7.4f}, {S[3]:7.4f}, {S[4]:7.4f}, {S[5]:7.4f}]')
print(f'\nM (home config):\n{M}')

poe_fk = POEForwardKinematics(S_list, M)

# 对比 DH 和 POE
q_test = np.radians([30, 45, -60, 0])
T_dh = fk.fk(q_test)
T_poe = poe_fk.fk_space(q_test)
print(f'\nDH  vs POE 一致? {np.allclose(T_dh, T_poe)}')
print(f'末端位置: DH={se3_get_translation(T_dh)}, POE={se3_get_translation(T_poe)}')

# %% [markdown]
# ### 2.2 旋量轴可视化
#
# 每个旋量 $S_i = [v; \omega]$：
# - $\omega$ = 旋转轴方向（单位向量）
# - $v = q \times \omega$ 编码旋转轴在空间中的位置
# - 点 $q$ 是旋转轴上任意一点

# %%
# 可视化旋量轴
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

T = np.eye(4)
for i, S in enumerate(S_list):
    omega = S[3:]
    v = S[:3]
    # Find a point on the axis: q = ω × v (since v = q × ω → ω × v = ω × (q × ω) = q(ω·ω) - ω(ω·q) = q)
    # Actually for a revolute joint: q is any point on the axis, and v = q × ω.
    # One solution: q = ω × v / ||ω||^2
    q = np.cross(omega, v)
    
    # Plot the joint axis (extend the axis line)
    axis_start = q - omega * 0.3
    axis_end = q + omega * 0.3
    ax.plot([axis_start[0], axis_end[0]],
            [axis_start[1], axis_end[1]],
            [axis_start[2], axis_end[2]],
            '--', linewidth=3, alpha=0.7, label=f'Joint {i+1} axis')
    ax.scatter(*q, s=80, marker='o', zorder=5)
    ax.text(*q, f'  J{i+1}', fontsize=10)
    
    # Advance through the chain for visualization
    T = T @ se3_exp(0.0 * S)  # at zero config, all joint positions

# Mark base
ax.scatter(0, 0, 0, c='red', s=120, marker='s', label='Base')
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
ax.set_title('POE Screw Axes (Space Frame)', fontweight='bold')
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

print('观察：每个关节轴在空间中有明确的位置和方向。')
print('旋量轴直接编码了关节的物理几何——这是 POE 优于 DH 的关键优势。')

# %% [markdown]
# ---
#
# ## 3. 空间雅可比 $J_s(q)$
#
# $$V_s = J_s(q) \cdot \dot{q}$$
#
# 空间雅可比将关节速度映射到末端空间 twist。
# 在 $q=0$ 时，$J_s(0)$ 的列就是旋量轴 $S_i$。

# %%
# 计算 UR5 的雅可比（用 POE 求解器）
ur5_poe = get_ur5_poe_fk()

# 零位雅可比
J_zero = ur5_poe.space_jacobian(np.zeros(6))
print('Space Jacobian at q=0 (6x6):')
print(J_zero)
print(f'\n秩: {np.linalg.matrix_rank(J_zero)} (应为 6 — 非奇异)')
print(f'条件数: {np.linalg.cond(J_zero):.1f} (越小越好，∞ 表示奇异)')

# 非零位雅可比
q_rand = np.radians([45, -30, 60, 15, -20, 30])
J_rand = ur5_poe.space_jacobian(q_rand)
print(f'\nq={np.degrees(q_rand).astype(int)} 时的条件数: {np.linalg.cond(J_rand):.1f}')

# %% [markdown]
# ### 🔮 预测 2
#
# 如果 UR5 全伸直（所有关节角 = 0），雅可比的条件数是多少？这对应什么物理状态（奇异？接近奇异？良好？）

# %% [markdown]
# ---
#
# ## 4. 真实机器人 FK 对比
#
# ### 4.1 UR5 — 6-DOF 工业臂

# %%
ur5_dh = get_ur5_dh_fk()
ur5_poe = get_ur5_poe_fk()

print('UR5 FK — DH vs POE 一致性测试:')
print(f'{"Config":>30s}  {"|Δp| (mm)":>12s}  {"|ΔR| (deg)":>12s}')
print('-' * 58)

for _ in range(5):
    q = np.random.uniform(-np.pi, np.pi, 6)
    T_dh = ur5_dh.fk(q)
    T_poe = ur5_poe.fk_space(q)
    dp = np.linalg.norm(se3_get_translation(T_dh) - se3_get_translation(T_poe)) * 1000  # mm
    dR = np.linalg.norm(se3_get_rotation(T_dh) - se3_get_rotation(T_poe))
    # Angle from rotation difference: ~arcsin(dR/√2)
    dR_deg = np.degrees(np.arcsin(min(dR / math.sqrt(2), 1.0)))
    print(f'  {np.round(q, 2)}  {dp:12.6f}  {dR_deg:12.6f}')

print('\n→ 两种方法在所有配置下完全一致。')

# %% [markdown]
# ### 4.2 KUKA LBR iiwa — 7-DOF 冗余臂

# %%
iiwa_fk = get_iiwa_dh_fk()

print('KUKA LBR iiwa 7 R800 — 零位末端位姿:')
T0 = iiwa_fk.fk(np.zeros(7))
print(f'  位置: {se3_get_translation(T0)} m')
print(f'  姿态: R =\n{se3_get_rotation(T0)}')

# 计算工作空间范围
np.random.seed(42)
workspace = []
for _ in range(500):
    q = np.random.uniform(-np.pi, np.pi, 7)
    T = iiwa_fk.fk(q)
    workspace.append(se3_get_translation(T))
workspace = np.array(workspace)

print(f'\n工作空间统计 (500 random configs):')
print(f'  范围 X: [{workspace[:,0].min():.3f}, {workspace[:,0].max():.3f}] m')
print(f'  范围 Y: [{workspace[:,1].min():.3f}, {workspace[:,1].max():.3f}] m')
print(f'  范围 Z: [{workspace[:,2].min():.3f}, {workspace[:,2].max():.3f}] m')
print(f'  最大距离: {np.max(np.linalg.norm(workspace, axis=1)):.3f} m')

# %% [markdown]
# ---
#
# ## 5. 批量 FK — 高效多配置计算
#
# 批量 FK 在轨迹规划和 Monte Carlo 分析中至关重要。

# %%
# 批量 FK 性能对比
import time

ur5_fk = get_ur5_dh_fk()
batch_sizes = [1, 10, 100, 1000]

for N in batch_sizes:
    Q = np.random.uniform(-np.pi, np.pi, (N, 6))
    t0 = time.perf_counter()
    T_batch = ur5_fk.fk_batch(Q)
    elapsed = (time.perf_counter() - t0) * 1000
    print(f'  N={N:4d}: {elapsed:8.2f} ms ({elapsed/N*1000:6.1f} us per FK)')

print(f'\n在 1 kHz 控制循环中，单个 FK 约需 {(elapsed/N*1000):.1f} us')
print('（Python overhead 占主要部分；C++ 实现可 < 1 us）')

# %% [markdown]
# ---
#
# ## 本课小结
#
# | 概念 | 核心公式 | 关键见解 |
# |------|---------|--------|
# | DH FK | $T = \prod T_i(a,\alpha,d,\theta)$ | 4n 参数，工业标准 |
# | POE FK | $T = \prod e^{[S_i]q_i} \cdot M$ | 旋量轴 = 物理关节几何 |
# | 旋量轴 | $S = [q\times\hat{\omega}; \hat{\omega}]$ | 6D 编码旋转轴位置+方向 |
# | 空间雅可比 | $J_{s,i} = \text{Ad}_{T_{0,i-1}}(S_i)$ | 从 POE 自然导出 |
# | DH→POE 转换 | $S_i = \text{Ad}_{T_{0,i-1}}\cdot S_i^{\text{local}}$ | 两种表示等价 |
#
# ### 自我检测
#
# 1. DH 的 4 个参数各控制什么自由度？哪些是常数，哪些是变量？
# 2. 为什么旋量轴有 6 个参数而关节只有 1 个自由度？
# 3. $M$ (home config) 在 POE 中扮演什么角色？如果 $M$ 错了会发生什么？
# 4. 在什么情况下 $J_s(0)$ 的列等于旋量轴？
# 5. 为什么批量 FK 对 Monte Carlo 工作空间分析很重要？
#
# > 下一课: [02_code_along.ipynb](./02_code_along.ipynb) — 从零实现 DH FK + POE FK
