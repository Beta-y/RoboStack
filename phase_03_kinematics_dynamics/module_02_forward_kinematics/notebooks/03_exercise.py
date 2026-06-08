# %% [markdown]
# # Module 3.2 — 独立练习：多机器人 FK 求解器
#
# ## 问题陈述
#
# ### Part A: 通用 DH FK 求解器 (35 分)
#
# 实现一个完整的 DH FK 求解器，支持：
# 1. 转动和平动关节
# 2. 所有中间坐标系
# 3. 批量 FK（1000 配置用时 < 10 ms）
# 4. 末端位置 + 姿态提取
#
# ### Part B: UR5e 工作空间分析 (30 分)
#
# 1. 随机采样 10,000 个配置
# 2. 计算每个配置的末端位置
# 3. 绘制工作空间的 2D 投影和 3D 点云
# 4. 识别工作空间边界
#
# ### Part C: 人形臂 FK + 前伸任务 (35 分)
#
# 1. 加载 7-DOF 人形臂模型
# 2. 计算并可视化零位姿态
# 3. 实现"前伸"约束运动（末端沿直线前伸 30 cm）
# 4. 用雅可比伪逆生成关节轨迹（为 Module 3.3 铺垫）
#
# > 预计: 1.5 h

# %%
import numpy as np
import matplotlib.pyplot as plt
import math, sys, os

sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', 'code', 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', '..', 'module_01_spatial_motion', 'code', 'src'))

from fk_dh import DHForwardKinematics
from fk_poe import POEForwardKinematics, dh_to_screw_axes
from robot_models import UR5E_DH, HUMANOID_ARM_DH
from se3 import se3_get_translation, se3_get_rotation, se3_inverse, se3_exp
from rotation import is_rotation_matrix

print('Ready. All FK primitives imported.')


# %% [markdown]
# ---
#
# ## Part A: 通用 DH FK 求解器 (35 分)
#
# ### 要求
#
# 1. 从 DH 参数表创建 FK 求解器
# 2. 支持 `fk_all_frames(q)` — 返回所有中间坐标系
# 3. 支持 `fk_batch(Q)` — 批量计算
# 4. 使用 UR5e 模型测试
#
# ### 评分
#
# - 零位末端位姿正确 (10 分)
# - 所有中间帧正确 (10 分)  
# - 批量 FK 正确 (10 分)
# - 性能：1000 配置 < 50 ms (5 分)

# %%
# TODO: 完成 DH FK 求解器

class CompleteDHFK(DHForwardKinematics):
    """扩展 DH FK，添加更多功能"""
    
    def __init__(self, dh_params):
        super().__init__(dh_params)
    
    def workspace_sample(self, n_samples=1000):
        """随机采样工作空间点"""
        # YOUR CODE HERE — 随机关节角 → FK → 位置
        positions = np.zeros((n_samples, 3))
        for i in range(n_samples):
            q = np.random.uniform(-np.pi, np.pi, self.n_joints)
            # YOUR CODE HERE
            pass
        return positions

print('Implement workspace_sample.')

# %%
# Part A 测试
print('=== Part A Tests ===\n')

fk_ur5e = CompleteDHFK(UR5E_DH)

# Test 1: Zero config
T0 = fk_ur5e.fk(np.zeros(6))
p0 = se3_get_translation(T0)
print(f'1. Zero config position: [{p0[0]:.3f}, {p0[1]:.3f}, {p0[2]:.3f}]')
print(f'   Valid SE(3)? {is_rotation_matrix(se3_get_rotation(T0))}')

# Test 2: All frames
frames = fk_ur5e.fk_all_frames(np.zeros(6))
print(f'2. All frames: {len(frames)} frames generated')
for i, f in enumerate(frames):
    print(f'   Frame {i+1}: pos=[{f[0,3]:.3f}, {f[1,3]:.3f}, {f[2,3]:.3f}]')

# Test 3: Batch FK
import time
Q = np.random.uniform(-np.pi, np.pi, (1000, 6))
t0 = time.perf_counter()
T_batch = fk_ur5e.fk_batch(Q)
elapsed = (time.perf_counter() - t0) * 1000
print(f'3. Batch FK: 1000 configs in {elapsed:.1f} ms')
print(f'   Average: {elapsed/1000:.3f} ms per FK')

# %% [markdown]
# ---
#
# ## Part B: UR5e 工作空间分析 (30 分)
#
# ### 要求
#
# 1. 随机采样 10,000 个配置
# 2. 绘制工作空间 3D 点云
# 3. 绘制 XY 和 XZ 投影
# 4. 标注工作空间边界
# 5. 计算工作空间体积估计
#
# ### 评分
#
# - 3D 点云正确 (10 分)
# - 投影图正确 (10 分)
# - 分析合理 (10 分)

# %%
# TODO: 工作空间分析
print('=== Part B: UR5e Workspace ===\n')

np.random.seed(42)
n_samples = 10000

# 采样配置
Q = np.random.uniform(-np.pi, np.pi, (n_samples, 6))
# YOUR CODE HERE — 批量 FK → 提取所有位置
# positions = ...

print(f'Sampled {n_samples} configurations.')

# 统计
# print(f'X range: [{positions[:,0].min():.3f}, {positions[:,0].max():.3f}] m')
# print(f'Y range: [{positions[:,1].min():.3f}, {positions[:,1].max():.3f}] m')
# print(f'Z range: [{positions[:,2].min():.3f}, {positions[:,2].max():.3f}] m')
# print(f'Reach max: {np.max(np.linalg.norm(positions, axis=1)):.3f} m')

print('Implement and uncomment workspace analysis.')

# %%
# TODO: 可视化工作空间
# fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# 
# # XY projection
# axes[0].scatter(positions[:, 0], positions[:, 1], s=1, alpha=0.3, c='steelblue')
# axes[0].scatter(0, 0, c='red', s=100, marker='s', label='Base')
# axes[0].set_xlabel('X (m)'); axes[0].set_ylabel('Y (m)')
# axes[0].set_title('UR5e Workspace — XY Projection', fontweight='bold')
# axes[0].set_aspect('equal'); axes[0].legend()
# 
# # XZ projection
# axes[1].scatter(positions[:, 0], positions[:, 2], s=1, alpha=0.3, c='darkorange')
# axes[1].scatter(0, 0, c='red', s=100, marker='s', label='Base')
# axes[1].set_xlabel('X (m)'); axes[1].set_ylabel('Z (m)')
# axes[1].set_title('UR5e Workspace — XZ Projection', fontweight='bold')
# axes[1].set_aspect('equal'); axes[1].legend()
# 
# plt.suptitle('UR5e Workspace Analysis', fontsize=14, fontweight='bold')
# plt.tight_layout(); plt.show()
print('Uncomment visualization code.')

# %% [markdown]
# ---
#
# ## Part C: 人形臂 FK + 前伸运动生成 (35 分)
#
# ### 场景
#
# 人形臂从零位（臂自然下垂）前伸 30 cm 到达目标位置。你需要：
# 1. 计算零位末端位姿
# 2. 定义目标位姿（末端前移 30 cm）
# 3. 用雅可比伪逆生成平滑关节轨迹
#
# ### 评分
#
# - 零位和目标位姿正确计算 (10 分)
# - 雅可比伪逆正确实现 (10 分)
# - 轨迹生成 + 收敛可视化 (15 分)

# %%
# 加载人形臂 POE FK
print('=== Part C: Humanoid Arm Reaching ===\n')

S_list, M = dh_to_screw_axes(HUMANOID_ARM_DH)
arm_poe = POEForwardKinematics(S_list, M)

# 零位
q_zero = np.zeros(7)
T_zero = arm_poe.fk_space(q_zero)
p_zero = se3_get_translation(T_zero)
print(f'Zero config EE position: [{p_zero[0]:.3f}, {p_zero[1]:.3f}, {p_zero[2]:.3f}]')

# 目标: 前伸 30 cm (= current pose shifted forward)
# 假设"向前" = base frame +x direction
# p_target = p_zero + [0.3, 0.0, 0.0]
print(f'\nTarget: reach forward 30 cm from current position.')
print('Use Jacobian pseudoinverse to generate joint trajectory.')


# %%
# TODO: 雅可比伪逆轨迹生成

def reach_trajectory(poe_fk, q_start, p_target, n_steps=100, alpha=0.5):
    """用雅可比伪逆生成前伸轨迹
    
    q_traj = [q_start.copy()]
    for step in range(n_steps):
        q_current = q_traj[-1].copy()
        T_current = poe_fk.fk_space(q_current)
        p_current = se3_get_translation(T_current)
        
        # 位置误差
        e_p = p_target - p_current
        if np.linalg.norm(e_p) < 1e-4:
            print(f'Converged at step {step}')
            break
        
        # TODO: 计算雅可比 J
        # J = poe_fk.space_jacobian(q_current)[:3, :]  # position Jacobian only
        
        # TODO: 伪逆 dq = alpha * J^+ @ e_p
        # J_pinv = np.linalg.pinv(J)
        # dq = alpha * J_pinv @ e_p
        
        # q_new = q_current + dq
        # q_traj.append(q_new)
        pass
    
    return np.array(q_traj)

print('Implement reach_trajectory.')


# %%
# 运行前伸轨迹
"""
q_traj = reach_trajectory(arm_poe, q_zero, p_target, n_steps=200)

# 验证最终位置
T_final = arm_poe.fk_space(q_traj[-1])
p_final = se3_get_translation(T_final)
error = np.linalg.norm(p_final - p_target) * 1000  # mm
print(f'Final EE: [{p_final[0]:.3f}, {p_final[1]:.3f}, {p_final[2]:.3f}]')
print(f'Position error: {error:.1f} mm')

# 可视化收敛
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 轨迹
p_traj = np.array([se3_get_translation(arm_poe.fk_space(q)) for q in q_traj])
axes[0].plot(p_traj[:, 0], p_traj[:, 1], 'b-', linewidth=1.5, alpha=0.7)
axes[0].scatter(p_traj[0, 0], p_traj[0, 1], c='green', s=80, marker='o', label='Start')
axes[0].scatter(p_traj[-1, 0], p_traj[-1, 1], c='red', s=80, marker='*', label='End')
axes[0].scatter(p_target[0], p_target[1], c='orange', s=120, marker='x', linewidths=2, label='Target')
axes[0].set_xlabel('X (m)'); axes[0].set_ylabel('Y (m)')
axes[0].set_title('EE Path (XY)', fontweight='bold')
axes[0].set_aspect('equal'); axes[0].legend()

# 误差随步数
errors = [np.linalg.norm(se3_get_translation(arm_poe.fk_space(q)) - p_target) * 1000 for q in q_traj]
axes[1].plot(errors, 'steelblue', linewidth=2)
axes[1].set_xlabel('Step'); axes[1].set_ylabel('Error (mm)')
axes[1].set_title('Convergence', fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.suptitle('Humanoid Arm Reaching', fontweight='bold')
plt.tight_layout(); plt.show()
"""
print('Uncomment and run reach trajectory.')

# %% [markdown]
# ---
#
# ## 评分标准
#
# | 部分 | 分值 | 通过条件 |
# |------|------|---------|
# | A — DH FK 零位 | 10 | 零位位姿正确，符合 UR5e 规格 |
# | A — 中间帧 | 10 | 所有 6 帧正确 |
# | A — 批量 FK | 10 | 1000 配置 < 50 ms |
# | A — 性能 | 5 | 平均每 FK < 0.05 ms |
# | B — 工作空间采样 | 10 | 10,000 个三维点正确 |
# | B — 投影可视化 | 10 | XY 和 XZ 投影清晰 |
# | B — 边界分析 | 10 | 可达范围统计正确 |
# | C — 零位/目标位姿 | 10 | 计算正确 |
# | C — 雅可比伪逆 | 10 | J^+ 正确实现 |
# | C — 运动生成 + 可视化 | 15 | 收敛 < 1 mm, 轨迹图清晰 |
# | **总计** | **100** | |
#
# > 完成本练习后，你应该能回答：「给一个全新的机械臂 CAD，如何快速建立它的 FK 模型？」
