# %% [markdown]
# # Module 3.1 — 独立练习：旋转转换大师挑战
#
# ## 问题陈述
#
# 本练习要求你独立完成以下任务，不依赖任何外部旋转库（如 `scipy.spatial.transform`）。
#
# ### Part A: 旋转表示全转换器 (40 分)
#
# 实现一个 `RotationConverter` 类，支持 4 种表示之间的任意方向转换：
# - 旋转矩阵 (3×3)
# - 欧拉角 ZYX (RPY, radians)
# - 轴角 (axis + angle)
# - 四元数 [w, x, y, z]
#
# 必须通过交替转换往返测试。
#
# ### Part B: SE(3) 链构建器 (30 分)
#
# 给定一个 DH 参数表，实现：
# 1. 计算所有中间坐标系变换
# 2. 计算末端执行器相对于基座的位姿
# 3. 计算从末端执行器到基座的逆变换
#
# ### Part C: 四元数 SLERP + 轨迹生成 (30 分)
#
# 实现 SLERP，并用它生成从起始姿态到目标姿态的平滑轨迹。
#
# > 预计: 1.5 h

# %%
import numpy as np
import math
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)
print('Good luck! Write everything from scratch below.')


# %% [markdown]
# ---
#
# ## Part A: RotationConverter (40 分)
#
# ### 要求
#
# 1. 实现 4 种表示之间的所有转换（至少 6 个核心函数）
# 2. 所有转换必须通过行列式 = +1 和正交性检查（对旋转矩阵）
# 3. 往返测试：R → euler → R 误差 < 1e-8
# 4. 四元数 → 旋转矩阵 → 四元数 误差 < 1e-8（注意双覆盖：$q$ vs $-q$）
#
# ### 提示
#
# 建议先实现一个内部表示（如旋转矩阵），所有转换都通过旋转矩阵中转——虽然效率不是最优，但逻辑最清晰。

# %%
class RotationConverter:
    """统一的旋转表示转换器。内部使用旋转矩阵作为枢纽。"""
    
    def __init__(self):
        pass
    
    # ── 帮助函数 ──
    @staticmethod
    def _skew(v):
        """TODO: 反对称矩阵"""
        pass
    
    @staticmethod
    def _unskew(V):
        """TODO: 从反对称矩阵提取向量"""
        pass
    
    # ── 欧拉角 ↔ 旋转矩阵 ──
    @staticmethod
    def euler_to_rotmat(euler):
        """ZYX 内旋 (RPY) → 3×3 R"""
        pass
    
    @staticmethod
    def rotmat_to_euler(R):
        """3×3 R → ZYX 内旋"""
        pass
    
    # ── 轴角 ↔ 旋转矩阵 ──
    @staticmethod
    def axis_angle_to_rotmat(axis, angle=None):
        """支持向量形式 (ω) 和 (axis, angle) 两种调用"""
        pass
    
    @staticmethod
    def rotmat_to_axis_angle(R):
        """返回 (axis_unit, angle_rad)"""
        pass
    
    # ── 四元数 ↔ 旋转矩阵 ──
    @staticmethod
    def quat_to_rotmat(q):
        """Hamilton quaternion [w,x,y,z] → 3×3 R"""
        pass
    
    @staticmethod
    def rotmat_to_quat(R):
        """3×3 R → Hamilton quaternion [w,x,y,z]"""
        pass
    
    # ── 跨表示转换（速记） ──
    def euler_to_quat(self, euler):
        """欧拉角 → 四元数"""
        return self.rotmat_to_quat(self.euler_to_rotmat(euler))
    
    def quat_to_euler(self, q):
        """四元数 → 欧拉角"""
        return self.rotmat_to_euler(self.quat_to_rotmat(q))

print('RotationConverter skeleton defined. Fill in all TODOs.')

# %%
# ── 测试 Part A ──
rc = RotationConverter()

# Test 1: Euler → Rotmat → Euler round-trip
print('=== Part A Tests ===\n')
for angles in [(0,0,0), (10,20,30), (-45,60,-30), (0,89.9,0)]:
    euler = np.radians(angles)
    R = rc.euler_to_rotmat(euler)
    euler_back = rc.rotmat_to_euler(R)
    err = np.max(np.abs(euler - euler_back))
    status = '✓' if err < 1e-8 else '✗'
    print(f'  {status} euler={angles}: error={err:.2e}')

# Test 2: Quaternion → Rotmat → Quaternion
print()
for axis, angle_deg in [([1,0,0], 45), ([0,1,0], 90), ([0,0,1], 120)]:
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    angle = math.radians(angle_deg)
    q = np.array([math.cos(angle/2), *(math.sin(angle/2) * axis)])
    R = rc.quat_to_rotmat(q)
    q_back = rc.rotmat_to_quat(R)
    # q and -q are the same rotation
    err = min(np.linalg.norm(q - q_back), np.linalg.norm(q + q_back))
    status = '✓' if err < 1e-8 else '✗'
    print(f'  {status} quat {angle_deg}° about {axis}: error={err:.2e}')

# Test 3: Axis-angle → Rotmat → Axis-angle
print()
for omega in [np.array([0.3, 0.0, 0.0]), np.array([0.0, 0.6, 0.0]), np.array([0.2, 0.4, 0.6])]:
    R = rc.axis_angle_to_rotmat(omega)
    axis_back, angle_back = rc.rotmat_to_axis_angle(R)
    omega_back = angle_back * axis_back
    err = np.linalg.norm(omega - omega_back)
    status = '✓' if err < 1e-8 else '✗'
    print(f'  {status} ω={omega}: error={err:.2e}')

# Test 4: Orthogonality check
R = rc.euler_to_rotmat(np.radians([15, 30, 45]))
print(f'\n  det(R) = {np.linalg.det(R):.6f} (must be +1)')
print(f'  RᵀR ≈ I? {np.allclose(R.T @ R, np.eye(3))}')

# %% [markdown]
# ---
#
# ## Part B: SE(3) 链构建器 (30 分)
#
# ### 场景
#
# 一个 6-DOF 机械臂（简化自 UR5e）的 DH 参数如下。实现正运动学。

# %%
# UR5e 简化的 DH 参数 (Craig 修改版) — 零位 θ = 0
UR5E_DH = np.array([
    [0.0,    math.pi/2,  0.1625,  0.0],   # Joint 1
    [-0.425, 0.0,        0.0,     0.0],   # Joint 2
    [-0.3922, 0.0,       0.0,     0.0],   # Joint 3
    [0.0,    math.pi/2,  0.1333,  0.0],   # Joint 4
    [0.0,   -math.pi/2,  0.0997,  0.0],   # Joint 5
    [0.0,    0.0,        0.0996,  0.0],   # Joint 6
])

# TODO: FK 实现
class RobotKinematics:
    def __init__(self, dh_params):
        """存储 DH 参数表"""
        self.dh_params = np.asarray(dh_params)
    
    def fk(self, joint_angles):
        """
        给定关节角（list），返回末端执行器位姿 T_{0,N} ∈ SE(3)。
        
        joint_angles: (N,) 弧度数组
        
        Returns:
            T_end: (4, 4) 齐次变换矩阵
        """
        # 复制 DH 参数，用给定关节角替代 θ 列
        dh = self.dh_params.copy().astype(float)
        for i, theta in enumerate(joint_angles):
            dh[i, 3] = theta
        
        # TODO: 用 dh_to_se3 计算正运动学
        pass
    
    def fk_all_frames(self, joint_angles):
        """返回所有中间坐标系 T_{0,i} for i=1..N"""
        pass
    
    def end_effector_pose(self, joint_angles):
        """返回 (position_3d, rotation_matrix_3x3)"""
        pass

robot = RobotKinematics(UR5E_DH)
print(f'UR5e: {len(UR5E_DH)} joints loaded.')

# %%
# Part B 测试
print('=== Part B Tests ===\n')

# Test 1: Zero configuration
q_zero = np.zeros(6)
# T_zero = robot.fk(q_zero)
# print(f'零位末端位置: ...')
# print(f'末端在可达空间内? {np.linalg.norm(T_zero[:3,3]) < 1.0}')

# Test 2: Joint 1 旋转 90°
q1 = np.array([math.pi/2, 0, 0, 0, 0, 0])
# T1 = robot.fk(q1)
# print(f'Joint 1 @ 90°: 末端位置 = ... (应该在 y 方向偏移)')

# Test 3: All intermediate frames
# frames = robot.fk_all_frames(q_zero)
# print(f'FK 生成 {len(frames)} 个中间帧')
print('Implement FK and uncomment tests.')


# %% [markdown]
# ---
#
# ## Part C: SLERP 轨迹生成 (30 分)
#
# ### 任务
#
# 实现 SLERP，并用它从起始姿态生成到目标姿态的平滑角位移轨迹。绘制角速度曲线验证其恒定性。

# %%
# TODO: SLERP 实现
def slerp(q0, q1, t):
    """
    球面线性插值
    
    Args:
        q0, q1: Hamilton 单位四元数 [w, x, y, z]
        t: 插值参数 ∈ [0, 1]
    
    Returns:
        插值后的单位四元数
    """
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    
    cos_omega = np.dot(q0, q1)
    
    # 走短路径
    if cos_omega < 0.0:
        q1 = -q1
        cos_omega = -cos_omega
    
    # 小角度线性近似
    if cos_omega > 0.9995:
        result = (1 - t) * q0 + t * q1
        return result / np.linalg.norm(result)
    
    omega = math.acos(cos_omega)
    # TODO: 用 sin((1-t)ω)/sin(ω) 和 sin(tω)/sin(ω) 组合
    pass


def generate_slerp_trajectory(q_start, q_end, n_points=50):
    """生成 SLERP 轨迹的 n 个等间隔采样点"""
    # TODO: 返回 (n_points, 4) 四元数数组
    pass

print('Implement slerp and generate_slerp_trajectory.')

# %%
# Part C 测试
print('=== Part C Tests ===\n')

# 起始姿态: identity
q_start = np.array([1.0, 0.0, 0.0, 0.0])
# 目标姿态: 90° about z-axis
q_end = np.array([math.cos(math.pi/4), 0.0, 0.0, math.sin(math.pi/4)])

# Test 1: SLERP midpoint
# q_mid = slerp(q_start, q_end, 0.5)
# 预期: 45° about z-axis
# q_expected = np.array([math.cos(math.pi/8), 0.0, 0.0, math.sin(math.pi/8)])
# print(f'SLERP midpoint correct? {np.allclose(q_mid, q_expected, atol=1e-10)}')

# Test 2: Trajectory generation
# traj = generate_slerp_trajectory(q_start, q_end, 50)
# print(f'Trajectory shape: {traj.shape} (expected (50, 4))')

# Test 3: Visualize angular velocity
# angles = []
# for i in range(len(traj) - 1):
#     # 用四元数差计算角位移
#     dq = quat_multiply(traj[i+1], quat_conjugate(traj[i]))
#     angle = 2 * math.acos(np.clip(abs(dq[0]), 0, 1))
#     angles.append(angle)
# print(f'\n角速度恒定性: mean={np.mean(angles):.6f}, std={np.std(angles):.2e}')
# print('std 应该接近于 0 — SLERP 保证恒定角速度')
print('Implement functions and uncomment tests.')

# %% [markdown]
# ---
#
# ## 评分标准
#
# | 部分 | 分值 | 通过条件 |
# |------|------|---------|
# | A — 欧拉角 ↔ 旋转矩阵 | 10 | 往返误差 < 1e-8，含万向节锁附近 |
# | A — 轴角 ↔ 旋转矩阵 | 10 | Rodrigues 公式正确实现，往返通过 |
# | A — 四元数 ↔ 旋转矩阵 | 10 | 往返通过（正确处理双覆盖） |
# | A — 跨表示转换 | 10 | euler→quat→euler 往返通过 |
# | B — DH → FK | 10 | 零位末端位姿合理 |
# | B — FK 中间帧 | 10 | 所有中间坐标系正确 |
# | B — 末端位姿提取 | 10 | position + rotation_matrix 正确 |
# | C — SLERP 实现 | 15 | 中点正确，短路径选择正确 |
# | C — 轨迹 + 角速度验证 | 15 | 生成轨迹角速度恒定 (std ≈ 0) |
# | **总计** | **100** | |
#
# > 完成本练习后，你应该能回答："机器人学中为什么需要 4 种不同的旋转表示？各自在什么场景下最优？"
