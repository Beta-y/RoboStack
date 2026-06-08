# %% [markdown]
# # Module 3.1 — 空间运动描述：交互式理论
#
# ## 学习目标
#
# 机器人学中，**位姿 (pose)** = **位置 (position)** + **姿态 (orientation)**。本 notebook 建立描述三维空间刚体运动的数学基础。
#
# 我们将走完一条完整的链条：
#
# 1. **旋转矩阵** → SO(3) 的定义与性质
# 2. **欧拉角** → RPY (ZYX) 约定与万向节锁
# 3. **轴角 / 旋转向量** → Rodrigues 公式与 so(3)
# 4. **四元数** → Hamilton 约定、复合、SLERP 插值
# 5. **齐次变换** → SE(3) 统一位置+姿态
# 6. **李代数 se(3)** → Exp/Log 映射、Adjoint
# 7. **DH 参数** → 串联机械臂的正运动学
#
# > 预计: 1.5 h

# %%
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import math
import sys, os

# Add reference code to path
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', 'code', 'src'))
from rotation import *
from se3 import *

np.set_printoptions(precision=4, suppress=True)
print('Libraries loaded. Let\'s explore spatial motion!')


# %% [markdown]
# ---
#
# ## 1. 旋转矩阵 — SO(3)
#
# ### 1.1 定义
#
# $$SO(3) = \{R \in \mathbb{R}^{3 \times 3} \mid R^\top R = I,\ \det(R) = +1\}$$
#
# 每个 3×3 特殊正交矩阵是一个**旋转矩阵**。它的列构成一组右手正交基。
#
# **关键性质**：
# - 逆 = 转置：$R^{-1} = R^\top$
# - 行列式恒为 +1（区别于反射的 -1）
# - 对向量的作用：$\mathbf{v}' = R\mathbf{v}$，保长度
#
# **思考**：为什么用旋转矩阵存储姿态会"漂移"？如果对旋转矩阵做数值积分，累计误差让其不再满足 $R^\top R = I$，怎么办？

# %%
# 可视化：旋转矩阵对坐标轴的作用
def visualize_rotation(R, title='Rotation'):
    """绘制旋转后的坐标系"""
    origin = np.zeros(3)
    colors = ['r', 'g', 'b']
    labels = ['X', 'Y', 'Z']
    
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    
    for i, (c, l) in enumerate(zip(colors, labels)):
        # Original axes
        orig_axis = np.eye(3)[:, i]
        ax.quiver(*origin, *orig_axis, color=c, alpha=0.3, linewidth=2, linestyle='--')
        # Rotated axes
        rot_axis = R @ orig_axis
        ax.quiver(*origin, *rot_axis, color=c, alpha=1.0, linewidth=3)
        ax.text(*rot_axis, f" {labels[i]}'", color=c, fontsize=12)
    
    ax.set_xlim([-1.5, 1.5]); ax.set_ylim([-1.5, 1.5]); ax.set_zlim([-1.5, 1.5])
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title(title, fontweight='bold')
    plt.tight_layout(); plt.show()

# RPY (30°, 20°, 0°)
R_example = euler_to_rotmat(np.radians([30, 20, 0]))
print('旋转矩阵 (30° roll, 20° pitch, 0° yaw):')
print(R_example)
print(f'\ndet(R) = {np.linalg.det(R_example):.6f}  ← 必须是 +1')
print(f'RᵀR ≈ I? {np.allclose(R_example.T @ R_example, np.eye(3))}  ← 必须是 True')

visualize_rotation(R_example, 'SO(3): Roll=30°, Pitch=20°')


# %% [markdown]
# ---
#
# ## 2. 欧拉角 — 三参数、直观、但有万向节锁
#
# ### 2.1 内旋 ZYX = RPY
#
# $$R = R_z(\text{yaw}) \cdot R_y(\text{pitch}) \cdot R_x(\text{roll})$$
#
# 绕**自身当前**坐标系的轴旋转（内旋），从右到左读：先绕 x (roll)，再绕**新的** y (pitch)，再绕**最新的** z (yaw)。
#
# 等价于外旋 XYZ：先绕世界 z (yaw)，再绕世界 y (pitch)，再绕世界 x (roll)。

# %%
# 演示：欧拉角 ↔ 旋转矩阵的来回转换
def demo_euler_conversion(roll_deg, pitch_deg, yaw_deg):
    euler = np.radians([roll_deg, pitch_deg, yaw_deg])
    R = euler_to_rotmat(euler)
    euler_back = rotmat_to_euler(R)
    
    print(f'输入:  roll={roll_deg}°  pitch={pitch_deg}°  yaw={yaw_deg}°')
    print(f'输出:  roll={np.degrees(euler_back[0]):.2f}°  pitch={np.degrees(euler_back[1]):.2f}°  yaw={np.degrees(euler_back[2]):.2f}°')
    print(f'往返误差: {np.max(np.abs(euler - euler_back)):.2e} rad\n')

demo_euler_conversion(10, 20, 30)
demo_euler_conversion(0, 45, -90)
demo_euler_conversion(30, 89, 45)  # 接近万向节锁

# %% [markdown]
# ### 2.2 万向节锁 — 欧拉角的拓扑缺陷
#
# 当 pitch = ±90° 时，roll 和 yaw 绕的是**同一个轴**。此时无限多种 (roll, yaw) 组合给出相同的最终姿态。

# %%
# 万向节锁演示
pitch = 90.0
print(f'Pitch = {pitch}° — 万向节锁！')
print(f'{"Roll":>8} {"Yaw":>8} → 相同的最终姿态\n')

for roll, yaw in [(0, 0), (30, 30), (45, 45), (-30, -60)]:
    R = euler_to_rotmat(np.radians([roll, pitch, yaw]))
    # 所有组合都产生相同的 z 轴方向
    z_axis = R[:, 2]
    print(f'  roll={roll:3d}° yaw={yaw:3d}° → z_axis = [{z_axis[0]:.4f}, {z_axis[1]:.4f}, {z_axis[2]:.4f}]')

print('\n观察：所有组合的 z_axis 相同（相同姿态），但 (roll, yaw) 不同。')
print('→ 欧拉角在这个姿态附近不能唯一表示旋转。')

# %% [markdown]
# ### 🔮 预测 1
#
# 如果机器人的末端执行器恰好处于 pitch ≈ 90° 的姿态，你会遇到什么问题？能不能通过修改欧拉角顺序（如 ZYZ 而不是 ZYX）来避免？

# %% [markdown]
# ---
#
# ## 3. 轴角与旋转向量 — 几何直观
#
# ### 3.1 Euler 定理
#
# 任何旋转都可表示为绕某个单位轴 $\hat{\mathbf{u}}$ 旋转角度 $\theta$。
#
# **Rodrigues 公式**：
#
# $$\boxed{R = I + \sin\theta[\hat{\mathbf{u}}]_\times + (1-\cos\theta)[\hat{\mathbf{u}}]_\times^2}$$
#
# **旋转向量** $\boldsymbol{\omega} = \theta \hat{\mathbf{u}} \in \mathbb{R}^3$ 同时编码轴和角度。

# %%
# 轴角 → 旋转矩阵 (Rodrigues)
axis = np.array([0.0, 0.0, 1.0])  # z-axis
angle = math.radians(45)
R_aa = axis_angle_to_rotmat(axis, angle)

print('绕 z 轴旋转 45°:')
print(R_aa)
print(f'\n对比欧拉角 (0°, 0°, 45°):')
R_euler = euler_to_rotmat(np.radians([0, 0, 45]))
print(R_euler)
print(f'\n完全一致? {np.allclose(R_aa, R_euler)}')

# 往返
omega = np.array([0.3, 0.6, 0.2])  # 旋转向量
R = rotation_vector_to_rotmat(omega)
omega_back = rotmat_to_rotation_vector(R)
print(f'\n旋转向量往返: {omega} → R → {omega_back}')
print(f'误差: {np.max(np.abs(omega - omega_back)):.2e}')

# %% [markdown]
# ### 3.2 反对称矩阵 — so(3) 的元素
#
# $$[\mathbf{v}]_\times = \begin{bmatrix} 0 & -v_z & v_y \\ v_z & 0 & -v_x \\ -v_y & v_x & 0 \end{bmatrix}$$
#
# 关键性质：$[\mathbf{v}]_\times \mathbf{w} = \mathbf{v} \times \mathbf{w}$（矩阵乘 = 叉积）
#
# $\mathfrak{so}(3)$ = 所有 3×3 反对称矩阵的向量空间 = SO(3) 的**李代数**

# %%
# 反对称矩阵演示
v = np.array([1.0, 2.0, 3.0])
w = np.array([4.0, 5.0, 6.0])

print(f'反对称矩阵 [v]×:\n{skew(v)}')
print(f'\n[v]× @ w = {skew(v) @ w}')
print(f'v × w     = {np.cross(v, w)}')
print(f'\n一致? {np.allclose(skew(v) @ w, np.cross(v, w))}')

print(f'\nhat/vee 往返: {so3_vee(so3_hat(v))} = {v}')

# %% [markdown]
# ---
#
# ## 4. 四元数 — 无万向节锁的旋转表示
#
# ### 4.1 Hamilton 约定
#
# $$\boxed{q = [w, x, y, z] = \left[\cos\frac{\theta}{2},\ \sin\frac{\theta}{2} \cdot \hat{\mathbf{u}}\right]}$$
#
# - 单位四元数 $\|q\| = 1$ 表示旋转
# - $q$ 和 $-q$ 表示**相同的**旋转（双覆盖）
# - 复合：$q_1 \otimes q_2$（对应 $R(q_1)R(q_2)$）
# - 逆：共轭 $q^* = [w, -x, -y, -z]$（对单位四元数）

# %%
# 四元数操作演示
# 从欧拉角创建四元数
q = euler_to_quat(np.radians([30, 20, 15]))
print(f'四元数 (30° roll, 20° pitch, 15° yaw):')
print(f'  q = [{q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}, {q[3]:.4f}]')
print(f'  ||q|| = {np.linalg.norm(q):.6f}  ← 单位四元数')

# 验证：四元数 → 旋转矩阵 与欧拉角 → 旋转矩阵一致
R_from_q = quat_to_rotmat(q)
R_from_euler = euler_to_rotmat(np.radians([30, 20, 15]))
print(f'\n四元数 R == 欧拉角 R? {np.allclose(R_from_q, R_from_euler)}')

# 四元数复合 = 旋转复合
q1 = euler_to_quat(np.radians([10, 0, 0]))  # roll only
q2 = euler_to_quat(np.radians([0, 20, 0]))  # pitch only
q12 = quat_multiply(q1, q2)
R12_quat = quat_to_rotmat(q12)
R12_mat = euler_to_rotmat(np.radians([10, 0, 0])) @ euler_to_rotmat(np.radians([0, 20, 0]))
print(f'\nq1⊗q2 对应 R1@R2? {np.allclose(R12_quat, R12_mat)}')

# %%
# SLERP — 球面线性插值
print('SLERP 演示：从 identity 到 90° 绕 z 轴的平滑旋转\n')

q_start = np.array([1.0, 0.0, 0.0, 0.0])  # identity
q_end = axis_angle_to_quat(np.array([0.0, 0.0, 1.0]), math.radians(90))

for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
    q_interp = slerp(q_start, q_end, t)
    euler = np.degrees(quat_to_euler(q_interp))
    print(f'  t={t:.2f}: yaw = {euler[2]:6.1f}°  (期望 {90*t:.1f}°)')

print('\n→ SLERP 保证角速度恒定，这正是机器人轨迹平滑所需要的。')

# %% [markdown]
# ### 🔮 预测 2
#
# 在 ROS 中，`geometry_msgs/Quaternion` 的顺序是 `[x, y, z, w]`。而 `scipy.spatial.transform.Rotation` 默认使用 `[x, y, z, w]`。如果你在 ROS 和 Scipy 之间传递四元数，不注意顺序会导致什么？

# %% [markdown]
# ---
#
# ## 5. 齐次变换矩阵 — SE(3)
#
# ### 5.1 同时编码旋转和平移
#
# $$T = \begin{bmatrix} R & \mathbf{p} \\ \mathbf{0}^\top & 1 \end{bmatrix} \in SE(3)$$
#
# - 点变换：$\mathbf{p}' = R\mathbf{p} + \mathbf{t}$
# - 复合：$T_{ac} = T_{ab} \cdot T_{bc}$
# - 逆：$T^{-1} = \begin{bmatrix} R^\top & -R^\top \mathbf{p} \\ \mathbf{0}^\top & 1 \end{bmatrix}$

# %%
# SE(3) 基本操作
R = euler_to_rotmat(np.radians([10, 20, 30]))
p = np.array([0.5, 0.3, 0.1])
T = se3_from_rot_trans(R, p)

print('齐次变换矩阵 T = [[R, p], [0, 1]]:')
print(T)

# 逆变换
T_inv = se3_inverse(T)
print(f'\nT⁻¹ @ T = I? {np.allclose(T_inv @ T, np.eye(4))}')

# 点变换
point = np.array([1.0, 0.0, 0.0])
point_tf = se3_transform_point(T, point)
print(f'\n点 {point} 经 T 变换 → {point_tf}')
print(f'手工验证 R@point + p = {R @ point + p}')

# 复合示例
T2 = se3_from_rot_trans(np.eye(3), np.array([0.2, 0.0, 0.0]))
T_comp = se3_compose(T, T2)  # T 后应用 T2
print(f'\n复合后的平移: {se3_get_translation(T_comp)}')

# %% [markdown]
# ---
#
# ## 6. se(3) — SE(3) 的李代数
#
# ### 6.1 Twist（旋量）
#
# $$\boldsymbol{\xi} = \begin{bmatrix} \mathbf{v} \\ \boldsymbol{\omega} \end{bmatrix} \in \mathbb{R}^6$$
#
# - $\boldsymbol{\omega}$ = 角速度 (angular velocity)
# - $\mathbf{v}$ = 线速度 (linear velocity)
#
# ### 6.2 指数映射：se(3) → SE(3)
#
# $$\exp(\boldsymbol{\xi}^\wedge) = \begin{bmatrix} \exp([\boldsymbol{\omega}]_\times) & G(\theta)\mathbf{v} \\ \mathbf{0}^\top & 1 \end{bmatrix}$$
#
# **直觉**：在 se(3) 中沿某个方向积分 → 得到 SE(3) 中的运动轨迹

# %%
# se(3) Exp/Log map
print('se(3) Exp/Log 往返测试:\n')

# 测试 1: 纯平移
xi_trans = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])  # 只有 v
T_trans = se3_exp(xi_trans)
print(f'纯平移 twist: v=[1,2,3], ω=[0,0,0]')
print(f'Exp → T:\n{T_trans}')

# 测试 2: 纯旋转
xi_rot = np.array([0.0, 0.0, 0.0, 0.0, 0.0, math.pi/4])  # ω 绕 z
T_rot = se3_exp(xi_rot)
print(f'\n纯旋转 twist: 绕 z 轴 45°')
print(f'Exp → R:\n{se3_get_rotation(T_rot)}')

# 测试 3: 一般 twist — 往返
xi = np.array([0.5, -0.3, 1.0, 0.1, 0.2, 0.8])
T = se3_exp(xi)
xi_back = se3_log(T)
print(f'\n一般 twist 往返:')
print(f'  ξ      = {xi}')
print(f'  ξ_back = {xi_back}')
print(f'  误差   = {np.max(np.abs(xi - xi_back)):.2e}')

# %% [markdown]
# ### 6.3 Adjoint — 坐标系变换
#
# $$\text{Ad}_T = \begin{bmatrix} R & [\mathbf{p}]_\times R \\ 0 & R \end{bmatrix} \in \mathbb{R}^{6 \times 6}$$
#
# Adjoint 将一个坐标系中的 twist 变换到另一个坐标系：$\boldsymbol{\xi}' = \text{Ad}_T \cdot \boldsymbol{\xi}$

# %%
# Adjoint 演示
T = se3_from_rot_trans(
    euler_to_rotmat(np.radians([0, 0, 45])),
    np.array([0.5, 0.0, 0.0])
)
Ad = se3_adjoint(T)
print('Adjoint 矩阵 Ad_T (6×6):')
print(Ad)

# 验证: Ad_T · ξ = log(T · exp(ξ) · T⁻¹)
xi = np.array([0.3, 0.1, 0.0, 0.0, 0.0, 0.5])  # twist
xi_via_adj = Ad @ xi

# 通过「运输 + 对数」得到相同结果
T_exp_xi = se3_compose(se3_compose(T, se3_exp(xi)), se3_inverse(T))
xi_via_transport = se3_log(T_exp_xi)

print(f'\nAd_T · ξ    = {xi_via_adj}')
print(f'log(T·exp(ξ)·T⁻¹) = {xi_via_transport}')
print(f'一致? {np.allclose(xi_via_adj, xi_via_transport, atol=1e-8)}')
print('\n→ Adjoint 是 Jacobian 推导的核心工具。')

# %% [markdown]
# ---
#
# ## 7. DH 参数 — 描述串联机械臂
#
# ### 7.1 Craig 修改版 DH
#
# 每个关节由 4 个参数 $(a, \alpha, d, \theta)$ 定义连杆间的变换：
#
# $$T_i = \text{Rot}_X(\alpha_{i-1}) \cdot \text{Trans}_X(a_{i-1}) \cdot \text{Rot}_Z(\theta_i) \cdot \text{Trans}_Z(d_i)$$

# %%
# DH 参数 → 正运动学
# 一个简化的 3-DOF 平面机械臂
L1, L2, L3 = 0.5, 0.4, 0.3  # 连杆长度 (m)

dh_params = np.array([
    [0.0,  0.0,                 0.0, math.radians(30)],   # 关节 1
    [L1,   0.0,                 0.0, math.radians(45)],   # 关节 2
    [L2,   0.0,                 0.0, math.radians(-60)],  # 关节 3
    [L3,   0.0,                 0.0, 0.0],                # 末端
])

# 计算所有中间变换
transforms = dh_to_all_transforms(dh_params)

# 提取各关节位置并绘制
joint_positions = np.zeros((len(transforms) + 1, 3))
for i, T in enumerate(transforms):
    joint_positions[i + 1] = se3_get_translation(T)

print('关节位置 (基座到末端):')
for i, pos in enumerate(joint_positions):
    print(f'  Joint {i}: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]')

# 简单 2D 可视化
fig, ax = plt.subplots(figsize=(7, 5))
for i in range(len(joint_positions) - 1):
    ax.plot([joint_positions[i, 0], joint_positions[i+1, 0]],
            [joint_positions[i, 1], joint_positions[i+1, 1]],
            'o-', linewidth=3, markersize=8, label=f'Link {i+1}')
ax.scatter([0], [0], c='red', s=100, marker='s', label='Base', zorder=5)
ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)')
ax.set_title('DH Parameter Chain: 3-DOF Planar Arm', fontweight='bold')
ax.set_aspect('equal'); ax.grid(True, alpha=0.3); ax.legend()
plt.show()

print(f'\n末端执行器位姿 T_{len(dh_params)}:')
print(dh_to_se3(dh_params))

# %% [markdown]
# ---
#
# ## 8. 旋转表示全景对比
#
# | 表示 | 参数数 | 约束 | 复合 | 插值 | 奇异性 | 机器人学用途 |
# |------|--------|------|------|------|--------|------------|
# | 旋转矩阵 SO(3) | 9 | 6个 | $R_1R_2$ | ✗ | 无 | 数学推导、可视化 |
# | 欧拉角 (RPY) | 3 | 0 | 三角运算 | ✗ | pitch=±90° | 用户界面、姿态指定 |
# | 轴角/so(3) | 3 | 0 | BCH | 近似 | θ=π | 优化参数、角速度 |
# | 四元数 | 4 | 1个 | 乘法 | SLERP | 双覆盖 | 存储、网络传输、ROS |
# | SE(3) | 12 | 约束 | $T_1T_2$ | ✗ | 无 | FK 链、坐标系运算 |
# | se(3) twist | 6 | 0 | — | ✓ | 无 | 速度、微分运动、IK |
#
# **选型建议**：
# - 内部存储 → 四元数
# - 优化变量 → so(3)/se(3)（向量空间，无约束优化友好）
# - 用户界面 → 欧拉角
# - 数学推导 → 旋转矩阵
# - 网络协议 → 四元数（ROS 标准）

# %% [markdown]
# ---
#
# ## 本课小结
#
# | 概念 | 核心公式 | 一句话 |
# |------|---------|--------|
# | SO(3) | $R^\top R = I,\ \det(R)=1$ | 3×3 正交矩阵，保长度 |
# | RPY 欧拉角 | $R = R_z R_y R_x$ | 直观但有万向节锁 |
# | 轴角 | $R = I + s[\hat{u}]_\times + (1-c)[\hat{u}]_\times^2$ | Rodrigues 公式 |
# | 四元数 | $q = [\cos\frac{\theta}{2}, \sin\frac{\theta}{2}\hat{u}]$ | 无万向节锁，4 参数 |
# | SE(3) | $T = [[R,p],[0,1]]$ | 位置+姿态统一框架 |
# | se(3) | $\boldsymbol{\xi} = [v;\omega]$ | 6D twist = 速度 |
# | Exp/Log | $\exp(\boldsymbol{\xi}^\wedge) \in SE(3)$ | se(3) ↔ SE(3) 桥接 |
# | Adjoint | $\text{Ad}_T = [[R, [p]_\times R],[0, R]]$ | 坐标系间 twist 变换 |
# | DH 参数 | $T_i(a,\alpha,d,\theta)$ | 4 参数定义串联臂 |
#
# ### 自我检测
#
# 1. 旋转矩阵为什么有 9 个元素却只有 3 个自由度？列出 6 个约束。
# 2. 万向节锁是什么？为什么四元数没有万向节锁？
# 3. $q$ 和 $-q$ 表示相同的旋转——这在插值和优化中有什么需要注意的？
# 4. 写出 $[\mathbf{v}]_\times$ 的定义，并证明 $[\mathbf{v}]_\times \mathbf{w} = \mathbf{v} \times \mathbf{w}$。
# 5. twist $\boldsymbol{\xi} = [v; \omega]$ 中，$v$ 和 $\omega$ 的物理含义是什么？
# 6. 为什么在优化问题中用 so(3) 而不是欧拉角？
#
# > 下一课: [02_code_along.ipynb](./02_code_along.ipynb) — 亲手实现旋转表示转换 + SE(3) 运算
