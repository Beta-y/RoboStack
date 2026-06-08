# %% [markdown]
# # Module 3.1 — 跟练：旋转表示转换 + SE(3) 运算
#
# ## 学习目标
#
# 本 notebook 带你**亲手实现**空间运动描述的核心算法：
#
# 1. **反对称矩阵** — so(3) 的基础运算
# 2. **旋转表示转换** — 欧拉角 ↔ 旋转矩阵 ↔ 四元数 ↔ 轴角
# 3. **齐次变换** — SE(3) 构造、逆、复合、点变换
# 4. **se(3) Exp/Log** — 李代数指数映射
# 5. **DH 参数链** — 从参数表计算正运动学
#
# > ⚡ 看到 🔮 先预测，看到 TODO 先自己写

# %%
import numpy as np
import matplotlib.pyplot as plt
import math

np.set_printoptions(precision=4, suppress=True)
print('Ready. Write your own implementations below!')


# %% [markdown]
# ---
#
# ## Part 1: 反对称矩阵 — so(3) 基础
#
# ### 🔮 预测 1
#
# 数组 `v = [1.0, 0.0, 0.0]`。手工写出 `[v]×` 的 3×3 矩阵。$[v]_\times \cdot v$ 应该等于什么？

# %%
# TODO: 实现反对称矩阵
def skew(v):
    """返回 3-向量 v 的反对称矩阵 [v]× ∈ so(3)
    
    [v]× = [[ 0, -vz,  vy],
            [ vz,  0, -vx],
            [-vy,  vx,  0]]
    """
    v = np.asarray(v).ravel()
    # YOUR CODE HERE (~3 lines)
    pass


def unskew(V):
    """从 3×3 反对称矩阵提取 3-向量。"""
    V = np.asarray(V)
    # YOUR CODE HERE (~1 line)
    pass

# Test:
v = np.array([0.5, -0.3, 0.8])
print('Test not running — implement skew and unskew first.')

# %% [markdown]
# <details>
# <summary>🔒 提示 — skew / unskew</summary>
#
# ```python
# def skew(v):
#     v = np.asarray(v).ravel()
#     return np.array([
#         [0.0,    -v[2],   v[1]],
#         [v[2],    0.0,   -v[0]],
#         [-v[1],   v[0],    0.0],
#     ])
#
# def unskew(V):
#     return np.array([V[2,1], V[0,2], V[1,0]])
# ```
# </details>

# %% [markdown]
# ### 🧪 破坏实验
#
# 验证 $[v]_\times \cdot w = v \times w$。尝试让 $v$ 平行于 $w$——叉积应该为零。

# %%
# 验证反对称矩阵的关键性质
v = np.array([1.0, 2.0, 3.0])
w = np.array([4.0, 5.0, 6.0])

# 测试: skew(v) @ w == np.cross(v, w)
# 测试: unskew(skew(v)) == v
# 测试: skew(v).T == -skew(v) (反对称性)

print('Fill in your tests above.')


# %% [markdown]
# ---
#
# ## Part 2: 欧拉角 ↔ 旋转矩阵
#
# ### ZYX 内旋 = RPY
#
# $$R = \begin{bmatrix}
# c_y c_p & c_y s_p s_r - s_y c_r & c_y s_p c_r + s_y s_r \\
# s_y c_p & s_y s_p s_r + c_y c_r & s_y s_p c_r - c_y s_r \\
# -s_p    & c_p s_r                & c_p c_r
# \end{bmatrix}$$

# %%
# TODO: 欧拉角 → 旋转矩阵
def euler_to_rotmat(euler):
    """ZYX 内旋 (roll, pitch, yaw) → 3×3 旋转矩阵"""
    roll, pitch, yaw = float(euler[0]), float(euler[1]), float(euler[2])
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    # YOUR CODE HERE — 构造上面矩阵中的 9 个元素
    pass


# TODO: 旋转矩阵 → 欧拉角
def rotmat_to_euler(R):
    """3×3 旋转矩阵 → ZYX 内旋 (roll, pitch, yaw)"""
    R = np.asarray(R)
    # pitch from -R[2,0]
    sp = -R[2, 0]
    sp = np.clip(sp, -1.0, 1.0)
    pitch = math.asin(float(sp))
    
    if abs(sp) > 0.99999:  # 万向节锁
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[0, 2])
    else:
        cp = math.cos(pitch)
        # YOUR CODE HERE — roll = atan2(R[2,1]/cp, R[2,2]/cp)
        # YOUR CODE HERE — yaw  = atan2(R[1,0]/cp, R[0,0]/cp)
        pass
    return np.array([roll, pitch, yaw])

print('Implement euler_to_rotmat and rotmat_to_euler.')

# %% [markdown]
# ### 🧪 验证
#
# 对 $(10°, 20°, 30°)$ 做往返测试。误差应该 < 1e-8 rad。

# %%
# 往返测试
euler_orig = np.radians([10, 20, 30])
# R = euler_to_rotmat(euler_orig)
# euler_back = rotmat_to_euler(R)
# print(f'误差: {np.max(np.abs(euler_orig - euler_back)):.2e}')
print('Uncomment and test after implementation.')


# %% [markdown]
# ---
#
# ## Part 3: 轴角与 Rodrigues 公式 → 旋转矩阵
#
# ### 🔮 预测 2
#
# 如果 $\theta = 0$，Rodrigues 公式应该返回什么？如果 $\hat{u} = [0, 0, 1]$ 且 $\theta = \pi/2$，手工写出 R。

# %%
# TODO: 轴角 → 旋转矩阵 (Rodrigues 公式)
def axis_angle_to_rotmat(axis, angle=None):
    """R = I + sin(θ)[û]× + (1-cos(θ))[û]²×"""
    if angle is None:
        # Single-vector form: ω = θ * û
        omega = np.asarray(axis, dtype=float).ravel()
        theta = float(np.linalg.norm(omega))
        if theta < 1e-12:
            return np.eye(3)
        u = omega / theta
    else:
        u = np.asarray(axis, dtype=float).ravel()
        u = u / np.linalg.norm(u)
        theta = float(angle)
    
    # YOUR CODE HERE — 使用 skew(u) 构造 K, 然后 Rodigues
    pass


# TODO: 旋转矩阵 → 轴角
def rotmat_to_axis_angle(R):
    """提取旋转轴 û 和角度 θ"""
    R = np.asarray(R)
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = math.acos(float(cos_theta))
    
    if theta < 1e-10:
        return np.array([1.0, 0.0, 0.0]), 0.0
    
    # YOUR CODE HERE — K = (R - Rᵀ) / (2 sin θ), u = unskew(K)
    pass

print('Implement axis-angle ↔ rotation matrix conversions.')

# %% [markdown]
# <details>
# <summary>🔒 提示 — Rodrigues 公式</summary>
#
# ```python
# K = skew(u)
# c, s = math.cos(theta), math.sin(theta)
# return np.eye(3) + s * K + (1 - c) * (K @ K)
# ```
# </details>

# %%
# 验证
axis = np.array([0.0, 0.0, 1.0])
angle = math.radians(45)
# R_aa = axis_angle_to_rotmat(axis, angle)
# R_euler = euler_to_rotmat([0, 0, angle])
# print(f'一致? {np.allclose(R_aa, R_euler)}')

# 往返测试
omega = np.array([0.5, 0.3, 0.2])
# R = axis_angle_to_rotmat(omega)
# axis2, angle2 = rotmat_to_axis_angle(R)
# print(f'轴一致? {abs(np.dot(axis2, omega/np.linalg.norm(omega))):.4f} ≈ 1.0')
# print(f'角一致? {abs(angle2 - np.linalg.norm(omega)):.2e}')
print('Uncomment tests after implementation.')


# %% [markdown]
# ---
#
# ## Part 4: 四元数 (Hamilton 约定)
#
# ### 4.1 四元数 → 旋转矩阵
#
# $$R = \begin{bmatrix}
# 1-2(y^2+z^2) & 2(xy-wz)    & 2(xz+wy)    \\
# 2(xy+wz)     & 1-2(x^2+z^2) & 2(yz-wx)    \\
# 2(xz-wy)     & 2(yz+wx)     & 1-2(x^2+y^2)
# \end{bmatrix}$$

# %%
# TODO: 四元数 → 旋转矩阵
def quat_to_rotmat(q):
    """Hamilton quaternion [w, x, y, z] → 3×3 旋转矩阵"""
    q = np.asarray(q, dtype=float).ravel()
    w, x, y, z = q[0], q[1], q[2], q[3]
    # YOUR CODE HERE — 构造上面的 3×3 矩阵
    pass


# TODO: 旋转矩阵 → 四元数
def rotmat_to_quat(R):
    """从旋转矩阵提取四元数（基于最大对角元的选择策略）"""
    R = np.asarray(R)
    trace = np.trace(R)
    
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2,1] - R[1,2]) / s
        y = (R[0,2] - R[2,0]) / s
        z = (R[1,0] - R[0,1]) / s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2.0 * math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
        w = (R[2,1] - R[1,2]) / s
        x = 0.25 * s
        y = (R[0,1] + R[1,0]) / s
        z = (R[0,2] + R[2,0]) / s
    elif R[1,1] > R[2,2]:
        # YOUR CODE HERE — similar pattern for y-dominant case
        pass
    else:
        # YOUR CODE HERE — z-dominant case
        pass
    
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


# %% [markdown]
# ### 4.2 四元数乘法

# %%
# TODO: 四元数乘法 q1 ⊗ q2
def quat_multiply(q1, q2):
    """Hamilton quaternion multiplication.
    
    q1⊗q2 = [w1*w2 - v1·v2,  w1*v2 + w2*v1 + v1×v2]
    对应旋转复合: R(q1⊗q2) = R(q1) @ R(q2)
    """
    w1, x1, y1, z1 = q1.ravel()
    w2, x2, y2, z2 = q2.ravel()
    # YOUR CODE HERE (~4 lines)
    pass


# TODO: 四元数旋转向量
def quat_rotate(q, v):
    """用四元数 q 旋转向量 v: v' = q ⊗ [0,v] ⊗ q⁻¹"""
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
    qv = np.array([0.0, v[0], v[1], v[2]])
    # YOUR CODE HERE — 两次 quat_multiply
    pass


# %%
# 验证四元数操作
# 1. 往返测试: rotmat → quat → rotmat
R_orig = euler_to_rotmat(np.radians([15, 30, 45]))
# q = rotmat_to_quat(R_orig)
# R_back = quat_to_rotmat(q)
# print(f'四元数往返: {np.allclose(R_orig, R_back)}')

# 2. 四元数复合 = 旋转复合
# q1 = rotmat_to_quat(euler_to_rotmat([0.1, 0, 0]))
# q2 = rotmat_to_quat(euler_to_rotmat([0, 0.2, 0]))
# q12 = quat_multiply(q1, q2)
# R12 = quat_to_rotmat(q12)
# R_expected = euler_to_rotmat([0.1, 0, 0]) @ euler_to_rotmat([0, 0.2, 0])
# print(f'四元数复合 = 旋转复合? {np.allclose(R12, R_expected)}')
print('Uncomment and test after implementation.')


# %% [markdown]
# ---
#
# ## Part 5: SE(3) 齐次变换
#
# ### 5.1 构造 SE(3)

# %%
# TODO: SE(3) 构造与基本操作
def se3_from_rot_trans(R, p):
    """从旋转和平移构造 4×4 齐次变换矩阵"""
    # YOUR CODE HERE — 3 lines: 创建 4×4 I, 填入 R, 填入 p
    pass


def se3_inverse(T):
    """SE(3) 逆变换（利用结构，O(9) 而不是 O(64)）"""
    # T⁻¹ = [[Rᵀ, -Rᵀ·p], [0, 1]]
    T = np.asarray(T)
    R = T[:3, :3]
    p = T[:3, 3]
    # YOUR CODE HERE (~4 lines)
    pass


def se3_transform_point(T, point):
    """用 SE(3) 变换 3D 点: p' = R·p + t"""
    # YOUR CODE HERE (~2 lines)
    pass


# %%
# 🧪 验证 SE(3)
R = euler_to_rotmat(np.radians([10, 20, 30]))
t = np.array([1.0, 0.5, 0.2])

# T = se3_from_rot_trans(R, t)
# T_inv = se3_inverse(T)
# print(f'T⁻¹ @ T = I? {np.allclose(T_inv @ T, np.eye(4))}')

# p = np.array([2.0, 3.0, 4.0])
# p_tf = se3_transform_point(T, p)
# p_expected = R @ p + t
# print(f'点变换一致? {np.allclose(p_tf, p_expected)}')
print('Uncomment to test.')


# %% [markdown]
# ---
#
# ## Part 6: se(3) Exp/Log Map
#
# ### 🔮 预测 3
#
# 如果 twist $\boldsymbol{\xi} = [1, 0, 0, 0, 0, 0]$（只有 x 方向的线速度，无角速度），$\exp(\boldsymbol{\xi}^\wedge)$ 应该是什么？手工写出来。

# %%
# TODO: se(3) 指数映射
def se3_exp(xi):
    """Exp: se(3) → SE(3). ξ = [v; ω] ∈ R⁶ → T ∈ SE(3)"""
    xi = np.asarray(xi).ravel()
    v, omega = xi[:3], xi[3:]
    theta = float(np.linalg.norm(omega))
    
    if theta < 1e-12:
        # 纯平移: exp([ξ]∧) = [[I, v], [0, 1]]
        # YOUR CODE HERE (~3 lines)
        pass
    
    # 旋转部分: SO(3) exp
    K = skew(omega)
    K2 = K @ K
    s, c = math.sin(theta), math.cos(theta)
    R = np.eye(3) + (s / theta) * K + ((1 - c) / (theta * theta)) * K2
    
    # 平移部分: G(θ) · v
    G = (np.eye(3)
         + ((1 - c) / (theta * theta)) * K
         + ((theta - s) / (theta * theta * theta)) * K2)
    t = G @ v
    
    # YOUR CODE HERE — 组装 4×4 T
    pass


# Test: pure translation
# xi_trans = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
# T = se3_exp(xi_trans)
# print('纯平移 x=2:')
# print(T)

# Test: pure rotation about z
# xi_rot = np.array([0.0, 0.0, 0.0, 0.0, 0.0, math.pi/3])
# T = se3_exp(xi_rot)
# print('\n纯旋转 60° 绕 z:')
# print(se3_get_rotation(T))
print('Implement se3_exp and run tests.')


# %% [markdown]
# ---
#
# ## Part 7: DH 参数 → 正运动学
#
# ### DH 变换矩阵:
#
# $$T_i = \begin{bmatrix}
# c\theta & -s\theta & 0 & a \\
# s\theta c\alpha & c\theta c\alpha & -s\alpha & -s\alpha d \\
# s\theta s\alpha & c\theta s\alpha & c\alpha & c\alpha d \\
# 0 & 0 & 0 & 1
# \end{bmatrix}$$

# %%
# TODO: DH 一行 → SE(3)
def dh_transform(a, alpha, d, theta):
    """Craig 修改版 DH 参数 → 4×4 齐次变换"""
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    # YOUR CODE HERE — 构造上面的 4×4 矩阵
    pass


# TODO: DH 参数表 → 末端位姿
def dh_to_se3(dh_params):
    """dh_params: (N, 4) array, 每行 [a, alpha, d, theta] → T_{0,N} ∈ SE(3)"""
    T = np.eye(4)
    for row in dh_params:
        a, alpha, d, theta = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        # YOUR CODE HERE — T = T @ dh_transform(...)
        pass
    return T

print('Implement DH functions.')

# %%
# 🧪 验证: 3-DOF 平面臂
L1, L2, L3 = 0.5, 0.4, 0.3
dh = np.array([
    [0.0, 0.0, 0.0, math.radians(30)],
    [L1,  0.0, 0.0, math.radians(45)],
    [L2,  0.0, 0.0, math.radians(-60)],
    [L3,  0.0, 0.0, 0.0],
])

# T_end = dh_to_se3(dh)
# print('末端位姿:')
# print(T_end)
# print(f'\n末端位置: {T_end[:3, 3]}')
# 
# # 末端应在可达范围内
# dist = np.linalg.norm(T_end[:3, 3])
# print(f'距原点距离: {dist:.3f} (最大 = {L1+L2+L3:.3f})')
print('Uncomment to test.')

# %% [markdown]
# ### 🧪 实验区
#
# | 实验 | 操作 | 观察 |
# |------|------|------|
# | 万向节锁附近 | euler = [45°, 89.5°, 30°] → rotmat → euler | 往返还精确吗？ |
# | 四元数 SLERP vs 欧拉角线性插值 | 从 (0,0,0) 到 (90,0,0) 在 t=0.5 | 哪个给出真正的"中间"旋转？ |
# | se(3) Exp/Log 往返 | 随机 ξ，200 组 | 最大误差是多少？ |
# | DH: 旋转 joint 1 从 0°→90° | 观察末端轨迹 | 是圆弧吗？ |

# %% [markdown]
# ---
#
# ## 本课小结
#
# - [ ] 我亲手实现了 skew/unskew 反对称矩阵
# - [ ] 我亲手实现了 欧拉角 ↔ 旋转矩阵 的往返转换
# - [ ] 我亲手实现了 Rodrigues 公式（轴角 → 旋转矩阵）
# - [ ] 我亲手实现了 四元数乘法 和 向量旋转
# - [ ] 我亲手实现了 SE(3) 构造、逆、点变换
# - [ ] 我亲手实现了 se(3) 指数映射
# - [ ] 我亲手实现了 DH 参数 → 正运动学
#
# > 下一课: [03_exercise.ipynb](./03_exercise.ipynb) — 独立练习：旋转转换大师挑战
