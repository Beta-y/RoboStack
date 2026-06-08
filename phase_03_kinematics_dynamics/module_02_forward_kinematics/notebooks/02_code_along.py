# %% [markdown]
# # Module 3.2 — 跟练：从零实现 FK
#
# ## 学习目标
#
# 本 notebook 带你**亲手实现**正运动学的核心算法：
#
# 1. **DH 链 FK** — 从参数表迭代构建变换
# 2. **POE FK** — 旋量轴 + 指数映射 + M 矩阵
# 3. **DH → POE 转换** — 自动化参数转换
# 4. **批量 FK** — 高效处理多配置
# 5. **空间雅可比** — 从 POE 自然导出
#
# > 看到 🔮 先预测，看到 TODO 先自己写

# %%
import numpy as np
import math

np.set_printoptions(precision=4, suppress=True)
print('Ready. Write your own FK implementations!')


# %% [markdown]
# ---
#
# ## Part 1: DH 链 FK
#
# ### 🔮 预测 1
#
# 一个 2 连杆平面臂：$L_1 = L_2 = 0.5$ m，关节角 $\theta_1 = 90°$, $\theta_2 = 0°$。
# 末端执行器在哪个位置（x, y 坐标）？手工画图。

# %%
# TODO: 实现单行 DH → SE(3) 变换矩阵
def dh_transform(a, alpha, d, theta):
    """Craig 修改版 DH: T_i = Rot_X(α)·Trans_X(a)·Rot_Z(θ)·Trans_Z(d)"""
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    # YOUR CODE HERE — 构造 4×4 矩阵
    pass


# TODO: DH 链 FK
class DHFK:
    def __init__(self, dh_params):
        """dh_params: (n, 4) array [a, alpha, d, theta_offset]"""
        self.dh = np.asarray(dh_params, dtype=float)
        self.n = len(self.dh)
    
    def fk(self, q):
        """给定关节角 q (n,)，返回末端 T_{0,n} ∈ SE(3)"""
        q = np.asarray(q, dtype=float).ravel()
        assert len(q) == self.n
        dh_current = self.dh.copy()
        for i in range(self.n):
            dh_current[i, 3] += q[i]  # add joint angle to offset
        # YOUR CODE HERE — 迭代乘 dh_transform，返回 T
        pass

print('Implement dh_transform and DHFK.')

# %% [markdown]
# <details>
# <summary>🔒 提示 — dh_transform 矩阵</summary>
#
# ```python
# T = np.array([
#     [ct,         -st,          0.0,       a         ],
#     [st * ca,     ct * ca,     -sa,      -sa * d    ],
#     [st * sa,     ct * sa,      ca,       ca * d    ],
#     [0.0,         0.0,          0.0,       1.0      ],
# ])
# return T
# ```
# </details>

# %%
# 验证: 3 连杆平面臂
L1, L2, L3 = 0.5, 0.4, 0.3
dh = np.array([
    [0.0, 0.0, 0.0, 0.0],
    [L1,  0.0, 0.0, 0.0],
    [L2,  0.0, 0.0, 0.0],
    [L3,  0.0, 0.0, 0.0],
])

# fk = DHFK(dh)
# T = fk.fk([0, 0, 0, 0])
# print('零位末端位置:', T[:3, 3])  # 应为 [1.2, 0, 0]
print('Uncomment to test.')


# %% [markdown]
# ---
#
# ## Part 2: 构建旋量轴
#
# ### 2.1 转动关节旋量
#
# $$S = \begin{bmatrix} q \times \hat{\omega} \\ \hat{\omega} \end{bmatrix}$$

# %%
# TODO: 转动关节旋量轴
def screw_axis_revolute(omega, q):
    """ω = 单位旋转轴, q = 轴上一点"""
    omega = np.asarray(omega, dtype=float).ravel()
    omega = omega / np.linalg.norm(omega)
    q = np.asarray(q, dtype=float).ravel()
    # YOUR CODE HERE — v = q × ω, return [v; ω]
    pass

# Test: rotation about z-axis through [1, 0, 0]
S_test = screw_axis_revolute([0, 0, 1], [1, 0, 0])
# 预期: v = [1,0,0]×[0,0,1] = [0, -1, 0], ω = [0, 0, 1]
print(f'Expected: [0, -1, 0, 0, 0, 1]')

# %% [markdown]
# ---
#
# ## Part 3: POE FK
#
# ### 空间系 POE: $T(q) = e^{[S_1]q_1} \cdot \dots \cdot e^{[S_n]q_n} \cdot M$

# %%
# TODO: 从 Module 3.1 导入 se3_exp（或自己实现简版）
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), '..', '..', '..',
    'module_01_spatial_motion', 'code', 'src'))
from se3 import se3_exp, se3_adjoint, se3_get_translation


# TODO: POE FK
class POEFK:
    def __init__(self, screw_axes, M):
        """screw_axes: (n, 6) 旋量轴, M: (4, 4) 零位末端位姿"""
        self.S = np.asarray(screw_axes)
        self.n = self.S.shape[0]
        self.M = np.asarray(M)
    
    def fk_space(self, q):
        """空间系 POE"""
        # YOUR CODE HERE — 迭代 se3_exp(q[i]*S[i]), 乘 M
        pass

print('Implement POEFK.fk_space.')

# %%
# 验证: 用 POE 计算 2 连杆臂
L1, L2 = 0.5, 0.3
# 旋量轴
S1 = screw_axis_revolute([0, 0, 1], [0, 0, 0])
S2 = screw_axis_revolute([0, 0, 1], [L1, 0, 0])
M = np.eye(4); M[:3, 3] = [L1+L2, 0, 0]

poe = POEFK(np.array([S1, S2]), M)
# T0 = poe.fk_space([0, 0])
# print('零位:', T0[:3, 3])  # [0.8, 0, 0]
# T90 = poe.fk_space([np.pi/2, 0])
# print('J1=90:', T90[:3, 3])  # [0, 0.8, 0]
print('Uncomment tests.')


# %% [markdown]
# ---
#
# ## Part 4: DH → POE 自动转换
#
# ### 🔮 预测 2
#
# DH 参数 $[a, \alpha, d, \theta]$ 中，哪些影响旋量轴 $S_i$ 的位置？哪些影响其方向？

# %%
# TODO: DH → 旋量轴 + M
def dh_to_poe(dh_params):
    """返回 (S_list, M)"""
    n = len(dh_params)
    S_list = np.zeros((n, 6))
    T = np.eye(4)
    
    for i in range(n):
        a, alpha, d, theta = dh_params[i]
        R = T[:3, :3]
        p = T[:3, 3]
        
        # 局部旋量轴 (frame {i-1})
        ca, sa = math.cos(alpha), math.sin(alpha)
        omega_local = np.array([0.0, -sa, ca])  # Rot_X(α)·[0,0,1]
        q_local = np.array([a, 0.0, 0.0])
        v_local = np.cross(q_local, omega_local)
        S_local = np.concatenate([v_local, omega_local])
        
        # 用 Adjoint 变换到空间系
        # YOUR CODE HERE — Ad_{T} @ S_local
        # Ad = se3_adjoint(T)
        pass
        
        # 更新 T
        T = T @ dh_transform(a, alpha, d, theta)
    
    return S_list, T.copy()

print('Implement dh_to_poe conversion.')

# %%
# 验证 DH ↔ POE 一致性
# S, M = dh_to_poe(dh)
# poe2 = POEFK(S, M)
# for q in [[0,0,0,0], [0.3,0.5,-0.7,0]]:
#     T_dh = DHFK(dh).fk(q)
#     T_poe = poe2.fk_space(q)
#     print(f'DH==POE? {np.allclose(T_dh, T_poe)}')
print('Uncomment test.')


# %% [markdown]
# ---
#
# ## Part 5: 空间雅可比
#
# $$J_{s,i}(q) = \text{Ad}_{T_{0,i-1}}(S_i)$$

# %%
# TODO: 空间雅可比
def space_jacobian(S_list, q):
    """返回 (6, n) 空间雅可比"""
    n = len(S_list)
    J = np.zeros((6, n))
    T = np.eye(4)
    for i in range(n):
        # YOUR CODE HERE
        # J[:, i] = Ad_{T} @ S_list[i]
        # T = T @ se3_exp(q[i] * S_list[i])
        pass
    return J

print('Implement space_jacobian.')

# %%
# 验证: 零位 J 的列 = S
# J0 = space_jacobian(S, np.zeros(4))
# print(f'J0 的前两列 == S1, S2? {np.allclose(J0[:,:2], S[:2].T)}')
print('Uncomment test.')

# %% [markdown]
# ### 🧪 实验区
#
# | 实验 | 操作 | 观察 |
# |------|------|------|
# | 旋量方向 | 改变 DH α 从 0→90° | 旋量轴方向改变 |
# | DH vs POE 批量 | 1000 random configs | 两种方法一致 |
# | J 条件数 | 在伸直位置 vs 弯曲位置 | 伸直 = 高条件数 |
# | 批量对比 | N=10 vs N=1000 | 时间线性增长 vs batch 开销 |

# %% [markdown]
# ---
#
# ## 本课小结
#
# - [ ] 我亲手实现了 DH 变换矩阵
# - [ ] 我亲手实现了 DH 链 FK（迭代乘）
# - [ ] 我亲手构建了转动关节旋量轴
# - [ ] 我亲手实现了 POE 空间系 FK
# - [ ] 我亲手实现了 DH → POE 自动转换
# - [ ] 我亲手实现了空间雅可比
#
# > 下一课: [03_exercise.ipynb](./03_exercise.ipynb) — 多机器人 FK 求解器
