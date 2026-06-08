# %% [markdown]
# # Module 3.5 — Code-Along: Null-Space + Task Hierarchy
#
# Implement:
# 1. Null-space projector $N = I - J^+J$
# 2. Recursive null-space for multiple tasks
# 3. Joint limit avoidance gradient
# 4. Obstacle avoidance gradient
# 5. 3-level task hierarchy solver
#
# > See TODOs — write your own implementation.

# %%
import numpy as np, math, sys, os
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','..','module_02_forward_kinematics','code','src'))
from robot_models import get_iiwa_dh_fk, get_iiwa_poe_fk, LBR_IIWA_JOINT_LIMITS
from se3 import se3_get_translation
poe_fk = get_iiwa_poe_fk(); fk_dh = get_iiwa_dh_fk()
print('Ready.')


# %% [markdown]
# ---
# ## Part 1: Null-Space Projector
#
# $N = I - J^+J$

# %%
def null_space_projector(J, reg=1e-8):
    """N = I - J^+J where J^+ is the damped pseudoinverse"""
    m, n = J.shape
    # YOUR CODE: J_pinv = J^T · (J·J^T + reg·I)^{-1}  (when m ≤ n)
    # N = I - J_pinv @ J
    pass

J = np.random.randn(3, 5)
# N = null_space_projector(J)
# print(f'N shape: {N.shape}')
# print(f'J@N ≈ 0? {np.allclose(J@N, 0)}')
print('Implement null_space_projector.')


# %% [markdown]
# ---
# ## Part 2: Joint Limit Avoidance

# %%
def joint_limit_gradient(q, limits, margin=0.1, gain=1.0):
    """Gradient of log-barrier potential: ∂H/∂q"""
    q = np.asarray(q).ravel()
    n = len(q)
    grad = np.zeros(n)
    for j in range(n):
        d_upper = limits[j,1] - q[j] - margin
        d_lower = q[j] - limits[j,0] - margin
        # YOUR CODE: grad_j = gain*(1/d_lower - 1/d_upper)
        pass
    return grad

# limits = np.array([[-1,1],[-1,1]])
# print(joint_limit_gradient(np.array([0.9, 0.0]), limits))
print('Implement joint_limit_gradient.')


# %% [markdown]
# ---
# ## Part 3: Strict Priority Solver

# %%
def solve_strict_priority(J_list, e_list, damping=0.01):
    """Solve tasks with strict priority order."""
    n = J_list[0].shape[1]
    dq_total = np.zeros(n)
    N = np.eye(n)
    for J_i, e_i in zip(J_list, e_list):
        J_i_N = J_i @ N
        e_hat = e_i - J_i @ dq_total
        # YOUR CODE: DLS solve for dq_i = (J_i_N)^+ @ e_hat
        # dq_total += N @ dq_i
        # N = N @ null_space_projector(J_i_N)
        pass
    return dq_total

print('Implement solve_strict_priority.')

# %% [markdown]
# ---
# ## Part 4: 3-Level Hierarchy Demo
#
# Level 1: End-effector pose
# Level 2: Joint limits
# Level 3: Posture attraction to home position

# %%
# Build a 3-level task stack for iiwa
q = np.zeros(7)
T_target = fk_dh.fk(np.array([0.3, -0.2, 0.5, 0.1, -0.3, 0.4, -0.1]))

# TODO: define J1 (6x7 spatial Jacobian), J2 (eye(7) for joint limits), J3 (eye(7) for posture)
# TODO: define e1 (twist error), e2 (joint limit gradient), e3 (posture attraction)
# TODO: solve

print('Implement 3-level hierarchy demo.')
print('Contrast: with vs without secondary tasks — does the EE still converge?')

# %% [markdown]
# ---
# ## Summary
# - [ ] Implemented null-space projector
# - [ ] Implemented joint limit gradient
# - [ ] Implemented strict priority solver
# - [ ] Built 3-level task hierarchy
#
# > Next: [03_exercise.ipynb](./03_exercise.ipynb)
