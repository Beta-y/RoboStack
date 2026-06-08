# %% [markdown]
# # Module 3.5 — Redundant DOF: Interactive Theory
#
# ## Learning Objectives
# 1. **Null-space projection** — $N = I - J^+J$
# 2. **Task priority** — Recursive null-space nesting
# 3. **Secondary tasks** — Joint limits, obstacle avoidance, posture, manipulability
# 4. **3-level hierarchy** — Production-grade redundant control
#
# > Est: 1.5 h

# %%
import numpy as np, math, sys, os
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','code','src'))
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','..','module_02_forward_kinematics','code','src'))
from null_space import null_space_projector, solve_strict_priority
from hierarchical_solver import RedundantIKSolver
from robot_models import get_iiwa_dh_fk, get_iiwa_poe_fk, LBR_IIWA_JOINT_LIMITS
from se3 import se3_get_translation
print('Ready.')

# %% [markdown]
# ---
# ## 1. Null-Space Projector
#
# $N = I - J^+ J$ — projects joint velocities into $\ker(J)$.

# %%
iiwa_poe = get_iiwa_poe_fk()
J = iiwa_poe.space_jacobian(np.zeros(7))
N = null_space_projector(J)

print(f'J shape: {J.shape} → N shape: {N.shape}')
print(f'N symmetric? {np.allclose(N, N.T, atol=1e-8)}')
print(f'N idempotent? {np.allclose(N@N, N, atol=1e-6)}')
print(f'J@N ≈ 0? {np.allclose(J@N, 0, atol=1e-6)}')
print(f'\nNull-space dimension: {np.trace(N):.1f} (expected ~{7-6}=1 for iiwa)')

# %% [markdown]
# ### Prediction 1
# If n−m = 2 (e.g., 8-DOF arm, 6-DOF task), what dimension is the null space? How many independent secondary tasks can you add?

# %% [markdown]
# ---
# ## 2. Strict Priority Task Resolution

# %%
# Demo: 3 tasks on a 3-DOF system
J1 = np.array([[1, 0, 0]]); e1 = np.array([2.0])
J2 = np.array([[0, 1, 0]]); e2 = np.array([1.0])
J3 = np.array([[0, 0, 1]]); e3 = np.array([0.5])

dq = solve_strict_priority([J1, J2, J3], [e1, e2, e3], damping=0.001)
print(f'dq = {dq}')
print(f'J1·dq = {J1@dq} (target: {e1})')
print(f'J2·dq = {J2@dq} (target: {e2})')
print(f'J3·dq = {J3@dq} (target: {e3})')

# %% [markdown]
# ---
# ## 3. Redundant IK with Secondary Tasks
#
# 3-level hierarchy:
# 1. End-effector pose (primary)
# 2. Joint limit avoidance
# 3. Posture attraction

# %%
fk_dh = get_iiwa_dh_fk()
solver = RedundantIKSolver(fk_dh.fk, iiwa_poe.space_jacobian, n_joints=7)
solver.set_joint_limits(LBR_IIWA_JOINT_LIMITS)
solver.set_preferred_posture(np.array([0.5, -0.2, 0.3, 0.0, -0.1, 0.2, 0.0]))

T_target = fk_dh.fk(np.zeros(7))
q, success = solver.solve(T_target, np.zeros(7), max_iter=500,
                           tol_trans=1e-3, tol_rot=1e-2)
print(f'Converged: {success}')
print(f'Iterations: {solver.info["iterations"]}')
print(f'Final error: {solver.info["error_history"][-1]:.2e}')

# %% [markdown]
# ---
# ## Summary
#
# | Concept | Formula | Key Insight |
# |---------|---------|------------|
# | Null space | $N = I - J^+J$ | Maps to $\ker(J)$ |
# | Priority recursion | $N_i = N_{i-1} \cdot \text{null}(J_i N_{i-1})$ | Strict hierarchy |
# | Joint limits | $\nabla_q \log$-barrier | Safety-critical secondary |
# | Posture | $\dot{q} = -k(q - q_{pref})$ | Maintain natural pose |
#
# ### Self-check
# 1. Why does $N^2 = N$? Prove it from $J^+JJ^+ = J^+$.
# 2. What happens if task 1 leaves 0 DOF for task 2?
# 3. Why is posture the lowest-priority task?
#
# > Next: [02_code_along.ipynb](./02_code_along.ipynb)
