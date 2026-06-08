# %% [markdown]
# # Module 3.5 — Exercise: Obstacle-Aware Redundant IK
#
# ## Problem Statement
#
# ### Part A: Null-Space Obstacle Avoidance (40 pts)
# 1. Place an obstacle near the iiwa workspace
# 2. Track a Cartesian path while avoiding the obstacle via null-space
# 3. Plot minimum obstacle distance vs time
#
# ### Part B: 3-Level Hierarchy Implementation (30 pts)
# 1. EE tracking (primary)
# 2. Joint limit avoidance (secondary)
# 3. Posture optimisation (tertiary)
# 4. Demonstrate that lower-priority tasks don't affect higher-priority ones
#
# ### Part C: Self-Collision Avoidance (30 pts)
# 1. Add self-collision detection between non-adjacent links
# 2. Add as a secondary task in the hierarchy
# 3. Show a configuration where self-collision is avoided
#
# > Est: 1.5 h

# %%
import numpy as np, math, sys, os, matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','code','src'))
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','..','module_02_forward_kinematics','code','src'))
from hierarchical_solver import RedundantIKSolver
from secondary_tasks import obstacle_avoidance_gradient, closest_distance_to_obstacle
from robot_models import get_iiwa_dh_fk, get_iiwa_poe_fk, LBR_IIWA_JOINT_LIMITS
from se3 import se3_get_translation
print('Ready.')

# %% [markdown]
# ---
# ## Part A: Obstacle Avoidance (40 pts)

# %%
fk_dh = get_iiwa_dh_fk()
poe_fk = get_iiwa_poe_fk()

solver = RedundantIKSolver(fk_dh.fk, poe_fk.space_jacobian, n_joints=7,
                            fk_all_frames_fn=fk_dh.fk_all_frames)
solver.set_joint_limits(LBR_IIWA_JOINT_LIMITS)
solver.add_obstacle(np.array([0.4, 0.0, 0.4]), 0.08)

# TODO: Track a trajectory, record min distance to obstacle

print('Implement obstacle avoidance tracking.')
print('Compare: min distance with vs without obstacle avoidance.')

# %% [markdown]
# ---
# ## Part B: 3-Level Hierarchy (30 pts)

# %%
# TODO: Demonstrate strict priority:
# 1. Secondary task (joint limits) does NOT affect EE tracking
# 2. Tertiary task (posture) does NOT affect joint limits or EE

q0 = np.zeros(7)
T_target = fk_dh.fk(np.array([0.3, -0.2, 0.5, 0.1, -0.3, 0.4, -0.1]))

# Solve with and without secondary tasks, compare EE error

print('Implement priority demonstration.')

# %% [markdown]
# ---
# ## Part C: Self-Collision Avoidance (30 pts)
#
# Place the iiwa in a configuration where two links are close together.

# %%
from secondary_tasks import self_collision_avoidance

# TODO: Find a near-self-collision config
# TODO: Show that the avoidance gradient pushes links apart
# TODO: Integrate as a secondary task

print('Implement self-collision avoidance.')
print('Show distance between close links before vs after avoidance.')

# %% [markdown]
# ---
# ## Grading Rubric
#
# | Part | Points | Criteria |
# |------|--------|----------|
# | A — Obstacle in null space | 20 | Obstacle avoidance doesn't affect EE tracking |
# | A — Distance visualisation | 20 | Distance plot shows avoidance |
# | B — 3-level stack | 15 | Three tasks solved correctly |
# | B — Priority verification | 15 | Lower tasks don't affect higher ones |
# | C — Self-collision detection | 15 | Detects close links |
# | C — Avoidance integration | 15 | Added to task hierarchy |
# | **Total** | **100** | |
#
# > Post-exercise: When would you use strict priority vs weighted sum for multi-task control?
