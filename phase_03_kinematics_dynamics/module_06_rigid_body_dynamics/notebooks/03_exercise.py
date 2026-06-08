# %% [markdown]
# # Module 3.6 — Exercise: Dynamics Simulation + Gravity Compensation
#
# ## Problem Statement
#
# ### Part A: Gravity Compensation Controller (35 pts)
# 1. Compute gravity torques for UR5 across a trajectory
# 2. Implement feed-forward gravity compensation: τ = τ_g(q) + Kp·(q_des - q) + Kd·(q̇_des - q̇)
# 3. Simulate the response
#
# ### Part B: Forward Dynamics Simulation (35 pts)
# 1. Implement Euler integration of the dynamics equation
# 2. Simulate the 2-link arm under gravity from an initial condition
# 3. Plot joint angles vs time (should show pendulum-like motion)
#
# ### Part C: Mass Matrix Analysis (30 pts)
# 1. Compute and plot the UR5 mass matrix condition number across random configurations
# 2. Identify configurations where the mass matrix is ill-conditioned
# 3. Relate to kinematic singularities from Module 3.4
#
# > Est: 1.5 h

# %%
import numpy as np, math, sys, os, matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','code','src'))
from dynamics_model import make_2link_planar_model, make_ur5_model
from rnea import rnea, gravity_torque
from crba import crba, forward_dynamics
model = make_2link_planar_model(); ur5 = make_ur5_model()
print('Ready.')

# %% [markdown]
# ---
# ## Part A: Gravity Compensation (35 pts)

# %%
# TODO: Gravity compensation controller
Kp, Kd = 50.0, 5.0
q_des = np.array([math.radians(30), math.radians(45)])  # desired position

# Compute gravity torque at desired position
# tau_g = gravity_torque(model, q_des)

# Simulate with PD + gravity compensation

print('Implement gravity compensation controller.')
print('Compare: with vs without gravity compensation — steady-state error.')

# %% [markdown]
# ---
# ## Part B: Forward Dynamics Simulation (35 pts)

# %%
# TODO: Euler integration of forward dynamics
# q_{k+1} = q_k + dt * qd_k
# qd_{k+1} = qd_k + dt * qdd_k
# where qdd_k = forward_dynamics(model, q_k, qd_k, tau=0) (free motion under gravity)

q = np.array([math.radians(0), math.radians(0)])  # start hanging down...
# Actually for the planar model with grav along z, maybe start at 90°
q = np.array([math.radians(45), math.radians(0)])
qd = np.array([0.0, 0.0])

dt = 0.001; n_steps = 2000
q_hist = [q.copy()]

for step in range(n_steps):
    # YOUR CODE: qdd = forward_dynamics(model, q, qd, tau=np.zeros(2))
    # qd += dt * qdd
    # q += dt * qd
    pass

print('Implement forward dynamics simulation.')
print('Plot joint angles vs time — should show pendulum motion.')

# %% [markdown]
# ---
# ## Part C: Mass Matrix Analysis (30 pts)

# %%
# TODO: UR5 mass matrix condition number across configurations
np.random.seed(42)
conds = []
for _ in range(500):
    q = np.random.uniform(-np.pi, np.pi, 6)
    H = crba(ur5, q)
    # YOUR CODE: compute condition number of H
    pass

print('Implement mass matrix condition analysis.')
print('Compare: κ(H) distribution vs κ(J) from Module 3.4 — correlated?')

# %% [markdown]
# ---
# ## Grading Rubric
#
# | Part | Points | Criteria |
# |------|--------|----------|
# | A — Gravity computation | 15 | Correct τ_g for UR5 |
# | A — Compensation controller | 20 | PD+g reduces steady-state error to ~0 |
# | B — Euler integration | 15 | Correct forward dynamics integration |
# | B — Pendulum visualisation | 20 | Physically plausible motion |
# | C — Mass matrix condition | 15 | κ(H) histogram |
# | C — Singularity correlation | 15 | Comparison with kinematic singularities |
# | **Total** | **100** | |
#
# > Post-exercise: Why does an ill-conditioned mass matrix make forward dynamics numerically challenging?
