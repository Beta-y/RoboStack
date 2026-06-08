# %% [markdown]
# # Module 3.6 — Rigid Body Dynamics: Interactive Theory
#
# ## Learning Objectives
# 1. **RNEA** — Recursive Newton-Euler (inverse dynamics)
# 2. **CRBA** — Mass matrix computation
# 3. **Forward dynamics** — q̈ = H⁻¹(τ - Cq̇ - g)
# 4. **Energy** — Kinetic + potential energy
#
# > Est: 1.5 h

# %%
import numpy as np, math, sys, os
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','code','src'))
from dynamics_model import make_2link_planar_model, make_ur5_model
from rnea import rnea, gravity_torque, coriolis_torque
from crba import crba, forward_dynamics, kinetic_energy, potential_energy
import matplotlib.pyplot as plt

model = make_2link_planar_model(); ur5 = make_ur5_model()
print('Dynamics models loaded.')

# %% [markdown]
# ---
# ## 1. Inverse Dynamics (RNEA)
#
# τ = RNEA(q, q̇, q̈) — compute torques from motion.

# %%
# RNEA at rest → gravity compensation
q = np.array([math.radians(30), math.radians(45)])
tau = rnea(model, q, np.zeros(2), np.zeros(2))
print(f'Gravity torques at q=[30°,45°]: τ={np.round(tau,3)} Nm')

# With acceleration
tau_acc = rnea(model, q, np.zeros(2), np.array([2.0, 1.0]))
print(f'With q̈=[2,1]: τ={np.round(tau_acc,3)} Nm')

# %% [markdown]
# ### Prediction 1
# If you halve the mass of link 1, how does the gravity torque on joint 1 change? Exactly half, more than half, or less than half?

# %% [markdown]
# ---
# ## 2. Mass Matrix (CRBA)
#
# H(q) = CRBA(q) — the joint-space inertia matrix.

# %%
q_test = np.array([0.3, 0.5])
H = crba(model, q_test)
print(f'H({np.round(q_test,2)}):')
print(f'  [[{H[0,0]:.4f}, {H[0,1]:.4f}]')
print(f'   [{H[1,0]:.4f}, {H[1,1]:.4f}]]')
print(f'  Symmetric: {np.allclose(H, H.T)}')
print(f'  Diag dominant: {H[0,0]-abs(H[0,1]) > 0}')

# Sweep q2
q2_range = np.linspace(-np.pi, np.pi, 100)
H00_vals = [crba(model, np.array([0.0, q2]))[0,0] for q2 in q2_range]
plt.figure(figsize=(7,3))
plt.plot(np.degrees(q2_range), H00_vals, 'steelblue', linewidth=2)
plt.xlabel('q2 (deg)'); plt.ylabel('H[0,0]'); plt.title('Mass Matrix H[0,0] vs q2')
plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

# %% [markdown]
# ---
# ## 3. Forward Dynamics
#
# q̈ = H⁻¹(τ - Cq̇ - g) — compute acceleration from torques.

# %%
q = np.array([0.3, 0.5]); qd = np.array([0.5, -0.3])
tau = np.array([2.0, 0.5])
qdd = forward_dynamics(model, q, qd, tau)
print(f'Applied τ={tau}, resulting q̈={np.round(qdd,4)}')

# Verify: RNEA(q, qd, qdd) should recover tau
tau_recovered = rnea(model, q, qd, qdd)
print(f'Recovered τ={np.round(tau_recovered,4)}')
print(f'Match: {np.allclose(tau, tau_recovered)}')

# %% [markdown]
# ---
# ## 4. UR5 Dynamics
#
# 6-DOF industrial arm — mass matrix and gravity torque.

# %%
H_ur5 = crba(ur5, np.zeros(6))
print(f'UR5 H(0): shape {H_ur5.shape}')
print(f'  Trace: {np.trace(H_ur5):.3f}')
print(f'  Symmetric: {np.allclose(H_ur5, H_ur5.T, atol=1e-6)}')

# Gravity torque profile
tau_g = gravity_torque(ur5, np.zeros(6))
print(f'\nGravity at zero config: τ_g={np.round(tau_g,2)} Nm')

# %% [markdown]
# ---
# ## Summary
#
# | Algorithm | Input | Output | Complexity |
# |-----------|-------|--------|-----------|
# | RNEA | q, q̇, q̈ | τ | O(n) |
# | CRBA | q | H ∈ R^(n×n) | O(n²) |
# | Forward Dyn | q, q̇, τ | q̈ | O(n³) |
#
# ### Self-check
# 1. Why is RNEA O(n) but CRBA O(n²)?
# 2. What happens to H near a kinematic singularity?
# 3. How would you compute C(q,q̇) without finite differences?
#
# > Next: [02_code_along.ipynb](./02_code_along.ipynb)
