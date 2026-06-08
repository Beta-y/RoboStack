# %% [markdown]
# # Module 3.4 — Jacobian & Singularity: Interactive Theory
#
# ## Learning Objectives
#
# 1. **Jacobian types** — Geometric vs analytical
# 2. **SVD** — Singular value decomposition of the Jacobian
# 3. **Manipulability ellipsoids** — Velocity & force duality
# 4. **Singularity detection** — Condition number, σ_min, classification
# 5. **Adaptive DLS** — Singularity-robust damping
#
# > Est: 1.5 h

# %%
import numpy as np, math, sys, os
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','code','src'))
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','..','module_01_spatial_motion','code','src'))
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','..','module_02_forward_kinematics','code','src'))
from jacobian_analysis import *
from singularity_detection import *
from robot_models import get_ur5_poe_fk, get_ur5_dh_fk
print('Libraries loaded.')

# %% [markdown]
# ---
# ## 1. SVD of the Jacobian
#
# $$J = U \Sigma V^\top = \sum \sigma_i \, u_i \, v_i^\top$$
#
# - $\sigma_i$: singular values
# - $u_i$: task-space principal directions
# - $v_i$: joint-space principal directions

# %%
poe_fk = get_ur5_poe_fk()
q = np.array([0.5, -0.3, 0.8, 0.2, -0.4, 0.6])
J = poe_fk.space_jacobian(q)
U, S, Vt = jacobian_svd(J)

print('Singular values:')
for i, s in enumerate(S):
    bar = '█' * int(s / S[0] * 40)
    print(f'  σ_{i+1} = {s:10.6f} {bar}')
print(f'\nCondition number κ = {S[0]/S[-1]:.1f}')
print(f'Isotropy = {S[-1]/S[0]:.4f}')

# %% [markdown]
# ### Prediction 1
#
# If $\sigma_6 \approx 0$, what does that tell us about the robot's ability to move in the direction $u_6$?

# %% [markdown]
# ---
# ## 2. Velocity & Force Ellipsoids
#
# Velocity: $\{\dot{x} = J\dot{q} \mid \|\dot{q}\| \le 1\}$ — axes $\sigma_i u_i$
#
# Force: $\{\tau = J^\top F \mid \|F\| \le 1\}$ — axes $u_i / \sigma_i$

# %%
# Visualize position ellipsoid (first 3 rows)
J_p = J[:3, :]
axes_v, lengths_v = velocity_ellipsoid_axes(J_p)
axes_f, lengths_f = force_ellipsoid(J_p)

print('Position subspace (3D):')
print(f'  Velocity axes: {lengths_v}')
print(f'  Force axes:    {lengths_f}')
print(f'\nDuality: direction with best velocity = worst force, and vice versa.')
print(f'  max v / min f ratio: {lengths_v[0]/lengths_v[-1]:.1f}')

# %% [markdown]
# ---
# ## 3. Singularity Scan on UR5

# %%
detector = SingularityDetector(cond_threshold=100, sigma_min_threshold=0.01)

# Scan different wrist configurations
print('Wrist θ_5 sweep — approach wrist singularity at θ_5=0:\n')
for deg in [90, 45, 20, 10, 5, 1]:
    q = np.array([0.3, 0.5, 0.7, 0.1, math.radians(deg), 0.5])
    J = poe_fk.space_jacobian(q)
    report = detector.report(J, q)
    print(f'  θ_5={deg:3d}°: σ_min={report["sigma_min"]:.4f} 'f'κ={report["condition_number"]:.0f} 'f'{"SINGULAR" if report["is_singular"] else ""}')

# %% [markdown]
# ---
# ## 4. Adaptive DLS Damping
#
# $$\lambda(\sigma_{\min}) = \lambda_{\max} \cdot \left(1 - \frac{\sigma_{\min}}{\tau}\right)^2$$

# %%
sigmas = np.logspace(-3, 0, 100)
lam = [adaptive_dls_damping(np.diag([1,1,1,1,1,s]), sigma_min_threshold=0.1, damping_max=1.0)
       for s in sigmas]

plt.figure(figsize=(8,4))
plt.semilogx(sigmas, lam, 'steelblue', linewidth=3)
plt.axvline(0.1, color='red', linestyle='--', label='Threshold τ=0.1')
plt.xlabel('σ_min'); plt.ylabel('λ (damping)')
plt.title('Adaptive DLS Damping', fontweight='bold')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

# %% [markdown]
# ---
# ## Summary
#
# | Concept | Formula | Key Insight |
# |---------|---------|------------|
# | SVD | $J = U\Sigma V^\top$ | Decomposes into principal directions |
# | Yoshikawa | $w = \prod \sigma_i$ | Ellipsoid volume |
# | Condition | $κ = \sigma_{\max}/\sigma_{\min}$ | $κ=1$ = isotropic |
# | Vel/Force dual | $\sigma_i$ vs $1/\sigma_i$ | Trade-off |
# | Adaptive DLS | $λ(\sigma_{\min})$ | Smooth singular transition |
#
# ### Self-check
# 1. Why does $κ \to \infty$ at a singularity?
# 2. What does the force ellipsoid tell us about singularity utility?
# 3. Why is adaptive damping better than constant damping?
#
# > Next: [02_code_along.ipynb](./02_code_along.ipynb)
