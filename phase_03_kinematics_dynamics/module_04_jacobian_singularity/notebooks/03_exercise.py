# %% [markdown]
# # Module 3.4 — Exercise: UR5 Singularity Analysis + Manipulability Optimisation
#
# ## Problem Statement
#
# ### Part A: UR5 Singularity Map (40 pts)
# 1. Sample 5000 random UR5 configurations
# 2. Compute σ_min and κ for each
# 3. Identify and classify singular regions
# 4. Plot 2D singularity heatmaps (project onto joint pairs)
#
# ### Part B: Manipulability Optimisation (30 pts)
# 1. Find the most isotropic UR5 configuration (min κ)
# 2. Find the configuration with maximum Yoshikawa manipulability
# 3. Compare: are they the same config?
#
# ### Part C: Adaptive DLS Trajectory (30 pts)
# 1. Generate a Cartesian path that passes near a singularity
# 2. Compare DLS with fixed λ vs adaptive λ
# 3. Plot joint velocities and damping adaptation
#
# > Est: 1.5 h

# %%
import numpy as np, math, sys, os, matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','code','src'))
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','..','module_01_spatial_motion','code','src'))
sys.path.insert(0, os.path.join(os.getcwd(),'..','..','..','module_02_forward_kinematics','code','src'))
from jacobian_analysis import *
from singularity_detection import *
from robot_models import get_ur5_poe_fk
print('Ready.')

# %% [markdown]
# ---
# ## Part A: UR5 Singularity Map (40 pts)

# %%
poe_fk = get_ur5_poe_fk()
n_samples = 5000
results = []

# TODO: Sample configurations and compute manipulability
np.random.seed(42)
for i in range(n_samples):
    q = np.random.uniform(-np.pi, np.pi, 6)
    J = poe_fk.space_jacobian(q)
    # NOTE: configs at/near zero may be singular; skip if σ_min ≈ 0
    # YOUR CODE: compute w, κ, σ_min
    pass

print(f'Sampled {n_samples} configs.')
print('TODO: Analyse and visualise singularity distribution.')

# %% [markdown]
# ---
# ## Part B: Manipulability Optimisation (30 pts)

# %%
# TODO: Find the most isotropic configuration
# Strategy: random search with local refinement
best_q = np.zeros(6)
best_iso = 0.0

np.random.seed(42)
for trial in range(1000):
    q = np.random.uniform(-np.pi, np.pi, 6)
    J = poe_fk.space_jacobian(q)
    # YOUR CODE: compute isotropy, track best
    pass

print(f'Best isotropy: {best_iso:.4f}')
print(f'Best config: {best_q}')

# TODO: Optimise for max Yoshikawa manipulability
print('\nNow maximise Yoshikawa manipulability. Same config?')

# %% [markdown]
# ---
# ## Part C: Adaptive DLS Trajectory (30 pts)

# %%
# TODO: Compare fixed-λ vs adaptive-λ DLS on a path through a singularity

# Generate a trajectory that approaches θ_5 = 0 (wrist singularity)
q_traj = []
for t in np.linspace(0, 1, 30):
    q = np.array([0.5, -0.3, 0.8, 0.2, math.radians(90*(1-t)), 0.5])
    q_traj.append(q)

# TODO: For each q, compute fixed-λ and adaptive-λ damping values
# Compare joint velocities

print('Implement adaptive vs fixed damping comparison.')

# %% [markdown]
# ---
# ## Grading Rubric
#
# | Part | Points | Criteria |
# |------|--------|----------|
# | A — Sampling | 15 | 5000 configs, all metrics computed |
# | A — Visualisation | 15 | Heatmap + singular region identification |
# | A — Classification | 10 | Boundary/wrist/interior classified |
# | B — Isotropy search | 15 | Best κ < some threshold |
# | B — Comparison | 15 | Max w ≠ max isotropy — explain why |
# | C — Trajectory generation | 15 | Path passes near singularity |
# | C — Damping comparison | 15 | Adaptive λ → smoother velocities |
# | **Total** | **100** | |
#
# > Post-exercise: Can you explain why the best isotropy and max manipulability configurations are different? Hint: consider the volume vs shape of the ellipsoid.
