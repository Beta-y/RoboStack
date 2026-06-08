"""Module 3.3 — Inverse Kinematics.

Numerical (Newton-Raphson, DLS, SDLS), analytical (UR5/UR5e), and hybrid
(TRAC-IK style) IK solvers.
"""

from .ik_numerical import (
    NumericalIK, NewtonRaphsonIK, DampedLeastSquaresIK, SelectiveDLSIK,
    pose_error_twist, pose_error_split, position_error,
    null_space_project, joint_center_attraction, obstacle_avoidance_potential,
)
from .ik_analytical import (
    ur5_ik, has_spherical_wrist, pieper_decouple,
    UR5_DH_A, UR5_DH_D, UR5E_DH_A, UR5E_DH_D,
)
from .ik_solver import (
    IKSolver, NumericalIKSolver, AnalyticalIKSolver, HybridIKSolver,
    create_ur5_hybrid_solver,
)
