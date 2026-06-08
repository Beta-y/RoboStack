"""Module 3.4 — Jacobian Matrices and Singularities.

Jacobian analysis (SVD, manipulability, ellipsoids), singularity detection
and classification, and singularity avoidance (adaptive DLS, null-space).
"""

from .jacobian_analysis import (
    jacobian_svd,
    manipulability_yoshikawa,
    manipulability_condition_number,
    manipulability_min_singular_value,
    manipulability_isotropy,
    velocity_ellipsoid,
    velocity_ellipsoid_axes,
    force_ellipsoid,
    directional_manipulability,
    best_manipulability_direction,
    worst_manipulability_direction,
    decompose_jacobian,
    position_manipulability,
    orientation_manipulability,
    isotropy_objective,
)
from .singularity_detection import (
    SingularityDetector,
    adaptive_dls_damping,
    adaptive_dls_solve,
    manipulability_gradient,
    manipulability_gradient_from_jacobian,
    check_trajectory_singularity,
)
