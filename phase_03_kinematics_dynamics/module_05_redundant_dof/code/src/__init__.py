"""Module 3.5 — Redundant DOF Optimization.

Null-space projection, hierarchical task prioritization, and secondary
tasks (joint limits, obstacle avoidance, posture, manipulability).
"""

from .null_space import (
    null_space_projector, null_space_project,
    augmented_jacobian, augmented_error,
    recursive_null_space, solve_strict_priority,
    Task, TaskStack,
)
from .secondary_tasks import (
    joint_limit_potential, joint_limit_gradient,
    obstacle_avoidance_gradient, closest_distance_to_obstacle,
    posture_attraction, manipulability_maximisation_gradient,
    self_collision_avoidance,
)
from .hierarchical_solver import RedundantIKSolver
