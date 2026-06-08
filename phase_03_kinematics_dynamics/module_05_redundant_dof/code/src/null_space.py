"""Null-Space Projection and Task Priority Framework.

Provides the mathematical foundation for exploiting kinematic redundancy
in robots with more DOF than the task requires (n > m).

Core concepts:
    - Null-space projector: N = I - J⁺J  (projects into ker(J))
    - Task augmentation: stack multiple tasks with strict priority
    - Recursive null-space: N_{k|k-1} = N_{k-1} - (J_k·N_{k-1})⁺·(J_k·N_{k-1})

References:
    - Siciliano & Slotine — A General Framework for Managing Multiple Tasks
      in Highly Redundant Robotic Manipulators (ICAR, 1991)
    - Nakamura — Advanced Robotics: Redundancy and Optimization (1990)
"""

import numpy as np
from typing import List, Callable, Optional, Tuple


# ──────────────────────────────────────────────────────────────────────
# Null-space projector
# ──────────────────────────────────────────────────────────────────────

def null_space_projector(J: np.ndarray,
                          reg: float = 1e-8) -> np.ndarray:
    """Compute the null-space projector N = I - J⁺J ∈ R^(n×n).

    N projects joint velocities into the null space of J, meaning:
        J · (N · dq) = 0  for any dq

    This allows secondary tasks to be executed without affecting the
    primary task.

    Args:
        J: (m, n) Jacobian matrix.
        reg: Regularisation for pseudoinverse (prevents numerical issues).

    Returns:
        (n, n) null-space projector.
    """
    m, n = J.shape
    # Damped pseudoinverse: J⁺ = J^T·(J·J^T + reg·I)^{-1}  (when m ≤ n)
    if m <= n:
        JJt_reg = J @ J.T + reg * np.eye(m)
        J_pinv = J.T @ np.linalg.solve(JJt_reg, np.eye(m))
    else:
        JtJ_reg = J.T @ J + reg * np.eye(n)
        J_pinv = np.linalg.solve(JtJ_reg, J.T)
    N = np.eye(n) - J_pinv @ J
    return N


def null_space_project(J: np.ndarray, dq_secondary: np.ndarray,
                        reg: float = 1e-8) -> np.ndarray:
    """Project a secondary joint velocity into the null space of J.

    dq_proj = N · dq_secondary  where N = I - J⁺J

    Args:
        J: (m, n) Jacobian.
        dq_secondary: (n,) secondary task joint velocity.
        reg: Regularisation.

    Returns:
        (n,) projected joint velocity that does NOT affect J's task.
    """
    N = null_space_projector(J, reg)
    return N @ dq_secondary


# ──────────────────────────────────────────────────────────────────────
# Augmented Jacobian for multiple equal-priority tasks
# ──────────────────────────────────────────────────────────────────────

def augmented_jacobian(J_list: List[np.ndarray]) -> np.ndarray:
    """Stack multiple task Jacobians into an augmented Jacobian.

    J_aug = [J_1; J_2; ...; J_k]  ∈ R^{(m_1+...+m_k) × n}

    All tasks have equal priority — solved jointly via least squares.

    Args:
        J_list: List of (m_i, n) Jacobians.

    Returns:
        Augmented Jacobian.
    """
    return np.vstack(J_list)


def augmented_error(e_list: List[np.ndarray]) -> np.ndarray:
    """Stack task errors for the augmented Jacobian.

    e_aug = [e_1; e_2; ...; e_k]
    """
    return np.concatenate(e_list)


# ──────────────────────────────────────────────────────────────────────
# Recursive null-space for strict task priority
# ──────────────────────────────────────────────────────────────────────

def recursive_null_space(J_list: List[np.ndarray],
                          reg: float = 1e-8) -> List[np.ndarray]:
    """Compute the recursive null-space projectors for a priority-ordered task stack.

    N_0 = I
    N_k = N_{k-1} - (J_k · N_{k-1})⁺ · (J_k · N_{k-1})

    Each N_k projects into the null space of all tasks 1..k combined.

    Args:
        J_list: List of (m_i, n) task Jacobians in priority order (highest first).
        reg: Regularisation.

    Returns:
        List of (n, n) null-space projectors N_0, N_1, ..., N_k.
    """
    k = len(J_list)
    if k == 0:
        return []
    n = J_list[0].shape[1]
    N_list = [np.eye(n)]  # N_0
    for i in range(k):
        J_i_N = J_list[i] @ N_list[-1]
        N_i = N_list[-1] @ null_space_projector(J_i_N, reg)
        N_list.append(N_i)
    return N_list


# ──────────────────────────────────────────────────────────────────────
# Strict priority task resolver
# ──────────────────────────────────────────────────────────────────────

def solve_strict_priority(J_list: List[np.ndarray],
                           e_list: List[np.ndarray],
                           reg: float = 1e-8,
                           damping: float = 0.0) -> np.ndarray:
    """Solve a stack of tasks with strict priority ordering.

    For tasks ordered by priority (1 = highest):
        dq_1  = J_1⁺ · e_1               (primary solution)
        dq_2  = dq_1 + N_1 · (J_2·N_1)⁺ · (e_2 - J_2·dq_1)  (secondary)
        ...

    Each lower-priority task is solved in the null space of all higher-
    priority tasks.

    Args:
        J_list: List of (m_i, n) task Jacobians, highest priority first.
        e_list: List of (m_i,) task errors.
        reg: Regularisation.
        damping: DLS damping for each sub-problem.

    Returns:
        (n,) combined joint velocity.
    """
    k = len(J_list)
    n = J_list[0].shape[1]
    dq_total = np.zeros(n)
    N = np.eye(n)

    for i in range(k):
        J_i = J_list[i]
        e_i = e_list[i]
        J_i_N = J_i @ N
        e_i_hat = e_i - J_i @ dq_total

        # Solve: (J_i·N)·dq_i = ê_i with DLS
        m = J_i_N.shape[0]
        JJt = J_i_N @ J_i_N.T
        A = JJt + damping * damping * np.eye(m)
        dq_i = J_i_N.T @ np.linalg.solve(A, e_i_hat)

        dq_total = dq_total + N @ dq_i
        N = N @ null_space_projector(J_i_N, reg)

    return dq_total


# ──────────────────────────────────────────────────────────────────────
# Task definition helper
# ──────────────────────────────────────────────────────────────────────

class Task:
    """A task for hierarchical priority-based control.

    Each task has a Jacobian function J(q) and an error function e(q).
    Priority is determined by order in the task stack.
    """

    def __init__(self, name: str,
                 jacobian_fn: Callable[[np.ndarray], np.ndarray],
                 error_fn: Callable[[np.ndarray], np.ndarray],
                 weight: float = 1.0):
        self.name = name
        self.jacobian_fn = jacobian_fn
        self.error_fn = error_fn
        self.weight = weight

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        return self.jacobian_fn(q)

    def error(self, q: np.ndarray) -> np.ndarray:
        return self.error_fn(q)


class TaskStack:
    """Ordered stack of tasks for hierarchical resolution."""

    def __init__(self, tasks: Optional[List[Task]] = None):
        self.tasks: List[Task] = tasks or []

    def add_task(self, task: Task):
        self.tasks.append(task)

    def solve(self, q: np.ndarray,
              reg: float = 1e-8,
              damping: float = 0.01) -> np.ndarray:
        """Solve the task stack for a joint velocity at configuration q.

        Returns:
            (n,) combined joint velocity dq.
        """
        J_list = [t.jacobian(q) for t in self.tasks]
        e_list = [t.error(q) * t.weight for t in self.tasks]
        return solve_strict_priority(J_list, e_list, reg, damping)

    def __len__(self) -> int:
        return len(self.tasks)
