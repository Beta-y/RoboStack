# Module 3.5 — Redundant DOF Optimization

## Overview

When a robot has more joints than the task requires (n > m), the extra degrees of freedom form a null space. This module teaches how to exploit that null space for secondary objectives — joint limit avoidance, obstacle avoidance, posture optimization — using strict task priority hierarchies.

## Learning Objectives

1. Derive and implement the null-space projector $N = I - J^+J$
2. Build recursive null-space projectors for strict-priority task stacks
3. Implement secondary tasks: joint limits, obstacle avoidance, posture, manipulability
4. Assemble a 3-level task hierarchy solver
5. Apply to 7-DOF iiwa redundant manipulator

## Notebooks

| Notebook | Type | Content | Est |
|----------|------|---------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | Theory | Null-space projector, priority recursion, 3-level demo | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | Code-along | Implement N, joint limits, priority solver, 3-level hierarchy | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | Exercise | Obstacle avoidance, 3-level priority demo, self-collision avoidance | 1.5 h |

## Reference Implementations

- `code/src/null_space.py` — Null-space projector, recursive null-space, strict priority solver, Task/TaskStack
- `code/src/secondary_tasks.py` — Joint limits, obstacle avoidance, posture, manipulability, self-collision
- `code/src/hierarchical_solver.py` — RedundantIKSolver with 3-level hierarchy
- `code/tests/test_redundant.py` — 21 tests (all pass)

## Time Budget: ~5.0 h
