# Module 3.4 — Jacobian & Singularities

## Overview

The Jacobian is the central object connecting joint space to task space. Understanding its structure — via SVD, manipulability measures, and ellipsoids — is essential for singularity detection and avoidance in robot control.

## Learning Objectives

1. Distinguish geometric vs analytical Jacobian
2. Perform SVD on the Jacobian and interpret singular values/vectors
3. Compute manipulability measures (Yoshikawa, condition number, isotropy)
4. Construct and interpret velocity/force manipulability ellipsoids
5. Detect and classify singularities (boundary, interior, wrist)
6. Implement adaptive DLS damping for singularity-robust control

## Notebooks

| Notebook | Type | Content | Est |
|----------|------|---------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | Theory | SVD, ellipsoids, singularity scan, adaptive damping demo | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | Code-along | Implement SVD + manipulability + ellipsoids + adaptive DLS | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | Exercise | UR5 singularity map + manipulability optimisation + DLS trajectory | 1.5 h |

## Reference Implementations

- `code/src/jacobian_analysis.py` — SVD, manipulability measures, velocity/force ellipsoids, directional manipulability
- `code/src/singularity_detection.py` — SingularityDetector, adaptive DLS damping, trajectory scanner
- `code/tests/test_jacobian_singularity.py` — 30 tests (all pass)

## Time Budget: ~5.0 h
