# Module 3.6 — Rigid Body Dynamics

## Overview

Rigid body dynamics connects motion (q, q̇, q̈) to forces (τ) via the recursive Newton-Euler algorithm. This module implements RNEA for inverse dynamics, CRBA for the mass matrix, and forward dynamics — completing Phase 3's kinematics-to-dynamics chain.

## Learning Objectives

1. Implement RNEA forward pass (velocity/acceleration propagation)
2. Implement RNEA backward pass (force/torque propagation)
3. Compute the joint-space mass matrix via CRBA
4. Solve forward dynamics: q̈ = H⁻¹(τ - Cq̇ - g)
5. Apply to 2-DOF planar arm and UR5

## Notebooks

| Notebook | Type | Content | Est |
|----------|------|---------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | Theory | RNEA/CRBA forward/backward passes, UR5 demo | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | Code-along | Implement RNEA + CRBA + forward dynamics | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | Exercise | Gravity compensation, forward sim, mass matrix analysis | 1.5 h |

## Reference Implementations

- `code/src/dynamics_model.py` — DynamicsModel, LinkParams, example models (2-link, UR5)
- `code/src/rnea.py` — RNEA inverse dynamics, gravity torque, Coriolis torque
- `code/src/crba.py` — CRBA mass matrix, forward dynamics, kinetic/potential energy
- `code/tests/test_dynamics.py` — 23 tests (all pass)

## Time Budget: ~5.0 h
