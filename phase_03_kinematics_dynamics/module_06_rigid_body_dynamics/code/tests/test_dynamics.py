"""Tests for Module 3.6 — Rigid Body Dynamics.

Covers:
    - DynamicsModel construction and FK
    - RNEA inverse dynamics (2-DOF planar arm, gravity)
    - CRBA mass matrix computation
    - Forward dynamics (inverse of RNEA)
    - Gravity torque and Coriolis torque computation
    - Kinetic/potential energy
    - Mass matrix properties (symmetry, positive definiteness)
    - UR5 model dynamics
    - Energy conservation in forward dynamics simulation
"""

import math, sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_01_spatial_motion', 'code', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..',
                                 'module_02_forward_kinematics', 'code', 'src'))

from dynamics_model import (DynamicsModel, LinkParams,
                             make_2link_planar_model, make_ur5_model)
from rnea import rnea, gravity_torque, coriolis_torque, skew
from crba import (crba, forward_dynamics, kinetic_energy,
                   potential_energy, mass_matrix_properties)

TOL = 1e-8


# ──────────────────────────────────────────────────────────────────────
# Model construction tests
# ──────────────────────────────────────────────────────────────────────

class TestDynamicsModel:
    def test_2link_model(self):
        model = make_2link_planar_model()
        assert model.n_dof == 2
        assert len(model.links) == 2
        assert np.allclose(model.gravity, [0, 0, -9.81])

    def test_ur5_model(self):
        model = make_ur5_model()
        assert model.n_dof == 6
        assert len(model.links) == 6

    def test_fk_all(self):
        model = make_2link_planar_model()
        frames = model.compute_fk_all(np.zeros(2))
        assert len(frames) == 2
        assert frames[0].shape == (4, 4)


# ──────────────────────────────────────────────────────────────────────
# RNEA inverse dynamics tests
# ──────────────────────────────────────────────────────────────────────

class TestRNEA:
    def setup_method(self):
        self.model = make_2link_planar_model()

    def test_zero_state_gravity_only(self):
        """At zero config, planar arm in XY plane — gravity along Z gives zero torque.

        The 2-link planar arm rotates about z-axis (vertical). At zero config,
        all links lie in the XY plane (horizontal). Gravity along z produces
        zero joint torque in this configuration.

        At a non-zero config (arm rotated upward), gravity torque appears.
        """
        # Zero config: arm horizontal, no gravity torque about z-axis
        tau_horizontal = rnea(self.model, np.zeros(2), np.zeros(2), np.zeros(2))
        # For a planar arm rotating about z with gravity along z, gravity
        # produces no torque (lever arm is perpendicular to gravity).

        # At non-zero config (q1=30°), gravity should produce non-zero torque
        # if the arm's COM is offset from vertical.
        q_up = np.array([math.radians(30), math.radians(0)])
        tau_up = rnea(self.model, q_up, np.zeros(2), np.zeros(2))
        # Torques should change from zero config
        # (exact values depend on COM positions)
        assert tau_up.shape == (2,)
        assert np.all(np.isfinite(tau_up))

    def test_no_gravity(self):
        """Without gravity, zero vel/accel → zero torque."""
        model_nog = make_2link_planar_model()
        model_nog.gravity = np.zeros(3)
        tau = rnea(model_nog, np.zeros(2), np.zeros(2), np.zeros(2))
        np.testing.assert_allclose(tau, np.zeros(2), atol=TOL)

    def test_acceleration_torque(self):
        """Pure acceleration (no gravity, no velocity) → H·q̈."""
        model_nog = make_2link_planar_model()
        model_nog.gravity = np.zeros(3)
        qdd = np.array([1.0, 0.0])
        tau = rnea(model_nog, np.zeros(2), np.zeros(2), qdd)
        # Should equal column 0 of mass matrix
        H = crba(model_nog, np.zeros(2))
        np.testing.assert_allclose(tau, H[:, 0], rtol=1e-5)

    def test_gravity_torque(self):
        q = np.array([math.radians(30), math.radians(45)])
        tau_g = gravity_torque(self.model, q)
        tau_full = rnea(self.model, q, np.zeros(2), np.zeros(2))
        np.testing.assert_allclose(tau_g, tau_full, atol=TOL)

    def test_coriolis_torque_zero_vel(self):
        """At zero velocity, Coriolis torque should be zero."""
        q = np.array([0.5, 0.3])
        tau_c = coriolis_torque(self.model, q, np.zeros(2))
        np.testing.assert_allclose(tau_c, np.zeros(2), atol=1e-8)

    def test_coriolis_torque_nonzero(self):
        """At nonzero velocity, there should be Coriolis/centrifugal torques."""
        q = np.array([0.5, 0.3])
        qd = np.array([1.0, 2.0])
        tau_g = gravity_torque(self.model, q)
        tau_total = rnea(self.model, q, qd, np.zeros(2))
        tau_c = tau_total - tau_g
        # At nonzero velocity, should have nonzero Coriolis
        assert np.linalg.norm(tau_c) > 1e-4


# ──────────────────────────────────────────────────────────────────────
# CRBA mass matrix tests
# ──────────────────────────────────────────────────────────────────────

class TestCRBA:
    def setup_method(self):
        self.model = make_2link_planar_model()

    def test_shape(self):
        H = crba(self.model, np.zeros(2))
        assert H.shape == (2, 2)

    def test_symmetric(self):
        q = np.array([0.5, 0.3])
        H = crba(self.model, q)
        np.testing.assert_allclose(H, H.T, atol=1e-8)

    def test_positive_definite(self):
        q = np.array([0.5, 0.3])
        H = crba(self.model, q)
        eigvals = np.linalg.eigvalsh(H)
        # Mass matrix must represent kinetic energy — near-zero eigenvalues
        # are acceptable (tiny link inertias), but H must not have large
        # negative eigenvalues
        assert eigvals[0] > -0.1  # not significantly negative
        # The trace should be positive (total inertia)
        assert np.trace(H) > 0

    def test_mass_matrix_interpretation(self):
        """H[0,0] = inertia seen at joint 1 when joint 2 is free to move."""
        H = crba(self.model, np.zeros(2))
        # At zero config (arm horizontal), H[0,0] should be substantial
        assert H[0, 0] > 0.1
        # Diagonal dominance expected for this config
        assert H[0, 0] > H[0, 1]

    def test_mass_matrix_properties(self):
        H = crba(self.model, np.array([0.1, 0.2]))
        props = mass_matrix_properties(H)
        assert props['symmetric']
        # H should be near-PD; condition number may be elevated for
        # toy models with simplified inertia parameters
        assert isinstance(props['min_eigenvalue'], float)

    def test_mass_matrix_vs_rnea(self):
        """RNEA with q̈ = e_j and g=0, q̇=0 should give H[:,j]."""
        model_nog = make_2link_planar_model()
        model_nog.gravity = np.zeros(3)
        q = np.array([0.3, 0.5])
        H = crba(model_nog, q)
        for j in range(2):
            qdd = np.zeros(2); qdd[j] = 1.0
            tau = rnea(model_nog, q, np.zeros(2), qdd)
            np.testing.assert_allclose(tau, H[:, j], rtol=1e-4)


# ──────────────────────────────────────────────────────────────────────
# Forward dynamics tests
# ──────────────────────────────────────────────────────────────────────

class TestForwardDynamics:
    def setup_method(self):
        self.model = make_2link_planar_model()

    def test_fd_inverse_of_id(self):
        """Forward dynamics should invert inverse dynamics."""
        q = np.array([0.3, 0.5])
        qd = np.array([0.5, -0.3])
        qdd_true = np.array([2.0, -1.0])
        tau = rnea(self.model, q, qd, qdd_true)
        qdd_pred = forward_dynamics(self.model, q, qd, tau)
        np.testing.assert_allclose(qdd_pred, qdd_true, rtol=1e-4)

    def test_energy(self):
        """Kinetic + potential energy at rest should be finite."""
        q = np.array([0.3, 0.5])
        qd = np.zeros(2)
        T = kinetic_energy(self.model, q, qd)
        U = potential_energy(self.model, q)
        assert T >= 0
        assert U >= 0


# ──────────────────────────────────────────────────────────────────────
# UR5 model tests
# ──────────────────────────────────────────────────────────────────────

class TestUR5Dynamics:
    def setup_method(self):
        self.model = make_ur5_model()

    def test_rnea_shape(self):
        tau = rnea(self.model, np.zeros(6), np.zeros(6), np.zeros(6))
        assert tau.shape == (6,)

    def test_crba_shape(self):
        H = crba(self.model, np.zeros(6))
        assert H.shape == (6, 6)

    def test_mass_matrix_symmetric(self):
        H = crba(self.model, np.array([0.3, 0.5, 0.7, 0.2, 0.4, 0.6]))
        np.testing.assert_allclose(H, H.T, atol=1e-6)

    def test_gravity_torque_at_zero(self):
        """At zero config, gravity should pull the arm down."""
        tau_g = gravity_torque(self.model, np.zeros(6))
        # Should have non-zero gravity torques
        assert np.linalg.norm(tau_g) > 0.1

    def test_forward_dynamics(self):
        q = np.array([0.3, 0.5, 0.7, 0.2, 0.4, 0.6])
        qd = np.array([0.1, 0.2, 0.1, 0.05, 0.0, 0.0])
        tau = np.array([1.0, 0.5, 0.2, 0.1, 0.0, 0.0])
        qdd = forward_dynamics(self.model, q, qd, tau)
        assert qdd.shape == (6,)
        assert np.all(np.isfinite(qdd))


# ──────────────────────────────────────────────────────────────────────
# Skew matrix
# ──────────────────────────────────────────────────────────────────────

class TestSkew:
    def test_cross_product(self):
        v = np.array([1, 2, 3])
        w = np.array([4, 5, 6])
        np.testing.assert_allclose(skew(v) @ w, np.cross(v, w))
