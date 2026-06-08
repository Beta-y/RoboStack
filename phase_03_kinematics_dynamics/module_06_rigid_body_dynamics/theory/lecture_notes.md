# Module 3.6 — Rigid Body Dynamics: Theory Notes

## 1. Dynamics Problem

**Forward dynamics**: given q, q̇, τ → compute q̈
**Inverse dynamics**: given q, q̇, q̈ → compute τ

Equation of motion:
$$\tau = H(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q)$$

where:
- $H(q)$: n×n mass matrix (symmetric positive definite)
- $C(q,\dot{q})$: Coriolis/centrifugal matrix
- $g(q)$: gravity torque vector

## 2. Recursive Newton-Euler Algorithm (RNEA)

Two-pass algorithm:

**Forward pass** (base → tip):
$$\omega_i = \omega_{i-1} + \dot{q}_i z_{i-1}$$
$$\alpha_i = \alpha_{i-1} + \ddot{q}_i z_{i-1} + \omega_{i-1} \times (\dot{q}_i z_{i-1})$$
$$a_{c,i} = a_i + \alpha_i \times c_i + \omega_i \times (\omega_i \times c_i)$$
$$F_i = m_i a_{c,i}$$
$$N_i = I_i \alpha_i + \omega_i \times (I_i \omega_i)$$

**Backward pass** (tip → base):
$$f_i = F_i + f_{i+1}$$
$$n_i = N_i + n_{i+1} + c_i \times F_i + r_{i,i+1} \times f_{i+1}$$
$$\tau_i = n_i^T z_{i-1}$$

## 3. Composite Rigid Body Algorithm (CRBA)

Computes $H(q)$ column by column using RNEA with q̇=0, g=0:
$$H_{:,j} = \text{RNEA}(q, \dot{q}=0, \ddot{q}=e_j)_{g=0}$$

## 4. Energy

Kinetic: $T = \frac{1}{2}\dot{q}^T H(q) \dot{q}$
Potential: $U = \sum m_i g^T h_i$

## References
- Featherstone — *Rigid Body Dynamics Algorithms* (2008)
- Luh, Walker, Paul — *On-Line Computational Scheme for Mechanical Manipulators* (1980)
- Lynch & Park — *Modern Robotics* (Ch. 8)
