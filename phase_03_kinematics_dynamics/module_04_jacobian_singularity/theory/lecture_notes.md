# Module 3.4 — Jacobian & Singularity: Theory Notes

## 1. Geometric vs Analytical Jacobian

**Geometric (spatial) Jacobian** $J_s \in \mathbb{R}^{6 \times n}$ maps joint velocities to the spatial twist:
$$V_s = J_s(q) \cdot \dot{q}$$

**Analytical Jacobian** $J_A \in \mathbb{R}^{m \times n}$ maps to the derivative of a minimal parameterisation (e.g., Euler angles):
$$\dot{x}_A = J_A(q) \cdot \dot{q}$$

Key distinction: $J_s$ uses geometrically meaningful twist coordinates, while $J_A$ depends on the chosen orientation parameterisation and inherits its singularities (e.g., gimbal lock).

## 2. SVD of the Jacobian

$$J = U \Sigma V^\top = \sum_{i=1}^{r} \sigma_i \cdot u_i \cdot v_i^\top$$

- $\sigma_i$: singular values (r = min(m, n) nonzero)
- $u_i$: output principal directions (task space)
- $v_i$: input principal directions (joint space)

## 3. Manipulability Measures

| Measure | Formula | Meaning |
|---------|---------|---------|
| Yoshikawa | $w = \sqrt{\det(JJ^\top)}$ | Volume of velocity ellipsoid |
| Condition number | $\kappa = \sigma_{\max}/\sigma_{\min}$ | Isotropy ($\kappa=1$ ideal) |
| Min singular value | $\sigma_{\min}$ | Bottleneck direction |
| Isotropy | $\sigma_{\min}/\sigma_{\max}$ | $\in [0,1]$, 1 = isotropic |

## 4. Velocity/Force Ellipsoids

**Velocity**: $\{ \dot{x} = J\dot{q} \mid \|\dot{q}\| \le 1 \}$ — axes = $\sigma_i u_i$

**Force**: $\{ \tau = J^\top F \mid \|F\| \le 1 \}$ — axes = $u_i / \sigma_i$

Duality: directions of high velocity capability = directions of low force capability, and vice versa.

## 5. Singularity Types

- **Boundary**: Arm fully stretched/retracted (workspace boundary). $\sigma_{\min}(J_p) \approx 0$.
- **Interior**: Two joint axes aligned. Typically $\sigma_{\min}(J) \approx 0$.
- **Wrist**: Spherical wrist axes aligned ($\theta_5 \approx 0, \pi$). $\det(J_r) \approx 0$.

## 6. Singularity Avoidance — DLS

Adaptive damping: $\lambda(\sigma_{\min}) = \lambda_{\max} \cdot (1 - \sigma_{\min}/\tau)^2$ for $\sigma_{\min} < \tau$

This smoothly transitions from well-conditioned (no damping) to near-singular (full damping), avoiding the instability of pure Newton-Raphson.

## References

- Yoshikawa — *Manipulability of Robotic Mechanisms* (IJRR 1985)
- Nakamura & Hanafusa — *Inverse Kinematic Solutions With Singularity Robustness* (1986)
- Siciliano et al. — *Robotics*, Ch. 3
