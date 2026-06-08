# Module 3.5 — Redundant DOF Optimization: Theory Notes

## 1. Kinematic Redundancy

A robot is **kinematically redundant** when it has more DOF than the task requires:
$$n > m \quad \text{where} \quad J \in \mathbb{R}^{m \times n}$$

The null space of $J$ has dimension $n - m$, giving the robot extra freedom to satisfy secondary objectives without affecting the primary task.

## 2. Null-Space Projector

$$N = I - J^+ J \in \mathbb{R}^{n \times n}$$

Properties:
- $N^T = N$ (symmetric)
- $N^2 = N$ (idempotent)
- $J \cdot N = 0$ (projects into $\ker(J)$)

For any secondary velocity $\dot{q}_2$:
$$J \cdot (N \cdot \dot{q}_2) = 0$$

## 3. Hierarchical Task Priority

For $k$ tasks ordered by priority:

$$N_0 = I$$
$$N_i = N_{i-1} \cdot \text{null}(J_i \cdot N_{i-1})$$

Combined velocity:
$$\dot{q} = \dot{q}_1 + N_1\dot{q}_2 + N_2\dot{q}_3 + \dots + N_{k-1}\dot{q}_k$$

Each $\dot{q}_i$ is solved in the null space of all higher-priority tasks.

## 4. Secondary Tasks

| Task | Formulation | Purpose |
|------|------------|---------|
| Joint limits | $H(q) = \sum -\log(q_{\max}-q_j) - \log(q_j-q_{\min})$ | Keep joints within range |
| Obstacle avoidance | $H(p) = \sum 1/d^2_{link,obs}$ | Push links away from obstacles |
| Posture attraction | $\dot{q} = -k(q - q_{pref})$ | Maintain preferred configuration |
| Manipulability | $\nabla_q w(q)$ via finite differences | Avoid singularities |

## References

- Siciliano & Slotine — *A General Framework for Managing Multiple Tasks* (ICAR 1991)
- Maciejewski & Klein — *Obstacle Avoidance for Kinematically Redundant Manipulators* (IJRR 1985)
- Nakamura — *Advanced Robotics: Redundancy and Optimization* (1990)
