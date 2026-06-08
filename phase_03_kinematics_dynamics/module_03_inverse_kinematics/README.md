# Module 3.3 — 逆运动学 (Inverse Kinematics)

## 概述

逆运动学是机器人控制的核心——给定目标末端位姿，找到对应的关节角度。本模块覆盖数值方法（Newton-Raphson, DLS）、解析方法（Pieper 准则）和混合方法（TRAC-IK 风格）。

## 学习目标

完成本模块后，你将能够：

1. 用 twist 误差公式计算 SE(3) 空间中的位姿误差
2. 实现 Newton-Raphson IK（雅可比伪逆迭代）
3. 实现 Damped Least Squares IK（奇异稳健）
4. 理解自适应阻尼的原理
5. 实现零空间投影（冗余臂次级任务）
6. 搭建 TRAC-IK 风格的混合 IK 求解器
7. 用 DLS 生成笛卡尔空间直线轨迹

## 前置知识

- Module 3.1: SE(3), se(3), Log/Exp maps, Adjoint
- Module 3.2: FK (DH + POE), 空间雅可比

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | NR vs DLS 对比、收敛可视化、解析 IK、混合求解、零空间 | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 从零实现 twist_error + NR + DLS + 零空间投影 | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | 收敛分析 + 直线轨迹跟踪 + 零空间避障 | 1.5 h |

## 参考实现

- `code/src/ik_numerical.py` — NR, DLS, SDLS IK + twist/pose 误差 + 零空间 + 关节限位 + 避障
- `code/src/ik_analytical.py` — UR5/UR5e 几何解耦 IK + Pieper 准则检测
- `code/src/ik_solver.py` — 混合求解器 (TRAC-IK 风格) + 工厂函数
- `code/tests/test_ik.py` — 26 tests 全部通过

## 参考文献

- [references/papers.md](references/papers.md)
- [theory/lecture_notes.md](theory/lecture_notes.md)

## 时间分配 (~5.0 h)
