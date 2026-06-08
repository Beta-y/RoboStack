# Module 3.2 — 前向运动学 (Forward Kinematics)

## 概述

前向运动学是机器人学中最基础的映射——给定关节角度，计算末端执行器在空间中的位姿。本模块覆盖两种 FK 参数化方法：DH 参数法（工业标准）和 POE 法（现代首选）。

## 学习目标

完成本模块后，你将能够：

1. 从 DH 参数表构建串联机械臂的 FK 链
2. 理解并实现 Product of Exponential (POE) FK 公式
3. 自动将 DH 参数转换为 POE 旋量轴表示
4. 计算空间雅可比矩阵（为 IK 做准备）
5. 对 UR5/UR5e/iiwa/人形臂等多种机器人运行 FK
6. 批量 FK：高效处理数千个配置（工作空间分析）

## 前置知识

- Module 3.1: 空间运动描述（SO(3), SE(3), 齐次变换, se(3) Exp/Log, DH 参数, 旋量轴）
- Phase 1: 线性代数、Python/NumPy

---

## 如何使用本模块

> ⚠️ **不要在 notebook 中一路 Shift+Enter 到底。**

### 三步学习法

```
🔮 预测 → ✍️ 动手 → 🧪 破坏
```

| 阶段 | 触发信号 | 你要做什么 |
|------|---------|-----------|
| **预测** | 看到 🔮 标记 | 写下你的判断再运行验证 |
| **动手** | 看到 TODO | 先自己写，写不出来再看渐进提示 |
| **破坏** | 看到 🧪 标记 | DH vs POE 对比 / 批量性能 / 雅可比条件数实验 |

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | DH/POE 框架对比、旋量轴可视化、空间雅可比、UR5/iiwa 实战、批量 FK | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 从零实现 DH 链 FK + POE FK + DH→POE 转换 + 空间雅可比 | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | 通用 FK 求解器 + UR5e 工作空间分析 + 人形臂前伸轨迹 | 1.5 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能写出 POE 空间系 FK 公式的完整形式
- [ ] 能解释旋量轴的物理含义（v 和 ω 各代表什么）
- [ ] 能对比 DH 和 POE 的优缺点（至少 3 条）
- [ ] 能说出 $M$ 矩阵在 POE 中的作用
- [ ] 能解释为什么在 $q=0$ 时 $J_s = [S_1|S_2|\\dots|S_n]$

### 02_code_along 通关标准

- [ ] 不看答案，能写 `dh_transform` 的完整 4×4 矩阵
- [ ] 亲手实现 DH 链 FK（迭代乘）
- [ ] 亲手构建转动关节旋量轴
- [ ] 亲手实现 POE 空间系 FK
- [ ] 亲手实现 DH → POE 转换
- [ ] 亲手实现空间雅可比

### 03_exercise 通关标准

- [ ] UR5e 零位末端位姿正确
- [ ] 批量 FK 1000 配置 < 50 ms
- [ ] 工作空间 3D 点云 + XY/XZ 投影完成
- [ ] 人形臂前伸运动收敛误差 < 1 mm

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 lecture_notes.md | 30 min | 10% |
| 运行 01_theory 交互 demo | 45 min | 15% |
| 跟练 02_code_along | 75 min | 25% |
| 破坏实验 | 20 min | 7% |
| 独立练习 03_exercise | 90 min | 30% |
| 对照清单自检 + 回补盲区 | 30 min | 10% |
| **总计** | **~5.0 h** | — |

---

## 参考实现

- `code/src/fk_dh.py` — DH FK：单配置/全帧/批量/位置提取 + 关节类型
- `code/src/fk_poe.py` — POE FK：空间系/体坐标系/全帧/批量 + 旋量轴 + DH→POE 转换 + 空间/体雅可比
- `code/src/robot_models.py` — UR5, UR5e, KUKA LBR iiwa 7, 人形臂 7-DOF 参数 + FK 工厂
- `code/tests/test_fk.py` — 42 tests 全部通过

## 参考文献

- [references/papers.md](references/papers.md) — 经典教材与必读论文
- [theory/lecture_notes.md](theory/lecture_notes.md) — DH vs POE 完整推导
