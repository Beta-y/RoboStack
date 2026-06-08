# Module 3.1 — 空间运动描述

## 概述

空间运动描述是机器人学的数学起点。本模块覆盖从旋转矩阵到李代数 se(3) 的完整数学链，为后续的 FK（Module 3.2）、IK（Module 3.3）、Jacobian（Module 3.4）和动力学（Module 3.6）提供数学基础。

**核心问题**：如何用最少的参数、最方便的运算来描述和操作三维空间中的旋转与位姿？

## 学习目标

完成本模块后，你将能够：

1. 写出 SO(3) 和 SE(3) 的数学定义，解释约束数量
2. 在手写代码中实现 欧拉角 ↔ 旋转矩阵 ↔ 四元数 ↔ 轴角 的相互转换
3. 用 Rodrigues 公式计算 so(3) → SO(3)，理解旋转向量就是 so(3) 元素
4. 用四元数旋转向量、复合旋转、做 SLERP 插值
5. 构造 SE(3) 齐次变换矩阵，做逆、复合、点变换
6. 实现 se(3) Exp/Log 映射，理解 twist 的物理含义
7. 从 DH 参数表计算串联机械臂的正运动学
8. 理解为什么在优化问题中用 so(3)/se(3) 而不是欧拉角

## 前置知识

- Phase 1: 线性代数（矩阵乘法、正交性、行列式、SVD）
- Phase 1: Python + NumPy 向量化编程
- 基础三角函数（cos/sin、atan2）
- 基础的群论概念有帮助但非必须

---

## 如何使用本模块

> ⚠️ **不要在 notebook 中一路 Shift+Enter 到底。** 那样你什么也学不到。

### 三步学习法

```
🔮 预测 → ✍️ 动手 → 🧪 破坏
```

| 阶段 | 触发信号 | 你要做什么 |
|------|---------|-----------|
| **预测** | 看到 🔮 标记 | 写下你的判断再运行验证 |
| **动手** | 看到 TODO | 先自己写，写不出来再看渐进提示 |
| **破坏** | 看到 🧪 标记 | 万向节锁附近实验 / 四元数 vs 欧拉角插值 / 随机 SE3 往返 |

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | SO(3)/SE(3)、旋转表示全景、万向节锁演示、se(3) Exp/Log、DH 参数可视化 | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 从零实现所有旋转转换 + SE(3) 操作 + DH 正运动学 | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | RotationConverter 全转换器 + UR5e FK + SLERP 轨迹 | 1.5 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能写出 SO(3) 的定义，解释为什么 9 个数只有 3 自由度
- [ ] 能画出 ZYX 内旋的顺序图
- [ ] 能在代码中复现万向节锁现象（pitch=90°）
- [ ] 能写出 Rodrigues 公式的矩阵形式
- [ ] 能解释为什么 $q$ 和 $-q$ 表示相同旋转
- [ ] 能写出 se(3) 指数映射的特殊情形（纯平移 / 纯旋转）
- [ ] 能说出 Adjoint 矩阵的维度和用途

### 02_code_along 通关标准

- [ ] 不看答案，能写 `skew(v)` 和 `unskew(V)`
- [ ] 不看答案，能写 `euler_to_rotmat` 和 `rotmat_to_euler`
- [ ] 不看答案，能写 Rodrigues 公式（轴角 → 旋转矩阵）
- [ ] 亲手实现 `quat_multiply` 和 `quat_rotate`
- [ ] 亲手实现 `se3_inverse`（利用结构，不调用 `np.linalg.inv`）
- [ ] 亲手实现 `dh_to_se3`（迭代乘 DH 变换矩阵）
- [ ] 玩过至少一项破坏实验

### 03_exercise 通关标准

- [ ] RotationConverter 所有 4 种表示之间的往返测试通过
- [ ] UR5e FK 在零位和 Joint 1=90° 给出合理结果
- [ ] SLERP 中点正确，角速度曲线平坦（std ≈ 0）
- [ ] 能解释为什么在优化/滤波问题中优先选择 so(3) 或四元数

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 lecture_notes.md | 30 min | 10% |
| 运行 01_theory 交互 demo | 45 min | 15% |
| 跟练 02_code_along（手写全部转换） | 75 min | 25% |
| 破坏实验 (🧪 区域) | 20 min | 7% |
| 独立练习 03_exercise | 90 min | 30% |
| 对照清单自检 + 回补盲区 | 30 min | 10% |
| **总计** | **~5.0 h** | — |

---

## 参考实现

- `code/src/rotation.py` — SO(3): skew/unskew, Euler, axis-angle, quaternion, so(3) exp/log
- `code/src/se3.py` — SE(3): 齐次变换、逆、复合、点变换、se(3) Exp/Log、Adjoint、DH 参数
- `code/tests/test_spatial.py` — 49 tests: skew, 旋转矩阵, 欧拉角, 轴角, 四元数, so(3), SE(3), se(3) Exp/Log, Adjoint, DH

## 参考文献

- [references/papers.md](references/papers.md) — 经典教材与必读论文
- [theory/lecture_notes.md](theory/lecture_notes.md) — 完整理论推导（含 LaTeX 公式）
