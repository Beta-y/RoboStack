# Module 3.2 — 前向运动学：理论讲义

## 1. 引言：正运动学问题

**正运动学 (Forward Kinematics, FK)** 回答一个基础问题：

> 给定所有关节变量 $q = [q_1, q_2, \dots, q_n]$，末端执行器在空间中的位姿 $T_{0,n} \in SE(3)$ 是什么？

这是一个**确定性的**映射——给定关节角，末端位姿唯一确定。

$$\boxed{FK: \mathbb{R}^n \to SE(3), \quad q \mapsto T_{0,n}(q)}$$

本模块覆盖两种参数化方法：
- **DH 参数法**：历史悠久，广泛使用
- **POE (Product of Exponential)**：基于旋量理论，更优雅现代

---

## 2. DH 参数法

### 2.1 Craig 修改版 DH

每个关节的变换矩阵（从 frame {i-1} 到 frame {i}）：

$$T_i(a_{i-1}, \alpha_{i-1}, d_i, \theta_i) = \text{Rot}_X(\alpha_{i-1}) \cdot \text{Trans}_X(a_{i-1}) \cdot \text{Rot}_Z(\theta_i) \cdot \text{Trans}_Z(d_i)$$

| 参数 | 含义 | 转动关节 | 平动关节 |
|------|------|---------|---------|
| $a_{i-1}$ | 连杆长度 (沿 $X_{i-1}$) | 常数 | 常数 |
| $\alpha_{i-1}$ | 连杆扭角 (绕 $X_{i-1}$) | 常数 | 常数 |
| $d_i$ | 关节偏距 (沿 $Z_i$) | 常数 | **变量** |
| $\theta_i$ | 关节角 (绕 $Z_i$) | **变量** | 常数 |

### 2.2 正运动学链

$$\boxed{T_{0,n}(q) = T_1(q_1) \cdot T_2(q_2) \cdot \dots \cdot T_n(q_n)}$$

**算法复杂度**: $O(n)$ — 只需 $n$ 次 4×4 矩阵乘法。

### 2.3 DH 方法的局限性

1. **帧分配不唯一**：对同一机械臂，不同工程师可能选择不同的 DH 帧
2. **不自然描述运动**：关节 i 绕 $Z_i$ 旋转，连杆 i 沿 $X_{i-1}$ 定义——与 CAD 模型不对应
3. **奇异性问题**：邻近平行关节轴时，DH 参数对微小姿态变化高度敏感
4. **不适用于分支链和并联机构**

→ 这些限制催生了 POE 方法。

---

## 3. POE (Product of Exponential) 法

### 3.1 核心思想

POE 用**旋量 (screw)** 描述每个关节的运动，将所有关节的指数映射相乘得到 FK。

### 3.2 旋量轴 (Screw Axis)

**转动关节**（绕轴 $\hat{\omega}$ 通过点 $q$）：
$$\boxed{S = \begin{bmatrix} q \times \hat{\omega} \\ \hat{\omega} \end{bmatrix}}$$

**平动关节**（沿方向 $\hat{v}$）：
$$\boxed{S = \begin{bmatrix} \hat{v} \\ \mathbf{0} \end{bmatrix}}$$

注意事项：
- 旋量轴 $S$ 在**固定空间系 {s}** 中表达
- 在零位（$q=0$）时确定所有旋量轴
- $\|\hat{\omega}\| = 1$（转动关节），$\|\hat{v}\| = 1$（平动关节）

### 3.3 空间系 POE 公式

$$\boxed{T_{sb}(q) = e^{[S_1]q_1} \cdot e^{[S_2]q_2} \cdot \dots \cdot e^{[S_n]q_n} \cdot M}$$

其中：
- $S_i$ = 关节 i 的旋量轴（在 {s} 系、$q=0$ 时）
- $e^{[S_i]q_i}$ = SE(3) 指数映射（Module 3.1）
- $q_i = \theta_i$（转动）或 $q_i = d_i$（平动）
- $M = T_{sb}(0)$ = 零位末端位姿

### 3.4 体坐标系 POE 公式

$$\boxed{T_{sb}(q) = M \cdot e^{[B_1]q_1} \cdot e^{[B_2]q_2} \cdot \dots \cdot e^{[B_n]q_n}}$$

其中 $B_i = \text{Ad}_{M^{-1}}(S_i)$ 是旋量轴在末端体坐标系 {b} 中的表达。

**空间 vs 体坐标系的区别**：
- 空间系：关节 i 的运动从基座开始影响所有后续关节
- 体坐标系：关节 i 的运动从末端开始在体坐标系中表达

### 3.5 从 DH 到 POE 的转换

给定 DH 参数表，可以唯一确定 POE 旋量轴。关键公式：

对于第 i 个关节（DH 行 $[a_{i-1}, \alpha_{i-1}, d_i, \theta_i]$），在 frame {i-1} 中的局部旋量轴为：

$$\omega_i^{\text{local}} = \text{Rot}_X(\alpha_{i-1}) \cdot \begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ -\sin\alpha_{i-1} \\ \cos\alpha_{i-1} \end{bmatrix}$$

$$q_i^{\text{local}} = \begin{bmatrix} a_{i-1} \\ 0 \\ 0 \end{bmatrix}$$

然后用 Adjoint 变换到空间系：

$$S_i = \text{Ad}_{T_{0,i-1}} \cdot S_i^{\text{local}}$$

---

## 4. 空间雅可比矩阵 (Space Jacobian)

### 4.1 从 POE 导出

空间雅可比 $J_s(q) \in \mathbb{R}^{6 \times n}$ 将关节速度映射到空间系 twist：

$$V_s = J_s(q) \cdot \dot{q}$$

对于空间系 POE，第 i 列：

$$\boxed{J_{s,i}(q) = \text{Ad}_{e^{[S_1]q_1} \dots e^{[S_{i-1}]q_{i-1}}}(S_i)}$$

在零位（$q=0$），$J_s(0) = [S_1 \mid S_2 \mid \dots \mid S_n]$。

### 4.2 体雅可比

$$J_b(q) = \text{Ad}_{T_{sb}^{-1}}(J_s(q))$$

---
    
## 5. DH vs POE 对比

| 维度 | DH 参数法 | POE 法 |
|------|----------|--------|
| **参数数量** | 4n | 6n + 12（旋量轴 + M） |
| **冗余** | 最小（每关节4参数） | 有冗余（旋量轴6参数/joint） |
| **帧定义** | 严格约定，易出错 | 自由选择，不需要严格帧对齐 |
| **奇异问题** | 平行关节轴时参数不稳定 | 无奇异 |
| **分支链** | 不直接支持 | 可直接扩展 |
| **物理直观性** | 低（抽象参数） | 高（旋量轴 = 关节物理轴） |
| **微分运动** | 雅可比需要额外推导 | 雅可比自然从 POE 导出 |
| **工业使用** | 极为广泛 | 日益增长（Pinocchio 等库采用） |
| **计算效率** | $n$ 次矩阵乘 | $n$ 次 SE(3) exp + $n$ 次矩阵乘 |

**推荐**：
- 阅读论文/理解工业机器人手册 → 需掌握 DH
- 实现自己的 FK 求解器 → 优先选择 POE
- 专业库（Pinocchio, RBDL） → 内部使用 POE / 改进 POE

---

## 6. 关节类型

| 类型 | 运动 | 变量 | 自由度 | 旋量轴 |
|------|------|------|--------|--------|
| 转动 (Revolute) | 绕轴旋转 | $\theta$ | 1 | $S = [q \times \hat{\omega}; \hat{\omega}]$ |
| 平动 (Prismatic) | 沿轴平移 | $d$ | 1 | $S = [\hat{v}; 0,0,0]$ |

> 螺旋 (Helical) 关节 = 旋转 + 平移耦合，在标准工业机械臂中罕见。

---

## 7. 批量 FK 优化

对于需要计算大量配置的 FK 的场景（如轨迹规划、运动学蒙特卡洛）：

1. **标量三角函数**：预计算 $\sin/\cos$ 表
2. **向量化**：利用 NumPy 批处理整个配置批次
3. **C++ 实现**：对于 1 kHz 控制循环，用 C++实现 FK（见 Phase 10）
4. **缓存**：对于重复查询的配置，缓存变换矩阵

---

## 参考文献

- Lynch & Park — *Modern Robotics*, Ch. 4 (Forward Kinematics)
- Murray, Li, Sastry — *A Mathematical Introduction to Robotic Manipulation*, Ch. 3
- Craig — *Introduction to Robotics*, Ch. 3 (Manipulator Kinematics)
- Park — *Computational Aspects of the Product-of-Exponentials Formula* (IEEE TAC, 1994)
