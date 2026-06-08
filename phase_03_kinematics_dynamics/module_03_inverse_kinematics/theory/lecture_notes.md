# Module 3.3 — 逆向运动学：理论讲义

## 1. 引言：逆运动学问题

**逆运动学 (Inverse Kinematics, IK)** 回答正运动学的反向问题：

> 给定期望的末端执行器位姿 $T_{des} \in SE(3)$，找到所有关节配置 $q$ 使得 $FK(q) = T_{des}$。

$$\boxed{IK: SE(3) \to \mathbb{R}^n, \quad T_{des} \mapsto \{q \mid FK(q) = T_{des}\}}$$

与 FK 不同，IK 是一个**一对多**的映射——同一末端位姿可能对应多个关节配置（如 elbow up / elbow down）。

## 2. 数值 IK — 雅可比迭代

### 2.1 Newton-Raphson / Gauss-Newton

核心思想：在当前配置 $q_k$ 附近线性化 FK：

$$T(q_k + dq) \approx T(q_k) \cdot \exp([J_b(q_k) \cdot dq]^\wedge)$$

其中 $J_b$ 是体雅可比。末端误差以 twist 形式表达：

$$e(q_k) = \log\left(T_{des} \cdot T(q_k)^{-1}\right)^\vee \in \mathbb{R}^6$$

更新规则：

$$\boxed{dq = J^+(q_k) \cdot e(q_k), \quad q_{k+1} = q_k + dq}$$

其中 $J^+$ 是雅可比的 Moore-Penrose 伪逆。

### 2.2 Damped Least Squares (DLS / Levenberg-Marquardt)

纯 Newton-Raphson 在奇异位型附近不稳定（伪逆爆炸）。DLS 添加阻尼项：

$$\boxed{\min_{dq} \|J \cdot dq - e\|^2 + \lambda^2 \|dq\|^2}$$

最优解：

$$\boxed{dq = (J^\top J + \lambda^2 I)^{-1} J^\top e = J^\top (J J^\top + \lambda^2 I)^{-1} e}$$

**自适应阻尼**：
- 误差下降 → 减小 λ（加速收敛）
- 误差上升 → 增大 λ（增加稳定性）

### 2.3 冗余机械臂与零空间

当 $n > 6$（7-DOF 臂），雅可比 $J \in \mathbb{R}^{6 \times n}$ 有一个 $n-6$ 维零空间。

零空间投影算子：$N = I - J^+ J$

次级任务（如关节限位、避障）可投影到零空间中，不干扰主任务：

$$\boxed{dq = J^+ e + N \cdot dq_{secondary}}$$

## 3. 解析 IK — Pieper 准则

### 3.1 解耦方法

对于满足 Pieper 准则的 6-DOF 臂（最后 3 个关节轴交于一点——球腕）：

1. **分离手腕位置**：$p_w = p_{EE} - d_6 \cdot z_{EE}$
2. **求解 θ₁, θ₂, θ₃**：平面几何（2 个连杆求手腕位置）
3. **求解 θ₄, θ₅, θ₆**：$R_{36} = R_{03}^\top \cdot R_{06}$ 提取欧拉角

### 3.2 多解

典型的 6-DOF 球腕臂有最多 8 组解：
- θ₁: ± 2 种
- θ₃: elbow up/down 2 种
- θ₅: wrist flip ± 2 种

## 4. 方法对比

| 方法 | 速度 | 精度 | 奇异处理 | 冗余处理 | 多解 |
|------|------|------|---------|---------|------|
| Newton-Raphson | 快（二次收敛） | 高 | 差 | 伪逆 | 无 |
| DLS | 中 | 中 | 好 | 伪逆+阻尼 | 无 |
| 解析 IK | 极快 | 精确 | 需特殊处理 | 不支持 | 全部 |
| Hybrid (TRAC-IK) | 快 | 高 | 好 | 支持 | 全部 |

## 参考文献

- Buss — *Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares* (2004)
- Beeson & Ames — *TRAC-IK: An Open-Source Library for Improved Solving of Generic Inverse Kinematics* (Humanoids 2015)
- Siciliano et al. — *Robotics*, Ch. 3
- Pieper — *The Kinematics of Manipulators Under Computer Control* (1968)
