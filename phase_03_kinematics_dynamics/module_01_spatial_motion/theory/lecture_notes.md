# Module 3.1 — 空间运动描述：理论讲义

## 1. 引言：为什么空间运动描述是机器人学的基础？

机器人的核心任务之一是**运动**——在三维空间中移动躯体、手臂、手指。要精确描述这种运动，我们需要一套严格的数学语言。这根植于**刚体运动学**：一个刚体在空间中的位姿 (pose) 由位置 (position) 和姿态 (orientation) 共同定义。

本讲义建立了从旋转矩阵到李代数 se(3) 的完整数学链条，是 Phase 3 后续所有模块（FK、IK、Jacobian、动力学）的数学模型基础。

**核心问题**：如何用最少的参数、最方便的运算来描述和操作三维旋转？

---

## 2. 旋转的参数化

### 2.1 旋转矩阵 ∈ SO(3)

**定义**：3D 特殊正交群

$$\boxed{SO(3) = \{R \in \mathbb{R}^{3 \times 3} \mid R^\top R = I,\ \det(R) = +1\}}$$

**性质**：
- 列向量构成右手正交基（互相垂直、单位长度）
- $R^{-1} = R^\top$（正交性带来求逆极简）
- 旋转矩阵对向量 v 的作用：$v' = R v$
- 旋转的复合：$R_{ac} = R_{ab} \cdot R_{bc}$（矩阵乘法，从右向左读）

**为什么有 9 个数却只有 3 个自由度？** 正交性 $R^\top R = I$ 给出了 6 个独立约束（对称矩阵的 6 个独立元素），$9 - 6 = 3$。

**缺点**：
- 冗余（9 个数表示 3 自由度）→ 数值漂移后不再是精确的旋转矩阵
- 不适合插值（两个旋转矩阵的线性插值不是旋转矩阵）
- 不适合优化（约束非线性）

### 2.2 欧拉角 (Euler Angles)

**定义**：将旋转分解为绕三个坐标轴的连续旋转。

$$\boxed{R = R_z(\psi) \cdot R_y(\theta) \cdot R_x(\phi)} \quad \text{(ZYX 内旋 = RPY)}$$

其中 $\phi$ = roll, $\theta$ = pitch, $\psi$ = yaw。

基本旋转矩阵：

$$R_x(\alpha) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\alpha & -\sin\alpha \\ 0 & \sin\alpha & \cos\alpha \end{bmatrix}$$

$$R_y(\beta) = \begin{bmatrix} \cos\beta & 0 & \sin\beta \\ 0 & 1 & 0 \\ -\sin\beta & 0 & \cos\beta \end{bmatrix}$$

$$R_z(\gamma) = \begin{bmatrix} \cos\gamma & -\sin\gamma & 0 \\ \sin\gamma & \cos\gamma & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

**内旋 (Intrinsic) vs 外旋 (Extrinsic)**：
- 内旋 ZYX = 外旋 XYZ（逆序等价）
- 机器人学中 ZYX 内旋（RPY）最为常用
- ZYZ 内旋在某些工业机器人控制器中使用

**万向节锁 (Gimbal Lock)**：
- 当 pitch = ±90° 时，roll 和 yaw 的旋转轴对齐
- 此时丢失一个自由度——无限多种 (roll, yaw) 组合给出相同的最终姿态
- 这是欧拉角作为 3 参数表示的**拓扑缺陷**：$SO(3) \not\cong S^1 \times S^1 \times S^1$

**优缺点**：
- ✅ 只有 3 个参数，直观（人容易理解 roll/pitch/yaw）
- ❌ 万向节锁
- ❌ 插值不平滑（角度线性插值 ≠ 旋转平滑插值）
- ❌ 多对一映射（多种欧拉角对应同一旋转）

### 2.3 轴角表示 (Axis-Angle)

**定理 (Euler)**：任何旋转都可以表示为绕某个单位轴 $\hat{\mathbf{u}}$ 旋转角度 $\theta$。

$$\boxed{R = I + \sin\theta[\hat{\mathbf{u}}]_\times + (1 - \cos\theta)[\hat{\mathbf{u}}]_\times^2}$$

其中 $[\hat{\mathbf{u}}]_\times$ 是 $\hat{\mathbf{u}}$ 的反对称矩阵：

$$[\hat{\mathbf{u}}]_\times = \begin{bmatrix} 0 & -u_z & u_y \\ u_z & 0 & -u_x \\ -u_y & u_x & 0 \end{bmatrix}$$

**从旋转矩阵提取轴角**：
$$\theta = \arccos\left(\frac{\text{tr}(R) - 1}{2}\right)$$
$$[\hat{\mathbf{u}}]_\times = \frac{R - R^\top}{2\sin\theta}$$

**旋转向量**：定义 $\boldsymbol{\omega} = \theta\hat{\mathbf{u}} \in \mathbb{R}^3$。这其实就是 so(3) 中的元素。

**优缺点**：
- ✅ 只需 3 个参数（且参数空间部分连续）
- ✅ 指数映射提供 so(3) ↔ SO(3) 的微分同胚（在原点附近）
- ❌ 奇点在 $\theta = \pi$（$-\hat{\mathbf{u}}$ 和 $\hat{\mathbf{u}}$ 给出相同旋转）
- ❌ 旋转的复合没有简单的闭式公式

### 2.4 四元数 (Quaternions)

**定义（Hamilton 约定）**：

$$\boxed{q = w + xi + yj + zk = [w, \mathbf{v}]}$$

其中 $i^2 = j^2 = k^2 = ijk = -1$。

**单位四元数**（$\|q\| = 1$）表示旋转：

$$q = \left[\cos\frac{\theta}{2},\ \sin\frac{\theta}{2} \cdot \hat{\mathbf{u}}\right]$$

**四元数乘法**（对应旋转复合 $R(q_1 \otimes q_2) = R(q_1)R(q_2)$）：

$$q_1 \otimes q_2 = \begin{bmatrix} w_1 w_2 - \mathbf{v}_1 \cdot \mathbf{v}_2 \\ w_1 \mathbf{v}_2 + w_2 \mathbf{v}_1 + \mathbf{v}_1 \times \mathbf{v}_2 \end{bmatrix}$$

**向量旋转**：$v' = q \otimes [0, v] \otimes q^{-1}$

**球面线性插值 (SLERP)**：

$$\boxed{\text{slerp}(q_0, q_1, t) = \frac{\sin((1-t)\Omega)}{\sin\Omega} q_0 + \frac{\sin(t\Omega)}{\sin\Omega} q_1}$$

其中 $\Omega = \arccos(q_0 \cdot q_1)$。

**为什么 SLERP 重要？**
- 在四元数单位球面上匀速插值 → 旋转匀速
- 与线性插值 + 归一化不同，SLERP 保证角速度恒定
- 在轨迹平滑和动画中广泛使用

**四元数约定陷阱**：
- **Hamilton** (本教程采用)：$q = [w, x, y, z]$，$ijk = -1$
- **JPL** (NASA/航天)：$q = [x, y, z, w]$（标量在后），$ijk = 1$（左手系）
- **ROS**：使用 Hamilton 约定 (`geometry_msgs/Quaternion` 为 `[x, y, z, w]`，但 $ijk = -1$)
- → **跨库使用四元数时必须明确检查约定！**

**优缺点**：
- ✅ 无万向节锁
- ✅ 只需 4 个参数（比旋转矩阵少），归一化约束易维护
- ✅ 旋转复合和求逆计算高效（只需乘法和共轭）
- ✅ SLERP 提供最佳旋转插值
- ❌ 不直观（四个数的几何意义不直接）
- ❌ 双覆盖（$q$ 和 $-q$ 表示相同旋转）→ 需要小心处理

---

## 3. 齐次变换矩阵 SE(3)

### 3.1 定义

$$\boxed{SE(3) = \left\{ T = \begin{bmatrix} R & \mathbf{p} \\ \mathbf{0}^\top & 1 \end{bmatrix} \ \middle|\ R \in SO(3),\ \mathbf{p} \in \mathbb{R}^3 \right\}}$$

齐次变换 $T \in SE(3)$ 同时编码旋转和平移。

### 3.2 基本运算

**逆**：
$$T^{-1} = \begin{bmatrix} R^\top & -R^\top \mathbf{p} \\ \mathbf{0}^\top & 1 \end{bmatrix}$$

**复合**：$T_{ac} = T_{ab} \cdot T_{bc}$（标准矩阵乘法）

**点变换**：$\begin{bmatrix} \mathbf{p}' \\ 1 \end{bmatrix} = T \begin{bmatrix} \mathbf{p} \\ 1 \end{bmatrix}$

即 $\mathbf{p}' = R\mathbf{p} + \mathbf{t}$

### 3.3 几何解释

$T_{ab}$ 读取方式（Lynch & Park 约定）：
- 下标 ab 表示 "frame {b} 相对于 frame {a} 的位姿"
- $T_{ab} \cdot \mathbf{p}^b = \mathbf{p}^a$：将 frame {b} 中的点坐标变换到 frame {a}
- $T_{ab} = T_{ac} \cdot T_{cb}$：链式法则

---

## 4. 李群与李代数

### 4.1 so(3) — SO(3) 的李代数

**定义**：

$$\boxed{\mathfrak{so}(3) = \{ [\boldsymbol{\omega}]_\times \mid \boldsymbol{\omega} \in \mathbb{R}^3 \}}$$

即所有 3×3 反对称矩阵的集合。

**hat 算子** $\wedge: \mathbb{R}^3 \to \mathfrak{so}(3)$：
$$\boldsymbol{\omega}^\wedge = [\boldsymbol{\omega}]_\times = \begin{bmatrix} 0 & -\omega_z & \omega_y \\ \omega_z & 0 & -\omega_x \\ -\omega_y & \omega_x & 0 \end{bmatrix}$$

**vee 算子** $\vee: \mathfrak{so}(3) \to \mathbb{R}^3$：从反对称矩阵提取 3 向量。

### 4.2 指数映射：so(3) → SO(3)

$$\boxed{\exp([\boldsymbol{\omega}]_\times) = I + \frac{\sin\theta}{\theta}[\boldsymbol{\omega}]_\times + \frac{1 - \cos\theta}{\theta^2}[\boldsymbol{\omega}]_\times^2}$$

其中 $\theta = \|\boldsymbol{\omega}\|$。

这就是 **Rodrigues 公式**！$\boldsymbol{\omega}$ 即旋转向量，$\exp([\boldsymbol{\omega}]_\times)$ 即轴角 → 旋转矩阵。

**对数映射** SO(3) → so(3)：
$$\theta = \arccos\left(\frac{\text{tr}(R)-1}{2}\right)$$
$$[\boldsymbol{\omega}]_\times = \frac{\theta}{2\sin\theta}(R - R^\top) \quad (\theta \neq 0, \pi)$$

### 4.3 se(3) — SE(3) 的李代数

**定义**：

$$\boxed{\mathfrak{se}(3) = \left\{ \boldsymbol{\xi}^\wedge = \begin{bmatrix} [\boldsymbol{\omega}]_\times & \mathbf{v} \\ \mathbf{0}^\top & 0 \end{bmatrix} \ \middle|\ \boldsymbol{\xi} = \begin{bmatrix} \mathbf{v} \\ \boldsymbol{\omega} \end{bmatrix} \in \mathbb{R}^6 \right\}}$$

$\boldsymbol{\xi} = [\mathbf{v}; \boldsymbol{\omega}]$ 称为 **twist**（旋量），在空间系中表示。

### 4.4 指数映射：se(3) → SE(3)

$$\exp(\boldsymbol{\xi}^\wedge) = \begin{bmatrix} \exp([\boldsymbol{\omega}]_\times) & G(\theta)\mathbf{v} \\ \mathbf{0}^\top & 1 \end{bmatrix}$$

其中：
$$G(\theta) = I + \frac{1-\cos\theta}{\theta^2}[\boldsymbol{\omega}]_\times + \frac{\theta-\sin\theta}{\theta^3}[\boldsymbol{\omega}]_\times^2$$

**特殊情形**：
- $\theta \approx 0$（纯平移）：$\exp(\boldsymbol{\xi}^\wedge) = \begin{bmatrix} I & \mathbf{v} \\ 0 & 1 \end{bmatrix}$
- $\mathbf{v} = 0$（纯旋转）：$\exp(\boldsymbol{\xi}^\wedge) = \begin{bmatrix} R & 0 \\ 0 & 1 \end{bmatrix}$

### 4.5 Adjoint 表示

**Adjoint 映射** Ad$_{T} \in \mathbb{R}^{6 \times 6}$：

$$\boxed{\text{Ad}_T = \begin{bmatrix} R & [\mathbf{p}]_\times R \\ 0 & R \end{bmatrix}}$$

**重要性质**：$T \cdot \exp(\boldsymbol{\xi}^\wedge) \cdot T^{-1} = \exp((\text{Ad}_T \boldsymbol{\xi})^\wedge)$

即 Adjoint 描述如何在不同坐标系之间变换 twist。

### 4.6 李群方法的实用价值

| 概念 | 机器人学应用 |
|------|------------|
| so(3) 指数映射 | 角速度积分 → 姿态更新 |
| se(3) 指数映射 | 关节旋量 (screw axis) → FK |
| se(3) 对数映射 | 位姿误差 → twist 误差 (用于 IK) |
| Adjoint | 将末端 twist 变换到基座标系 (Jacobian 推导) |

**为什么李代数对优化很友好？**
- so(3)/se(3) 是**向量空间**（可加、可缩、无边界的优化参数）
- 指数映射提供到 SO(3)/SE(3) 的平滑映射
- 梯度下降在 so(3)/se(3) 中做，再通过 exp 映射回群上
- 这就是 Pinocchio / GTSAM / Ceres 等库处理姿态优化的底层原理

---

## 5. DH 参数 (Denavit-Hartenberg)

### 5.1 经典（Craig 修改版）DH 约定

每个关节 i 由 4 个参数描述：

| 参数 | 符号 | 含义 | 关节类型依赖 |
|------|------|------|------------|
| Link length | $a_{i-1}$ | 沿 $X_{i-1}$ 从 $Z_{i-1}$ 到 $Z_i$ 的距离 | — |
| Link twist | $\alpha_{i-1}$ | 绕 $X_{i-1}$ 从 $Z_{i-1}$ 到 $Z_i$ 的角度 | — |
| Link offset | $d_i$ | 沿 $Z_i$ 从 $X_{i-1}$ 到 $X_i$ 的距离 | 棱柱关节 ($d_i$ 可变) |
| Joint angle | $\theta_i$ | 绕 $Z_i$ 从 $X_{i-1}$ 到 $X_i$ 的角度 | 转动关节 ($\theta_i$ 可变) |

**变换矩阵**：

$$T_i = \text{Rot}_X(\alpha_{i-1}) \cdot \text{Trans}_X(a_{i-1}) \cdot \text{Rot}_Z(\theta_i) \cdot \text{Trans}_Z(d_i)$$

$$T_i = \begin{bmatrix}
c\theta_i & -s\theta_i & 0 & a_{i-1} \\
s\theta_i c\alpha_{i-1} & c\theta_i c\alpha_{i-1} & -s\alpha_{i-1} & -s\alpha_{i-1} d_i \\
s\theta_i s\alpha_{i-1} & c\theta_i s\alpha_{i-1} & c\alpha_{i-1} & c\alpha_{i-1} d_i \\
0 & 0 & 0 & 1
\end{bmatrix}$$

**正运动学链**：$T_{0,N} = T_1 T_2 \cdots T_N$

### 5.2 DH 的局限性

- 要求坐标系的 Z 轴沿关节轴——有时选择不唯一
- 不适用于分支链或并联机构
- 与实际 CAD 模型中的坐标系关系不直观

→ 现代方法倾向使用 **POE (Product of Exponential)** 公式（见 Module 3.2）。

---

## 6. 旋转表示对比总结

| 表示 | 参数数 | 约束 | 复合 | 插值 | 奇异性 |
|------|--------|------|------|------|--------|
| 旋转矩阵 | 9 | $R^\top R=I$ (6个) | $R_1 R_2$ | ✗ | 无 |
| 欧拉角 | 3 | 无 | 复杂（三角运算） | ✗ | 万向节锁 |
| 轴角 | 3 | 无 | 无闭式 | 近似可做 | $\theta = \pi$ |
| 四元数 | 4 | $\|q\|=1$ (1个) | 乘法 | SLERP | 仅双覆盖 |
| so(3) | 3 | 无 | BCH 公式 | ✓ | 仅在 $\pi$ 远处 |

**推荐选择**：
- **内部计算/存储**：四元数（高效、无万向节锁）
- **用户界面**：欧拉角（人容易理解）
- **数学推导**：旋转矩阵（线性操作透明）
- **优化/微分**：so(3) 或四元数
- **网络传输**：四元数（ROS 标准）

---

## 参考文献

- Lynch & Park — *Modern Robotics: Mechanics, Planning, and Control*, Chapters 3-4
- Murray, Li, Sastry — *A Mathematical Introduction to Robotic Manipulation*, Chapter 2
- J. J. Craig — *Introduction to Robotics: Mechanics and Control*, Chapter 2
- Solà — *Quaternion Kinematics for the Error-State Kalman Filter* (arXiv:1711.02508)
- Blanco — *A tutorial on SE(3) transformation parameterizations and on-manifold optimization* (2019)
