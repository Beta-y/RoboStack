# Module 3.1 — 参考文献

## 经典教材

| 教材 | 说明 |
|------|------|
| Lynch & Park — *Modern Robotics: Mechanics, Planning, and Control* (2017) | ★ 本模块的主要参考。Ch. 3: Rigid-Body Motions（旋转矩阵、四元数、指数坐标）、Ch. 4: Forward Kinematics（DH 参数、POE 公式） |
| Murray, Li, Sastry — *A Mathematical Introduction to Robotic Manipulation* (1994) | ★ SE(3) 李群理论的标准参考。Ch. 2: Rigid Body Motion（提供 twist、wrench、adjoint 的严格推导） |
| J. J. Craig — *Introduction to Robotics: Mechanics and Control* (4th ed, 2017) | Ch. 2: Spatial Descriptions and Transformations（DH 参数最详细的解释之一） |
| Siciliano, Sciavicco, Villani, Oriolo — *Robotics: Modelling, Planning and Control* (2009) | Ch. 2: Kinematics（全面覆盖欧拉角约定和 DH 变体） |

## 四元数与李群

| 论文/资料 | 说明 |
|----------|------|
| Solà — *Quaternion Kinematics for the Error-State Kalman Filter* (arXiv:1711.02508, 2017) | ★ 四元数运动学的权威参考。覆盖 Hamilton vs JPL 约定、四元数微分、ESKF 中的四元数使用。对机器人状态估计极其重要。 |
| Blanco — *A tutorial on SE(3) transformation parameterizations and on-manifold optimization* (2019) | ★ SE(3) 参数化综述。so(3)/se(3) 在优化问题中的实践指南。覆盖指数映射的 Jacobian 推导。 |
| Chirikjian — *Stochastic Models, Information Theory, and Lie Groups* (Vol 1, 2009) | SO(3)/SE(3) 上的概率分布和随机过程 |
| Barfoot — *State Estimation for Robotics* (2017) | Ch. 7: Matrix Lie Groups（SE(3) 和 on-manifold 优化的实践指南） |

## 旋转插值

| 论文 | 说明 |
|------|------|
| Shoemake — *Animating Rotation with Quaternion Curves* (SIGGRAPH 1985) | SLERP 原始论文 |
| Dam, Koch, Lillholm — *Quaternions, Interpolation and Animation* (1998) | Squad (Spherical Quadrangle Interpolation) — SLERP 的高阶推广 |
| Kim, Kim, Shin — *A General Construction Scheme for Unit Quaternion Curves* (SIGGRAPH 1995) | 四元数样条曲线的一般构造方法 |

## 机器人应用

| 论文 | 说明 |
|------|------|
| Kuffner — *Effective Sampling and Distance Metrics for 3D Rigid Body Path Planning* (ICRA 2004) | SE(3) 上的采样和距离度量的工程实践 |
| Park — *Computational Aspects of the Product-of-Exponentials Formula for Robot Kinematics* (IEEE TAC 1994) | POE 公式的起源（Chirikjian & Brockett 基础上） |
| Hartenberg & Denavit — *A Kinematic Notation for Lower-Pair Mechanisms* (ASME J. Applied Mechanics, 1955) | DH 参数原始论文（历史意义） |

## 在线资源

- [Modern Robotics Wiki (Northwestern)](https://modernrobotics.northwestern.edu/) — Lynch & Park 教材的配套资源（含 Python/MATLAB 代码）
- [Visualizing Quaternions (3Blue1Brown)](https://eater.net/quaternions) — Ben Eater 的四元数交互可视化
- [Understanding Quaternions (Chiens, 3D Game Engine Programming)](https://www.3dgep.com/understanding-quaternions/) — 编程导向的四元数教程
- [EuclideanSpace.com — Rotation Formalisms in Three Dimensions](https://www.euclideanspace.com/maths/geometry/rotations/) — 旋转表示全面对比
