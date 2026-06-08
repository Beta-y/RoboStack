# RoboStack — 具身智能规划控制工程师技术栈

[![Phase](https://img.shields.io/badge/Phases-10-blue)](.)
[![Modules](https://img.shields.io/badge/Modules-50-brightgreen)](.)
[![Est. Duration](https://img.shields.io/badge/有效课时-24~28_周-orange)](.)

**RoboStack** 是一套面向具身智能与人形机器人规划控制方向的系统化教学+实操教程, 大部分内容由 AI 完成。覆盖从数学基础、深度学习、运动学动力学、运动控制、全身控制、状态估计、仿真平台、强化学习、VLA 大模型到系统集成与工程落地的完整技术栈。

> 目标定位：帮助具有 C++/Python 编程基础和本科数学基础的工程师，成长为能够在工业界独当一面的具身智能规划控制工程师。

---

## 目录

- [整体架构](#整体架构)
- [前置条件](#前置条件)
- [Phase 1: 数学与编程基础](#phase-1-数学与编程基础)
- [Phase 2: 深度学习与 PyTorch 工程](#phase-2-深度学习与-pytorch-工程)
- [Phase 3: 机器人运动学与动力学](#phase-3-机器人运动学与动力学)
- [Phase 4: 运动控制基础](#phase-4-运动控制基础)
- [Phase 5: 高级控制与全身控制](#phase-5-高级控制与全身控制)
- [Phase 6: 状态估计与传感器融合](#phase-6-状态估计与传感器融合)
- [Phase 7: 物理仿真平台深度实践](#phase-7-物理仿真平台深度实践)
- [Phase 8: 强化学习与 Sim-to-Real](#phase-8-强化学习与-sim-to-real)
- [Phase 9: VLA 大模型](#phase-9-vla-大模型)
- [Phase 10: 系统集成与工程落地](#phase-10-系统集成与工程落地)
- [扩展技术方向](#扩展技术方向)
- [模块结构规范](#模块结构规范)
- [学习路线建议](#学习路线建议)

---

## 整体架构

```
Phase  1 ████ 数学与编程基础              (4 modules, ~2 周)
Phase  2 ████ 深度学习与 PyTorch 工程      (5 modules, ~3 周)     ← 为 RL/VLA 奠基
Phase  3 ████ 运动学与动力学              (6 modules, ~3 周)
Phase  4 ████ 运动控制基础                (4 modules, ~2 周)
Phase  5 ████ 高级控制与全身控制           (4 modules, ~3 周)
Phase  6 ████ 状态估计与传感器融合         (4 modules, ~2 周)
Phase  7 ████ 物理仿真平台深度实践         (6 modules, ~3 周)     ← Mujoco + Isaac 全链路
Phase  8 ████ 强化学习与 Sim-to-Real      (5 modules, ~3 周)
Phase  9 ████ VLA 大模型                  (8 modules, ~4 周)     ← 核心模块，占课时最长
Phase 10 ████ 系统集成与工程落地           (4 modules, ~2 周)
                              ─────────────────
                               50 modules, ~24–28 周（有效课时）
```

### 技术栈全景图

```
                    ┌──────────────────────────────────────────┐
                    │           Capstone: 全链路系统集成           │
                    │   VLA → WBC → Real-time Control → Deploy  │
                    └──────────────────────────────────────────┘
                                        ▲
            ┌───────────────────────────┴───────────────────────┐
            │                                                   │
     ┌──────┴──────┐    ┌──────────────┐    ┌──────────────────┐
     │   VLA 大模型  │    │  强化学习 RL  │    │  高级控制 (WBC/MPC) │
     │  (Phase 9)   │    │  (Phase 8)   │    │     (Phase 5)      │
     └──────┬──────┘    └──────┬───────┘    └────────┬─────────┘
            │                  │                      │
     ┌──────┴──────────────────┴──────────────────────┴─────────┐
     │              物理仿真平台 (Mujoco / Isaac)                  │
     │                      (Phase 7)                            │
     └──────────────────────────┬───────────────────────────────┘
                                │
     ┌──────────────────────────┴───────────────────────────────┐
     │      深度学习 & PyTorch (Phase 2)                          │
     │      运动学动力学 (Phase 3)  │  运动控制 (Phase 4)          │
     │      状态估计 (Phase 6)      │  系统集成 (Phase 10)         │
     └──────────────────────────┬───────────────────────────────┘
                                │
     ┌──────────────────────────┴───────────────────────────────┐
     │         数学基础 (Phase 1): 线性代数 / 优化 / C++ / Python  │
     └──────────────────────────────────────────────────────────┘
```

---

## 前置条件

| 领域 | 要求 | 说明 |
|------|------|------|
| **数学** | 本科工科数学（微积分、线性代数、概率统计） | Phase 1 会做针对性强化 |
| **编程** | Python 基础 + C/C++ 基础 | 能独立完成 LeetCode 中等难度题目 |
| **操作系统** | Linux 基本使用（命令行、编译工具链） | Phase 7/10 需要 Ubuntu 环境 |
| **英语** | 能阅读英文论文和技术文档 | 大部分参考文献为英文 |
| **硬件** | NVIDIA GPU (≥8GB VRAM) | Phase 2/8/9 训练需要；纯推理可降级 |

---

## Phase 1: 数学与编程基础

> **目标**：夯实数学基础和工程编程能力，为后续所有模块提供底层支撑。

### Module 1.1 — 线性代数精要
- 矩阵分解（SVD、QR、Cholesky）、特征值/特征向量、伪逆
- **实操**：Eigen 库实战；手写 SVD 求解器与伪逆
- **关联**：Jacobian 伪逆 → IK；Hessian → QP 优化；Cholesky → 快速 QP

### Module 1.2 — 优化理论入门
- 凸优化、KKT 条件、QP、非线性优化（Gauss-Newton、LM、BFGS）
- **实操**：OSQP / qpOASES 求解 QP；手写 GN / LM 优化器
- **关联**：WBC → QP 约束优化；MPC → 在线 QP

### Module 1.3 — C++ for Robotics
- RAII、智能指针、模板、Eigen 内存布局、实时系统内存约束（no-malloc）
- **实操**：实时安全内存池；零拷贝环形缓冲区
- **关联**：1 kHz 控制循环禁止动态分配

### Module 1.4 — Python 与原型开发
- NumPy 向量化、PyBind11 / nanobind 绑定 C++、matplotlib / plotly 可视化
- **实操**：将 C++ 正解库暴露为 Python 模块；搭建原型验证管线
- **关联**：算法在 Python 中快速迭代，成熟后移植 C++ 部署

---

## Phase 2: 深度学习与 PyTorch 工程

> **目标**：建立扎实的深度学习工程能力，覆盖从模型设计、训练、部署到生成模型的全链路，为后续 RL（Phase 8）和 VLA（Phase 9）做好技术储备。

### Module 2.1 — PyTorch 核心基础
- Tensor 操作与 Broadcasting、Autograd 自动微分原理、nn.Module 体系、优化器与学习率调度
- **实操**：手写 MLP + MNIST（手工反向传播 vs autograd 双版本对比）；梯度检查工具

### Module 2.2 — 经典网络架构
- MLP / CNN (ResNet, EfficientNet) / RNN-LSTM-GRU / Transformer / Vision Transformer (ViT)
- **实操**：从零实现 Transformer Encoder；用 ResNet-18 做机器人视角目标分类；LSTM 关节角度预测

### Module 2.3 — 训练工程化
- DataLoader 设计、混合精度训练 (AMP)、分布式训练 (DDP)、WandB 实验管理、训练诊断
- **实操**：搭建完整训练 Pipeline（config → data → train → eval → logging → checkpoint）

### Module 2.4 — 模型部署基础
- TorchScript（trace / script）、ONNX 导出与推理、TensorRT（FP16 / INT8 量化）、实时推理约束
- **实操**：模型导出为 TorchScript → ONNX → TensorRT 全链路；延迟与吞吐量对比

### Module 2.5 — 生成模型入门
- VAE 与重参数化；Diffusion Model（DDPM 加噪/去噪、DDIM 加速采样、Score-based 视角）；Flow Matching（CNF、OT 路径）
- **实操**：从零实现 DDPM（toy data 可视化）；DDIM 加速；OT Flow Matching；在轨迹数据上做条件生成

---

## Phase 3: 机器人运动学与动力学

> **目标**：掌握从空间运动描述到完整动力学建模的理论与实现，能够手写核心算法并使用 Pinocchio 等工业级库。

### Module 3.1 — 空间运动描述
- 旋转矩阵、欧拉角 (RPY/ZYX)、四元数、轴角、齐次变换矩阵、SE(3)/SO(3) 李群与李代数
- **实操**：实现四元数与旋转矩阵互转；DH 参数 → 齐次变换矩阵；Exp / Log Map (SE3 ↔ se3)

### Module 3.2 — 前向运动学 (FK)
- DH 参数法 vs POE (Product of Exponential) 法；关节类型差异
- **实操**：手写 C++ 六轴/七轴机械臂正解；构建 UR5 / 人形手臂 FK 求解器（支持批处理）

### Module 3.3 — 逆向运动学 (IK)
- 解析法（Pieper 准则）、数值法（Newton-Raphson、阻尼最小二乘 DLS）、优化法
- **实操**：实现 DLS IK；实现 TRAC-IK 风格混合求解器

### Module 3.4 — 雅可比矩阵与奇异点
- 几何雅可比 vs 解析雅可比；SVD 分解与条件数；可操作度椭球；奇异点检测与规避
- **实操**：手写雅可比计算；DLS / Null-space 奇异点规避

### Module 3.5 — 冗余自由度优化
- 零空间投影；分级任务优先级（Hierarchical Task）；避障 / 关节限位 / 姿态优化作为次级任务
- **实操**：零空间避障；三级任务层次实现

### Module 3.6 — 刚体动力学
- 牛顿-欧拉递推 vs 拉格朗日方程；CRBA（Composite Rigid Body Algorithm）；RNEA（Recursive Newton-Euler Algorithm）
- **实操**：Pinocchio / RBDL 库工程应用；实现 CRBA + RNEA；构建人形机器人完整动力学模型

---

## Phase 4: 运动控制基础

> **目标**：掌握从轨迹规划到力位混合控制的经典运动控制技术栈。

### Module 4.1 — 轨迹规划
- 三次/五次/B 样条多项式；梯形/S 曲线速度规划；时间最优轨迹 (TOPP)；Minimum Jerk
- **实操**：实现五次多项式轨迹平滑 + S 曲线速度规划；带约束的点到点运动规划器

### Module 4.2 — 伺服控制三环
- 电流环 → 速度环 → 位置环级联；前馈 + 反馈复合控制；参数整定顺序与带宽匹配；Anti-windup
- **实操**：搭建仿真电机模型（DC/PMSM）；手写 PID 及三环级联；低速震荡与超调抑制

### Module 4.3 — 阻抗控制
- 阻抗控制 (Impedance) vs 导纳控制 (Admittance)；质量-弹簧-阻尼模型；刚度/阻尼参数物理含义
- **实操**：实现笛卡尔空间阻抗控制器；对比阻抗/导纳在不同环境刚度下的行为；力控拖动示教

### Module 4.4 — 力位混合控制
- 自然约束/人工约束（Mason 理论）；选择矩阵法；Hybrid Force/Motion Control
- **实操**：法向力控 + 切向位置控；机械臂擦桌面任务

---

## Phase 5: 高级控制与全身控制

> **目标**：掌握人形机器人核心控制算法——MPC、WBC、步态规划与冲击抑制。

### Module 5.1 — 模型预测控制 (MPC)
- 预测时域/控制时域设计；线性 MPC → 非线性 MPC；约束处理（软约束/硬约束）；实时迭代 (RTI)
- **实操**：实现线性 MPC（离散化 → QP 构造 → OSQP 求解）；CasADi + IPOPT 非线性 MPC

### Module 5.2 — 全身控制 (WBC)
- WBC 框架原理；任务空间分层；QP 约束优化形式化；Hierarchical QP vs Weighted QP
- **实操**：实现 Weighted WBC（质心 + 脚底位姿 + 关节限位 + 力矩限值）；人形站立抗扰动

### Module 5.3 — 步态与落脚规划
- LIPM / SLIP 模型；ZMP 判据与支撑多边形；步态时序 (Gait Pattern)；落脚点规划
- **实操**：LIPM + ZMP 步态生成器；不平整地面落脚点自适应规划

### Module 5.4 — 冲击抑制与接触过渡
- 足底碰撞建模（Hunt-Crossley / Hertz 模型）；冲击抑制策略；接触状态机
- **实操**：柔顺着陆控制（落地检测 + 阻抗参数自适应切换）

---

## Phase 6: 状态估计与传感器融合

> **目标**：掌握从卡尔曼滤波到多传感器融合的状态估计全链路，具备真机部署所需的状态估计能力。

### Module 6.1 — 卡尔曼滤波基础
- 贝叶斯滤波 → KF → EKF → UKF 推导；误差状态卡尔曼滤波 (ESKF)；可观测性分析
- **实操**：手写 KF / EKF / UKF；非线性场景精度对比；协方差发散诊断

### Module 6.2 — 多传感器融合
- IMU 预积分；编码器 + IMU + 足底力/力矩传感器融合架构；接触检测融合
- **实操**：IMU + 编码器 EKF 里程计；加入足底接触约束；人形机器人完整状态估计器

### Module 6.3 — 传感器标定与补偿
- 零漂/温漂物理模型；六维力传感器标定（6×6 耦合矩阵）；在线标定方法
- **实操**：IMU Allan Variance 零偏估计；力传感器温漂补偿；多传感器时间同步标定管线

### Module 6.4 — 机器人视觉基础
- 相机模型（针孔/内参外参/畸变）；2D 检测 + 6D 位姿估计；点云处理（ICP / 下采样 / FPS）
- **实操**：仿真相机标定与手眼标定；DETR + FoundationPose 6D 位姿估计；实现简单 PointNet

---

## Phase 7: 物理仿真平台深度实践

> **目标**：深入掌握 Mujoco 和 Isaac 生态的仿真建模、API 编程、性能优化及仿真→真机工作流。为 RL 训练和 VLA 数据生成提供仿真基础设施能力。

### Module 7.1 — 仿真引擎原理对比
- 刚体物理引擎通识（约束求解、接触建模、时间步进）；Mujoco / Isaac Gym / Isaac Sim / Gazebo / Bullet 架构对比
- **实操**：安装配置完整仿真环境；同一场景对比不同引擎接触行为

### Module 7.2 — Mujoco 深度建模
- MJCF 建模语言全解析：body / joint / geom / site / camera；执行器类型（position / velocity / torque / muscle）；接触建模（geom 类型、pair、condim）；equality / tendon 约束；传感器系统（touch / force / torque / IMU / camera）；运动学环
- **实操**：从零用 MJCF 建模六轴机械臂（含执行器 + 传感器）；建模双足机器人（含足底力传感器 + IMU）；建模并联机构 / 绳驱灵巧手

### Module 7.3 — Mujoco API 编程深度
- mjModel vs mjData；mj_step / mj_forward / mj_inverse / mj_step1+step2 分步控制；状态访问（qpos / qvel / qacc / qfrc_*）；雅可比与动力学 API；离屏渲染（RGB / Depth）；碰撞检测与接触力
- **实操**：手写 Mujoco 仿真 Loop；前向/逆向动力学切换；离屏渲染 + 接触力实时可视化

### Module 7.4 — Isaac 生态实战
- Isaac Gym：环境抽象与 GPU 物理管线；Isaac Lab（Orbit）：模块化 RL 环境框架、InteractiveScene；Isaac Sim：USD、ROS2 Bridge、RTX 传感器仿真
- **实操**：在 Isaac Lab 加载人形机器人；自定义观测空间/奖励函数/域随机化；Isaac Sim CAD → USD → Isaac Lab 管线；ROS2 + Isaac Sim 联合仿真

### Module 7.5 — 机器人建模管线
- URDF → MJCF 转换；CAD → 惯量提取；传动系统建模（减速比、摩擦模型、backlash）；传感器噪声建模（白噪声、随机游走、带宽限制）
- **实操**：URDF 生成 Mujoco 模型并精调；CAD 惯性参数提取；电机模型 + IMU 噪声模型实现

### Module 7.6 — 仿真性能与调试
- 仿真步长选择（物理稳定性、substep）；Profiler 工具链；常见问题（穿透、发散、抖振）及调参策略
- **实操**：步长精度/性能对比实验；Mujoco profiler 定位瓶颈；穿透/发散诊断修复；万级并行环境吞吐量 benchmark

---

## Phase 8: 强化学习与 Sim-to-Real

> **目标**：掌握 PPO/SAC 等核心 RL 算法的原理与实现，理解 Sim-to-Real 迁移的完整方法论。

### Module 8.1 — RL 算法原理与实现
- PPO 核心流程（Clip、GAE、Actor-Critic）；SAC（最大熵 RL）
- **实操**：手写 PPO 训练器（含 GAE、多环境 Vectorized Env）；Mujoco 人形站立/行走

### Module 8.2 — 奖励函数与观测设计
- 奖励函数设计原则（稀疏 vs 密集、shaping、课程奖励）；观测空间工程（历史帧、特权信息）
- **实操**：行走任务奖励函数设计（速度跟踪 + 能耗 + 稳定惩罚）；不同奖励权重对比实验

### Module 8.3 — 域随机化
- 域随机化类型（动力学/视觉/执行器）；均匀随机 vs 课程随机；DR 的理论依据
- **实操**：完整 DR 训练管线（摩擦、质量、质心、执行器增益、观测噪声）；DR vs No-DR 对比

### Module 8.4 — Sim-to-Real 迁移
- 系统辨识 (SysID)；残差策略 (Residual Policy)；域自适应；Teacher-Student 蒸馏
- **实操**：残差学习管线（仿真 Base Policy + 真实 Residual Policy）；Gazebo 噪声环境评估

### Module 8.5 — RL 高级主题
- DreamerV3（World Model RL）；Offline RL（CQL / IQL）；策略蒸馏
- **实操**：SAC 训练器实现；大教师网络 → 小学生网络蒸馏；World Model latent 空间规划

---

## Phase 9: VLA 大模型

> **目标**：系统掌握 Vision-Language-Action 模型的理论、架构、训练与部署，覆盖从基础概念到工业落地的全技术栈。这是本教程中内容最丰富的模块。

### Module 9.1 — VLA 基础概念
- VLA 模型定义与架构；与传统"感知-规划-控制"分层范式的核心区别
- VLA 输入输出全流程（多视角图像 + 语言指令 + 历史状态 → 动作序列）
- 视觉/语言/动作三模态对齐机制（Contrastive / Cross-Attention / Adapter / Q-Former）
- 视觉编码器选型（ResNet / ViT / SigLIP / DINOv2）对比
- 语言编码器选型（T5 / LLaMA / Gemma）与 freeze / fine-tune 策略
- 跨模态融合模块设计（Concat / Cross-Attention / Perceiver）
- 动作 Token 化方法（离散化 VQ / 连续回归 / Flow-based）
- 条件生成与历史状态融合；具身先验 (Embodiment Prior)；物理约束处理

### Module 9.2 — 经典 VLA 模型深度剖析
- RT-1 / RT-2 / RT-X 系列；OpenVLA；Octo；π0 (Physical Intelligence)；GR00T (NVIDIA)；SmolVLA
- **实操**：搭建 OpenVLA 推理环境；OpenVLA vs Octo 同任务对比；仿真中控制机械臂完成语言指令

### Module 9.3 — 动作生成架构
- **ACT**：CVAE + Transformer Encoder-Decoder 完整推导；动作分块 (Action Chunking) 思想
- **Diffusion Policy**：DDPM/DDIM 在动作空间的去噪过程
- **Flow Matching**：连续归一化流在动作生成中的优势
- 离散 vs 连续动作空间；人形机器人动作空间设计；动作平滑性 (Temporal Ensemble)；接触丰富任务挑战

### Module 9.4 — VLA 数据与训练
- 数据采集/预处理/自动化标注；SFT (Supervised Fine-Tuning)；多任务混合训练；数据增强；课程学习
- **实操**：仿真采集轨迹数据 (Phase 7 仿真 → 批量生成)；构建 VLA 训练 DataLoader；Fine-tune SmolVLA

### Module 9.5 — VLA + 强化学习
- 离线 RL (CQL/IQL) 在 VLA 后训练的应用；PPO 在线微调 VLA；RLHF；安全 RL (Constrained RL)
- **实操**：VLA 策略的 PPO 后训练；BC → RL 两阶段 vs 纯 BC vs 纯 RL 泛化性能对比

### Module 9.6 — VLA Sim-to-Real
- 视觉域差距 vs 动力学域差距；域随机化 (DR)；系统辨识 (SysID)；残差适配 (Residual Adaptation)；零样本迁移
- **实操**：Sim2Real 评估管线（噪声注入 → 性能退化 → 微调 → 恢复）；跨域泛化评估与微调

### Module 9.7 — VLA 部署与工程化
- 推理加速（INT8/INT4 量化、剪枝、蒸馏、TensorRT-LLM）；边缘部署 (Jetson Orin)；安全护栏设计；在线更新
- **实操**：VLA INT8 量化；End-to-End 推理 Pipeline；安全护栏（关节限位/力矩/碰撞检测后处理）；延迟优化（目标 <50ms @ Jetson Orin）

### Module 9.8 — VLA 前沿与开放问题
- 世界模型 + VLA；主动感知；长视距任务规划；复杂指令理解；工具使用；多智体 VLA；人形 VLA + WBC 融合
- **实操**：简化的 World Model + VLA 联合推理；前沿方向文献综述 + 复现实验

---

## Phase 10: 系统集成与工程落地

> **目标**：掌握实时操作系统、系统架构设计和全链路集成能力，完成 Capstone 综合项目。

### Module 10.1 — 实时操作系统
- Linux PREEMPT_RT 内核；实时调度策略（SCHED_FIFO / SCHED_RR / SCHED_DEADLINE）；中断亲和性；CPU 隔离 (isolcpus)；内存锁定 (mlockall)
- **实操**：编译部署 PREEMPT_RT 内核；cyclictest 测量最坏情况延迟；实现 1 kHz 硬实时控制循环

### Module 10.2 — 系统架构设计
- 分层控制架构（感知 → 决策 → 规划 → 控制 → 驱动）；ROS2 (DDS) + 实时内核共存方案；进程间通信 (ICE / Shared Memory / ZeroMQ)
- **实操**：设计机器人控制软件架构图并实现原型

### Module 10.3 — 调试与可视化
- 实时数据记录与回放；信号诊断方法；性能剖析工具
- **实操**：搭建仿真调试仪表盘（实时关节状态 / 力矩曲线 / 接触力热力图）

### Module 10.4 — Capstone 项目
- **综合项目**：人形机器人在仿真中完成"接收自然语言指令 → VLA 理解 → WBC 执行 → 稳定站立/行走/操作"
- **交付物**：完整代码仓库 + 技术报告 + 演示视频 + 可复现 Docker 环境

---

## 扩展技术方向

以下是本教程覆盖之外，建议持续学习的进阶方向：

| 领域 | 内容 | 说明 |
|------|------|------|
| **3D 视觉** | NeRF / 3D Gaussian Splatting / TSDF / 占用网络 | VLA 的空间感知前端 |
| **SLAM 与导航** | ORB-SLAM3 / VINS / Global & Local Planner | 移动操作基础 |
| **工业通信** | EtherCAT / CANopen 总线协议 / ROS2 DDS | 真机部署刚需 |
| **功能安全** | ISO 10218 / ISO 13482 / SIL 等级 | 产品化必备 |
| **灵巧操作** | GraspNet / 灵巧手抓取规划 / 接触规划 | 人形操作能力拓展 |
| **多模态感知** | 触觉传感 (GelSight) / 语言-视觉-力觉-触觉融合 | 前沿研究方向 |
| **具身推理** | Chain-of-Thought for Embodied / 空间推理 / TAMP | VLA 2.0 趋势 |
| **DevOps** | Docker for Robotics / CI/CD / Git LFS | 工程协作 |
| **数据平台** | Open X-Embodiment / RH20T / DROID 数据集 | 训练数据基础设施 |

---

## 模块结构规范

> **教学媒介**：RoboStack 以 **Jupyter Notebook** 作为主要教学交付形式。课程站点由 Jupyter Book 构建，各类 notebook 定位如下：
>
> | Notebook | 类型 | 说明 |
> |----------|------|------|
> | `01_theory.ipynb` | 交互式理论 | 公式推导 + 微型 demo + 思考题（~40/50/10 配比） |
> | `02_code_along.ipynb` | 跟练 | 教师骨架代码 + 学生 `# TODO` 补全（~20/30/50 配比） |
> | `03_exercise.ipynb` | 独立练习 | 明确题目 + 隐藏验证 cell（~10/80/10 配比） |
>
> C++ 核心模块（Phase 3/4/5/10）通过 PyBind11/Pinocchio Python 绑定在 notebook 中进行原型验证，部署代码保留在 `code/src/`。

每个模块遵循统一目录结构：

```
module_XX_name/
├── README.md              # 模块概述、学习目标、前置知识、预计学时
├── theory/
│   └── lecture_notes.md   # 理论讲义（教科书式公式推导参考）
├── notebooks/             # ★ Jupyter notebooks — 主要教学媒介
│   ├── 01_theory.ipynb    # 交互式理论：概念 + 演示 + 反思题
│   ├── 02_code_along.ipynb # 跟练课：骨架代码 + 学生 TODO 留空
│   ├── 03_exercise.ipynb  # 独立练习：问题陈述 + 隐藏测试
│   └── project.ipynb      # (部分模块) 综合项目
├── practice/
│   ├── exercise_01/       # 编程练习 starter code + 测试用例
│   ├── exercise_02/       # 编程练习 2
│   └── project/           # 模块大作业含评分 Rubric
├── code/
│   ├── src/               # 参考实现代码
│   └── tests/             # 单元测试 (GoogleTest / pytest)
├── references/
│   └── papers.md          # 必读论文清单
└── data/                  # 示例数据 / 仿真模型文件（如需要）
```

### 学习流程

```
Notebook 理论 → Notebook 跟练 → Notebook 独立练习 → 模块项目 → Phase Checkpoint
(交互式阅读+运行)  (补全 TODO)    (独立编程+验证)      (综合)       (Phase 结束时)
```

---

## 学习路线建议

### 按目标岗位选择路径

**路径 A：运动控制工程师**（侧重传统控制）
```
Phase 1 → Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7 → Phase 10
```
重点掌握：运动学/动力学、WBC/MPC、状态估计、实时系统

**路径 B：具身智能算法工程师**（侧重学习-based 方法）
```
Phase 1 → Phase 2 → Phase 7 → Phase 8 → Phase 9 → Phase 10
```
重点掌握：深度学习、仿真平台、RL、VLA 模型

**路径 C：全栈规划控制工程师**（完整路线）
```
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5 → Phase 6 → Phase 7 → Phase 8 → Phase 9 → Phase 10
```
覆盖所有模块，有效课时约 24–28 周

### 优先级建议

| 优先级 | Phase | 理由 |
|--------|-------|------|
| **P0** | Phase 1, 2, 3, 7, 9.1–9.4 | 基础能力 + VLA 核心 + 仿真载体 |
| **P1** | Phase 4, 5, 6, 9.5–9.7 | 控制核心 + VLA 实用化 |
| **P2** | Phase 8, 9.8, 10 | RL 进阶 + 前沿 + 系统收官 |

---

## 推荐开发环境

| 工具 | 版本 / 说明 |
|------|------------|
| **OS** | Ubuntu 22.04 / 24.04 |
| **Python** | 3.10+ |
| **Jupyter** | JupyterLab 4.x + Jupyter Book 1.x（教学交付平台） |
| **C++** | C++17, GCC 11+ / Clang 16+ |
| **环境** | 使用 `environment.yml` 创建 conda 环境：`conda env create -f environment.yml` |
| **CUDA** | 12.x（如需 GPU 训练） |
| **仿真** | Mujoco 3.x, Isaac Lab, Isaac Sim 4.x |
| **深度学习** | PyTorch 2.x, TensorRT 10.x |
| **控制** | Eigen 3.4+, Pinocchio 3.x, OSQP 0.6+ |
| **ROS** | ROS2 Humble / Iron |

---

## 贡献指南

本项目持续建设中，欢迎通过以下方式参与：

- **内容贡献**：提交 PR 完善模块讲义、习题或参考代码
- **问题反馈**：通过 Issue 报告内容错误或改进建议
- **论文推荐**：在对应模块的 `references/papers.md` 中补充推荐论文

---

## 许可证

本项目仅供学习与研究使用。

---

> **开始学习**：从 [Phase 1: 数学与编程基础](./phase_01_foundation/) 开始你的旅程。
