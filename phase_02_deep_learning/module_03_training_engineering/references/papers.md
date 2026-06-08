# Module 2.3 — 参考文献

## 混合精度训练

| 论文 | 说明 |
|------|------|
| Micikevicius et al. — *Mixed Precision Training* (ICLR 2018) | FP16 混合精度训练的原始论文：loss scaling + FP32 master weights |
| NVIDIA — [Apex Documentation](https://nvidia.github.io/apex/amp.html) | NVIDIA AMP 的工程实现（PyTorch 官方 AMP 的前身） |
| PyTorch — [Automatic Mixed Precision Package](https://pytorch.org/docs/stable/amp.html) | PyTorch 官方 AMP API (GradScaler + autocast) |

## 分布式训练

| 论文 | 说明 |
|------|------|
| Li et al. — *PyTorch Distributed: Experiences on Accelerating Data Parallel Training* (VLDB 2020) | PyTorch DDP 的设计与实现：Ring-AllReduce 算法细节 |
| Sergeev & Balso — *Horovod: Fast and Easy Distributed Deep Learning in TensorFlow* (2018) | Ring-AllReduce 的工业级实现，带宽最优性证明 |

## 学习率与优化

| 论文 | 说明 |
|------|------|
| Smith — *Cyclical Learning Rates for Training Neural Networks* (WACV 2017) | LR Range Test：通过指数增长 LR 自动找到最优学习率 |
| Smith & Topin — *Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates* (2019) | OneCycleLR 调度策略：大幅加速训练 |
| Loshchilov & Hutter — *SGDR: Stochastic Gradient Descent with Warm Restarts* (ICLR 2017) | Cosine Annealing with Warm Restarts |
| Goyal et al. — *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour* (2017) | 大批量训练的线性缩放规则：LR ∝ batch_size |

## 训练诊断与实验管理

| 论文/资源 | 说明 |
|----------|------|
| [Weights & Biases Documentation](https://docs.wandb.ai/) | WandB 官方文档：实验跟踪、超参搜索 (Sweep)、模型注册 |
| [TensorBoard Guide](https://www.tensorflow.org/tensorboard) | TensorBoard 使用指南 |
| Karpathy — [A Recipe for Training Neural Networks](http://karpathy.github.io/2019/04/25/recipe/) | 训练神经网络的实用检查清单（经典博客） |
| Goodfellow et al. — *Deep Learning* (2016), Ch. 8 & 11 | 优化算法与训练技巧的理论基础 |

## 工业机器人训练管线

| 资源 | 说明 |
|------|------|
| [OpenAI Roboschool / Gym Training Recipes](https://github.com/openai/baselines) | RL 训练管线参考 (OpenAI Baselines) |
| [Isaac Lab — Training Configuration](https://isaac-sim.github.io/IsaacLab/) | NVIDIA Isaac Lab 的训练配置模式 |
