# Module 2.1 — 参考文献

## 核心阅读

| 论文 | 说明 |
|------|------|
| PyTorch Documentation — [Autograd Mechanics](https://pytorch.org/docs/stable/notes/autograd.html) | PyTorch 自动微分的官方文档，理解计算图构建与反向传播的基础 |
| Paszke et al. — *Automatic Differentiation in PyTorch* (NeurIPS 2017) | PyTorch autograd 的设计论文，解释动态计算图 vs 静态图的权衡 |
| Kingma & Ba — *Adam: A Method for Stochastic Optimization* (ICLR 2015) | Adam 优化器的原始论文 |
| Loshchilov & Hutter — *Decoupled Weight Decay Regularization* (ICLR 2019) | AdamW 的原始论文，解释为什么 weight decay 应从自适应学习率中解耦 |

## 经典网络架构

| 论文 | 说明 |
|------|------|
| He et al. — *Deep Residual Learning for Image Recognition* (CVPR 2016) | ResNet：残差连接解决了深层网络的梯度消失问题 |
| Vaswani et al. — *Attention Is All You Need* (NeurIPS 2017) | Transformer 架构的原始论文，自注意力机制的核心参考文献 |
| Dosovitskiy et al. — *An Image is Worth 16x16 Words* (ICLR 2021) | Vision Transformer (ViT)：将 Transformer 应用于图像分类 |

## 工程实践

| 论文/资源 | 说明 |
|----------|------|
| Micikevicius et al. — *Mixed Precision Training* (ICLR 2018) | 混合精度训练 (AMP) 的原始论文 |
| Li et al. — *PyTorch Distributed: Experiences on Accelerating Data Parallel Training* (VLDB 2020) | DDP 分布式训练的设计与实现 |
