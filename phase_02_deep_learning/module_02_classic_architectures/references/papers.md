# Module 2.2 — 参考文献

## 核心架构论文

| 论文 | 说明 |
|------|------|
| He et al. — *Deep Residual Learning for Image Recognition* (CVPR 2016) | ResNet 原始论文：残差连接解决深层网络退化问题 |
| Tan & Le — *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks* (ICML 2019) | 复合缩放策略：深度×宽度×分辨率协同放大 |
| Vaswani et al. — *Attention Is All You Need* (NeurIPS 2017) | Transformer 架构原始论文：Self-Attention + Multi-Head + Positional Encoding |
| Dosovitskiy et al. — *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ICLR 2021) | Vision Transformer (ViT)：将图像视为 patch token 序列 |
| Hochreiter & Schmidhuber — *Long Short-Term Memory* (Neural Computation 1997) | LSTM 原始论文：遗忘门、输入门、输出门设计 |
| Cho et al. — *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation* (EMNLP 2014) | GRU 原始论文：简化门控的循环单元 |

## 机器人视觉应用

| 论文 | 说明 |
|------|------|
| Saxena et al. — *Robotic Grasping of Novel Objects using Vision* (IJRR 2008) | 早期机器人视觉抓取：用视觉特征预测抓取点 |
| Levine et al. — *Learning Hand-Eye Coordination for Robotic Grasping with Deep Learning and Large-Scale Data Collection* (IJRR 2018) | 用 CNN 做端到端手眼协调抓取 |
| Sundermeyer et al. — *Implicit 3D Orientation Learning for 6D Object Pose Estimation* (ECCV 2018) | 用 CNN 估计 6D 物体位姿 |

## 序列建模与轨迹预测

| 论文 | 说明 |
|------|------|
| Martinez et al. — *On Human Motion Prediction Using Recurrent Neural Networks* (CVPR 2017) | 用 seq2seq RNN 预测人体运动轨迹 |
| Aksan et al. — *Structured Prediction Helps 3D Human Motion Modelling* (ICCV 2019) | Transformer 用于人体运动预测：优于 RNN 的方案 |

## 工程实践

| 资源 | 说明 |
|------|------|
| [timm (PyTorch Image Models)](https://github.com/huggingface/pytorch-image-models) | 最全面的预训练 ViT/CNN 模型库，机器人视觉的首选 |
| [x-transformers](https://github.com/lucidrains/x-transformers) | 灵活的 Transformer 实现，含 ViT、Cross-Attention 等变体 |
| [PyTorch — Sequence Models Tutorial](https://pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html) | LSTM/GRU 的 PyTorch 官方教程 |
