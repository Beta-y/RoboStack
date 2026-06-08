# Module 2.4 — 参考文献

## TorchScript & JIT

| 资源 | 说明 |
|------|------|
| [PyTorch TorchScript Documentation](https://pytorch.org/docs/stable/jit.html) | TorchScript 官方文档：trace、script、图优化 |
| Paszke et al. — *PyTorch: An Imperative Style, High-Performance Deep Learning Library* (NeurIPS 2019) | PyTorch 设计论文，含 JIT 编译原理 |

## ONNX & ONNX Runtime

| 资源 | 说明 |
|------|------|
| [ONNX Documentation](https://onnx.ai/) | ONNX 开放标准：opset、算子规范、版本管理 |
| [ONNX Runtime GitHub](https://github.com/microsoft/onnxruntime) | ONNX Runtime 实现：CPU/GPU/NPU 多后端 |
| Jia et al. — *Optimizing DNN Computation with Relaxed Graph Substitutions* (SysML 2019) | ONNX Runtime 的图优化技术 |

## TensorRT & 推理优化

| 资源 | 说明 |
|------|------|
| [NVIDIA TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/) | TensorRT 官方文档：builder config、INT8 calibration、trtexec CLI |
| [torch-tensorrt](https://github.com/pytorch/TensorRT) | PyTorch 原生集成 TensorRT：一行代码编译 |
| Khudia et al. — *Real-Time Neural Network Inference on Mobile GPU* (2019) | 移动端 GPU 推理优化（kernel tuning、内存管理） |

## 量化

| 论文 | 说明 |
|------|------|
| Jacob et al. — *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference* (CVPR 2018) | INT8 量化基础论文：symmetric/asymmetric quantization scheme |
| Krishnamoorthi — *Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper* (2018) | Google 量化白皮书：per-channel vs per-tensor、QAT 流程 |
| Nagel et al. — *A White Paper on Neural Network Quantization* (2021) | Qualcomm 量化白皮书：最新量化技术的全面综述 |

## 实时机器人推理

| 资源 | 说明 |
|------|------|
| [NVIDIA Jetson Benchmarking](https://developer.nvidia.com/embedded/jetson-benchmarks) | Jetson 系列 (Orin/Xavier/Nano) 的 DNN 推理 benchmark |
| Redmon & Farhadi — *YOLOv3: An Incremental Improvement* (2018) | 单次推理 (batch=1) 的实时目标检测设计 |
| [ROS 2 Real-Time Working Group](https://ros-realtime.github.io/) | 机器人实时系统的延迟分析框架 |
