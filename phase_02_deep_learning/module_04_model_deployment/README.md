# Module 2.4 — 模型部署基础

## 概述

训练好的模型只有部署到机器人上才有价值。本模块覆盖从 PyTorch 模型到生产级推理引擎的完整链路：TorchScript 编译、ONNX 中间表示、TensorRT 优化、INT8 量化、以及实时推理的延迟约束分析。

## 学习目标

完成本模块后，你将能够：

1. 用 `torch.jit.trace()` / `script()` 导出 TorchScript，理解两者的控制流差异
2. 导出 ONNX 模型并验证结构正确性，用 ONNX Runtime 进行跨平台推理
3. 理解 TensorRT 的三层优化（layer fusion、kernel auto-tuning、precision reduction）
4. 应用动态量化将模型缩小 75% 并测量精度损失
5. 测量推理延迟的 p50/p95/p99 分布，判断模型是否满足实时控制约束

## 前置知识

- PyTorch `nn.Module` 体系 (Module 2.1)
- CNN/ResNet 架构 (Module 2.2)
- GPU 基本概念（显存、kernel launch overhead）
- 基础 Python profiling

---

## 如何使用本模块

> ⚠️ **不要在 notebook 中一路 Shift+Enter 到底。** 那样你什么也学不到。

### 三步学习法

```
🔮 预测 → ✍️ 动手 → 🧪 破坏
```

| 阶段 | 触发信号 | 你要做什么 |
|------|---------|-----------|
| **预测** | 看到 🔮 标记 | 停下，写下判断再运行验证 |
| **动手** | 看到 TODO | 先自己写，写不出来再看渐进提示 |
| **破坏** | 看到 🧪 标记 | 刻意"弄坏"——用低 opset 导出、trace 含 if 的模型、量化不该量化的层 |

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | trace vs script 陷阱、ONNX opset、TensorRT 优化层次、量化演示、batch=1 benchmark | 1.5 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | TorchScript 导出 + ONNX 导出 + ORT 推理 + 多 backend benchmark + 动态量化 | 2.0 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | 全链路导出验证 + 综合 benchmark + 量化对比 + 部署就绪检查清单 | 1.5 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能写出 `torch.jit.trace()` 冻结控制流的例子（含 if 的 forward 为什么 trace 不对）
- [ ] 能说出 ONNX opset 版本的作用，以及选太低会怎样
- [ ] 能画出 TensorRT 优化 pipeline：ONNX → builder → engine，每步做什么
- [ ] 能区分动态量化、静态量化、QAT 的使用场景和数据需求
- [ ] 能计算 200Hz 控制频率下模型的最大允许推理延迟

### 02_code_along 通关标准

- [ ] 亲手完成了 TorchScript trace 导出 + freeze + optimize_for_inference
- [ ] 亲手完成了 ONNX 导出 + 结构验证 + ONNX Runtime 推理
- [ ] 测量了至少 3 个 backend 的延迟分布（mean + p95 + p99）并绘制对比图
- [ ] 运行了动态量化并测量了大小缩减和精度变化
- [ ] 能解释为什么 batch=1 时 GPU 利用率最低

### 03_exercise 通关标准

- [ ] 完成了 PyTorch → TorchScript → ONNX → ORT 全链路，验证输出一致性
- [ ] 生成了至少 2 张 benchmark 图（延迟分布 + 吞吐量对比）
- [ ] 量化模型并报告了：大小缩减 %、精度损失、延迟变化
- [ ] 填写了部署就绪检查清单，每项有明确的 PASS/FAIL/TODO

---

## 时间分配建议

| 活动 | 预估时间 | 占比 |
|------|---------|------|
| 阅读 + 运行 01_theory demo | 45 min | 15% |
| 跟练 02_code_along (导出 + benchmark) | 75 min | 25% |
| 破坏实验 (🧪 区域) | 20 min | 7% |
| 独立练习 03_exercise | 90 min | 30% |
| Run benchmarks (等待时可做其他) | 30 min | 10% |
| 对照清单自检 + 回补盲区 | 30 min | 10% |
| **总计** | **~5.0 h** | — |

---

## 参考实现

- `code/src/export_utils.py` — TorchScript/ONNX 导出 + ONNX Runtime wrapper
- `code/src/benchmark.py` — 延迟/吞吐量测量 (p50/p95/p99, GPU event timing)
- `code/src/quantize_utils.py` — 动态/静态量化 + 精度对比
- `code/tests/test_export_benchmark.py` — 6 tests: TorchScript export/load, ONNX export, benchmark stats

## 环境依赖

除了基础 robo_stack 环境外，建议安装：

```bash
pip install onnx onnxruntime       # ONNX 支持 (CPU)
pip install onnxruntime-gpu        # ONNX Runtime + CUDA
# pip install torch-tensorrt       # TensorRT (需要 NVIDIA TensorRT 库)
```

## 参考文献

- [references/papers.md](references/papers.md) — TorchScript/ONNX/TensorRT/量化/实时推理 论文
