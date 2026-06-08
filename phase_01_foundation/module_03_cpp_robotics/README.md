# Module 1.3 — C++ for Robotics

## 概述

机器人控制循环以 1 kHz 运行——每毫秒完成一次传感器读取→状态估计→控制计算→指令发送。在 1 毫秒内，你**不能**调用 `malloc`、不能阻塞等锁、不能让 cache miss 吃掉你的时间预算。本模块讲授实时 C++ 的核心工程实践：编译期多态、确定性内存管理、零拷贝数据结构。

> ⚠️ 本模块是 **C++ 实战模块**。Notebook 负责概念讲解和代码走读，真正的编程在 IDE 中用 CMake + GoogleTest 完成。

## 学习目标

完成本模块后，你将能够：

1. 理解 RAII 和智能指针在机器人资源管理中的应用（`unique_ptr` 用于独占硬件句柄，`shared_ptr` 用于共享传感器数据）
2. 掌握 Eigen 的列主序内存布局（column-major）、SSE/AVX 对齐要求、以及固定大小矩阵的栈分配特性
3. 理解为什么实时控制循环中禁用 `malloc`：延迟不可预测、内存碎片化、页错误风险
4. 实现一个固定大小块内存池（Memory Pool）和零拷贝 SPSC 环形缓冲区（Ring Buffer）
5. 用 GoogleTest 验证实时安全代码的正确性和性能边界

## 前置知识

- C++ 基础（类、继承、多态、STL 容器）
- 基础操作系统概念（堆 vs 栈、虚拟内存）
- Phase 1 Module 1.1 中的 Eigen 基础概念

---

## 如何使用本模块

```
Notebook 阅读概念 → IDE 写 C++ 代码 → GoogleTest 验证 → 🧪 破坏实验
```

本模块的 notebook 不包含可运行的 Python cell（C++ 无法在 Jupyter 中直接运行）。替代方式是：

1. 阅读 notebook 中的概念讲解和代码走读
2. 在你的 IDE 中打开 `code/src/` 目录
3. 用 CMake 构建，用 GoogleTest 运行测试
4. 修改代码做破坏实验

> 💡 建议安装 [GoogleTest Adapter](https://marketplace.visualstudio.com/items?itemName=DavidSchuldenfrei.gtest-adapter) 等 IDE 插件，在编辑器中直接看到测试结果。

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 概念讲解 | RAII/智能指针/Eigen 内存/实时约束 | 0.75 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 代码走读 | 内存池 + 环形缓冲区设计与实现 | 0.75 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 编程练习 | 实现简化版内存池 + 性能测试 | 1.0 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能说出 `unique_ptr`、`shared_ptr`、`weak_ptr` 各自的适用场景（机器人举例）
- [ ] 能解释为什么 `std::vector` 不能在实时控制循环中使用（哪怕预留了 capacity）
- [ ] 理解 Eigen 的列主序 layout：`Eigen::MatrixXd` vs `Eigen::Matrix<double, Dynamic, Dynamic, RowMajor>`
- [ ] 能说出 malloc 的三种不可预测延迟来源（系统调用、锁竞争、页错误）

### 02_code_along 通关标准

- [ ] 能画出内存池的结构图（freelist 链表如何连接空闲块）
- [ ] 理解 SPSC 环形缓冲区为什么不需要锁（单生产者 + 单消费者 = 只需原子计数器）
- [ ] 能解释 `alignas(std::hardware_destructive_interference_size)` 的作用（防止 false sharing）

### 03_exercise 通关标准

- [ ] 实现了能通过所有 GoogleTest 的固定大小内存池
- [ ] benchmark 对比了 `malloc/free` 和 memory pool 的分配延迟（期望 pool 快 10-100× 且延迟恒定）
- [ ] 实现了 SPSC ring buffer 并通过了满/空边界条件测试

---

## 构建指南

```bash
cd phase_01_foundation/module_03_cpp_robotics/code
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
./tests/test_memory_pool
./tests/test_ring_buffer
./benchmarks/bench_alloc
```

---

## 参考实现

- `code/src/memory_pool.hpp` — 固定大小块内存池
- `code/src/ring_buffer.hpp` — 无锁 SPSC 环形缓冲区
- `code/tests/test_memory_pool.cpp` — GoogleTest
- `code/tests/test_ring_buffer.cpp` — GoogleTest

## 参考文献

- [CppCon 2015: John Lakos — Memory Allocation in C++](https://www.youtube.com/watch?v=nZNd5FjSquk)
- [Eigen Documentation — Memory Alignment](https://eigen.tuxfamily.org/dox/group__TopicUnalignedArrayAssert.html)
- [Linux Foundation — Real-Time Linux (PREEMPT_RT)](https://wiki.linuxfoundation.org/realtime/start)
- [folly::ProducerConsumerQueue (Facebook)](https://github.com/facebook/folly/blob/main/folly/ProducerConsumerQueue.h)
