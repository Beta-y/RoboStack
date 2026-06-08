# Module 1.4 — Python 与原型开发

## 概述

机器人算法工程师的标准工作流：**Python 快速验证 → C++ 部署**。本模块教你把这条路走通——不是泛泛地"学 PyBind11"，而是用真实的 C++ 运动学代码，从 CMake 编译到 Python `import`，benchmark 出 Python 和 C++ 之间 100× 的性能差，理解为什么关键路径必须下沉到 C++。

## 学习目标

完成本模块后，你将能够：

1. 掌握 NumPy 向量化与 Broadcasting 的性能优化模式（避免 for 循环）
2. 用 PyBind11/nanobind 将 C++ 函数封装为 Python 可调用的模块
3. 用 `timeit`/`perf_counter` 做 Python vs C++ 的量化性能对比
4. 理解原型验证管线的设计：Python 写测试用例和可视化 → C++ 跑性能关键路径
5. 构建一个完整的 `CMakeLists.txt` 来编译 PyBind11 绑定

## 前置知识

- Module 1.1 线性代数（NumPy 操作）
- Module 1.3 C++ for Robotics（编译、CMake）
- Python 基础（函数、模块、`pip`）

---

## 如何使用本模块

```
01_theory: 理解向量化和绑定原理 (notebook)
02_code_along: 跟着写 PyBind11 绑定 (IDE + notebook 并排)
03_exercise: 独立构建原型管线 (IDE)
```

> ⚠️ 本模块需要 C++ 编译器（GCC 11+ / Clang 16+ / MSVC 2022）和 PyBind11。

---

## Notebook 学习路径

| Notebook | 类型 | 内容 | 预计 |
|----------|------|------|------|
| [01_theory.ipynb](notebooks/01_theory.ipynb) | 交互式理论 | NumPy 向量化/Broadcasting/PyBind11 原理/原型管线 | 0.75 h |
| [02_code_along.ipynb](notebooks/02_code_along.ipynb) | 跟练 | 从 C++ 函数到 Python `import` 的完整流程 | 0.75 h |
| [03_exercise.ipynb](notebooks/03_exercise.ipynb) | 独立练习 | 构建 FK 原型管线 + 性能 benchmark | 1.0 h |

---

## 主动学习清单

### 01_theory 通关标准

- [ ] 能把一个双层 for 循环的矩阵乘法改写为 NumPy broadcasting
- [ ] 能解释 PyBind11 的内存管理：返回值是拷贝还是引用？
- [ ] 能画出原型管线的数据流图：Python test cases → C++ solver → Python validation

### 02_code_along 通关标准

- [ ] 亲手编译过 `CMakeLists.txt` → `import` 自己的 C++ 模块
- [ ] 用 `timeit` 对比了纯 Python FK vs C++ FK 的速度
- [ ] 理解了 `pybind11::array` 和 `Eigen::Matrix` 之间的零拷贝转换

### 03_exercise 通关标准

- [ ] 独立搭建了 C++ FK solver + PyBind11 绑定 + Python 测试脚本的完整管线
- [ ] Benchmark 显示 C++ 比纯 Python 至少快 50×（batch 模式下）
- [ ] 用 matplotlib 可视化了 Python vs C++ 的性能对比柱状图

---

## 构建指南

```bash
cd phase_01_foundation/module_04_python_prototyping/code
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
# The compiled .so/.pyd will be importable from Python:
python -c "import fk_solver; print(fk_solver.forward_2dof(0.5, 1.0))"
```

---

## 参考实现

- `code/src/fk_solver.cpp` — 2-DOF FK C++ 实现
- `code/src/bindings.cpp` — PyBind11 绑定
- `code/CMakeLists.txt` — 编译配置
- `code/tests/test_fk.py` — Python 端测试与 benchmark

## 参考文献

- [PyBind11 Documentation](https://pybind11.readthedocs.io/) — 官方文档，涵盖函数绑定、STL 容器、Eigen 互操作
- [nanobind Documentation](https://nanobind.readthedocs.io/) — 下一代 PyBind11，更快的编译和更小的二进制
- [NumPy Broadcasting Guide](https://numpy.org/doc/stable/user/basics.broadcasting.html) — Broadcasting 语义的官方解释
