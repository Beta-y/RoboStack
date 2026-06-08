# Module 1.3 — 参考文献

## 实时 C++ 核心资源

| 资源 | 说明 |
|------|------|
| CppCon 2015: John Lakos — *Memory Allocation in C++* | 深入讲解 C++ 中内存分配的性能特性与陷阱 |
| [Eigen Documentation — Memory Alignment & Vectorization](https://eigen.tuxfamily.org/dox/group__TopicUnalignedArrayAssert.html) | Eigen 对齐问题的官方解释与解决方案 |
| [Linux Foundation — Real-Time Linux (PREEMPT_RT)](https://wiki.linuxfoundation.org/realtime/start) | 实时 Linux 内核的配置与性能分析 |

## 无锁数据结构

| 资源 | 说明 |
|------|------|
| [folly::ProducerConsumerQueue (Meta)](https://github.com/facebook/folly/blob/main/folly/ProducerConsumerQueue.h) | 工业级 SPSC 队列实现，处理了 cache line、memory order 等细节 |
| Preshing, J. — *An Introduction to Lock-Free Programming* (2012) | 无锁编程的经典入门系列，涵盖 memory ordering、ABA problem 等 |
| [RidiculousFish — *False Sharing*](https://ridiculousfish.com/blog/posts/false-sharing.html) | 用一个生动的例子解释 false sharing 如何拖慢多线程性能 |

## GoogleTest & 构建

| 资源 | 说明 |
|------|------|
| [GoogleTest User Guide](https://google.github.io/googletest/) | GoogleTest 的官方文档，测试 fixture、断言、death test 等 |
| [Modern CMake — Introduction](https://cliutils.gitlab.io/modern-cmake/) | Modern CMake (3.x+) 的最佳实践指南 |

## 拓展阅读

| 书籍 | 章节 | 说明 |
|------|------|------|
| Williams, A. — *C++ Concurrency in Action* (2nd ed., 2019) | Ch. 5-7 | C++ 内存模型、原子操作、无锁数据结构的权威书籍 |
| McKenney, P. — *Is Parallel Programming Hard, And, If So, What Can You Do About It?* (2022) | Ch. 9-10 | 深入理解 memory barriers、cache coherency 与无锁编程 |
