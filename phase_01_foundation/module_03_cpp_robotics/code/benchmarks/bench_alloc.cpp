/// Benchmark: MemoryPool vs malloc vs new latency.
///
/// Measures allocation latency distribution for 10000 iterations,
/// comparing a fixed-size block memory pool against general-purpose
/// allocators. Demonstrates why malloc is unacceptable in real-time loops.
///
/// Build: cmake .. -DCMAKE_BUILD_TYPE=Release && make bench_alloc
/// Run:   sudo chrt -f 99 ./benchmarks/bench_alloc  (for real-time priority)

#include "../src/memory_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

struct alignas(64) TestBlock {
  char data[256];  // Realistic sensor frame size
};

constexpr int kIterations = 10000;

struct LatencyStats {
  double min_us;
  double median_us;
  double p99_us;
  double max_us;

  static LatencyStats from_samples(std::vector<double>& us) {
    std::sort(us.begin(), us.end());
    return {
        us.front(),
        us[us.size() / 2],
        us[static_cast<size_t>(us.size() * 0.99)],
        us.back(),
    };
  }
};

// Warmup: touch a large memory region to reduce first-access page fault noise
void warmup() {
  constexpr size_t kSize = 10 * 1024 * 1024;  // 10 MB
  auto* buf = new char[kSize];
  for (size_t i = 0; i < kSize; i += 4096) buf[i] = 1;
  delete[] buf;
}

int main() {
  warmup();

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "Allocator          Min(us)   Median(us)  P99(us)   Max(us)\n";
  std::cout << "──────────────────────────────────────────────────────────\n";

  // ── MemoryPool ──
  {
    MemoryPool<TestBlock, 20000> pool;
    std::vector<double> latencies;
    latencies.reserve(kIterations);

    for (int i = 0; i < kIterations; ++i) {
      auto t0 = std::chrono::high_resolution_clock::now();
      auto* block = pool.allocate();
      auto t1 = std::chrono::high_resolution_clock::now();
      pool.deallocate(block);

      double us =
          std::chrono::duration<double, std::micro>(t1 - t0).count();
      latencies.push_back(us);
    }
    auto stats = LatencyStats::from_samples(latencies);
    std::cout << "MemoryPool          " << std::setw(8) << stats.min_us
              << "  " << std::setw(8) << stats.median_us << "  " << std::setw(8)
              << stats.p99_us << "  " << std::setw(8) << stats.max_us << "\n";
  }

  // ── malloc/free ──
  {
    std::vector<double> latencies;
    latencies.reserve(kIterations);

    for (int i = 0; i < kIterations; ++i) {
      auto t0 = std::chrono::high_resolution_clock::now();
      auto* block = std::malloc(sizeof(TestBlock));
      auto t1 = std::chrono::high_resolution_clock::now();
      std::free(block);

      double us =
          std::chrono::duration<double, std::micro>(t1 - t0).count();
      latencies.push_back(us);
    }
    auto stats = LatencyStats::from_samples(latencies);
    std::cout << "malloc/free         " << std::setw(8) << stats.min_us
              << "  " << std::setw(8) << stats.median_us << "  " << std::setw(8)
              << stats.p99_us << "  " << std::setw(8) << stats.max_us << "\n";
  }

  // ── new/delete ──
  {
    std::vector<double> latencies;
    latencies.reserve(kIterations);

    for (int i = 0; i < kIterations; ++i) {
      auto t0 = std::chrono::high_resolution_clock::now();
      auto* block = new TestBlock;
      auto t1 = std::chrono::high_resolution_clock::now();
      delete block;

      double us =
          std::chrono::duration<double, std::micro>(t1 - t0).count();
      latencies.push_back(us);
    }
    auto stats = LatencyStats::from_samples(latencies);
    std::cout << "new/delete          " << std::setw(8) << stats.min_us
              << "  " << std::setw(8) << stats.median_us << "  " << std::setw(8)
              << stats.p99_us << "  " << std::setw(8) << stats.max_us << "\n";
  }

  std::cout << "\nMemoryPool max latency should be < 0.05 us regardless of"
            << " iteration count.\n"
            << "malloc/new max can spike to hundreds of us — lethal for 1 kHz"
            << " control loops.\n";

  return 0;
}
