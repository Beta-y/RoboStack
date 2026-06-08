#pragma once
/// Fixed-size block memory pool for real-time robotics.
///
/// Provides O(1) deterministic allocation/deallocation. No system calls,
/// no locks (single-threaded use), predictable latency ~5-10 ns per operation.
///
/// Usage:
///   MemoryPool<SensorFrame, 64> pool;     // 64 blocks of sizeof(SensorFrame)
///   auto* frame = pool.allocate();
///   // ... use frame ...
///   pool.deallocate(frame);

#include <cstddef>
#include <cstdint>
#include <new>  // std::launder

template <typename T, std::size_t NumBlocks>
class MemoryPool {
  static_assert(NumBlocks > 0, "NumBlocks must be positive");
  static_assert(sizeof(T) >= sizeof(void*),
                "T must be at least pointer-sized for freelist embedding");

 public:
  MemoryPool() noexcept;
  ~MemoryPool() = default;

  // Non-copyable, non-movable — owns its storage
  MemoryPool(const MemoryPool&) = delete;
  MemoryPool& operator=(const MemoryPool&) = delete;
  MemoryPool(MemoryPool&&) = delete;
  MemoryPool& operator=(MemoryPool&&) = delete;

  /// Allocate a block. Returns nullptr if pool exhausted.
  /// O(1), no system calls, latency ~5 ns.
  T* allocate() noexcept;

  /// Return a block to the pool. ptr must come from this pool.
  /// O(1), no system calls, latency ~5 ns.
  void deallocate(T* ptr) noexcept;

  /// Number of blocks currently available.
  std::size_t available() const noexcept;

  /// Total block capacity.
  constexpr std::size_t capacity() const noexcept { return NumBlocks; }

 private:
  struct FreeNode {
    FreeNode* next;
  };

  // Align storage to T's alignment requirement, plus cache-line padding
  // to prevent false sharing if pool is used across threads.
  alignas(64) char storage_[NumBlocks * sizeof(T)];
  FreeNode* freelist_;
  std::size_t available_;
};

// ─── Implementation ────────────────────────────────────────────

template <typename T, std::size_t NumBlocks>
MemoryPool<T, NumBlocks>::MemoryPool() noexcept : freelist_(nullptr), available_(NumBlocks) {
  // Chain all blocks into the freelist
  char* base = storage_;
  for (std::size_t i = 0; i < NumBlocks; ++i) {
    auto* node = reinterpret_cast<FreeNode*>(base + i * sizeof(T));
    node->next = freelist_;
    freelist_ = node;
  }
}

template <typename T, std::size_t NumBlocks>
T* MemoryPool<T, NumBlocks>::allocate() noexcept {
  if (freelist_ == nullptr) {
    return nullptr;  // Pool exhausted — deterministic failure, no throw
  }
  FreeNode* node = freelist_;
  freelist_ = node->next;
  --available_;
  return std::launder(reinterpret_cast<T*>(node));
}

template <typename T, std::size_t NumBlocks>
void MemoryPool<T, NumBlocks>::deallocate(T* ptr) noexcept {
  if (ptr == nullptr) return;
  auto* node = reinterpret_cast<FreeNode*>(ptr);
  node->next = freelist_;
  freelist_ = node;
  ++available_;
}

template <typename T, std::size_t NumBlocks>
std::size_t MemoryPool<T, NumBlocks>::available() const noexcept {
  return available_;
}
