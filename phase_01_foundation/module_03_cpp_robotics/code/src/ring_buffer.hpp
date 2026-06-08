#pragma once
/// Lock-free Single-Producer Single-Consumer (SPSC) ring buffer.
///
/// One thread pushes, one thread pops. No mutexes, no system calls.
/// Cache-line padded to prevent false sharing between producer and consumer.
///
/// Capacity MUST be a power of 2 — enables fast index masking instead of modulo.
///
/// Usage:
///   RingBuffer<SensorFrame, 64> buf;  // 64-slot buffer
///   // Producer thread:
///   buf.try_push(frame);              // returns false if full
///   // Consumer thread:
///   SensorFrame f;
///   buf.try_pop(f);                   // returns false if empty

#include <atomic>
#include <cstddef>
#include <type_traits>

template <typename T, std::size_t Capacity>
class RingBuffer {
  static_assert(Capacity > 0, "Capacity must be positive");
  static_assert((Capacity & (Capacity - 1)) == 0,
                "Capacity must be a power of 2 for fast index masking");

 public:
  RingBuffer() noexcept = default;
  ~RingBuffer() = default;

  // Non-copyable, non-movable — indices are atomic, not safe to copy
  RingBuffer(const RingBuffer&) = delete;
  RingBuffer& operator=(const RingBuffer&) = delete;

  /// Try to push an item. Returns false if buffer is full.
  /// Called by the producer thread only.
  bool try_push(const T& item) noexcept(std::is_nothrow_copy_assignable_v<T>);

  /// Try to pop an item. Returns false if buffer is empty.
  /// Called by the consumer thread only.
  bool try_pop(T& item) noexcept(std::is_nothrow_copy_assignable_v<T>);

  /// Number of items currently in the buffer.
  std::size_t size() const noexcept;

  constexpr std::size_t capacity() const noexcept { return Capacity; }
  bool empty() const noexcept { return size() == 0; }
  bool full() const noexcept { return size() == Capacity; }

 private:
  // Separate cache lines for producer and consumer indices.
  // Prevents false sharing: producer touching write_idx_ does NOT
  // invalidate the cache line containing read_idx_ (and vice versa).
  static constexpr std::size_t kCacheLineSize = 64;

  alignas(kCacheLineSize) std::atomic<std::size_t> write_idx_{0};
  alignas(kCacheLineSize) std::atomic<std::size_t> read_idx_{0};
  T buffer_[Capacity];
};

// ─── Implementation ────────────────────────────────────────────

template <typename T, std::size_t Capacity>
bool RingBuffer<T, Capacity>::try_push(const T& item) noexcept(
    std::is_nothrow_copy_assignable_v<T>) {
  const std::size_t w =
      write_idx_.load(std::memory_order_relaxed);
  const std::size_t r =
      read_idx_.load(std::memory_order_acquire);

  if (w - r >= Capacity) {
    return false;  // Full
  }

  buffer_[w % Capacity] = item;
  write_idx_.store(w + 1, std::memory_order_release);
  return true;
}

template <typename T, std::size_t Capacity>
bool RingBuffer<T, Capacity>::try_pop(T& item) noexcept(
    std::is_nothrow_copy_assignable_v<T>) {
  const std::size_t r =
      read_idx_.load(std::memory_order_relaxed);
  const std::size_t w =
      write_idx_.load(std::memory_order_acquire);

  if (r >= w) {
    return false;  // Empty
  }

  item = buffer_[r % Capacity];
  read_idx_.store(r + 1, std::memory_order_release);
  return true;
}

template <typename T, std::size_t Capacity>
std::size_t RingBuffer<T, Capacity>::size() const noexcept {
  const std::size_t w = write_idx_.load(std::memory_order_acquire);
  const std::size_t r = read_idx_.load(std::memory_order_acquire);
  return w - r;
}
