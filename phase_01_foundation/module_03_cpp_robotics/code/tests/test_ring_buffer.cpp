/// GoogleTest suite for RingBuffer.
///
/// Build: see CMakeLists.txt in parent directory.
/// Run:   ./build/tests/test_ring_buffer

#include <gtest/gtest.h>
#include "../src/ring_buffer.hpp"

#include <atomic>
#include <thread>
#include <vector>

// ─── Basic single-threaded tests ───────────────────────────────

using Buffer = RingBuffer<int, 8>;

TEST(RingBufferTest, NewBufferIsEmpty) {
  Buffer buf;
  EXPECT_TRUE(buf.empty());
  EXPECT_FALSE(buf.full());
  EXPECT_EQ(buf.size(), 0);
}

TEST(RingBufferTest, PushIncreasesSize) {
  Buffer buf;
  EXPECT_TRUE(buf.try_push(42));
  EXPECT_EQ(buf.size(), 1);
  EXPECT_FALSE(buf.empty());
}

TEST(RingBufferTest, PopReturnsPushedValue) {
  Buffer buf;
  buf.try_push(99);
  int val = 0;
  EXPECT_TRUE(buf.try_pop(val));
  EXPECT_EQ(val, 99);
  EXPECT_TRUE(buf.empty());
}

TEST(RingBufferTest, PopEmptyReturnsFalse) {
  Buffer buf;
  int val = 0;
  EXPECT_FALSE(buf.try_pop(val));
  EXPECT_EQ(val, 0);  // Unchanged
}

TEST(RingBufferTest, PushFullReturnsFalse) {
  Buffer buf;
  for (std::size_t i = 0; i < 8; ++i) {
    EXPECT_TRUE(buf.try_push(static_cast<int>(i)));
  }
  EXPECT_TRUE(buf.full());
  EXPECT_FALSE(buf.try_push(999));  // Should fail
}

TEST(RingBufferTest, FifoOrdering) {
  Buffer buf;
  for (int i = 0; i < 5; ++i) {
    buf.try_push(i);
  }
  for (int i = 0; i < 5; ++i) {
    int val = -1;
    ASSERT_TRUE(buf.try_pop(val));
    EXPECT_EQ(val, i);
  }
}

TEST(RingBufferTest, WrapAround) {
  // Push 8, pop 3, push 3 — indices should wrap correctly
  Buffer buf;
  for (int i = 0; i < 8; ++i) buf.try_push(i);
  for (int i = 0; i < 3; ++i) { int v; buf.try_pop(v); }
  for (int i = 10; i < 13; ++i) EXPECT_TRUE(buf.try_push(i));

  EXPECT_EQ(buf.size(), 8);
  int expected[] = {3, 4, 5, 6, 7, 10, 11, 12};
  for (int e : expected) {
    int v = -1;
    ASSERT_TRUE(buf.try_pop(v));
    EXPECT_EQ(v, e);
  }
}

// ─── Multi-threaded SPSC test ──────────────────────────────────

TEST(RingBufferTest, SpscThreaded) {
  RingBuffer<int, 64> buf;
  constexpr int kNumItems = 10000;

  std::atomic<bool> producer_done{false};

  std::thread producer([&]() {
    for (int i = 0; i < kNumItems; ++i) {
      while (!buf.try_push(i)) {
        // Busy-wait — in real code you'd use a notification mechanism
      }
    }
    producer_done.store(true);
  });

  std::thread consumer([&]() {
    int sum = 0;
    int count = 0;
    while (count < kNumItems) {
      int val;
      if (buf.try_pop(val)) {
        sum += val;
        ++count;
      }
    }
    // Sum of 0..9999 = 49,995,000
    EXPECT_EQ(sum, kNumItems * (kNumItems - 1) / 2);
    EXPECT_EQ(count, kNumItems);
  });

  producer.join();
  consumer.join();
}

// ─── Main ──────────────────────────────────────────────────────

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
