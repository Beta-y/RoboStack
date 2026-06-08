/// GoogleTest suite for MemoryPool.
///
/// Build: see CMakeLists.txt in parent directory.
/// Run:   ./build/tests/test_memory_pool

#include <gtest/gtest.h>
#include "../src/memory_pool.hpp"

#include <vector>

// ─── Test fixture ──────────────────────────────────────────────

struct TestObject {
  int x;
  double y;
  char padding[24];  // ensure object is larger than a pointer
};

using Pool = MemoryPool<TestObject, 8>;

// ─── Basic operations ──────────────────────────────────────────

TEST(MemoryPoolTest, ConstructAndQuery) {
  Pool pool;
  EXPECT_EQ(pool.capacity(), 8);
  EXPECT_EQ(pool.available(), 8);
}

TEST(MemoryPoolTest, AllocateReturnsNonNull) {
  Pool pool;
  auto* obj = pool.allocate();
  ASSERT_NE(obj, nullptr);
  EXPECT_EQ(pool.available(), 7);
}

TEST(MemoryPoolTest, DeallocateReturnsBlock) {
  Pool pool;
  auto* obj = pool.allocate();
  pool.deallocate(obj);
  EXPECT_EQ(pool.available(), 8);
}

TEST(MemoryPoolTest, AllocateAllBlocks) {
  Pool pool;
  std::vector<TestObject*> ptrs;
  for (std::size_t i = 0; i < 8; ++i) {
    ptrs.push_back(pool.allocate());
    ASSERT_NE(ptrs.back(), nullptr) << "Failed on block " << i;
  }
  EXPECT_EQ(pool.available(), 0);
  EXPECT_EQ(pool.allocate(), nullptr);  // Pool exhausted
}

TEST(MemoryPoolTest, AllocateDeallocateCycle) {
  Pool pool;
  auto* a = pool.allocate();
  auto* b = pool.allocate();
  pool.deallocate(a);
  pool.deallocate(b);
  EXPECT_EQ(pool.available(), 8);

  // Allocate again — should reuse freed blocks
  auto* c = pool.allocate();
  auto* d = pool.allocate();
  EXPECT_NE(c, nullptr);
  EXPECT_NE(d, nullptr);
}

TEST(MemoryPoolTest, ObjectsRetainValues) {
  Pool pool;
  auto* obj = pool.allocate();
  obj->x = 42;
  obj->y = 3.14;
  pool.deallocate(obj);

  // Reallocate — the same memory, but we shouldn't rely on old values
  auto* obj2 = pool.allocate();
  obj2->x = 100;
  obj2->y = 2.71;
  EXPECT_EQ(obj2->x, 100);
  EXPECT_EQ(obj2->y, 2.71);
}

TEST(MemoryPoolTest, DeallocateNullSafe) {
  Pool pool;
  EXPECT_NO_THROW(pool.deallocate(nullptr));
  EXPECT_EQ(pool.available(), 8);  // No change
}

// ─── Main ──────────────────────────────────────────────────────

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
