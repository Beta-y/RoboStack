cmake_minimum_required(VERSION 3.16)
project(RoboStack_RealTime_Cpp LANGUAGES CXX)

# C++17 required for std::launder, std::hardware_destructive_interference_size
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable warnings
if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ─── GoogleTest ─────────────────────────────────────────────────

include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.14.0
)
# Set this to avoid overriding the parent project's settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

# ─── Headers-only library (memory_pool, ring_buffer) ────────────

add_library(robostack_realtime INTERFACE)
target_include_directories(robostack_realtime INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ─── Tests ──────────────────────────────────────────────────────

add_executable(test_memory_pool tests/test_memory_pool.cpp)
target_link_libraries(test_memory_pool PRIVATE robostack_realtime GTest::gtest_main)
add_test(NAME MemoryPool COMMAND test_memory_pool)

add_executable(test_ring_buffer tests/test_ring_buffer.cpp)
target_link_libraries(test_ring_buffer PRIVATE robostack_realtime GTest::gtest_main)
add_test(NAME RingBuffer COMMAND test_ring_buffer)

# ─── Benchmarks ─────────────────────────────────────────────────

add_executable(bench_alloc benchmarks/bench_alloc.cpp)
target_link_libraries(bench_alloc PRIVATE robostack_realtime)
target_compile_options(bench_alloc PRIVATE $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-O3 -march=native>)
