cmake_minimum_required(VERSION 3.16)
project(FkLib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ─── PyBind11 ───────────────────────────────────────────────────

# Option A: system-installed PyBind11 (recommended)
#   pip install pybind11
#   Then: cmake .. -DCMAKE_BUILD_TYPE=Release
#
# Option B: FetchContent (uncomment if PyBind11 not in system path)
# include(FetchContent)
# FetchContent_Declare(
#   pybind11
#   GIT_REPOSITORY https://github.com/pybind/pybind11.git
#   GIT_TAG v2.11.1
# )
# FetchContent_MakeAvailable(pybind11)

find_package(pybind11 REQUIRED)

# ─── FK Library (header-only) ──────────────────────────────────

add_library(fk_lib INTERFACE)
target_include_directories(fk_lib INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ─── Python module ──────────────────────────────────────────────

pybind11_add_module(fk_solver src/bindings.cpp)
target_link_libraries(fk_solver PRIVATE fk_lib)

# Build with optimizations
target_compile_options(fk_solver PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-O3 -march=native>)
