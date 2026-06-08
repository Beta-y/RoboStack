"""Python-side test and benchmark for the FK C++ library.

Usage:
    cd code/build && cmake .. && make -j$(nproc)
    python tests/test_fk.py
"""

import sys
import os
import timeit
import numpy as np

# Add build directory to path
build_dir = os.path.join(os.path.dirname(__file__), '..', 'build')
sys.path.insert(0, build_dir)


def test_forward_kinematics():
    """Verify C++ FK matches NumPy reference."""
    import fk_solver

    rng = np.random.default_rng(42)
    for _ in range(100):
        q1, q2 = rng.uniform(-np.pi, np.pi), rng.uniform(-np.pi, np.pi)

        # C++ result
        cpp = fk_solver.forward_2dof(q1, q2)

        # Python reference
        x = np.cos(q1) + np.cos(q1 + q2)
        y = np.sin(q1) + np.sin(q1 + q2)

        assert np.isclose(cpp[0], x, atol=1e-12), f"Mismatch: {cpp[0]} vs {x}"
        assert np.isclose(cpp[1], y, atol=1e-12), f"Mismatch: {cpp[1]} vs {y}"

    print("✅ test_forward_kinematics passed")


def test_batch_fk():
    """Verify C++ batch FK matches NumPy reference."""
    import fk_solver

    rng = np.random.default_rng(42)
    N = 500
    q1 = rng.uniform(-np.pi, np.pi, N)
    q2 = rng.uniform(-np.pi, np.pi, N)

    cpp_flat = fk_solver.batch_forward_2dof(q1.tolist(), q2.tolist())
    cpp_result = np.array(cpp_flat).reshape(-1, 2)

    x = np.cos(q1) + np.cos(q1 + q2)
    y = np.sin(q1) + np.sin(q1 + q2)
    py_result = np.column_stack([x, y])

    assert np.allclose(cpp_result, py_result, atol=1e-12)
    print("✅ test_batch_fk passed")


def benchmark():
    """Compare C++ vs Python FK performance."""
    import fk_solver

    rng = np.random.default_rng(42)
    N = 10000
    q1_arr = rng.uniform(-np.pi, np.pi, N)
    q2_arr = rng.uniform(-np.pi, np.pi, N)

    # Python for-loop
    def fk_py():
        x = np.empty(N)
        y = np.empty(N)
        for i in range(N):
            x[i] = np.cos(q1_arr[i]) + np.cos(q1_arr[i] + q2_arr[i])
            y[i] = np.sin(q1_arr[i]) + np.sin(q1_arr[i] + q2_arr[i])
        return x, y

    # NumPy vectorized
    def fk_np():
        x = np.cos(q1_arr) + np.cos(q1_arr + q2_arr)
        y = np.sin(q1_arr) + np.sin(q1_arr + q2_arr)
        return x, y

    # C++
    q1_list = q1_arr.tolist()
    q2_list = q2_arr.tolist()

    def fk_cpp():
        return fk_solver.batch_forward_2dof(q1_list, q2_list)

    runs = 100
    t_py = timeit.timeit(fk_py, number=runs)
    t_np = timeit.timeit(fk_np, number=runs)
    t_cpp = timeit.timeit(fk_cpp, number=runs)

    print(f"\nBenchmark ({N} configs × {runs} runs):")
    print(f"  Python for-loop: {t_py*1000:8.1f} ms")
    print(f"  NumPy vectorized:{t_np*1000:8.2f} ms")
    print(f"  C++ PyBind11:    {t_cpp*1000:8.2f} ms")

    if t_py > 0:
        print(f"\n  C++ is {t_py/t_cpp:.0f}× faster than Python for-loop")
    if t_cpp > 0:
        print(f"  NumPy is {t_np/t_cpp:.1f}× faster than C++ (NumPy uses C backend too!)\n"
              f"  → For scalar functions, NumPy suffices.\n"
              f"  → C++ bindings shine for complex algorithms (IK, dynamics) that\n"
              f"    can't be expressed as simple vectorized ops.")

    assert t_py > t_cpp, "C++ should be faster than Python for-loop"


if __name__ == '__main__':
    try:
        import fk_solver  # noqa: F811
    except ImportError:
        print("ERROR: fk_solver not found. Build it first:")
        print("  cd code && mkdir build && cd build && cmake .. && make")
        sys.exit(1)

    test_forward_kinematics()
    test_batch_fk()
    benchmark()
    print("\n🎉 All tests passed!")
