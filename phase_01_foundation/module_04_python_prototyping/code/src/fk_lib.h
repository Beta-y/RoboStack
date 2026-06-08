#pragma once
/// 2-DOF planar arm FK and Jacobian — lightweight C++ library.
///
/// No external dependencies (STL only). Designed to be wrapped with
/// PyBind11 for Python prototyping → C++ deployment workflow.
///
/// Link lengths: L1 = L2 = 1.0 (hardcoded for simplicity).

#include <cmath>
#include <vector>

/// Forward kinematics: (q1, q2) -> (x, y).
/// Returns {x, y}.
inline std::vector<double> forward_2dof(double q1, double q2) {
  double x = std::cos(q1) + std::cos(q1 + q2);
  double y = std::sin(q1) + std::sin(q1 + q2);
  return {x, y};
}

/// Jacobian of the 2-DOF arm.
/// Returns {dX/dq1, dX/dq2, dY/dq1, dY/dq2} (row-major 2×2).
///   J = [ -sin(q1)-sin(q1+q2),   -sin(q1+q2)     ]
///       [  cos(q1)+cos(q1+q2),    cos(q1+q2)      ]
inline std::vector<double> jacobian_2dof(double q1, double q2) {
  double s1 = std::sin(q1);
  double s12 = std::sin(q1 + q2);
  double c1 = std::cos(q1);
  double c12 = std::cos(q1 + q2);

  return {
      -s1 - s12,   // dX/dq1
      -s12,        // dX/dq2
       c1 + c12,   // dY/dq1
       c12         // dY/dq2
  };
}

/// Batch FK: N configurations → 2N flat result [x0, y0, x1, y1, ...].
inline std::vector<double> batch_forward_2dof(
    const std::vector<double>& q1,
    const std::vector<double>& q2) {
  const std::size_t N = q1.size();
  std::vector<double> result(2 * N);
  for (std::size_t i = 0; i < N; ++i) {
    result[2 * i]     = std::cos(q1[i]) + std::cos(q1[i] + q2[i]);
    result[2 * i + 1] = std::sin(q1[i]) + std::sin(q1[i] + q2[i]);
  }
  return result;
}
