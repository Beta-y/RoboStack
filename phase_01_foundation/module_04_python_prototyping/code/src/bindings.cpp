/// PyBind11 bindings for the 2-DOF FK library.
///
/// Exposes forward_2dof, jacobian_2dof, and batch_forward_2dof
/// as the Python module `fk_lib`.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // std::vector <-> Python list conversion

#include "fk_lib.h"

namespace py = pybind11;

PYBIND11_MODULE(fk_lib, m) {
  m.doc() = "2-DOF planar arm FK and Jacobian — C++ backend for RoboStack";

  m.def("forward_2dof", &forward_2dof,
        "Compute end-effector position from joint angles.\n\n"
        "Args:\n"
        "    q1: Joint 1 angle (rad).\n"
        "    q2: Joint 2 angle (rad).\n\n"
        "Returns:\n"
        "    [x, y] end-effector position.",
        py::arg("q1"), py::arg("q2"));

  m.def("jacobian_2dof", &jacobian_2dof,
        "Compute 2x2 Jacobian matrix (row-major).\n\n"
        "Args:\n"
        "    q1: Joint 1 angle (rad).\n"
        "    q2: Joint 2 angle (rad).\n\n"
        "Returns:\n"
        "    [dX/dq1, dX/dq2, dY/dq1, dY/dq2] — reshape to (2,2) in Python.",
        py::arg("q1"), py::arg("q2"));

  m.def("batch_forward_2dof", &batch_forward_2dof,
        "Batch FK: N configurations → 2N flat result.\n\n"
        "Args:\n"
        "    q1: List of N joint-1 angles.\n"
        "    q2: List of N joint-2 angles.\n\n"
        "Returns:\n"
        "    Flat list [x0, y0, x1, y1, ...] of length 2*N.",
        py::arg("q1"), py::arg("q2"));
}
