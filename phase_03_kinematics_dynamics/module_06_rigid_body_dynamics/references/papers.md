# Module 3.6 — References

## Core Algorithms

| Paper | Description |
|-------|------------|
| Luh, Walker, Paul — *On-Line Computational Scheme for Mechanical Manipulators* (ASME JDSMC 1980) | ★ Original RNEA paper — O(n) inverse dynamics |
| Walker & Orin — *Efficient Dynamic Computer Simulation of Robotic Mechanisms* (ASME JDSMC 1982) | CRBA — O(n²) mass matrix computation |
| Featherstone — *Rigid Body Dynamics Algorithms* (2008, Springer) | ★ Definitive text on all rigid body dynamics algorithms |

## Dynamics Formulations

| Paper | Description |
|-------|------------|
| Hollerbach — *A Recursive Lagrangian Formulation of Manipulator Dynamics* (IEEE SMC 1980) | Recursive Lagrangian alternative to RNEA |
| Balafoutis & Patel — *Dynamic Analysis of Robot Manipulators: A Cartesian Tensor Approach* (1991) | Tensor-based formulation |

## Implementation

| Resource | Description |
|----------|------------|
| Pinocchio — *A Fast and Flexible Implementation of Rigid Body Dynamics Algorithms* (Carpentier et al., 2019) | ★ Production-grade C++ dynamics library |
| RBDL — *Rigid Body Dynamics Library* (Felis, 2017) | Open-source C++ dynamics library |
| Lynch & Park — *Modern Robotics*, Ch. 8 | RNEA/CRBA with modern notation |
