# RoboStack — Project Context for AI Assistants

## Project Overview

RoboStack is a comprehensive, hands-on curriculum for becoming an embodied intelligence / humanoid robot planning & control engineer. It covers the full tech stack from math foundations to VLA model deployment.

## Repository Structure

- `README.md` — Full syllabus with 10 phases, 50 modules
- `_config.yml` + `_toc.yml` — Jupyter Book configuration
- `environment.yml` — Conda environment for reproducible setup
- `phase_01_foundation/` through `phase_10_system_integration/` — Course content
- Each `phase_XX/` contains `module_XX_name/` directories
- Each module follows the template below
- `resources/` — Shared papers, datasets, tools

## Module Template

When creating new module content, follow this structure. **Not all directories are mandatory** — use the judgement guide below to decide what to fill vs. delete.

```
module_XX_name/
├── README.md              # ★ REQUIRED: overview, objectives, prerequisites, active-learning checklist, time budget
├── notebooks/             # ★ REQUIRED: Jupyter notebooks — primary teaching medium
│   ├── 01_theory.ipynb    # interactive theory: formulas + mini-demos + reflection Qs
│   ├── 02_code_along.ipynb # guided walkthrough: skeleton code + student TODO blocks
│   └── 03_exercise.ipynb  # independent practice: problem statement + hidden tests
├── code/src/              # CONDITIONAL: reference implementation (.py for Python, .cpp for C++)
├── code/tests/            # CONDITIONAL: pytest or GoogleTest for reference code
├── theory/                # CONDITIONAL: lecture_notes.md — only if formal math derivations needed
├── references/            # CONDITIONAL: papers.md — key papers + extended reading list
└── practice/              # CONDITIONAL: only for C++ modules or project specs not in notebooks
```

### Directory Judgement Guide

| Directory | Fill if... | Delete if... |
|-----------|-----------|--------------|
| `code/src/` | Reference code can be extracted from notebooks as clean, importable modules | Notebook code is throwaway or too simple to extract |
| `code/tests/` | Reference code exists and benefits from unit tests | No reference code, or tests are embedded in notebooks |
| `theory/` | Module involves dense math derivations (linear algebra, dynamics, control proofs) | Notebook 01_theory covers it sufficiently (applied modules like PyTorch) |
| `references/` | Module has canonical papers worth listing | No significant external references beyond notebook content |
| `practice/` | Module is C++ based (Phase 3/4/5/10) and needs offline project specs | Python module — notebooks (02_code_along + 03_exercise) already serve this role |

### Notebook conventions
- `01_theory.ipynb`: ~40% Markdown (concepts/formulas), ~50% Code (mini-demos), ~10% reflection questions
- `02_code_along.ipynb`: ~20% guidance text, ~30% skeleton code, ~50% student TODO cells
- `03_exercise.ipynb`: clear problem statement, constraints, acceptance criteria, hidden test cells
- Use `ipywidgets` for interactive controls (PID sliders, IK damping, etc.)
- Use `mediapy` for Mujoco simulation video rendering in notebooks
- Run `jupytext --set-formats ipynb,py:percent *.ipynb` before committing to generate paired `.py` files for clean git diffs
- Clear notebook outputs with `nbstrip` before committing to keep repo lean

## Key Conventions

- **Primary teaching medium**: Jupyter notebooks (Jupyter Book for course site)
- **Languages**: C++17 for real-time control code, Python 3.10+ for prototyping/RL/VLA
- **C++ in notebooks**: PyBind11/nanobind wrappers or Pinocchio/CasADi Python bindings; not xeus-cling
- **Math notation**: Use LaTeX in markdown cells and markdown files (MathJax rendering), "\\" for *.ipynb but "\" for *.md
- **Code style**: Google C++ Style Guide, PEP 8 for Python
- **Testing**: GoogleTest (C++), pytest (Python) — all exercises must have passing tests
- **Simulation**: Mujoco 3.x is the primary physics engine; Isaac Lab for RL training
- **Notebook git workflow**: jupytext paired `.py` files + nbstrip for clean diffs
- **No references to tmp.txt or any draft materials** — this is a polished, standalone project

## Current State

- Project scaffold with full directory tree: ✅
- README.md syllabus: ✅
- Phase 1: ✅ Complete (4/4 modules)
  - Module 1.1 (Linear Algebra): ✅ README + 3 notebooks + code/tests + theory + references
  - Module 1.2 (Optimization): ✅ README + 3 notebooks + code/tests + theory + references
  - Module 1.3 (C++ for Robotics): ✅ README + 3 notebooks + code/tests + benchmarks + references
  - Module 1.4 (Python Prototyping): ✅ README + 3 notebooks + C++/PyBind11 code + tests + references
- Phase 2.1 (PyTorch Core): ✅ README + 3 notebooks (jupytext-paired) + code/tests + references
- Phase 2.2 (Classic Architectures): ✅ README + 3 notebooks (jupytext-paired) + 3 ref impls + 24 tests + references
- Phase 2.3 (Training Engineering): ✅ README + 3 notebooks (jupytext-paired) + 3 ref impls + 9 tests + references
- Phase 2.4 (Model Deployment): ✅ README + 3 notebooks (jupytext-paired) + 3 ref impls + 6 tests + references
- Phase 2.5 (Generative Models): ✅ README + 3 notebooks (jupytext-paired) + 4 ref impls + 14 tests + references
- Phase 2: ✅ Complete (5/5 modules)
- Phase 3.1 (Spatial Motion): ✅ README + 3 notebooks (jupytext-paired) + 2 ref impls (rotation.py + se3.py) + 49 tests + theory + references
- Phase 3.2 (Forward Kinematics): ✅ README + 3 notebooks (jupytext-paired) + 3 ref impls (fk_dh/fk_poe/robot_models) + 42 tests + theory + references
- Phase 3.3 (Inverse Kinematics): ✅ README + 3 notebooks (jupytext-paired) + 3 ref impls (ik_numerical/analytical/solver) + 26 tests + theory + references
- Phase 3.4 (Jacobian & Singularity): ✅ README + 3 notebooks (jupytext-paired) + 2 ref impls + 30 tests + theory + references
- Phase 3.5 (Redundant DOF): ✅ README + 3 notebooks (jupytext-paired) + 3 ref impls (null_space/secondary_tasks/hierarchical_solver) + 21 tests + theory + references
- Phase 3.6 (Rigid Body Dynamics): ✅ README + 3 notebooks (jupytext-paired) + 3 ref impls (dynamics_model + rnea + crba) + 23 tests + theory + references
- Phase 3: ✅ Complete (6/6 modules)
- Module content: 🚧 To be developed per module (35 of 50 remaining)
