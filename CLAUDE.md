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

When creating new module content, follow this structure:
```
module_XX_name/
├── README.md              # overview, objectives, prerequisites, estimated hours
├── theory/
│   └── lecture_notes.md   # formal math derivations (textbook-style reference)
├── notebooks/             # ★ Jupyter notebooks — primary teaching medium
│   ├── 01_theory.ipynb    # interactive theory: formulas + mini-demos + reflection Qs
│   ├── 02_code_along.ipynb # guided walkthrough: skeleton code + student TODO blocks
│   ├── 03_exercise.ipynb  # independent practice: problem statement + hidden tests
│   └── project.ipynb      # (optional) capstone project for the module
├── practice/              # supplementary exercise specs and starter files
│   ├── exercise_01/
│   ├── exercise_02/
│   └── project/           # with rubric
├── code/
│   ├── src/               # reference implementation (Python modules / C++ libs)
│   └── tests/             # pytest (Python) / GoogleTest (C++)
└── references/
    └── papers.md          # required + extended reading
```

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
- **Math notation**: Use LaTeX in markdown cells and markdown files (MathJax rendering)
- **Code style**: Google C++ Style Guide, PEP 8 for Python
- **Testing**: GoogleTest (C++), pytest (Python) — all exercises must have passing tests
- **Simulation**: Mujoco 3.x is the primary physics engine; Isaac Lab for RL training
- **Notebook git workflow**: jupytext paired `.py` files + nbstrip for clean diffs
- **No references to tmp.txt or any draft materials** — this is a polished, standalone project

## Current State

- Project scaffold with full directory tree: ✅
- README.md syllabus: ✅
- Jupyter Book config + module template: ✅
- Showcase module (Phase 2.1 PyTorch Core): ✅
- Module content: 🚧 To be developed per module
