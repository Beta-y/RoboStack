# RoboStack — Project Context for AI Assistants

## Project Overview

RoboStack is a comprehensive, hands-on curriculum for becoming an embodied intelligence / humanoid robot planning & control engineer. It covers the full tech stack from math foundations to VLA model deployment.

## Repository Structure

- `README.md` — Full syllabus with 10 phases, 52 modules
- `phase_01_foundation/` through `phase_10_system_integration/` — Course content
- Each `phase_XX/` contains `module_XX_name/` directories
- Each module follows: `theory/` + `practice/` + `code/src/` + `code/tests/` + `references/`
- `resources/` — Shared papers, datasets, tools

## Module Template

When creating new module content, follow this structure:
```
module_XX_name/
├── README.md              # overview, objectives, prerequisites, estimated hours
├── theory/lecture_notes.md
├── practice/exercise_01/  # with starter code + tests
├── practice/exercise_02/
├── practice/project/      # with rubric
├── code/src/              # reference implementation
├── code/tests/            # unit tests (GoogleTest for C++, pytest for Python)
└── references/papers.md   # required + extended reading
```

## Key Conventions

- **Languages**: C++17 for real-time control code, Python 3.10+ for prototyping/RL/VLA
- **Math notation**: Use LaTeX in markdown files
- **Code style**: Google C++ Style Guide, PEP 8 for Python
- **Testing**: GoogleTest (C++), pytest (Python) — all exercises must have passing tests
- **Simulation**: Mujoco 3.x is the primary physics engine; Isaac Lab for RL training
- **No references to tmp.txt or any draft materials** — this is a polished, standalone project

## Current State

- Project scaffold with full directory tree: ✅
- README.md syllabus: ✅
- Module content: 🚧 To be developed per module
