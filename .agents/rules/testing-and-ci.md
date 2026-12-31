---
trigger: glob
globs: ["tests/**", "scripts/verify_repo.py", ".github/workflows/ci.yml"]
description: "Pytest marker conventions, CI model-free boundaries, and formatting/lint gate settings."
---

# Testing & CI Rules

- **Registered pytest markers:** Use only markers declared in `pyproject.toml` — `unit`, `integration`, `api`, `e2e`, `hdf5`.
- **CI-safe boundaries:** Tests under `tests/unit/` (except `test_hdf5.py`, marked/ignored in CI) must not require gitignored `models/` or `assets/dataset.h5`.
- **Integrity contract:** Keep `scripts/verify_repo.py` checking `frame_features_dim == 253`, `input_sequence_dim == 506`, and `num_frames == 20`.
- **Style & static gates:** Respect `black` line length `120`, `isort --profile black`, `ruff` (`E, F, W, I, UP`), `mypy` scoped modules, and `bandit -ll` (excluded dirs: `venv`, `experimental`, `Paper`).
