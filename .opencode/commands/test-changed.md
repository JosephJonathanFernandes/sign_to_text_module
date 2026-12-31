---
description: Run ruff, scoped mypy, scripts/verify_repo.py, and relevant pytest targets for changed files.
agent: ml-verifier
---

Inspect modified files via `git status --short` and `git diff --name-only` (or use `$ARGUMENTS` if provided).

1. Run `ruff check src/ api/ tests/` (or scoped to changed Python files).
2. If `src/core/config.py`, `src/shared/feature_extractor.py`, or `api/schemas.py` changed, run:
   `mypy src/core/config.py src/shared/feature_extractor.py api/schemas.py`
3. Run `python scripts/verify_repo.py`.
4. Run targeted `pytest` unit/API tests matching the changed areas (skip `tests/unit/test_hdf5.py` if `assets/dataset.h5` is absent).
5. Summarize exact pass/fail counts and any failures.
