---
name: api-and-streaming-verify
description: >-
  Modify and verify FastAPI REST/WebSocket routes (api/app.py, api/schemas.py,
  api/session.py) and streaming temporal filters (temporal_postprocessor.py,
  sentence_builder.py, nlp_postprocessor.py). Use when adding endpoints, tuning
  OOD/hysteresis thresholds, or validating API readiness.
---

# API & Streaming Pipeline Verification

## Steps

1. **Check schema and config contracts:**
   - Keep `api/schemas.py` strictly typed (`mypy` enforces `disallow_untyped_defs = true`).
   - Read `NUM_FRAMES`, `INPUT_SIZE`, and `CONFIDENCE_THRESHOLD` from `get_config()` (`src/core/config.py`); never hardcode `20` or `506`.
   - Keep `ENABLE_ADAPTER` opt-in (`false` by default) and `WS_REJECT_CONF_THRESHOLD` (`0.70` default) wired through `check_ood` in `/ws/translate`.

2. **Check streaming post-processor invariants:**
   - In `src/inference/temporal_postprocessor.py`, `StablePredictor` must retain `confidence_decay` (`0.95` default) and reset cleanly on `None` or `reject_class` so high-confidence signs cannot latch at `0.98`.
   - In `src/inference/nlp_postprocessor.py`, keep `'i'` out of `SINGULAR_PRONOUNS` (first-person `'i'` uses base verbs and `'am'`).
   - All blocking model inference in `api/app.py` must execute inside `loop.run_in_executor(...)` (never block the asyncio event loop).

3. **Run static checks on API and inference modules:**
   ```bash
   ruff check api/ src/inference/
   mypy src/core/config.py src/shared/feature_extractor.py api/schemas.py
   bandit -r src api -ll --configfile pyproject.toml
   ```

4. **Run automated unit, API schema, and import smoke tests:**
   ```bash
   pytest tests/unit/test_schema_validation.py tests/unit/test_confidence_smoother.py -v --tb=short
   pytest tests/api/test_endpoints.py -k "TestSchemas or TestHealthEndpoint or TestPredictEndpoint or TestValidateFeaturesEndpoint" -v --tb=short
   python scripts/verify_repo.py
   ```

5. **Optional local server smoke test:**
   - Start with `python run_api.py` and verify `GET /health` returns `200` and `POST /predict` succeeds against the loaded `EnsembleModel` without `TypeError`.
