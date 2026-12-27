---
trigger: glob
globs: ["api/**", "run_api.py"]
description: "FastAPI schema typing, non-blocking inference, adapter gating, and WebSocket rejection rules."
---

# API & Schema Rules

- **Strict typing on `api/schemas.py`:** `pyproject.toml` sets `disallow_untyped_defs = true` for `api.schemas`; keep full parameter and return annotations.
- **Config-driven shapes:** Read sequence length, feature dimension, and confidence thresholds from `get_config()`; never hardcode `20`, `506`, or `301`.
- **Non-blocking inference:** Execute model inference in `loop.run_in_executor(...)` and keep `EnsembleModel.__call__` compatible with `api/inference.py:run_predict`.
- **Adapter safety:** Keep `ENABLE_ADAPTER` defaulting to `false` so stale `adapter_weights/*.pt` files are never auto-loaded on startup.
- **WebSocket rejection:** Run `check_ood(all_probs, conf_thresh=WS_REJECT_CONF_THRESHOLD)` and `__reject__` checks in `/ws/translate`, resetting `session.postprocessor.predictor.update(None, 0.0)` on rejected frames.
