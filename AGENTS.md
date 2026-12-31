# AGENTS.md — ISL Sign-to-Text (`isl-sign-to-text`)

Real-time Indian Sign Language (ISL) word recognition on CPU using MediaPipe landmarks (`20 × 506`), a 364.5K-parameter Conv1D + 21-joint Spatial GNN + 3-layer BiGRU + 4-head HybridAttention classifier (`SignLanguageGRU`), ONNX Runtime, and FastAPI WebSocket streaming.

## Environment & Setup
- **Python:** `>=3.10` (local Windows venv: `.\venv\Scripts\python.exe`).
- **Install:**
  - Core: `pip install -r requirements.txt`
  - API: `pip install -r requirements_api.txt`
  - Dev/lint/test: `pip install -e ".[dev]"`
- **Run API server:** `python run_api.py` (serves `api/app.py:app` on FastAPI/Uvicorn).
- **Run CLI entrypoint:** `isl-recognize` (`src.core.main:main`).

## Verified Quality & Test Commands
- **Lint:** `ruff check src/ api/ tests/`
- **Format check:** `black --check --diff src/ api/ tests/` and `isort --check-only --diff src/ api/ tests/`
- **Typecheck (strict scoped modules):** `mypy src/core/config.py src/shared/feature_extractor.py api/schemas.py`
- **Security scan:** `bandit -r src api -ll --configfile pyproject.toml`
- **Unit tests (CI-safe, no HDF5):** `pytest tests/unit/ -m "unit or not unit" --ignore=tests/unit/test_hdf5.py -v --tb=short`
- **Unit tests (with `assets/dataset.h5`):** `pytest tests/unit/ -v --tb=short`
- **API schema tests:** `pytest tests/api/test_endpoints.py -k "TestSchemas or TestHealthEndpoint or TestPredictEndpoint or TestValidateFeaturesEndpoint" -v --tb=short`
- **Repo integrity check:** `python scripts/verify_repo.py`

## Architecture Map
- `src/core/config.py` — Single source of truth (`get_config()`) for dimensions (`253`/`506`, `20` frames, `301` classes), training, and live inference thresholds.
- `src/shared/feature_extractor.py` — Canonical `253-D` per-frame feature builder (hands + 3 FaceMesh anchors `1, 33, 263`; no pose/shoulders).
- `src/preprocessing/` — Offline video extraction (`preprocess.py`), hybrid HDF5+NPY loader (`dataset.py`), augmentation/FPS balancing (`merge_augmentations.py`, `cleanup_dataset_npy.py`).
- `src/training/` — `SignLanguageGRU` (`model.py`), 21-joint `LightweightSpatialGNN` (`spatial_gnn.py`), single/K-fold trainer (`train.py`), continual adapter (`adapter_model.py`, `adapter_training.py`).
- `src/train_continuous.py` — Two-phase continuous trainer with leak-free synthetic transitions (`src/augmentations1/`).
- `src/inference/` — ONNX export (`export_onnx.py`), dynamic INT8 quantization (`quantize_onnx.py`), ONNX/PyTorch wrappers (`onnx_inference.py`, `onnx_ensemble.py`, `onnx_ensemble_integration.py`, `ensemble.py`), temporal filters (`temporal_postprocessor.py`, `sentence_builder.py`, `nlp_postprocessor.py`), post-baseline TENT (`tent.py`).
- `src/core/webcam.py` — Local OpenCV + MediaPipe desktop app (1-in-5 face-landmark caching).
- `api/` — FastAPI REST + WebSocket backend (`app.py`, `session.py`, `inference.py`, `schemas.py`, `emergency.py`, `feedback.py`).
- `models/` — Gitignored checkpoints & ONNX exports (`model.pth`, `model.onnx`, `model_int8.onnx`, `model_metadata.json`, MediaPipe `.task` files).
- `assets/` — Gitignored HDF5 (`dataset.h5`) and NPY negatives (`processed_negatives/`).
- `experimental/`, `Paper/`, `audit_icmai/`, `CONFERENCE_PREPARATION/` — Research prototypes and ICMAI-MAC 2026 audit/defense artifacts (excluded from Black/Ruff/Mypy/Bandit).

## Critical Invariants
1. **Never hardcode feature dimensions or class counts:** Read `get_config()` (`253` pos, `506` pos+vel, `20` frames) and `models/model_metadata.json` (`301` classes).
2. **Never add body/shoulder pose landmarks to the 506-D vector** without retraining `models/model.pth` and updating `scripts/verify_repo.py` + `tests/unit/test_feature_extractor.py`.
3. **Never export ONNX with `opset_version=18`, `dynamo=True`, or `batch=1`:** Always pass `--opset-version 17` and keep `dynamo=False, dummy_batch=2` (`src/inference/export_onnx.py`); opset-18 Dynamo causes `-5.60 pp` GRU drift and breaks `B > 1`.
4. **Never convert ONNX probabilities to logits with `scipy.special.logit`:** Use `np.log(np.clip(probs, 1e-12, 1.0))` (`src/inference/onnx_ensemble.py`).
5. **Preserve `strict=True` checkpoint compatibility with `models/model.pth`:** Do not delete registered modules (such as `spatial_attention` in `src/training/model.py`) without a migration or new checkpoint.
6. **Never delete files in `assets/` or `models/backup/`:** Handle negative-folder label collisions non-destructively in `src/preprocessing/dataset.py`.
7. **Keep continual adapter opt-in:** `ENABLE_ADAPTER` defaults to `false` in `api/app.py` to avoid loading stale `adapter_weights/*.pt`.

## Environment Gotchas
- `models/`, `assets/*.h5`, `assets/processed*/`, and `*.onnx`/`*.pth` are gitignored; CI runs model-free unit tests only.
- `PREFER_INT8_ONNX=0` (default) loads `models/model.onnx` (FP32: faster and more accurate at `batch=1` on CPU); set `PREFER_INT8_ONNX=1` to prioritize `models/model_int8.onnx`.
- `WS_REJECT_CONF_THRESHOLD` defaults to `0.70` in `api/app.py` for `/ws/translate` OOD/confidence rejection.
- Never commit `.env` or secrets (`detect-secrets` and `bandit` enforce this).
