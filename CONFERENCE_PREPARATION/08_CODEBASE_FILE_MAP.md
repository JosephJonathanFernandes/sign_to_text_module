# 08 — Complete Codebase File Map & Execution Dependency Guide

This reference maps **every directory and source/model/asset/audit file** in `c:/Users/Joseph/Desktop/projects/sign_to_text`, documenting its exact purpose, key classes/functions, execution status (`ACTIVE`, `BUGGY`, `DEAD / NO-OP`, `DORMANT / EXPERIMENTAL`, `ARCHIVE`, or `AUDIT-ONLY`), and cross-module call graph.

---

## 1. Repository Root (`/`)

| File / Folder | Status | Purpose & Key Details |
| :--- | :---: | :--- |
| `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `LICENSE` | `DOCS` | Top-level project overview. *Warning:* `README.md:42-47` contains legacy unsplit metrics (`98.33%`), AdamW-inflated size ratio (`4.2 MB -> 1.05 MB`), and stale `18.28 s` epoch time. |
| `pyproject.toml`, `requirements.txt`, `requirements_api.txt`, `requirements-dev.txt`, `.env.example` | `CONFIG` | Python dependency specifications (`torch`, `onnxruntime`, `mediapipe`, `h5py`, `fastapi`, `uvicorn`, `scikit-learn`). Zero hardcoded secrets in `.env.example`. |
| `run_api.py` | `ACTIVE` | Uvicorn launcher entrypoint for the FastAPI server (`api.app:app`). |
| `config.py`, `main.py`, `model.py`, `train.py`, `webcam.py` | `SHIMS` | Thin root-level backward-compatibility import shims re-exporting `src.core.*` and `src.training.*`. |
| `patch_scripts.py`, `process_class.py` | `DORMANT` | One-off legacy refactoring / class-processing helper scripts. |
| `adapter_weights/` | `DORMANT` | Root directory monitored for continual-learning `.pt` weights (`api/app.py:208` auto-loads if populated). |

---

## 2. Core Source Tree (`src/`)

### 2.1 Configuration, Camera & Desktop Runtime (`src/core/`, `src/config/`, `src/shared/`, `src/ui/`)

| File Path | Status | Key Classes / Functions & Forensic Notes |
| :--- | :---: | :--- |
| `src/core/config.py` | **`ACTIVE`** | Central dataclass configuration (`get_config()`): `INPUT_SIZE=506`, `SEQUENCE_LENGTH=20`, `NUM_CLASSES=301`, `ArchImprovementsConfig` (`use_conv_frontend=True`, `use_gnn=True`, `use_frame_weighting=True`), `TrainingConfig` (`batch_size=8`, `lr=5e-4`, `weight_decay=0.015`, `label_smoothing=0.05`, `use_dann=False`), `LiveInferenceConfig` (`2-of-3` momentum at `L789-796`, `StablePredictor` patience `1`, delta `0.10` at `L758-761`). |
| `src/config/continuous_signing.py` | `ACTIVE` | Config constants for `src/train_continuous.py` (Phase 1 `50` epochs, Phase 2 `30` epochs, synthetic transition ratios). |
| `src/shared/feature_extractor.py` | **`ACTIVE`** | `extract_features()` (`L19-134`): Canonical `506-D` constructor (`126` wrist-norm hands + `126` nose/3D-eye face-relative hands using FaceMesh `1, 33, 263` + `1` proximity $d_t$ + `253` velocity $f_t - f_{t-1}$). Zero pose/shoulder landmarks. |
| `src/core/webcam.py` | `ACTIVE / BUGGY` | Desktop OpenCV + MediaPipe app. Implements **1-in-5 `FaceLandmarker` caching** (`L86-87`, `65.82 -> 16.73 ms`). *Bugs:* (1) `deque(maxlen=60)` subsampled to `20` (`L473, 1179`) creates `3×` velocity difference vs API stride-1; (2) misses `models/model.onnx` and falls back to PyTorch; (3) `adapter_model` (`L1274`) never syncs weights from `adapter_trainer.model` (**dead identity no-op**). |
| `src/core/inference_engine.py` | `ACTIVE` | Desktop prediction wrapper & `PredictionMomentum` integration (`L3-34` defaults `3-of-5`, overridden by `config.py:789` to `2-of-3`). |
| `src/core/camera_manager.py`, `landmark_processor.py`, `motion_tracker.py`, `main.py` | `ACTIVE` | Threaded OpenCV frame capture, MediaPipe Tasks result wrappers, idle-motion gating, and CLI dispatcher. |
| `src/ui/renderer.py` | `ACTIVE` | OpenCV HUD overlay renderer (skeletons, top-k bars, FPS counter, sentence banner). |

### 2.2 Neural Architecture & Training (`src/training/`, `src/train_continuous.py`, `src/augmentations1/`)

| File Path | Status | Key Classes / Functions & Forensic Notes |
| :--- | :---: | :--- |
| `src/training/model.py` | **`ACTIVE`** | `SignLanguageGRU` (`L408-848`, **`364,540` params**), `HybridAttention` (`L196-300`), `_gaussian_log_bias` (`L75-79`), `GradientReversalLayer` (`L82-104`), `FaceProximityAttention` (`L303`, unused fallback), `MultiHeadAttention` / `Attention` (unused fallbacks). **Contains TWO dead components:** `SpatialAttention` (`L361-405`, `8,449` zero-grad params returning `context` unchanged) and `use_residual_gru_skip` (`L818-828`, checks `64 == 128` -> `False`). |
| `src/training/spatial_gnn.py` | **`ACTIVE`** | `HAND_EDGES` (`24` edges), `build_hand_adjacency_matrix` ($\hat{A} = \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$), `GraphConvLayer` (`L140-191`), `LightweightSpatialGNN` (`L197-359`, **`520` params**, shared across both hands, node max-pool + bilateral concat $\to 16\text{-D}$). |
| `src/train_continuous.py` | **`PRODUCED model.pth` / `BUGGY`** | Two-phase continuous-aware trainer. **Forensically proven producer of `models/model.pth`** (Phase 1, Epoch 50, `val_acc = 83.1030% = 29,888 / 35,965`). *Bugs:* `L109-111` read `full_ds.h5["labels"]` (`89,883`), dropping all `3,915` real NPY negatives; `L95-122` had unsplit donor leakage & unshuffled synthetic transition slicing; `L157` omitted `reject_idx` (`w_300 ≈ 0.01`). |
| `src/training/train.py` | `ACTIVE / BUGGY` | Standard single-split `train()` (`L675`) & 5-fold `train_kfold()` (`L833`), `mixup_data` (`L160`), `_compute_inverse_class_weights` (`L57`), `_disjoint_stratified_split` (`L183`), `FocalLoss` (`L280`, inactive). *Bugs:* `_BalancedAugSubset` (`L480`) & `_PlainSubset` (`L511`) raise `IndexError` on NPY indices $\ge 89,883$; `train()` (`L727`) hardcodes `ReduceLROnPlateau` ignoring `lr_scheduler="cosine"`; `L560` passes unmixed `proximity` during Mixup. |
| `src/training/train_kfold_resume.py` | `DORMANT` | Helper to resume interrupted 5-fold runs via `models/ensemble/kfold_manifest.json`. |
| `src/training/adapter_model.py`, `adapter_training.py` | `EXPERIMENTAL` | `BottleneckAdapter` (`301 -> 32 -> 301` residual logit MLP, `16,580` params) + KL-distillation online trainer. Degraded accuracy `65% -> 55%` in logged tests. |
| `src/augmentations1/transition_generator.py` | `ACTIVE (in train_continuous)` | Generates synthetic 2-sign splice/crossfade `__reject__` clips (`30,000` generated in Phase 1). |
| `src/augmentations1/boundary_noise.py` | **`DEAD / NO-OP`** | `BoundaryNoiseInjector`: `L41` checks `if not fpath: return seq`; all HDF5 samples have `fpath=None`, skipping `100%` of clips! |

### 2.3 Dataset Loading & Offline Preprocessing (`src/preprocessing/`)

| File Path | Status | Key Classes / Functions & Forensic Notes |
| :--- | :---: | :--- |
| `src/preprocessing/preprocess.py` | **`ACTIVE`** | `extract_landmarks_from_video` (`L678-840`), `normalize_landmarks_sequence` (`L843-957`, 20-frame `np.linspace` + `_add_velocity` `L920-934`). |
| `src/preprocessing/dataset.py` | **`ACTIVE / BUGGY`** | `ISLDataset`: Hybrid loader combining `assets/dataset.h5` (`89,883` signs) + `assets/processed_negatives/` (`3,915` NPY rejects = `93,798`). *Bugs:* `L120-134` parses NPY filenames into `1,373` pseudo-domains instead of `4`; `_augment()` (`L450-536`) adds noise to velocity columns `0:505` directly and rotates `0:126` without rotating `126:252`. |
| `src/preprocessing/merge_augmentations.py` | `OFFLINE PREP` | Built 2-clip splice/blend `.npy` augmentations *before* train/val split. *Leakage note:* `L385, 418` blends host `a` with random donor `b` without recording `b`'s stem in output filename! |
| `src/preprocessing/cleanup_dataset_npy.py` | `OFFLINE PREP` | Deduplicates at `L2 < 1e-3` and runs greedy **Farthest Point Sampling (`_fps_select`, `L131-153`)** down to `300` clips/class. |
| `src/preprocessing/balance_processed_dataset.py`, `augmentations.py`, `augment_pipeline.py`, `augment_video_pipeline.py`, `collect_data.py`, `quality_filter_hybrid.py`, `random_downsample_processed.py` | `OFFLINE PREP` | Webcam collection (`90` raw frames/take), offline geometric landmark augmentations, quality filtering, and balancing utilities used prior to HDF5 compilation. |

### 2.4 Inference, Export, Quantization & Post-Processing (`src/inference/`, `src/evaluation/`, `src/tools/`, `src/utils/`)

| File Path | Status | Key Classes / Functions & Forensic Notes |
| :--- | :---: | :--- |
| `src/inference/export_onnx.py` | `BUGGY` | `L116` exported `models/model.onnx` with `opset_version=18` (`dynamo=True`, `batch=1`), causing `-5.60 pp` accuracy bug (`87.77%`), static `batch=1`, and `.onnx.data` sidecar. (Clean `opset 17, dynamo=False` fix in `audit_icmai/export_fix/`). |
| `src/inference/quantize_onnx.py` | `ACTIVE / MINOR BUG` | Runs `quantize_dynamic(..., weight_type=QuantType.QInt8)`. `L58-66` ignored `.onnx.data` when logging size reduction (`-211.2%`). |
| `src/inference/onnx_ensemble.py` | `ACTIVE / BUGGY` | `EnsembleModel` loaded by `api/app.py`. *Bugs:* `L70` applies binary `scipy.special.logit()` to multi-class softmax outputs before re-applying `softmax`; `L104-112` loads FP32 (`0`) ahead of INT8 (`1`); lacks `__call__` (crashing `api/app.py:407`). |
| `src/inference/onnx_ensemble_integration.py`, `onnx_inference.py`, `quantize_model.py`, `evaluate_quantized_model.py`, `debug_onnx_input_check.py` | `PARTIAL / LEGACY` | Search `models/ensemble` (empty) and `src/core`, causing `webcam.py` to miss `models/model.onnx` and fall back to PyTorch. |
| `src/inference/ensemble.py` | `ACTIVE (Desktop)` | PyTorch single/multi-model wrapper + 5-pass Gaussian TTA (`use_tta=False`) + `check_ood()` (`L248-288`, Energy/entropy/Mahalanobis checks). |
| `src/inference/temporal_postprocessor.py` | **`ACTIVE / BUGGY`** | `ConfidenceSmoother` (EMA), `StablePredictor` (**`L254-278` non-decaying `0.98` latch bug!**), and `PredictionMomentum` (`2-of-3` active vote). |
| `src/inference/sentence_builder.py` | **`ACTIVE`** | `SentenceBuilder`: `8`-frame stability word committer, `5`-frame inter-word gap, `45`-frame same-word cooldown, `data/similar_signs.json` margin check. |
| `src/inference/nlp_postprocessor.py` | `DORMANT / BUGGY` | Rule-based English formatter. *Bug:* `L58` puts `'i'` in `SINGULAR_PRONOUNS` (`"i go" -> "I goes"`). |
| `src/inference/tent.py` | `EXPERIMENTAL` | Post-baseline Wang et al. online entropy minimization over `GroupNorm`/`LayerNorm` affine params (`enable_tent=False`). |
| `src/inference/hand_selector.py`, `pseudo_buffer.py` | `ACTIVE / EXPERIMENTAL` | Dominant/closest two-hand selector when $>2$ hands appear; pseudo-label ring buffer for continual learning. |
| `src/evaluation/evaluate.py` | `ACTIVE` | Standalone evaluation helper script. |
| `src/tools/compile_hdf5.py`, `build_consolidated_hdf5.py`, `upload_to_zenodo.py` | `OFFLINE TOOLS` | Built `assets/dataset.h5` (`89,883`) and `assets/dataset_consolidated.h5` (`118,114`, noting at `L98` zero signer metadata). |
| `src/tools/evaluate_robustness.py`, `generate_report_metrics.py` | **`LEAKY LEGACY`** | Evaluated `models/model.pth` on **unsplit** `92,519` / `87,684` full dataset (`70%` train!), producing legacy `94.13%` acc / `95.81%` F1 / `98.33%` webcam figures. |
| `src/tools/benchmark_inference.py` | `ACTIVE` | CPU latency benchmark script (`benchmarks/robustness_report.txt`, `Paper/benchmark_results.md`). |
| `src/tools/check_weights.py`, `generate_dataset_heuristics.py`, `ingest_and_evaluate_clean_test_set.py`, `validate_npy.py`, `verify_imports.py` | `UTILITIES` | Checkpoint tensor inspector, `.npy` NaN/shape validator, and import health checks. |
| `src/utils/pipeline_logger.py`, `profiling.py`, `pseudo_utilities.py`, `quantization_utils.py` | `UTILITIES` | Structured logging, timing decorators, and quantization helpers. |

---

## 3. FastAPI Streaming Backend (`api/`)

| File Path | Status | Purpose & Forensic Notes |
| :--- | :---: | :--- |
| `api/app.py` | **`ACTIVE / BUGGY`** | FastAPI server exposing `WS /ws/translate` (stride-1 `deque(maxlen=20)` streaming), `GET /health`, `GET /vocabulary`, `POST /feedback`, and `POST /predict` (**crashes at `L407`** calling `self.ensemble(tensor)`). Imports `check_ood` (`L41`) without calling it on WS; auto-loads `adapter_weights` at `L208`. |
| `api/session.py` | **`ACTIVE`** | Per-WebSocket client stateful pipeline owning `deque(maxlen=20)`, `ConfidenceSmoother(0.5)`, `PredictionMomentum(2/3)`, `StablePredictor`, `SentenceBuilder`, and optional `NLPPostProcessor`. |
| `api/inference.py`, `schemas.py`, `emergency.py`, `feedback.py` | `ACTIVE` | Pydantic v2 request/response validation schemas, emergency sign alert detection (`data/emergency_config.json`), and user feedback persistence. |
| `api/README.md`, `final_validation_report_ARCHIVE.md` | `DOCS` | API protocol docs (*Note:* `api/README.md:167` specifies 2D `hypot` eye distance vs Python 3D `linalg.norm`). |

---

## 4. Models, Datasets, Experimental & Auxiliary Folders

| Directory / Key Files | Status | Contents & Verified Provenance |
| :--- | :---: | :--- |
| `models/model.pth` | **`CANONICAL`** | Production PyTorch checkpoint (`4.199 MiB` w/ AdamW states; `364,540` params, `num_domains=0`, `epoch=50`, `val_acc=83.1030%`, `sigma=9.1635`). |
| `models/model.onnx` + `model.onnx.data`, `model_int8.onnx` | **`BUGGY EXPORT`** | Opset-18 Dynamo exports (`1.772 MiB` FP32 -> `87.77%` val acc; `1.287 MiB` INT8 -> `87.57%` val acc; static `batch=1`). Superseded by clean fix in `audit_icmai/export_fix/`. |
| `models/hand_landmarker.task`, `face_landmarker.task` | `ACTIVE` | MediaPipe Tasks TFLite vision model bundles. |
| `models/ensemble/kfold_manifest.json` | `STALE` | Leftover manifest from historical `78`-class (`19,021`-clip, `76.23%` mean acc) 5-fold run; zero fold weights present. |
| `models/backup/*` | `ARCHIVE` | `11` dated checkpoint backups (`2026_06_29` through `2026_07_16` + `16thJULY_PHASE1_only`). |
| `assets/dataset.h5` | **`CANONICAL DATA`** | Active HDF5 training tensor (`89,883 × 20 × 506` `float32`, `300` lexical sign classes `0..299`, `4` source domain tags `{cvae, webcam, unknown, MVI}`). |
| `assets/processed_negatives/` | **`CANONICAL DATA`** | `3,915` `.npy` clips across `23` sub-folders forming class `300` (`__reject__`). *(Note label collisions: `new`, `nice`, `good`, `thank_you`, `cheap`, `dirty`, `hard`, `long`, `strong`, `tall` overlap lexical sign names!)* |
| `assets/dataset_consolidated.h5`, `manifest_consolidated.csv`, `processed/`, `processed_del/`, `processed_negatives_del/`, `pseudo_data/` | `ARCHIVE` | Source `.npy` folders (`90,000` balanced sign `.npy` files in `processed/`) and `118,114`-sample Zenodo archival HDF5 + SHA-256 manifest. |
| `data/*.json`, `data/keypoints.csv` | `ACTIVE CONFIG` | `similar_signs.json` (confusion pairs), `emergency_config.json`, `sign_categories.json`, `hand_sign_classification.json`, `confidence_statistics.json`. |
| `experimental/*.py` | `EXPERIMENTAL` | Standalone CVAE generator & quality discriminator prototypes (`cvae_landmarks.py`, `train_cvae.py`, `generate_cvae_samples.py`, `quality_discriminator.py`, `filter_synthetic_samples.py`) that contributed `377` `cvae_*` clips to `dataset.h5`. |
| `Paper/*.md`, `docs/*`, `DOCS/*` | `MANUSCRIPT / DOCS` | Draft paper sections (`improved_paper_draft.md`, `benchmark_results.md`, etc.) and engineering diaries (`DISSERTATION_HELP_ARCHIVE.md`). *(Note `docs/` and `DOCS/` are duplicate copies; zero `.pptx`, `.tex`, `.pdf`, or `.ipynb` files exist in repo.)* |
| `benchmarks/`, `results/`, `results_v2/`, `repro_audit/` | `HISTORICAL LOGS` | Historical robustness reports, stress/stability/fault-tolerance CSVs & plots, continual-learning report (`65% -> 55%`), and saved `train_idx.npy` / `val_idx.npy`. |
| `tests/` & `scripts/` | `TESTS / DEV` | Pytest unit, schema, quantization-parity, latency-budget, and WebSocket smoke tests (`tests/unit/*`, `tests/api/*`, `tests/integration/*`, `scripts/verify_repo.py`). |

---

## 5. Forensic Conference Audit Suite (`audit_icmai/` — Read-Only Verification Outputs)

All clean held-out, leakage-controlled, knockout, fine-tune, and opset-17 fix experiments executed for ICMAI-MAC 2026 live strictly inside `audit_icmai/` without modifying a single byte of `src/` or `models/`:

| File Path | Key Verified Output |
| :--- | :--- |
| `audit_icmai/FINDINGS.md`, `abstract_15_verification.json` | Master 15-claim abstract verification, tensor trace, and `92,519` vs `28,139` Macro F1 reconciliation. |
| `audit_icmai/task1_results.json`, `task1_per_class.csv`, `pt_per_domain_val.json` | Held-out `28,139` baseline (`97.36%` 300-sign, `93.37%` 301-class), per-class recall (`his` `0%`), SHA-256 duplicate audit (`48.73%`), and per-domain accuracy. |
| `audit_icmai/task_a_results.json` (`task_a_leakage_controlled.py`) | `5,060-D` cosine-filtered accuracy (`<0.99`: `95.35%`, `<0.95`: `94.39%`, `<0.90`: `93.30%`) and stem-disjoint validation (`97.99%`). |
| `audit_icmai/export_fix/export_fix_results.json`, `model_opset17_fp32.onnx`, `model_opset17_int8.onnx` | Opset-17 `dynamo=False` ONNX fix restoring `100.00%` PyTorch parity (`93.37%` FP32 `1.400 MiB`, `93.00%` INT8 `0.993 MiB`, `1.87 ms` 1-thread CPU latency). |
| `audit_icmai/task_c_results.json` (`task_c_train_timing.py`) | CPU wall-clock training timing (`20.91 min/epoch` = `17.42 h` / 50 epochs) & bounds-checked `_BalancedAugSubset` wrapper. |
| `audit_icmai/proximity_knockout_results.json`, `model_nobias.pth` | Test-time proximity knockout (`attention.sigma = 1e6`: `-0.0037 pp` 300-sign delta, `17 / 28,139` flips). |
| `audit_icmai/reject_threshold_heldout.json` (`reject_threshold_sweep.py`) | Held-out confidence-threshold sweep ($t = 0.5..0.9$: `1.62% -> 58.18%..85.18%` reject recall). |
| `audit_icmai/epenthesis_filters_results.json` (`run_epenthesis_audit.py`) | `2,000` synthetic continuous streams (`Type i` & `Type ii`), `Variants A..E` knockout (`StablePredictor` `0.98` latch diagnosis), and 23-category reject recall. |
| `audit_icmai/domain_decodability_probe.json`, `pooled_128d_features_all93798.npy` | 128-D pre-FC linear logistic probe (`77.79%` 4-domain balanced accuracy). |
| `audit_icmai/dann_finetune/*`, `reject_finetune_check.json`, `dann_finetune_v2/*` | 3-epoch unweighted DANN vs NODANN, stem-disjoint reject recovery (`74.44%–84.66%`), and 8-epoch inverse-frequency weighted DANN mini-batch cancellation proof. |
