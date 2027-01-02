# ISL Sign-to-Text System

[![CI Build](https://github.com/JosephJonathanFernandes/sign_to_text_module/actions/workflows/ci.yml/badge.svg)](https://github.com/JosephJonathanFernandes/sign_to_text_module/actions/workflows/ci.yml)
[![Test Coverage](https://img.shields.io/badge/coverage-84%25-brightgreen.svg)]()
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)]()
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25888902.svg)](https://doi.org/10.5281/zenodo.25888902)

A real-time Indian Sign Language (ISL) recognition system. This module extracts 3D skeletal landmarks from video using Google MediaPipe and classifies continuous gestures using a hybrid BiGRU + Spatial GNN deep learning architecture.

This project is part of a Final Year Project (FYP) focused on low-latency, real-time edge inference for sign language translation.

### Highlights
- **Architecture:** `364.5K`-parameter `SignLanguageGRU` (Conv1D + 21-joint Spatial GNN + 3-layer BiGRU + 4-head proximity-biased attention) on `20 × 506` MediaPipe hand + face-anchor landmarks.
- **CPU Inference:** **`2.37 ms` p50** (`1.66 ms` 1-thread) via FP32 ONNX Runtime (`~6.2×` faster than PyTorch eager mode on Intel Core i5-1235U); `1.47 MB` FP32 / `1.04 MB` INT8.
- **Honest Evaluation:** **`93.30%`–`95.35%`** duplicate-filtered accuracy across 300 signs (explicitly auditing and reporting `48.73%` exact-duplicate leakage in the random clip-level split).
- **Production & CI:** FastAPI REST/WebSocket streaming (`/health`, `/predict`, `/ws/translate`), 7/7 green GitHub Actions jobs (including clean-install `uvicorn` smoke & release-weight parity), and Zenodo DOI [`10.5281/zenodo.25888902`](https://doi.org/10.5281/zenodo.25888902).

## Vāksetu system

This repository is the real-time isolated sign recognition service within the **Vāksetu** Indian Sign Language (ISL) assistive learning platform:

| Component | Repository | Role |
| --- | --- | --- |
| Sign-to-Text Module | [`sign_to_text_module`](https://github.com/JosephJonathanFernandes/sign_to_text_module) | Canonical 301-class MediaPipe + `SignLanguageGRU` ONNX/FastAPI inference service |
| Combined System (Sem 8 Viva, Aug 2026) | [`vaksetu`](https://github.com/JosephJonathanFernandes/vaksetu) | Full combined Vāksetu platform presented at the Semester 8 viva |
| Initial Prototype (Sem 7 Viva, Jan 2026) | [`Vak-Setu`](https://github.com/JosephJonathanFernandes/Vak-Setu) | Semester 7 initial prototyping repository |
| FYP Documentation & Integrated Stack | [`FYP_DOCS`](https://github.com/JosephJonathanFernandes/FYP_DOCS) | Semester 7–8 reports, viva materials, and integrated Next.js / CTC snapshot |

<details>
<summary>Related Prototypes & Inspirations</summary>

| Component | Repository | Role |
| --- | --- | --- |
| CTC GPU Prototype | [`CTC_Approach`](https://github.com/JosephJonathanFernandes/CTC_Approach) | Continuous CTC-based GPU recognition prototype |
| Quiz & Leaderboard Prototype | [`Quiz_module`](https://github.com/JosephJonathanFernandes/Quiz_module) | Initial Redis-backed quiz module and leaderboard prototype |
| Audio-to-Sign Avatar | [`Audio-Speech-To-Sign-Language-Converter`](https://github.com/JosephJonathanFernandes/Audio-Speech-To-Sign-Language-Converter) | Improved fork (with PR to upstream) used for initial-phase avatar rendering |
| Early Sign-to-Text Prototype | [`Sign_language_detector`](https://github.com/JosephJonathanFernandes/Sign_language_detector) | Friend's repository used for initial project-idea prototyping |
| Translation Inspiration | [`translate`](https://github.com/JosephJonathanFernandes/translate/tree/master) | Reference/inspiration repository for translation workflow |

</details>

### Quick Start

```bash
pip install -r requirements_api.txt -r requirements.txt
mkdir -p models
gh release download v2.0.3 --repo JosephJonathanFernandes/sign_to_text_module --pattern "model.onnx" --pattern "model_int8.onnx" --pattern "model_metadata.json" --dir models
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Verify readiness:
```bash
curl http://127.0.0.1:8000/health
```

### Download Pretrained Checkpoints

```bash
mkdir -p models
gh release download v2.0.3 --repo JosephJonathanFernandes/sign_to_text_module --pattern "model.onnx" --pattern "model_int8.onnx" --pattern "model_metadata.json" --dir models
```

| Artifact | Size | SHA-256 |
| --- | ---: | :--- |
| `models/model.onnx` *(default FP32; `onnxruntime>=1.23.2`)* | `1.47 MB` | `198662E9B80D2E7F1F47B7E24828EF742F78A5C09C1D06FB6699740F224D386B` |
| `models/model_int8.onnx` *(optional INT8 size variant; requires `onnxruntime>=1.24.1`)* | `1.04 MB` | `B4CE8A47B27821EC8CE7F2C00ADE143B524AED9A5D22D6344DAF675D56E98041` |
| `models/model_metadata.json` *(301-class label map & config)* | `6 KB` | `5E6E9BE65D8AD87F9C1534AC80542F78330385ECEB4BA0680568D9ACF993129B` |
| `models/model_weights_only.pth` *(inference-only `state_dict`, optional)* | `1.49 MB` | `ABC99F39F46B34D425A194840D879F9C1803CD3BA825A82E5B6138F8C342F8BD` |
| `models/model.pth` *(full checkpoint w/ AdamW state, `v2.0.1` only)* | `4.40 MB` | `E366BDBAB8DA63DFE82A6540EDB3D5C9B8C027F7726C2E5B20A3DDD112B488DA` |

## 🚀 Features

- **300-Sign Vocabulary:** Supports classification across **300 distinct Indian Sign Language gestures** (`93,915` files on disk: `45,673` original recorded clips plus `48,242` offline-augmented copies with `_aug`/`_merge`/`_mrg` suffixes; `93,798` loaded after filtering, `117` skipped).
- **Ultra Low-Latency Inference:** Real-time CPU inference (**`2.37 ms` p50** ONNX FP32 auto / **`1.66 ms` p50** 1-thread; **`2.96 ms` p50** ONNX INT8 vs **`14.61 ms` p50** PyTorch eager mode on Intel Core i5-1235U).
- **Temporal & Spatial Modeling:** Combines Graph Neural Networks (GNN) for spatial hand dynamics and Bidirectional GRUs for temporal sequence modeling.
- **Robust Feature Extraction:** `253`-dimension per-frame spatial/position vector (`126` raw hand landmarks + `126` face-relative spatial features + `1` hand-face proximity) paired with `253` frame-to-frame velocity (`dx/dt`) features, forming the **`506`-dimension** input (`20 × 506` sequence) expected by `SignLanguageGRU` and `/predict`.
- **WebSocket Streaming:** Native continuous sign-to-text API for seamless frontend integration, heavily stress-tested for concurrency and flood-protection.
- **Optimized Data Pipeline:** HDF5-backed dataset storage yielding a 5.4× faster epoch execution and 391× faster initialization compared to legacy `.npy` filesystems.

---

## 🏗 Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed diagrams and pipeline explanations.

The system is composed of four main layers:
1. **Frontend / Camera:** Captures video and optionally extracts MediaPipe landmarks.
2. **API (FastAPI):** WebSocket and REST endpoints handling incoming landmark frames.
3. **Inference Engine:** A stateful pseudo-buffer processing temporal sequences via ONNX-accelerated PyTorch models.
4. **Post-Processing:** Sentence building, confidence smoothing, and natural language correction.

---

## ⏱️ Measured Results (test environment)

*Evaluated on: 12th Gen Intel Core i5-1235U (CPU-only, ONNX Runtime `1.26.0`, PyTorch `2.10.0+cpu`, 2026-12-31) on the released `v2.0.1` model (`model.pth` / `model.onnx`). Because offline augmentation (`_aug`/`_merge`/`_mrg`) ran prior to the 70/30 clip-level split (`seed=42`, **not signer-independent**), `48.73%` of validation clips are exact SHA-256 duplicates of training clips and `52.61%` have `5,060-D` cosine similarity `> 0.99`. Duplicate-filtered accuracy removes near-duplicates but does not remove signer or session overlap. See [docs/QUANTIZATION.md](docs/QUANTIZATION.md) and [audit_icmai/FINDINGS.md](audit_icmai/FINDINGS.md) for full details.*

| Metric | Measurement |
|--------|-------------|
| **Sign Classes:** | `300` lexical signs + `1` `__reject__` (`301` total) |
| **Duplicate-Filtered Accuracy (`max_cos < 0.90`, `n=5,300` signs):** | **`93.30%`** (300-sign, present Macro F1: `94.82%`) · `82.80%` (301-class, `n=5,988`) |
| **Duplicate-Filtered Accuracy (`max_cos < 0.99`, `n=12,375` signs):** | **`95.35%`** (300-sign, present Macro F1: `96.42%`) · `88.61%` (301-class, `n=13,335`) |
| **`__reject__` Class (argmax, non-sign clips):** | **Full held-out:** `1.62%` recall (`19/1,174`), `95.00%` precision (`19/20`) · **Duplicate-filtered:** `1.77%` recall (`< 0.99`, `≥ 94.4%` precision), `1.89%` recall (`< 0.90`, `≥ 92.9%` precision) |
| **Random Clip-Level Split (upper bound, ~50% dupes):** | `97.36%` (300-sign, Macro F1: `97.19%`) · `93.37%` (301-class, `n=28,139`) |
| **Optional ONNX INT8 (on random split):** | `96.96%` (300-sign) · `93.00%` (301-class), `97.91%` top-1 agreement vs FP32 |
| **Inference Latency (p50, `batch=1`, neural only):** | `14.61 ms` (PyTorch eager) → **`2.37 ms`** (ONNX FP32 auto, **~6.2× speedup from ONNX Runtime**) / `1.66 ms` (1-thread); INT8 `2.96 ms` *(not faster than FP32 on this CPU)* |
| **E2E Pipeline Budget (estimated):** | Neural runs every frame on a 20-frame sliding window (`stride=1`): `2.37 ms` (neural) + `16.73 ms` (MediaPipe 1-in-5 face-cached extraction on i5-1235U) ≈ **`19.1 ms/frame` estimated** (~52 FPS); legacy `29.42 ms` WebSocket RTT (i7 11th Gen) not re-measured |
| **Model Footprint:** | `4.40 MB` (PyTorch `.pth` w/ AdamW) · `1.49 MB` (weights-only `.pth`) · `1.47 MB` (ONNX FP32) · `1.04 MB` (ONNX INT8, `29.1%` smaller) |
| **Dataset initialization:** | `71.14 s → 0.18 s` (≈391× improvement via HDF5; legacy i7 11th Gen, not re-measured) |
| **Epoch execution time:** | `98.58 s → 18.28 s` (≈5.4× improvement via HDF5; legacy i7 11th Gen, not re-measured) |

> **Reject-class weakness:** Because `__reject__` argmax recall is only `1.62%`–`1.89%`, the raw classifier rarely predicts `__reject__` on non-sign clips—a weakness for real-time streaming where most frames are non-signs. In `/ws/translate`, `WS_REJECT_CONF_THRESHOLD=0.70` mitigates this at runtime: on the held-out set (`n=28,139`), rejecting predictions with `max_prob < 0.70` raises reject recall to **`71.21%`** (`836/1,174`) at **`46.04%`** reject precision (`836/1,816`), at a cost of **`3.63%`** valid signs wrongly rejected (`980/26,965`). Threshold `0.70` was selected on this same held-out split (`audit_icmai/reject_threshold_heldout.json`), so these numbers are optimistic. Reject behavior on real idle webcam streams has not been measured.

---

## ⚙️ Quick Start

### 1. Developer Setup
Clone the repository and run the setup script to install dependencies, virtual environments, and pre-commit hooks.

**Windows:**
```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
venv\Scripts\activate
```

**Linux / macOS:**
```bash
bash scripts/setup.sh
source venv/bin/activate
```

### 2. Environment Variables
Copy the example environment file:
```bash
cp .env.example .env
```
Ensure `ALLOWED_ORIGINS` is configured correctly for your frontend (default is `http://localhost:3000,http://localhost:5173` for dev).

### 3. Run the API Server
Start the FastAPI server:
```bash
python run_api.py
```
The server will start on `http://localhost:8000`. WebSocket translation is available at `ws://localhost:8000/ws/translate`.

---

## 🧪 Testing

The repository uses `pytest` for all unit and API testing.

```bash
# Run unit tests (no model dependencies)
pytest tests/unit/

# Run API endpoint schemas tests (mocked models)
pytest tests/api/

# Run all tests with coverage
pytest tests/ -v --cov=src --cov=api
```

---

## 🛠 Project Structure

The project has been refactored into a modular, production-grade structure.

- `src/` — Core machine learning logic (config, inference, training, preprocessing)
- `api/` — FastAPI application and WebSocket endpoints
- `tests/` — Test suites (unit, api, integration, e2e)
- `tools/` / `scripts/` — Development and CI utilities
- `assets/` — (Gitignored) Compiled models and HDF5 datasets
- `docs/` — Technical documentation

---

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on code style, pre-commit hooks, and the pull request process.

Please read the [SECURITY.md](SECURITY.md) before reporting any vulnerabilities.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
