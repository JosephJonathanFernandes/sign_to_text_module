# 01 — Research Overview & Complete Repository Audit

**Conference:** ICMAI-MAC 2026  
**Paper / Presentation Title:** *Spatiotemporal Graph Convolutions and Proximity-Biased Recurrent Attention for Edge-Deployed Indian Sign Language Recognition*  
**Audit Role:** Senior Machine Learning Researcher, Research Supervisor & Technical Examiner  
**Repository Root:** `c:/Users/Joseph/Desktop/projects/sign_to_text`

---

## 1. Executive Summary of the Research

This repository implements an end-to-end **landmark-based isolated-to-streaming Indian Sign Language (ISL) recognition system** designed for **CPU-only edge deployment** without a discrete GPU. Instead of feeding raw RGB video frames ($H \times W \times 3$) into heavy 3D Convolutional Neural Networks (I3D, SlowFast) or Video Vision Transformers (VideoSwin, TimeSformer), the pipeline decouples visual perception from sequence classification:

1. **Geometric Perception Frontend:** MediaPipe Tasks (`HandLandmarker` for two 21-point 3D hands + `FaceLandmarker` for 468/478-point 3D face mesh) extracts skeletal landmarks and converts each 20-frame clip into a compact **$20 \times 506$ tensor** ($506\text{-D}$ per frame = $253\text{-D}$ normalized spatial/relational coordinates + $253\text{-D}$ first-order temporal velocity).
2. **Compact Hybrid Neural Classifier (`SignLanguageGRU`):** A **364,540-parameter** (`356,091` active + `8,449` dead no-op) PyTorch architecture fuses:
   - A **1D Depthwise-Separable Residual Convolutional** branch (`506 -> 128` channels) over all features,
   - A parallel **2-layer Static Graph Convolutional Network (`LightweightSpatialGNN`)** (`520` parameters) operating on the 21-joint hand skeleton (`126 -> 16` dims),
   - **Sigmoid Frame Gating** (`144 -> 32 -> 1`) and linear bottleneck projection (`144 -> 64`),
   - A **3-layer Bidirectional GRU** (`64` hidden units per direction $\rightarrow 128\text{-D}$ contextual states),
   - **4-Head `HybridAttention`** (2 standard temporal heads + 2 face-proximity Gaussian log-biased heads) with a **temporal-mean residual skip connection**, and
   - A **2-layer MLP classification head** (`128 -> 96 -> 301`) predicting **300 lexical ISL signs plus 1 `__reject__` non-sign class**.
3. **Edge & Streaming Post-Processing:** Model export to ONNX Runtime (FP32 and dynamic INT8 quantization) paired with FastAPI WebSocket / OpenCV webcam streaming pipelines using sliding windows, confidence thresholding, majority-vote momentum (`PredictionMomentum`), confidence hysteresis (`StablePredictor`), and lexical token commitment (`SentenceBuilder`).

### Core Scientific Verdict from the Forensic Audit

- **What genuinely works well:** The 506-D landmark + velocity representation paired with the 364.5K-parameter Conv1D + GNN + 3-layer BiGRU + multi-head attention backbone is genuinely compact (`1.400 MiB` clean FP32 ONNX; `0.993 MiB` clean INT8 ONNX), achieves **1.87–2.97 ms neural inference latency** on an Intel Core i5-1235U CPU (`16.73 ms` end-to-end MediaPipe latency with 1-in-5 face caching), and retains **93.30% 300-sign accuracy** even after aggressive near-duplicate removal ($\max \cos < 0.90$ across $5,060\text{-D}$ flattened clips).
- **What requires careful scientific qualification or correction during defense:**
  1. **Offline Augmentation Before Splitting:** `assets/dataset.h5` (`89,883` sign samples) was compiled *after* offline geometric/merged augmentations and FPS balancing (`~300` clips/class), causing `48.73%` SHA-256 duplicate overlap across ungrouped stratified splits and inflating legacy full-dataset evaluation scripts (`94.13%` / `98.33%`).
  2. **Zero Signer Metadata:** No signer IDs exist anywhere in filenames, HDF5 attributes, or manifests; therefore, **all evaluations are signer-mixed / within-distribution**, never signer-independent.
  3. **Production Checkpoint Provenance (`models/model.pth`):** Forensic reconciliation proves `models/model.pth` (`epoch=50`, `saved val_acc = 83.1030% = 29,888 / 35,965`) was produced by `src/train_continuous.py` Phase 1—which had an indexing bug (`train_continuous.py:109-111`) that **dropped all 3,915 real NPY `__reject__` clips** and trained `__reject__` exclusively on synthetic 2-sign splice transitions. Consequently, raw `argmax` recall on real held-out `__reject__` clips is **1.62%** (`19 / 1,174`), though confidence thresholding ($t = 0.7 \rightarrow 71.21\%$ recall) or 3-epoch fine-tuning with real NPY negatives ($74.44\%\text{–}84.66\%$ on strictly stem-disjoint negatives) restores rejection.
  4. **Proximity Bias & DANN Empirical Behavior:** Learned proximity bandwidth expanded from $\sigma_{\text{init}} = 0.15$ to $\sigma = 9.1635$; a test-time knockout ($\sigma \to 10^6$) changes 300-sign accuracy by only **$-0.0037\text{ pp}$** (`17 / 28,139` flips), proving the trained checkpoint does not functionally depend on the proximity prior at inference. Furthermore, `models/model.pth` has **no DANN head** (`num_domains=0`), and controlled 3-epoch and 8-epoch DANN fine-tunes reveal severe 4-domain imbalance (`97.33%` webcam) causing discriminator collapse (`25.0%` balanced accuracy) and minority-domain degradation under inverse-frequency weighting at `batch_size=8`.
  5. **Shipped ONNX Bug (Resolved in Audit):** The shipped `models/model.onnx` was exported with PyTorch `opset 18, dynamo=True` and static `batch=1`, introducing a **$-5.60\text{ pp}$ accuracy drop** (`93.37% -> 87.77%`) and an unaccounted `.onnx.data` sidecar (`1.772 MiB` total). Re-exporting via legacy TorchScript exporter (`opset 17, dynamo=False`) restores **100.00% top-1 parity** (`93.37%` FP32, `93.00%` INT8).

---

## 2. Actual End-to-End Execution Pipeline Trace

Do **not** rely on `Paper/` diagrams or `README.md` summaries; below is the exact code-verified execution flow across offline preparation, training, export, and live inference.

```
[Raw Videos & Live Webcam Captures]
  ├── INCLUDE corpus (.MOV / MVI_*.MP4) + custom webcam recordings + CVAE synthetic sequences
  │
  ▼  1. Raw Landmark Extraction & 506-D Preprocessing
  │     • Video clips  -> src/preprocessing/preprocess.py (extract_landmarks_from_video, L678-840;
  │                       normalize_landmarks_sequence, L843-957; 20 uniform frames via np.linspace)
  │     • Webcam signs -> src/data_collection/collect_data.py
  │     • Hard rejects -> src/data_collection/collect_negatives.py -> data/processed_negatives/<23_cats>/*.npy (3,915 clips)
  │     • Live runtime -> src/shared/feature_extractor.py:extract_features() (L19-134)
  │
  ▼  2. Offline Augmentation (BEFORE Train/Val Split!) & Class Balancing
  │     • Geometric / temporal / hand-crop merges: src/preprocessing/merge_augmentations.py (_aug, _merge, _mrg)
  │     • Farthest-Point Sampling (~300/sign):    src/preprocessing/balance_dataset.py -> data/processed_balanced/<300_signs>/*.npy (89,883 clips)
  │     • Optional synthetic CVAE generation:      experimental/generate_cvae_samples.py (377 cvae_* clips compiled into HDF5)
  │
  ▼  3. HDF5 Compilation
  │     • src/tools/compile_hdf5.py -> assets/dataset.h5
  │       Datasets: features (89883, 20, 506) float32, labels (89883,) int64 [0..299], domains (89883,) S20 {cvae,webcam,unknown,MVI}
  │       NOTE: __reject__ (index 300) is NOT stored inside dataset.h5; ISLDataset appends 3,915 NPY clips dynamically -> 93,798 total.
  │
  ▼  4. Training Pipelines (TWO Distinct Entrypoints!)
  │     ├── Path A (Standard): src/training/train.py -> train() (70/30 split, seed=42) or train_kfold() (5-fold)
  │     │     * WARNING: _BalancedAugSubset (L480) & _PlainSubset (L511) index full_ds.h5["features"] directly -> IndexError on NPY idx >= 89,883!
  │     └── Path B (Actual producer of models/model.pth): src/train_continuous.py -> Phase 1 (50 epochs)
  │           * Bug (L109-111): read full_ds.h5["labels"] (89,883), dropping all 3,915 real NPY negatives,
  │             and added 30,000 synthetic 2-sign splice transitions (21,000 train + 9,000 val) -> val set = 26,965 + 9,000 = 35,965.
  │           * Saved models/model.pth at Epoch 50 (val_acc = 83.1030%, num_domains = 0, params = 364,540).
  │
  ▼  5. Export & Quantization
  │     • src/training/train.py:export_to_onnx() (L984-1029) -> models/model.onnx + models/model.onnx.data (opset 18 dynamo bug!)
  │     • src/inference/quantize_onnx.py -> models/model_int8.onnx (quantize_dynamic, weight_type=QuantType.QInt8)
  │     • Clean fix verified in audit_icmai/export_fix/reexport_and_quantize.py (opset 17, dynamo=False).
  │
  ▼  6. Live Streaming Inference (TWO Divergent Runtime Stacks!)
        ├── Stack 1: FastAPI Server (api/app.py + api/session.py)
        │     • Loads EnsembleModel([models/model_int8.onnx] or [models/model.onnx])
        │     • Client sends 506-D frames over WS /ws/translate -> deque(maxlen=20), stride=1
        │     • Pipeline: ONNX Ensemble -> TENT (disabled) -> Adapter (auto-loads stale weights if present!) ->
        │                 ConfidenceSmoother (EMA alpha=0.5) -> PredictionMomentum (2-of-3, min_conf=0.60) ->
        │                 StablePredictor (patience=1, delta=0.10) -> SentenceBuilder (8 frames) -> NLPPostProcessor (disabled by default)
        │     • Note: check_ood imported in api/app.py:41 but NEVER called; POST /predict (L407) crashes calling self.ensemble(...) directly.
        └── Stack 2: Desktop OpenCV App (src/core/webcam.py + src/core/inference_engine.py)
              • MediaPipe HandLandmarker + FaceLandmarker (face cached every 5 frames, webcam.py:86-87)
              • Searches wrong ONNX dirs (models/ensemble, src/core) -> silently falls back to PyTorch models/model.pth!
              • Uses deque(maxlen=60) subsampled to 20 frames (webcam.py:473,1179) -> ~3x frame-step velocity mismatch vs training!
```

---

## 3. Feature & Component Status Classification

Every component mentioned across code, configuration, documentation, or the ICMAI-MAC abstract is classified below strictly by repository evidence:

| Category | Component / Feature | Exact Code Location | Verified Reality |
| :--- | :--- | :--- | :--- |
| **Implemented & Active** | 506-D hand + face-relative + proximity + velocity features | `src/shared/feature_extractor.py:19-134`, `src/preprocessing/preprocess.py:843-957` | Active in dataset (`assets/dataset.h5`) and `models/model.pth` (`input_size=506`). Zero body/shoulder landmarks. |
| **Implemented & Active** | Conv1D pointwise + residual depthwise-separable temporal frontend (`82,048` params) | `src/training/model.py:489-531, 724-755` | Active (`USE_CONV_FRONTEND=True`, `GroupNorm(8, 128)`). |
| **Implemented & Active** | 2-layer `LightweightSpatialGNN` on 21-joint hand graph (`520` params) | `src/training/spatial_gnn.py:44-359`, `model.py:546-555, 757-765` | Active (`USE_GNN=True`). Static 24-edge + 21-self-loop graph, shared across both hands, max-pooled to `16-D`/frame. |
| **Implemented & Active** | Sigmoid frame gating (`frame_weight_scorer`, `4,673` params) + `input_proj` (`9,408` params) | `src/training/model.py:561-580, 767-782` | Active (`USE_FRAME_WEIGHTING=True`). |
| **Implemented & Active** | 3-layer BiGRU (`198,912` params) + `LayerNorm(128)` (`256` params) | `src/training/model.py:586-595, 785-787` | Active (`hidden_size=64` per direction $\rightarrow 128\text{-D}$). |
| **Implemented & Active** | 4-Head `HybridAttention` (`18,693` params) + temporal-mean residual skip | `src/training/model.py:196-300, 792-808` | Active (`2` standard + `2` proximity heads + `context + gru_out.mean(dim=1)`). Learned $\sigma = 9.1635$ makes proximity bias nearly flat at test time. |
| **Implemented & Active** | 301-class MLP head (`41,581` params), Label Smoothing (`0.05`), Mixup (`Beta(0.3,0.3)`) | `src/training/model.py:636-641`, `src/training/train.py:570-608, 709` | Active in training (`SignLanguageGRU.fc` `128->96->301`). |
| **Dead / No-Op in Code** | `SpatialAttention` over 3 feature groups (`8,449` params) | `src/training/model.py:361-405, 624, 812` | **100% No-Op:** computes `spatial_weights` then executes `return context, spatial_weights` unchanged (`L405`). Zero gradient; `temperature = 1.0000` in `model.pth`. |
| **Dead / No-Op in Code** | `use_residual_gru_skip` (`input_proj` $\to$ post-GRU skip) | `src/training/model.py:631, 818-828` | **100% Dead Branch:** checks `input_proj_output.shape[-1] == context.shape[-1]` (`64 == 128`), which is always `False`. |
| **Dead / No-Op in Code** | `GraphConvLayer` residual connections | `src/training/spatial_gnn.py:157, 239` | **Inactive:** `gnn_use_residual=True`, but layer dims are `3->16` and `16->8`, so `in_dim == out_dim` is `False` on both layers. |
| **Dead / No-Op in Code** | `BoundaryNoiseInjector` in `train_continuous.py` | `src/augmentations1/boundary_noise.py:41` | **Silent No-Op on HDF5:** checks `if not fpath or "__reject__" in str(fpath): return seq`; HDF5 samples have `fpath=None`, skipping 100% of data. |
| **Dead / No-Op in Code** | Webcam continual-learning adapter forward pass | `src/core/webcam.py:619-648, 1274` | **Identity No-Op:** `webcam.py` trains `adapter_trainer.model` on background thread, never copies weights into `self.adapter_model` (which stays zero-initialized residual identity). |
| **Implemented, Inactive in `model.pth`** | Domain-Adversarial Neural Network (`GradientReversalLayer` + `domain_classifier`, `8,516` params) | `src/training/model.py:82-104, 644-652, 835-841` | Code exists; `use_dann=False` in `config.py:725`, omitted in `train_continuous.py:130`. `models/model.pth` has **no** `domain_classifier.*` weights. Tested in `audit_icmai/dann_finetune*`. |
| **Implemented, Buggy / Broken** | Shipped `models/model.onnx` & `models/model_int8.onnx` | `src/training/train.py:984-1029`, `src/inference/quantize_onnx.py` | Opset-18 dynamo export caused `-5.60 pp` accuracy drop (`87.77%`) & static `batch=1`; `onnx_ensemble.py:70` applies binary `logit()` to softmax probs; `onnx_ensemble.py:104` loads FP32 ahead of INT8. |
| **Implemented, Buggy / Broken** | `StablePredictor` confidence latch & `NLPPostProcessor` grammar | `src/inference/temporal_postprocessor.py:254-278`, `nlp_postprocessor.py:58` | `StablePredictor` latches at `0.98` without decay (collapsing continuous 2-sign accuracy from `42.1% -> 0.7%`); `NLPPostProcessor` puts `'i'` in `SINGULAR_PRONOUNS` (`"i go" -> "I goes"`). |
| **Dormant / Experimental** | 5-Fold ONNX Ensemble (`train_kfold`) | `src/training/train.py:833-982`, `models/ensemble/kfold_manifest.json` | Only a stale manifest from an older 78-class run (`val_acc` `75.1%–77.4%`) exists; zero fold `.pth` or `.onnx` files exist. |
| **Dormant / Experimental** | CVAE minority-class generator, TENT test-time adaptation, 3-gate Entropy/Margin OOD | `experimental/cvae_landmarks.py`, `src/inference/tent.py`, `src/inference/ensemble.py:248-288` | CVAE contributed `377` `cvae_*` clips to `dataset.h5`; TENT (`tent.py`) added post-baseline (`enable_tent` inactive); `check_ood` (`conf<0.40`, `margin<0.05`, `entropy>0.70*ln(301)`) wired in `webcam.py:1282`, imported in `api/app.py:41` but **never called** on WebSocket (Energy/Mahalanobis in `Paper/` drafts **NOT FOUND** in code). |
| **Proposed / Unimplemented** | Signer-independent LOSO split, MediaPipe Holistic shoulder/body pose landmarks, real continuous multi-sign sentence corpus | Mentioned across `Paper/*.md` / `docs/` | **NOT FOUND** in codebase or dataset. No signer IDs exist; no pose landmarks exist; no real continuous ISL video benchmark exists in `data/` or `assets/`. |

---

## 4. Master Discrepancy Table: Presentation / Paper / Docs vs. Repository Reality

> **Note on Slide Files:** A full filesystem scan confirmed **zero** `.pptx`, `.pdf`, `.tex`, or `.ipynb` files exist inside the repository. Claims below are audited against the **15 ICMAI-MAC 2026 Abstract ID 116 claims** (recorded in `audit_icmai/FINDINGS.md` and `audit_icmai/abstract_15_verification.json`), the manuscript drafts in `Paper/*.md`, `README.md`, and `docs/*.md`.

| # | Document / Abstract / Paper Claim | Citation of Claim | Verified Repository & Empirical Reality | Action Required for ICMAI-MAC Defense |
| :- | :--- | :--- | :--- | :--- |
| **1** | "301-class dataset (300 lexical signs + 1 dynamic reject class)" | Abstract Claim 1; `config.py:143` | **TRUE structurally, CAVEAT in training:** `models/model_metadata.json` (`assets/dataset.h5` `class_names`) has 301 classes (`300` signs in `dataset.h5` = `89,883` + `3,915` NPY negatives = `93,798`). However, `train_continuous.py:109-111` dropped all `3,915` real NPY negatives when training `models/model.pth`! | State `93,798` total dataset size (`89,883` HDF5 signs + `3,915` NPY rejects) and disclose synthetic-transition reject training of `model.pth`. |
| **2** | "506-D geometric-kinematic representation normalized by shoulder/facial anchors" | `Paper/System_Architecture_Overview.md`, `docs/COMPLETE_PROJECT_REPORT.md` | **PARTIALLY FALSE:** It is `506-D` (`253` pos + `253` vel), normalized by **wrist + max hand span** (`0:126`) and **nose tip + 3D inter-ocular outer-eye distance** (`126:252`). **Zero shoulder or body pose landmarks exist** (`feature_extractor.py:19-134`). Also `Paper/Complete_System_Pipeline_Architecture.md` inconsistently wrote `475-D` in one prose line. | Never say "shoulder width" or "MediaPipe Holistic body pose". Say **wrist-centered unit-span hand coordinates + nose-centered inter-ocular-scaled face-relative coordinates**. |
| **3** | "`api/README.md` 2D eye distance vs Python 3D eye distance" | `api/README.md:167` vs `feature_extractor.py:72` | **CODE/DOC MISMATCH:** `api/README.md:167` tells browser JS clients to compute `hypot(rx - lx, ry - ly)` (2D), whereas Python training preprocessing uses `np.linalg.norm(right_eye - left_eye)` in 3D `(x,y,z)`. | Mention if asked about client-server parity: Python training uses 3D Euclidean eye distance. |
| **4** | "2-layer Spatial GNN + 3-layer BiGRU + Proximity-Biased Attention (`364,540` params)" | Abstract Claims 3–6 | **TRUE structurally (`364,540` exact params), CRITICAL CAVEAT:** `8,449` params belong to a dead no-op `SpatialAttention` (`model.py:405`), and test-time knockout of proximity bias ($\sigma: 9.1635 \to 10^6$) alters 300-sign accuracy by only `-0.0037 pp` (`17/28,139` flips). | Present proximity bias as an **architectural inductive prior whose learned $\sigma = 9.16$ became broad**, and report the honest test-time knockout result (`-0.0037 pp`). |
| **5** | "Domain-Adversarial Neural Network (DANN) strips signer/environment specifics" | Abstract Claim 7; `Paper/Training_Pipeline_and_Optimization.md` | **NOT ACTIVE IN PRODUCTION CHECKPOINT:** `config.py:725` has `use_dann=False`; `models/model.pth` has `num_domains=0` (no `domain_classifier` weights). A linear probe decodes the 4 domains from `model.pth` 128-D features at **`77.79%` balanced accuracy** (chance `25%`). Controlled 3-ep & 8-ep DANN fine-tunes showed `97.33%` webcam imbalance collapses the discriminator (`25.0%` bal acc). | Frame DANN as an **implemented optional training module** that was disabled in the main checkpoint; share the `77.79%` domain-decodability probe and imbalance diagnosis if asked. |
| **6** | "Cosine Annealing Warm Restarts LR schedule" | `Paper/Training_Pipeline_and_Optimization.md`; `config.py:678` | **FALSE FOR SINGLE-MODEL TRAINING:** `train.py:727-730` and `train_continuous.py:165` hardcode `ReduceLROnPlateau(mode='max', factor=0.5, patience=5)`. `CosineAnnealingWarmRestarts` is only used inside `train_kfold()` (`train.py:920`). | Say single-model training used **AdamW + `ReduceLROnPlateau` (`factor=0.5, patience=5`)** (`CosineAnnealingWarmRestarts` is only in K-fold). |
| **7** | "95.81% Macro F1 / 94.13% Overall Accuracy / 98.33% Sign Accuracy" | Abstract Claim 8; `results_v2/FINAL_REPORT.md`; `README.md` | **CONTAMINATED FULL-DATASET EVAL:** `94.13%` acc / `95.81%` Macro F1 (`evaluate_robustness.py`) evaluated `model.pth` across `92,519` clips (~70% training data!). `98.33%` (`generate_report_metrics.py`) further filtered out low-confidence predictions (`87,684` kept). On the **clean `28,139` held-out split**, `model.pth` gets **`93.37%` 301-acc (`95.06%` Macro F1)** and **`97.36%` 300-sign acc (`97.19%` Macro F1)** (`93.30%` at $\max\cos < 0.90$). | Report **held-out numbers** (`97.36%` 300-sign acc; `93.37%` 301-class acc; `93.30%` leakage-controlled $\cos < 0.90$) and explicitly explain why legacy full-corpus scripts were higher. |
| **8** | "76.4% disk reduction (`4.20 MB -> 0.99 MB`) via Dynamic INT8 Quantization" | Abstract Claim 9; `benchmarks/benchmark_results.json` | **MISLEADING BASELINE & BROKEN SHIPPED ONNX:** `4.201 MiB` (`models/model.pth`) includes **2× AdamW optimizer state tensors** (`exp_avg`, `exp_avg_sq`)! Pure FP32 weights are `1.400 MiB`. Shipped `model.onnx` also had a hidden `1.391 MiB` `.onnx.data` sidecar (`1.772 MiB` total) and a `-5.60 pp` opset-18 bug (`87.77%`). Clean opset-17 FP32 (`1.400 MiB`, `93.37%`) $\to$ clean INT8 (`0.993 MiB`, `93.00%`) is a **29.07% weight-only reduction** (or **76.36% total artifact reduction** vs training checkpoint). | Clarify both ratios: **76.4% deployment artifact reduction** vs the full `.pth` checkpoint (which stores AdamW states), and **29.1% pure model-weight reduction** (`1.40 MiB -> 0.99 MiB`) because only `nn.Linear`/`nn.GRU` quantize dynamically. |
| **9** | "2.27 ms mean inference latency (`0.54 ms` min) on CPU" | Abstract Claim 10; `benchmarks/benchmark_results.json` | **PARTIALLY MISATTRIBUTED:** In `benchmark_inference.py`, `onnx_int8` (`2.27 ms`) ran single-sample `batch=1` with default multi-threading on the buggy opset-18 INT8 graph (`87.64%` acc), while `onnx_fp32` (`3.55 ms`) was timed through `EnsembleModel` wrapper overhead. Direct fair `ort.InferenceSession` timing on the **fixed opset-17** models gives **`2.47 ms` FP32 / `2.97 ms` INT8** (auto-threads) and **`1.87 ms` FP32 / `2.45 ms` INT8** (1-thread). | Quote **~1.9–3.0 ms** CPU neural inference latency (well under the 33.3 ms 30-FPS budget) and note end-to-end MediaPipe extraction adds **16.7 ms** with 1-in-5 face caching (`65.8 ms` uncached). |
| **10** | "3-of-5 majority voting + hysteresis mitigates epenthesis" | Abstract Claim 12; `temporal_postprocessor.py:293` vs `config.py:789` | **CONFIG OVERRIDE & HYSTERESIS BUG:** Active config (`config.py:789-796`) overrides `PredictionMomentum` default (`3-of-5`) to **`2-of-3` (`window_size=3, commit_threshold=2, min_confidence=0.60`)**. On 2,000 synthetic streams, `t=0.5 + PredictionMomentum` improves exact `[A,B]` accuracy from `0.40% -> 42.10%` (`51.00%` at `t=0.7`), **but** adding `StablePredictor` collapses accuracy to `0.70%` due to a non-decaying `0.98` confidence latch! | Specify active **`2-of-3` momentum + confidence rejection** as the effective anti-epenthesis filter, and acknowledge `StablePredictor`'s non-decaying latch limitation discovered during stream testing. |
| **11** | "Continual user adaptation improves personalized accuracy" | `README.md`; `docs/CONTINUAL_LEARNING_GUIDE.md` | **EMPIRICALLY CONTRADICTED:** `results/continual_learning/learning_report.md` records post-update accuracy **dropping from `65.0% -> 55.0%`** (`-10 pp`) after 20 updates, `webcam.py` never syncs adapter weights to inference, and `api/app.py:208` auto-loads leftover `models/adapter_weights/*.pt` at startup! | Do **not** claim online continual learning improves accuracy; present the bottleneck adapter as an experimental prototype only. |

---

## 5. Guide to the `CONFERENCE_PREPARATION/` Deliverables

1. **[01_RESEARCH_OVERVIEW.md](file:///c:/Users/Joseph/Desktop/projects/sign_to_text/CONFERENCE_PREPARATION/01_RESEARCH_OVERVIEW.md)** *(this document)* — Executive summary, actual execution pipeline, component status matrix, and master claim-vs-code discrepancy audit.
2. **[02_ARCHITECTURE_AND_MATHEMATICS.md](file:///c:/Users/Joseph/Desktop/projects/sign_to_text/CONFERENCE_PREPARATION/02_ARCHITECTURE_AND_MATHEMATICS.md)** — Deep 7-part architectural and mathematical breakdown of all 10 model and post-processing components, including dead/no-op disclosures.
3. **[03_TRAINING_AND_IMPLEMENTATION.md](file:///c:/Users/Joseph/Desktop/projects/sign_to_text/CONFERENCE_PREPARATION/03_TRAINING_AND_IMPLEMENTATION.md)** — Hyperparameters, loss derivations, optimizer & schedulers, class weighting, Mixup, DANN & GRL autograd mechanics, ONNX/INT8 quantization math, and code bugs.
4. **[04_EXPERIMENTS_AND_RESULTS.md](file:///c:/Users/Joseph/Desktop/projects/sign_to_text/CONFERENCE_PREPARATION/04_EXPERIMENTS_AND_RESULTS.md)** — Full scientific reconstruction (Hypothesis, Methodology, Results, Interpretation, Limitations, Verdict) of all 10 experimental investigations across legacy and clean held-out benchmarks.
5. **[05_LIMITATIONS_AND_DEFENCE.md](file:///c:/Users/Joseph/Desktop/projects/sign_to_text/CONFERENCE_PREPARATION/05_LIMITATIONS_AND_DEFENCE.md)** — Critical reviewer audit: novelty vs. established methods, defensible vs. indefensible claims, data leakage & signer-independence defense scripts, and journal-upgrade roadmap.
6. **[06_100_CONFERENCE_QUESTIONS.md](file:///c:/Users/Joseph/Desktop/projects/sign_to_text/CONFERENCE_PREPARATION/06_100_CONFERENCE_QUESTIONS.md)** — 100 grounded examiner Q&As (30 Basic, 35 Intermediate, 25 Advanced, 10 Critical Reviewer) with exact `file:line` references, equations, and verified numbers.
7. **[07_FORMULA_AND_DIMENSION_CHEATSHEET.md](file:///c:/Users/Joseph/Desktop/projects/sign_to_text/CONFERENCE_PREPARATION/07_FORMULA_AND_DIMENSION_CHEATSHEET.md)** — Rapid pre-talk revision sheet: layer-by-layer tensor dimensions, exact `364,540`-parameter accounting, core formulas, and safe numbers to quote on stage.
8. **[08_CODEBASE_FILE_MAP.md](file:///c:/Users/Joseph/Desktop/projects/sign_to_text/CONFERENCE_PREPARATION/08_CODEBASE_FILE_MAP.md)** — Exhaustive directory-by-directory map of the repository, key functions/classes, runtime call graphs, and audit status of every file.
