# ICMAI-MAC 2026 (Abstract ID 116) — Forensic Repository & Evidence Audit

**Generated / Updated:** 2026-11-28  
**Repository Branch / Commit Audited:** `icmai-tent-eval` (`5c3efb389`; canonical checkpoint `models/model.pth` identical to tag `as-presented-empower`)  
**Rule Compliance:** Zero existing repository files were modified. All new audit scripts, raw JSON/CSV outputs, and figures are isolated in `audit_icmai/`. Every figure is labeled **`MEASURED`** (executed in this audit) or **`STATED`** (quoted from a doc/comment/config).

---

## 1. Master Verification Summary Table (ICMAI-MAC Abstract ID 116 `[Abs-1..15]` + System Claims)

| ID / Claim | Old / Abstract Value (`STATED`) | Verified Repo Value (`MEASURED` / Inspected) | Status | Evidence (`file:line` or Command) |
| :--- | :--- | :--- | :--- | :--- |
| **`[Abs-1]` 506-D Space & Finite Differences ($f_t - f_{t-1}$)** | `506`-D spatiotemporal space; first-order finite differences ($f_t - f_{t-1}$) | **`506`-D (`VERIFIED`)**: `253` pos (`126` wrist-norm hands + `126` face-rel using FaceMesh `1,33,263` + `1` proximity) + `253` velocity ($v_t = f_t - f_{t-1}$ for $t \ge 1, v_0 = 0$). **Hands + 3 face points ONLY; NO pose/shoulders.** | **VERIFIED** | `src/preprocessing/preprocess.py:920-934`; `src/shared/feature_extractor.py:12-18,132-134`; `src/core/config.py:73-151` |
| **`[Abs-2]` Spatial GNN ($H' = \sigma(AHW)$)** | $H' = \sigma(AHW)$, $A$ = skeletal adjacency | **2-layer GCN (`3->16->8`, weight-tied across 2 hands)**: 21-node graph (`20` bones + `4` MCP palm edges + `21` self-loops), $\hat{A} = D^{-1/2}(A+I)D^{-1/2}$; uses **LayerNorm + bias + ReLU + Dropout(0.1)**, node max-pool `(8/hand)`, 2-hand concat `(16)`, and `Linear(16->16)+ReLU` | **PARTIAL** (code adds $\hat{A}$, LayerNorm, max-pool & proj) | `src/training/spatial_gnn.py:44-111,164-190,237-258,321-358`; `src/core/config.py:644-690` |
| **`[Abs-3]` Proximity-Aware Attention ($\text{log\_bias}_t = -\frac{d_t^2}{2\sigma^2}$)** | $\text{log\_bias}_t = -\frac{d_t^2}{2\sigma^2}$ over temporal weights | **Formula exact** (`-(d_t**2)/(2*clamp(sigma,1e-4)**2)`), applied on **LayerNorm-ed BiGRU outputs `(B,20,128)`** inside 4-head `HybridAttention` (**2 of 4 heads** biased). $d_t = \min(\|R_{t,\text{L}}\|_2, \|R_{t,\text{R}}\|_2)$; $\sigma$ is **learned** (`init=0.15`, **learned in `model.pth` = `9.1635` `MEASURED`**) | **VERIFIED** (2 of 4 heads; learned $\sigma=9.1635$) | `src/training/model.py:75-79,212-300,655-665,785-795`; `src/shared/feature_extractor.py:123-130`; `audit_icmai/abstract_15_verification.json:2-12` |
| **`[Abs-4]` Fusion into `144`-D Manifold** | Topological + temporal streams fused into `144`-D manifold | **`(B, 20, 144)` (`VERIFIED` & `MEASURED`)**: Conv1D `(B,20,128)` $\oplus$ Spatial GNN `(B,20,16)` = `(B,20,144)`, then gated by `(B,20,1)` frame weights and projected `144 -> 64` into BiGRU | **VERIFIED** | `src/training/model.py:550,760-776`; `python audit_icmai/verify_abstract_15.py` |
| **`[Abs-5]` Shoulder-Normalized Features** | "shoulder-normalized features" | **NEVER IMPLEMENTED** (`0` commits in `git log -S "shoulder"`). Explicitly excluded (`DOCS/DISSERTATION_HELP_ARCHIVE.md:1522`); pipeline uses **wrist-centered palm-scale** + **nose/inter-ocular** normalization | **CONTRADICTED** | `src/shared/feature_extractor.py:19-88`; `DOCS/DISSERTATION_HELP_ARCHIVE.md:1522`; `git log --all -S "shoulder" -- src api` |
| **`[Abs-6]` Overlapping Sliding Window** | Overlapping sliding window | **Window = `20` frames, Stride = `1` frame** (`19`-frame / `95%` overlap) via `deque(maxlen=20)` in live streaming (`api/app.py:580-582`, `webcam.py`). *(Offline training clips sub-sample 90 frames $\rightarrow$ 20 via `np.linspace`, no sliding window)* | **PARTIAL** (live inference only; stride=1, size=20) | `src/core/config.py:161`; `api/app.py:580-582,700-704`; `src/preprocessing/preprocess.py:854` |
| **`[Abs-7]` Cosine Annealing LR Schedule** | Cosine Annealing learning rate scheduling (`50` epochs) | `config.py:280,358,364` sets `epochs=50, lr_scheduler="cosine", lr_min=1e-5`, **but single-model `train()` (`train.py:727-730`) hardcodes `ReduceLROnPlateau(factor=0.5, patience=5)`**! Only K-fold `_train_fold` (`train.py:920`) uses `CosineAnnealingWarmRestarts(T_0=20, T_mult=2, eta_min=1e-5)` | **CONTRADICTED** in single-model trainer (`PARTIAL` in K-fold) | `src/core/config.py:280,358,364`; `src/training/train.py:727-730,920` |
| **`[Abs-8]` DANN Minimax Objective ($-\lambda$ GRL)** | Signer invariance via DANN scaled by $-\lambda$ through GRL | `GradientReversalLayer` (`backward: -lambda * grad`), $\lambda_p = \frac{2}{1+e^{-10p}}-1$, domains = **4 source tags (`cvae, webcam, unknown, MVI` — NOT signers)**. **Shipped `models/model.pth` has `num_domains=0` (`domain_classifier` absent!)** | **PARTIAL / CONTRADICTED** in shipped checkpoint | `src/training/model.py:13-22,644-652`; `src/training/train.py:553-554,661,690`; `src/train_continuous.py:169`; `audit_icmai/task1_results.json:22-23` |
| **`[Abs-9]` Test-Time Adaptation via Entropy Minimization** | TTA via entropy minimization suppresses transition jitter | **ABSENT (`NOT FOUND`) in baseline (`as-presented-empower`)** that produced `94.13%` (only 5-pass noise TTA `use_tta=False` + passive entropy check `check_ood` existed). `src/inference/tent.py` was written **post-audit** (`467b29f82`, `5c3efb389`) | **CONTRADICTED** for baseline results | `src/inference/ensemble.py:51-62,248-288`; `git log -- src/inference/tent.py` |
| **`[Abs-10]` Temporal Hysteresis vs. Momentum / 3-of-5 Vote** | Temporal hysteresis state filtering | **Distinct mechanisms in code**: (1) `StablePredictor` hysteresis (`patience=1..3, delta=0.10`, `temporal_postprocessor.py:165-293` + `webcam.py:1381-1385`); (2) `PredictionMomentum` majority vote (`inference_engine.py:10` defaults `3-of-5`, **active config `config.py:789-796` is `2-of-3`, `min_avg_conf=0.60`**); (3) `SentenceBuilder` (`stability_frames=8`) | **PARTIAL** (distinct modules; active vote is **2-of-3**) | `src/inference/temporal_postprocessor.py:165-293`; `src/core/inference_engine.py:3-34`; `src/core/config.py:395,758-796`; `src/inference/sentence_builder.py:53-160` |
| **`[Abs-11]` `93,798` FPS-Balanced Sequences (vs `118,114` & `28,139`)** | `93,798` Farthest Point Sampling-balanced sequences | **`93,798` (`VERIFIED`)** = `89,883` `dataset.h5` (`299×300 + clean:183`) + `3,915` `processed_negatives` (`65,659` train + `28,139` val). `118,114` is `dataset_consolidated.h5` (`+16,134` `processed_del` + `6,690` `pseudo_data` + `1,492` `neg_del`). **FPS is real** in `cleanup_dataset_npy.py:131-153` (`_fps_select` on `_aug_`/`_merge_`) | **PARTIAL** (`93,798` includes `3,915` un-FPS'd rejects; `65,659` trained) | `src/preprocessing/cleanup_dataset_npy.py:131-153`; `assets/validation_report.json:3,69`; `logs/consolidation_build_v2.log:8-15` |
| **`[Abs-12]` "Statistical Sequence Alignment"** | Statistical sequence alignment | **NOT FOUND** — zero CTC, HMM, or DTW alignment exists in the model or any separate module (`DOCS/DISSERTATION_HELP_ARCHIVE.md:838,1965` flags CTC/DTW as future work). Only `np.linspace` 20-frame sub-sampling exists | **CONTRADICTED / NOT FOUND** | `src/preprocessing/preprocess.py:854`; `DOCS/DISSERTATION_HELP_ARCHIVE.md:838,1965` |
| **`[Abs-13]` "Compressing Storage by 75%" (ONNX INT8)** | ONNX INT8 dynamic quantization compressing storage by `75%` | **`MEASURED` disk**: ONNX FP32 (`model.onnx` `0.414 MB` + `model.onnx.data` `1.358 MB`) = **`1.772 MB`**; ONNX INT8 = **`1.287 MB`** (**`27.36%` reduction**, ratio `0.7264`). Vs `model.pth` (`4.199 MB`, bloated by `2.773 MB` AdamW state): **`69.35%`**.Vs weights-only `.pth` (`1.415 MB`): **`9.05%`**. Theoretical `32->8` bit params: `75%` | **CONTRADICTED** on ONNX disk (`27.36%`) | `python audit_icmai/task3_benchmarks.py`; `audit_icmai/task3_results.json:18-39` |
| **`[Abs-14]` `95.81%` Macro F1-Score** | `95.81%` Macro F1 | **`MEASURED` on original `92,519` set (70% train leak):** **`95.81%`** (301 classes) / `98.06%` (300 signs). **`MEASURED` on held-out `28,139` val split:** **`95.06%`** (301 classes) / **`97.19%`** (300 signs); on `27,754` val subset: **`95.36%`** | **CONTRADICTED** (in-sample leak; held-out is **`95.06%`**) | `python audit_icmai/verify_abstract_15.py`; `audit_icmai/abstract_15_verification.json:211-260` |
| **`[Abs-15]` Script Origin of `94.13%` & `6.22 ms`** | `94.13%` test accuracy & `6.22 ms` CPU latency | **`94.13%`**: **YES (`VERIFIED` script)** — `python src/tools/evaluate_robustness.py` (`benchmarks/robustness_report.txt:212`, `MEASURED` `94.13%` on `92,519` contaminated samples). **`6.22 ms`**: benchmarked via `python src/tools/benchmark_inference.py` (`STATED` in `Paper/benchmark_results.md:30` for INT8; `MEASURED` today on same i5-1235U: INT8 **`4.11 ms` mean / `6.17 ms` p95**, FP32 **`3.34 ms` mean / `2.09 ms` 1-thread**) | **PARTIAL** (`94.13%` exact but leaky; `6.22 ms` ~INT8 p95) | `src/tools/evaluate_robustness.py`; `benchmarks/robustness_report.txt:212`; `src/tools/benchmark_inference.py`; `audit_icmai/task3_results.json:63-102` |
| **EMPOWER `98.33%` "Unseen / Reject Precision"** | `98.33%` (`README.md:42`, `Paper/benchmark_results.md:98`) | `generate_report_metrics.py` webcam accuracy (`70.00%` train overlap); true held-out 300-sign acc = **`97.36%`** (`97.96%` webcam); true held-out `__reject__` recall = **`1.62%`** (`19/1,174`), precision = **`95.00%`** | **CONTRADICTED** | `src/tools/generate_report_metrics.py:29-38`; `audit_icmai/task1_results.json:2-17` |
| **Leakage Inside 30% Held-Out Val Split** | Assumed independent validation split | **`48.73%` (`13,139/26,965`, `MEASURED`)** exact SHA256 train duplicates; **`37.57%`** same-class `L2 < 1e-4`; **`52.61%`** cosine sim `> 0.99`; **zero signer/session metadata** | **CONTRADICTED** | `assets/manifest_consolidated.csv`; `src/tools/build_consolidated_hdf5.py:98`; `audit_icmai/task1_results.json:358-412` |
| **ONNX Export Accuracy (`model.onnx` / `model_int8.onnx`)** | Assumed lossless export | **`MEASURED` (`n=28,139` val)**: PyTorch `model.pth` **`93.37%`** $\rightarrow$ ONNX FP32 **`87.77%`** (**`-5.60 pp` opset-18 export bug!**) $\rightarrow$ ONNX INT8 **`87.57%`** (`-0.20 pp` quant delta) | **CONTRADICTED** (`-5.60 pp` export drop) | `src/inference/export_onnx.py:116`; `audit_icmai/task3_results.json:192-224`; `audit_icmai/check_onnx_vs_pth.py` |
| **`[Task-A]` Leakage-Controlled Val Accuracy (`5,060`-D Cosine & Base Stem)** | Unfiltered held-out val: `93.37%` (301) / `97.36%` (300 signs) | **`MEASURED` (`models/model.pth`)**: `sim < 0.99` (`n=13,335`): **`88.61%`** (`95.35%` signs); `sim < 0.95` (`n=9,245`): **`86.12%`** (`94.39%` signs); `sim < 0.90` (`n=5,988`): **`82.80%`** (`93.30%` signs). Stem-disjoint (`_aug/_merge/_mrg` stripped, `n=20,904`): **`94.20%`** (`97.79%` signs); root-clip disjoint (`n=13,165`): **`95.67%`** (`97.99%` signs; peer-splice `b` stem unrecorded in `merge_augmentations.py:418`) | **PARTIAL** (`93.30%–95.35%` 300-sign acc survives strict `sim < 0.90–0.99` filtering; overall 301-acc drops due to higher `__reject__` share) | `python audit_icmai/task_a_leakage_controlled.py`; `audit_icmai/task_a_results.json:1-142`; `src/preprocessing/merge_augmentations.py:385-418` |
| **`[Task-B]` Fixed ONNX Opset-17 Export & Dynamic INT8 (`export_fix/`)** | Shipped ONNX: `87.77%` FP32 (`1.772 MB`), `87.57%` INT8 (`1.287 MB`), static `batch=1` | **`MEASURED` (`opset=17, dynamo=False`, dynamic batch verified `B=1,4,64,128`)**: Fixed FP32 (`1.400 MiB` single file) = **`93.37%`** (`100.0%` argmax parity, max logit diff **`1.20e-4`**, **`2.47 ms` mean / `1.87 ms` 1-thread**). Fixed INT8 (`0.993 MiB` / `1.041 MB` decimal, **`29.07%` smaller** than FP32; `76.36%` vs `4.20 MB` `.pth`) = **`93.00%`** (`96.96%` signs, **`2.97 ms` mean / `3.54 ms` p95**) | **VERIFIED FIX** (restores full `93.37%` FP32 parity & raises INT8 `87.57% -> 93.00%`) | `python audit_icmai/export_fix/run_export_fix.py`; `audit_icmai/export_fix/export_fix_results.json:1-133` |
| **`[Task-C]` Training Epoch Runtime & `50`-Epoch Estimate (i5-1235U CPU)** | `18.28 s` per epoch (`STATED` in `README.md:47`) | **`MEASURED` (`batch_size=8`, 11 threads)**: `1` train epoch (`65,741` samples / `8,218` batches) = **`1,163.74 s` (`19.40 min`)** + `1` val pass (`28,139` / `3,518` batches) = **`90.65 s` (`1.51 min`)** $\rightarrow$ **`1,254.38 s` (`20.91 min`) total/epoch** (**`68.62×`** `README.md:47`). **`50` epochs = `17.42 hours`** (`22.97 hours` extrapolated for `train_continuous.py`). Uncovered `IndexError` bug in `train.py:480,511` on hybrid NPY indices | **CONTRADICTED** vs `18.28 s` `STATED` (`20.91 min`/epoch `MEASURED` on 301-class CPU setup) | `python audit_icmai/task_c_train_timing.py`; `audit_icmai/task_c_results.json:1-35`; `README.md:47`; `src/training/train.py:480,511` |
| **Dead Layers (`SpatialAttention` & GRU Skip)** | Documented in `SignLanguageGRU` (`model.py:416,442`) | `SpatialAttention` computes weights then returns `context` untouched (`learned_spatial_temperature = 1.0`, zero grad); `use_residual_gru_skip` checks `64 == 128` (`False`) | **CONTRADICTED** (no-op in code) | `src/training/model.py:388-405,818-828`; `audit_icmai/abstract_15_verification.json:12` |
| **Groq, Sarvam, Ollama, CTC, Reverse Pipeline, Next.js** | Mentioned in external system/dissertation docs | **NOT FOUND** in this repository (`0` code implementations; Sarvam & CTC flagged unimplemented in `DOCS/DISSERTATION_HELP_ARCHIVE.md:174,714,1965`; Next.js is external repo per `api/README.md:3`) | **NOT FOUND** | `git grep` across `src/`, `api/`, `scripts/`; `api/README.md:3,36` |

---

## 2A. Point-by-Point Audit of All 15 ICMAI-MAC Abstract Claims (Abstract ID 116)

### Claim 1: `506`-D Spatiotemporal Space & First-Order Finite Differences ($f_t - f_{t-1}$) — **`VERIFIED`**
* **Where velocity is computed:** `src/preprocessing/preprocess.py:920-934` (`_add_velocity`):
  ```python
  velocity = np.zeros_like(sequence)
  velocity[1:] = sequence[1:] - sequence[:-1]
  return np.concatenate([sequence, velocity], axis=1).astype(np.float32)
  ```
  (Also computed identically in `src/preprocessing/dataset.py` `_prepare_sequence` and `src/core/config.py:128-144`).
* **Which landmarks are included (`src/shared/feature_extractor.py:12-18, 90-134`):**
  * **Hands + 3 Face keypoints ONLY:**
    * `[0:63]` (`63`-D): Left hand (`21` MediaPipe hand landmarks × `3` xyz), wrist-centered & palm-radius scaled.
    * `[63:126]` (`63`-D): Right hand (`21 × 3`), wrist-centered & palm-radius scaled.
    * `[126:189]` (`63`-D): Left hand relative to nose tip (`FaceMesh[1]`), scaled by inter-ocular distance `||FaceMesh[33] - FaceMesh[263]||`.
    * `[189:252]` (`63`-D): Right hand relative to nose tip, scaled by inter-ocular distance.
    * `[252]` (`1`-D): Scalar hand-to-face proximity $d_t$.
    * `[253:506]` (`253`-D): First-order finite differences $f_t - f_{t-1}$ ($v_0 = \mathbf{0}$).
  * **Pose / Shoulders:** **NOT INCLUDED.** MediaPipe Pose is never imported or called anywhere in the codebase.

### Claim 2: Lightweight Spatial GNN via $H' = \sigma(AHW)$ — **`PARTIAL` (Code Adds Normalization, Pooling & Projection)**
* **Adjacency $A$ construction (`src/training/spatial_gnn.py:44-93`):** Static undirected `21 × 21` binary graph (`HAND_SKELETON_EDGES`) with **`24` undirected edges** (`5` wrist-to-MCP/CMC, `15` phalangeal finger-chain edges, `4` cross-palm knuckle edges `(1,5), (5,9), (9,13), (13,17)`) plus **`21` self-loops** (`np.fill_diagonal(adj, 1.0)`).
* **Normalization (`src/training/spatial_gnn.py:96-111`):** Symmetrically degree-normalized $\hat{A} = D^{-1/2}\tilde{A}D^{-1/2}$ (`deg_inv_sqrt = np.power(np.sum(adj, axis=1), -0.5)`).
* **Number of layers & exact layer op (`src/core/config.py:659-690`, `src/training/spatial_gnn.py:164-190, 237-258, 321-358`):**
  * **`2` `GraphConvLayer`s** (`3 -> 16` with `dropout=0.10`, then `16 -> 8` with `dropout=0.0`), shared weights across left and right hands (`gnn_shared_weights = True`).
  * Each layer computes `ReLU(LayerNorm((adj @ x) @ W^T + b))` (residual skip is inactive because `3 != 16` and `16 != 8`).
  * Followed by node-wise max-pooling `max(dim=1)` $\rightarrow$ `(B*T, 8)` per hand $\rightarrow$ concat `[left, right]` `(B*T, 16)` $\rightarrow$ `ReLU(Linear(16, 16))` $\rightarrow$ `(B, 20, 16)`.

### Claim 3: Hybrid Proximity-Aware Attention ($\text{log\_bias}_t = -\frac{d_t^2}{2\sigma^2}$) — **`VERIFIED`**
* **Exact formula (`src/training/model.py:75-79`):**
  ```python
  def _gaussian_log_bias(proximity: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
      sigma = torch.clamp(sigma, min=1e-4)
      return -(proximity ** 2) / (2.0 * sigma ** 2)
  ```
* **What is $d_t$ (`src/shared/feature_extractor.py:123-130`, `src/training/model.py:655-665`):** Feature index `252` (`proximity`), equal to $\min(\|\text{left\_rel}_t\|_2, \|\text{right\_rel}_t\|_2)$ (the L2 norm of the 63-D face-relative hand vector; defaults to `1.0` if face or both hands are absent).
* **What is $\sigma$ (`src/core/config.py:246-250`, `src/training/model.py:248-250`):** **Learnable `nn.Parameter`** (`learnable_proximity_sigma = True`), initialized to `0.15` (`STATED`). **In the trained checkpoint `models/model.pth` (`MEASURED` via `verify_abstract_15.py`), `attention.sigma = 9.1635`** (`9.163471221923828`), because $d_t$ is the 63-element Euclidean norm ($\sim 15\text{–}35$), so gradient descent expanded $\sigma$ from `0.15` to `9.16` to prevent $-\frac{d_t^2}{2\sigma^2}$ from underflowing!
* **Where it is applied (`src/training/model.py:256-300, 785-795`):** Applied on **LayerNorm-ed 3-layer BiGRU outputs** `gru_out` `(B, 20, 128)` inside `HybridAttention` (`num_heads=4`, `head_dim=32`). Specifically, `gru_out` is projected via `Linear(128, 128)` into 4 heads:
  * **Heads `0, 1` (`num_standard_heads = 2`):** Unbiased temporal attention (learned temperatures in `model.pth`: `0.4453`, `0.5194`).
  * **Heads `2, 3` (`num_proximity_heads = 2`):** `scores = scores + log_bias` before `softmax(scores / temp)` (learned temperatures in `model.pth`: `2.3255`, `2.7144`).

### Claim 4: Fusion into a `144`-Dimensional Manifold — **`VERIFIED` (`MEASURED` Tensor Trace)**
Measured via PyTorch forward hooks on `models/model.pth` (`audit_icmai/abstract_15_verification.json:14-210`) for input `(1, 20, 506)`:
1. `input_seq`: `(1, 20, 506)`
2. **Branch A — `spatial_gnn` (`src/training/model.py:717`):** `(1, 20, 506)` $\rightarrow$ slices `:126` $\rightarrow$ `(1, 20, 2, 21, 3)` $\rightarrow$ 2-layer GCN + max-pool + `Linear(16,16)` $\rightarrow$ **`(1, 20, 16)`**
3. **Branch B — Conv1D Frontend (`src/training/model.py:727-746`):** transpose `(1, 506, 20)` $\rightarrow$ `conv_pw` `(1, 128, 20)` $\rightarrow$ residual `conv_dw(k=3, g=128)` + `conv_pw2(k=1)` `(1, 128, 20)` $\rightarrow$ `GroupNorm(8, 128)` + `ReLU` + `Dropout(0.1)` $\rightarrow$ transpose **`(1, 20, 128)`**
4. **Manifold Fusion (`src/training/model.py:761`, `torch.cat([x, gnn_features], dim=-1)`):** **`(1, 20, 144)`**
5. `frame_weight_scorer` (`Linear(144->32)->ReLU->Linear(32->1)->Sigmoid`): `(1, 20, 1)` multiplied into `(1, 20, 144)`
6. `input_proj` (`Linear(144->64)->LayerNorm(64)->ReLU->Dropout(0.1)`): `(1, 20, 64)`
7. `gru` (`3`-layer BiGRU, `hidden_size=64`) + `LayerNorm(128)`: `(1, 20, 128)`
8. `hybrid_attention` `(1, 128)` + `gru_out.mean(dim=1)` `(1, 128)` $\rightarrow$ `(1, 128)`
9. `fc` (`Linear(128->96)->ReLU->Dropout(0.25)->Linear(96->301)`): `(1, 301)`

### Claim 5: Shoulder-Normalized Features — **`CONTRADICTED` (Never in Pipeline)**
* Exhaustive git pickaxe search (`git log --all -S "shoulder" -- src api`) returned **`0` commits** across the entire history of `src/` and `api/`.
* `DOCS/DISSERTATION_HELP_ARCHIVE.md:1522` explicitly states under **"Intentional Exclusion of Pose Landmarks"** that MediaPipe Pose (shoulders/trunk) was deliberately omitted from design, and normalization uses **wrist-origin / palm-radius scaling** (`src/shared/feature_extractor.py:19-50`) plus **nose-origin / inter-ocular scaling** (`lines 52-88`).

### Claim 6: Overlapping Sliding Window (Window Size & Stride) — **`PARTIAL`**
* **Live Streaming Inference (`VERIFIED`):** **Window size = `20` frames**, **Stride = `1` frame** (`95%` / `19`-frame overlap). `api/app.py:580-582, 700-704` appends each incoming frame to `deque(maxlen=20)` and runs inference on every new frame (`1..20`, `2..21`, `3..22`, ...), gated only when `pending_count > MAX_PENDING` or `idle_frames >= 3` (`line 717`). Local `src/core/webcam.py:1286` similarly maintains `sequence_buffer` of length `20` updated per frame.
* **Offline Training/Evaluation Clips (`CONTRADICTED` for training):** Offline clips (`90` raw webcam frames in `collect_data.py`, or raw `.mp4` videos in `src/preprocessing/preprocess.py:854`) are uniformly sub-sampled once to a single `20`-frame array via `np.linspace(0, total - 1, 20, dtype=int)` — not via an overlapping sliding window.

### Claim 7: Cosine Annealing (`scheduler`, `T_max` / `T_0`, `eta_min`, `epochs`) — **`CONTRADICTED` in Single-Model `train()` / `PARTIAL` in K-Fold**
* **Config (`src/core/config.py:280, 358, 364`):** `num_epochs = 50`, `lr_scheduler = "cosine"`, `lr_min = 1e-5` (`eta_min = 1e-5`).
* **Single-Model `train()` (`src/training/train.py:727-730`, used by `src/train_continuous.py:169` which produced `models/model.pth` at `epoch=50`):** **Never checks `LR_SCHEDULER`** and hardcodes:
  ```python
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer, mode="max", factor=0.5, patience=SCHEDULER_PATIENCE  # patience=5
  )
  ```
* **K-Fold `_train_fold()` (`src/training/train.py:920`):** Uses `CosineAnnealingWarmRestarts` (not plain `CosineAnnealingLR(T_max)`), with **`T_0 = 20`, `T_mult = 2`, `eta_min = 1e-5`**, stepped once per epoch (`scheduler.step(epoch)` at `line 928`) for up to `epochs = 50` (early-stopping `patience = 10`).

### Claim 8: DANN Minimax Objective Scaled by $-\lambda$ via Gradient Reversal — **`PARTIAL` (In Code, Inactive in `models/model.pth`)**
* **Gradient Reversal (`src/training/model.py:13-22, 838`):** `GradientReversalLayer.backward` returns `-lambda_val * grad_output`.
* **$\lambda$ Schedule (`src/training/train.py:553-554`):**
  $$\lambda_p = \frac{2}{1 + \exp(-10p)} - 1, \qquad p = \frac{\text{epoch} - 1 + i / N_{\text{steps}}}{E} \in [0, 1)$$
  with unweighted domain Cross-Entropy added as `loss = sign_loss + domain_loss` (`train.py:575, 594`).
* **Actual Domain Labels (`src/tools/compile_hdf5.py:72-85`, `audit_icmai/task1_results.json:326-331`):** **4 data-source prefixes** (`{'cvae': 0, 'webcam': 1, 'unknown': 2, 'MVI': 3}` in `dataset.h5`), **NOT signer identities**.
* **Shipped Checkpoint (`MEASURED`):** `models/model.pth` has **`has_domain_classifier_weights = False`** (`domain_keys: []`) because `src/train_continuous.py:169` and `train.py:901` left `num_domains = 0`.

### Claim 9: Test-Time Adaptation via Entropy Minimization — **`CONTRADICTED` for Reported Results**
* **In the baseline repo (`as-presented-empower`) that produced `94.13%` / `95.81%`:** **NOT IMPLEMENTED.** `src/inference/ensemble.py:51-62` only implemented 5-pass Gaussian-noise/scale *Test-Time Augmentation* (disabled by default via `LIVE_USE_TTA = False`, `src/core/config.py:705`), while `check_ood` (`ensemble.py:248-288`) passively computed Shannon entropy $H(p) = -\sum p_i \log p_i$ for threshold rejection without updating any parameters.
* **Post-Audit Branch Only:** True Wang et al. entropy-minimization TTA (`src/inference/tent.py`, updating `LayerNorm`/`GroupNorm` affine params) was created during post-audit experimentation (`git log -- src/inference/tent.py`: commits `467b29f82` and `5c3efb389`) and was **not** used in the abstract's `94.13%` evaluation.

### Claim 10: Temporal Hysteresis State Filtering vs. Momentum Filter / 3-of-5 Majority Vote — **`PARTIAL` (Different Mechanisms; Active Vote is 2-of-3)**
These are **separate mechanisms** across three distinct classes:
1. **Temporal Hysteresis State Filter (`StablePredictor` in `src/inference/temporal_postprocessor.py:165-293` & `src/core/webcam.py:1381-1385`):** Holds `current_class` until a new `candidate_class` both persists for `patience` consecutive frames (`default=3`, `live_inference.temporal_patience=1` at `config.py:758`) **and** exceeds a confidence hysteresis margin `new_conf > min(max(current_conf + delta, current_conf * 1.10), 0.98)` (`delta = 0.10`, `transition_hysteresis = 0.10` at `config.py:395, 761`). Used in WebSocket sessions (`api/app.py:723`).
2. **Momentum Majority-Vote Filter (`PredictionMomentum` in `src/core/inference_engine.py:3-34`):** Circular `deque(maxlen=window)` committing a class when `count >= commit_count` and `avg_conf >= min_avg_conf`. Class signature defaults to **`window=5, commit_count=3` (3-of-5)** (`line 10`), **but active `LiveInferenceConfig` (`src/core/config.py:789-796`) overrides it to `momentum_window=3, momentum_commit_count=2, momentum_min_avg_conf=0.60` (2-of-3)** in `src/core/webcam.py:525-526` (even though a stale docstring at `config.py:793` still says `(3-of-5)`).
3. **Sentence State Machine (`SentenceBuilder` in `src/inference/sentence_builder.py:53-160`):** Applies an additional 3-frame majority vote (`lines 154-157`), `stability_frames = 8` (`line 55`), `min_frame_gap_between_words = 5`, and `same_word_cooldown_frames = 45`.

### Claim 11: "`93,798` Farthest Point Sampling-Balanced Sequences" (Reconciled with `118,114` & `28,139`) — **`PARTIAL`**
* **Exact origin of `93,798` (`MEASURED`):**
  * `assets/dataset.h5` (`89,883` positive samples across 300 ISL classes: `299` classes × `300` samples + class `clean` × `183` samples; `assets/validation_report.json:3,69`)
  * `+` `assets/processed_negatives/` (`3,915` `.npy` `__reject__` samples loaded by `ISLDataset(..., neg_root=...)` at `src/preprocessing/dataset.py:135-145`)
  * `=` **`93,798` total samples**.
* **Reconciliation with `28,139` val split (`MEASURED`):** `_disjoint_stratified_split` (`val_split=0.30, seed=42`, `src/training/train.py:183-218`) assigns `round(0.30 * N_c)` per class to validation: `299 × 90 + round(0.30 × 183 [=55]) + round(0.30 × 3915 [=1,174]) =` **`28,139` val** and **`65,659` train** (`65,659 + 28,139 = 93,798`). *(Thus the model trained on `65,659` sequences, not all `93,798`).*
* **Reconciliation with `118,114` (`logs/consolidation_build_v2.log:8-15`):** `assets/dataset_consolidated.h5` (built 28-09-2026 via `src/tools/build_consolidated_hdf5.py` for Zenodo archival; **never read by `ISLDataset`**) unions `93,798` with three archived/feedback folders:
  $$89,883\text{ (main\_pos)} + 3,915\text{ (neg)} + 16,134\text{ (processed\_del)} + 6,690\text{ (pseudo\_data)} + 1,492\text{ (neg\_del)} = 118,114$$
* **Is FPS actually used, and where?** **YES (`VERIFIED`)** in `src/preprocessing/cleanup_dataset_npy.py:131-153` (`_fps_select`): computes greedy Euclidean Farthest Point Sampling over L2-normalized flattened `.npy` vectors (after greedy near-duplicate removal at `DUPLICATE_EPS = 1e-3`, `lines 102-128`) to select diverse `_aug_` and `_merge_` files per class in `assets/processed/` down to the 300-sample class cap (`originals` were kept unconditionally at `line 9`, and the `3,915` `__reject__` samples were not FPS-balanced to 300).

### Claim 12: "Statistical Sequence Alignment" — **`CONTRADICTED / NOT FOUND`**
* Neither CTC, HMM, nor Dynamic Time Warping (DTW) exists anywhere in the evaluated model or in any separate module in the repository (`git grep -i "ctc"` and `git grep -i "dtw"` match zero code files; `DOCS/DISSERTATION_HELP_ARCHIVE.md:838, 1965` explicitly lists DTW and CTC as unimplemented future work). Videos are aligned solely by deterministic uniform index sub-sampling (`np.linspace(0, total - 1, 20, dtype=int)`, `src/preprocessing/preprocess.py:854`).

### Claim 13: "Compressing Storage by 75%" (Measured FP32 vs. INT8 Disk Ratio) — **`CONTRADICTED` on ONNX Disk**
Measured directly on `models/` (`audit_icmai/task3_results.json:18-39`):
* **ONNX FP32 total disk size:** `models/model.onnx` (`433,613` B) + `models/model.onnx.data` (`1,424,024` B) = **`1,857,637` bytes (`1.772 MB`)**.
* **ONNX INT8 total disk size:** `models/model_int8.onnx` = **`1,349,391` bytes (`1.287 MB`)**.
* **Exact ONNX INT8 / ONNX FP32 ratio:** $\frac{1,349,391}{1,857,637} = \mathbf{0.7264}$ $\implies$ **`27.36%` disk reduction** (`1.377×` compression).
* **Exact ONNX INT8 / PyTorch weights-only `.pth` (`1,483,641` B = `1.415 MB`) ratio:** $\mathbf{0.9095}$ $\implies$ **`9.05%` disk reduction**.
* **Exact ONNX INT8 / Full `models/model.pth` (`4,402,489` B = `4.199 MB`, containing `2.773 MB` of AdamW optimizer moments) ratio:** $\mathbf{0.3065}$ $\implies$ **`69.35%` disk reduction**. *(The abstract's `75%` came from `Paper/benchmark_results.md:37-39` comparing `4.2 MB` `.pth` against an earlier `1.05 MB` INT8 export — inadvertently measuring the removal of AdamW optimizer state, or citing theoretical `32-bit -> 8-bit` parameter compression `1.391 MB -> 0.348 MB`).*

### Claim 14: `95.81%` Macro F1 — Recomputed on Held-Out Val vs. Original Evaluation Set (`MEASURED`)
Measured on canonical `models/model.pth` via `.\venv\Scripts\python.exe -u audit_icmai\verify_abstract_15.py` (`audit_icmai/abstract_15_verification.json:211-260`):

| Evaluation Split | Samples (`n`) | Overall Acc (301) | **Macro F1 (301)** | Macro P / R (301) | 300 Signs Acc | **Macro F1 (300 Signs)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original `evaluate_robustness.py` Set (`70%` in `train_idx`)** | `92,519` | **`94.13%`** | **`95.81%`** | `94.66% / 97.88%` | `98.22%` | `98.06%` |
| **Full Held-Out 30% Val Split (`seed=42`)** | `28,139` | **`93.37%`** | **`95.06%`** | `93.96% / 97.04%` | **`97.36%`** | **`97.19%`** |
| **Held-Out Val (`webcam + MVI + __reject__` filter)** | `27,754` | `93.72%` | **`95.36%`** | `94.19% / 97.43%` | `97.79%` | `97.59%` |
| **Training Split Only (`train_idx`)** | `65,659` | `94.14%` | `95.87%` | `94.80% / 97.85%` | `98.17%` | `98.04%` |

### Claim 15: Script & Exact Command Origin of `94.13%` Accuracy and `6.22 ms` Latency
* **`94.13%` Accuracy (and `95.81%` Macro F1) — `VERIFIED` Script Origin:**
  * **Script:** `src/tools/evaluate_robustness.py` (original unsplit version at tag `as-presented-empower`).
  * **Exact Command:** `.\venv\Scripts\python.exe src\tools\evaluate_robustness.py`
  * **Recorded Output File in Repo:** `benchmarks/robustness_report.txt:212-215` (`Overall Accuracy: 0.9413`, `Macro Precision: 0.9466`, `Macro Recall: 0.9788`, `Macro F1: 0.9581` over `92,519` samples), reproduced identically (`MEASURED`) by `.\venv\Scripts\python.exe -u audit_icmai\verify_abstract_15.py`.
* **`6.22 ms` Execution Latency — `PARTIAL` (Script Exists; `6.22 ms` Matches Measured INT8 P95):**
  * **Script:** `src/tools/benchmark_inference.py` (`10` warm-up + `500` timed iterations over `models/model.pth`, `models/model.onnx`, and `models/model_int8.onnx`).
  * **Exact Command:** `.\venv\Scripts\python.exe src\tools\benchmark_inference.py`
  * **Comparison:** `6.22 ms` is `STATED` in `Paper/benchmark_results.md:30` (`ONNX INT8 Quantized Model: 6.22 ms`, `3.66×` speedup) and `README.md:43`. On this exact `i5-1235U` laptop (`results/end_to_end/metadata.json:8-11`), our 1,000-iteration benchmark (`audit_icmai/task3_benchmarks.py`) measures **`4.11 ms` mean / `6.17 ms` P95** (`3.62×` speedup vs `14.87 ms` PyTorch) for `model_int8.onnx`, and **`3.34 ms` mean (`2.09 ms` 1-thread)** for `model.onnx` (FP32).

---

## 2B. Supporting Details from Tasks 1–3 (Leakage, Worst Classes, Per-Stage Latency, ONNX Drop)

### Leakage Inside the 30% Held-Out Validation Split (`MEASURED`)
1. **Exact SHA256 Array Duplicates (`assets/manifest_consolidated.csv`):** **`13,139 / 26,965` (`48.73%`)** of HDF5 validation samples have an exact SHA256 tensor match in `train_idx` (`logs/consolidation_build_v2.log:87` logs `within_main_positive: 40,802` duplicate hashes).
2. **Same-Class 5,060-D (`20 × 253`) Nearest-Neighbor Distance (`n=28,139` val samples):**
   * Exact same-class duplicates (`L2 < 1e-4`): **`10,572 / 28,139` (`37.57%`; 25th-percentile L2 = `0.0000`)**.
   * Near-duplicates (`cosine similarity > 0.995`): **`14,000 / 28,139` (`49.75%`)**; `> 0.99`: **`14,804 / 28,139` (`52.61%`)**.
3. **Offline Augmentation Provenance (`assets/processed/`):** `45,327 / 90,000` (`50.36%`) `.npy` files carry `_aug`/`_merge`/`_mrg` tags across `12,957` multi-variant recording stems; `396 / 1,174` (`33.73%`) `__reject__` val files share a base stem with `train_idx`.
4. **Signer / Session Split Feasibility:** **Impossible** with existing HDF5/CSV metadata (`src/tools/build_consolidated_hdf5.py:98`: *"Signer metadata and consent records are not part of this dataset"*).

### Worst 15 Classes & Per-Domain Held-Out Accuracy (`MEASURED` on PyTorch `models/model.pth`)
* **Worst 15 Classes (full 301-row CSV in `audit_icmai/task1_per_class.csv`):** `his` (`0.00%`, `0/90`), `__reject__` (`1.62%`, `19/1,174`), `good` (`18.89%`, `17/90`), `5` (`35.56%`, `32/90`), `ugly` (`65.56%`, `59/90`), `nice` (`81.11%`), `mean` (`82.22%`), `1` (`84.44%`), `expensive` (`84.44%`), `dead` (`86.67%`), `sick` (`86.67%`), `small_little` (`86.67%`), `they` (`86.67%`), `we` (`86.67%`), `deaf` (`87.78%`), `it` (`87.78%`).
* **Per-Domain Val Accuracy (`audit_icmai/pt_per_domain_val.json`):**
  * `webcam` (`n=27,395`): **`94.14%`** overall | **`97.96%`** signs (`25,772/26,308`) | **`1.75%`** reject (`19/1,087`)
  * `MVI` (`n=321`): **`68.85%`** overall | **`81.25%`** signs (`221/272`) | `0.00%` reject (`0/49`)
  * `unknown` (`n=304`): **`66.45%`** overall | **`72.14%`** signs (`202/280`) | `0.00%` reject (`0/24`)
  * `cvae` (`n=119`): **`48.74%`** overall | **`55.24%`** signs (`58/105`) | `0.00%` reject (`0/14`)

### Per-Stage Latency & ONNX Export Accuracy Audit (`MEASURED`, `12th Gen Intel Core i5-1235U`, `15.71 GB` RAM, Windows 11, PyTorch `2.10.0+cpu`, ORT `1.26.0`)
* **Per-Stage Mean Latency (`audit_icmai/task3_results.json:116-191`):** MediaPipe Hand (`41.45 ms`) + MediaPipe Face (`24.37 ms`) + Normalization/253-D (`0.063 ms`) + Ring Buffer/506-D (`0.055 ms`) + ONNX Inference (`3.34 ms` FP32 auto / `2.09 ms` FP32 1t / `4.11 ms` INT8 auto) + Post-processing (`0.102 ms`) = **`3.56 ms` backend-only** | **`16.73 ms` local webcam with 1-in-5 MediaPipe caching** | **`69.38 ms` uncached**.
* **ONNX Opset-18 Export Accuracy Drop (`n=28,139` val):** PyTorch `model.pth` = **`93.37%`** $\rightarrow$ ONNX FP32 `model.onnx` = **`87.77%`** (**`-5.60 pp` drop from opset-18 export**, `max logit diff = 2.06`, static `batch=1` baked into `node_view_4`) $\rightarrow$ ONNX INT8 `model_int8.onnx` = **`87.57%`** (`-0.20 pp` from INT8 quantization itself, `98.518%` prediction agreement with ONNX FP32).

---

## 3. Exact Implemented Mathematics (Slide-Ready LaTeX)

### 3.1 Feature Extraction & Kinematic Finite Differences (`src/shared/feature_extractor.py:19-134`, `preprocess.py:920-934`)

$$
\tilde{P}_{t,h,i} = \frac{P_{t,h,i} - P_{t,h,0}}{\max_{j \in \{0..20\}} \|P_{t,h,j} - P_{t,h,0}\|_2}, \qquad
R_{t,h,i} = \frac{P_{t,h,i} - F_{t,1}}{\|F_{t,33} - F_{t,263}\|_2}
$$

$$
d_t = \min\!\big(\|\operatorname{vec}(R_{t,\text{L}})\|_2,\; \|\operatorname{vec}(R_{t,\text{R}})\|_2\big), \qquad
f_t = \big[\operatorname{vec}(\tilde{P}_{t,\text{L}}) \;\|\; \operatorname{vec}(\tilde{P}_{t,\text{R}}) \;\|\; \operatorname{vec}(R_{t,\text{L}}) \;\|\; \operatorname{vec}(R_{t,\text{R}}) \;\|\; d_t\big] \in \mathbb{R}^{253}
$$

$$
v_t = \begin{cases} \mathbf{0}_{253}, & t = 1 \\ f_t - f_{t-1}, & t \in \{2,\dots,20\} \end{cases}, \qquad
x_t = [f_t \;\|\; v_t] \in \mathbb{R}^{506}
$$

### 3.2 Lightweight Spatial GNN (`src/training/spatial_gnn.py:81-190, 321-358`)
With $\tilde{A} = A_{\text{hand}} + I_{21} \in \{0,1\}^{21 \times 21}$, $\hat{A} = D^{-1/2}\tilde{A}D^{-1/2}$, and $H_{t,h}^{(0)} = \tilde{P}_{t,h} \in \mathbb{R}^{21 \times 3}$:

$$
H_{t,h}^{(1)} = \operatorname{Dropout}_{0.1}\!\Big(\operatorname{ReLU}\!\big(\operatorname{LayerNorm}(\hat{A} H_{t,h}^{(0)} W_{\text{gcn}}^{(1)} + b_{\text{gcn}}^{(1)})\big)\Big) \in \mathbb{R}^{21 \times 16}
$$

$$
H_{t,h}^{(2)} = \operatorname{ReLU}\!\big(\operatorname{LayerNorm}(\hat{A} H_{t,h}^{(1)} W_{\text{gcn}}^{(2)} + b_{\text{gcn}}^{(2)})\big) \in \mathbb{R}^{21 \times 8}, \qquad
g_t = \operatorname{ReLU}\!\Big(\big[\max_i H_{t,\text{L},i}^{(2)} \;\|\; \max_i H_{t,\text{R},i}^{(2)}\big] W_{\text{proj}} + b_{\text{proj}}\Big) \in \mathbb{R}^{16}
$$

### 3.3 Conv1D Frontend, 144-D Manifold Fusion, Frame Gate & 3-Layer BiGRU (`src/training/model.py:490-595, 724-787`)

$$
C^{(0)} = \operatorname{Conv1D}_{1\times 1}(X^\top) \in \mathbb{R}^{128 \times 20}, \qquad
C = \operatorname{Dropout}_{0.1}\!\Big(\operatorname{ReLU}\!\big(\operatorname{GroupNorm}_8(C^{(0)} + \operatorname{Conv1D}_{1\times 1}(\operatorname{DWConv1D}_{3, g=128}(C^{(0)})))\big)\Big)^\top \in \mathbb{R}^{20 \times 128}
$$

$$
m_t = [c_t \;\|\; g_t] \in \mathbb{R}^{144}, \qquad
\omega_t = \sigma\!\big(w_{f2}^\top \operatorname{ReLU}(W_{f1} m_t + b_{f1}) + b_{f2}\big), \qquad
e_t = \operatorname{Dropout}_{0.1}\!\big(\operatorname{ReLU}(\operatorname{LayerNorm}(W_{\text{in}}(\omega_t m_t) + b_{\text{in}}))\big) \in \mathbb{R}^{64}
$$

Standard 3-layer bidirectional GRU ($h_t \in \mathbb{R}^{64}$ per direction, inter-layer dropout $0.30$):

$$
r_t = \sigma(W_{ir} z_t + b_{ir} + W_{hr} h_{t-1} + b_{hr}), \quad
z^{\text{gate}}_t = \sigma(W_{iz} z_t + b_{iz} + W_{hz} h_{t-1} + b_{hz})
$$

$$
n_t = \tanh\!\big(W_{in} z_t + b_{in} + r_t \odot (W_{hn} h_{t-1} + b_{hn})\big), \quad
h_t = (1 - z^{\text{gate}}_t) \odot n_t + z^{\text{gate}}_t \odot h_{t-1}, \quad
u_t = \operatorname{LayerNorm}\!\big([\vec{h}_t^{(3)} \;\|\; \overleftarrow{h}_t^{(3)}]\big) \in \mathbb{R}^{128}
$$

### 3.4 Hybrid Proximity-Biased Multi-Head Attention (`src/training/model.py:75-79, 212-300, 805-808`)
With $u_t^{(k)} \in \mathbb{R}^{32}$ ($k \in \{0,1,2,3\}$), learned $\sigma = 9.1635$ (`init=0.15`), and learned $\tau = [0.445, 0.519, 2.326, 2.714]$:

$$
s_t^{(k)} = w_{a2}^{(k)\top} \tanh\!\big(W_{a1}^{(k)} u_t^{(k)} + b_{a1}^{(k)}\big) + \mathbb{I}[k \in \{2, 3\}] \cdot \left(-\frac{d_t^2}{2\max(\sigma, 10^{-4})^2}\right)
$$

$$
\alpha_t^{(k)} = \operatorname{softmax}_t\!\Big(\frac{s_t^{(k)}}{\operatorname{clamp}(\tau_k, 0.1, 10.0)}\Big), \qquad
\tilde{c} = \operatorname*{Concat}_{k=0}^{3}\!\left(\sum_{t=1}^{20} \alpha_t^{(k)} u_t^{(k)}\right) + \frac{1}{20}\sum_{t=1}^{20} u_t \in \mathbb{R}^{128}
$$

### 3.5 DANN Objective & Total Loss (`src/training/train.py:57-86, 553-595, 712-720`)

$$
\ell_{\text{CE}}(\hat{y}, y) = -\sum_{c=1}^{301} w_c \left((1-\epsilon)\mathbb{I}[c = y] + \frac{\epsilon}{301}\right) \log \operatorname{softmax}(\hat{y})_c, \qquad \epsilon = 0.05
$$

$$
\mathcal{L}_{\text{sign}} = \frac{1}{B}\sum_{i=1}^{B} q_i \Big(\gamma\,\ell_{\text{CE}}(\hat{y}_i, y_i) + (1-\gamma)\,\ell_{\text{CE}}(\hat{y}_i, y_{\pi(i)})\Big), \qquad \gamma \sim \operatorname{Beta}(0.3, 0.3)\text{ w.p. }0.5
$$

$$
\lambda_p = \frac{2}{1 + \exp(-10p)} - 1, \quad
\frac{\partial \mathcal{R}_{\lambda_p}(\tilde{c})}{\partial \tilde{c}} = -\lambda_p I, \quad
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sign}} + \mathbb{I}[\text{num\_domains} > 0]\cdot \mathcal{L}_{\text{CE}}^{\text{dom}}(\hat{d}, d) \quad (\text{num\_domains}=0\text{ in }\texttt{model.pth})
$$

---

## 4. Slide Guidance: Safe Numbers vs. Remove / Reword

### Safe to Put on ICMAI-MAC 2026 Slides
* **Feature & Graph Geometry:** `20` frames × `506`-D (`253` position + `253` finite-difference velocity $f_t - f_{t-1}$); `21` hand nodes, `24` anatomical/palm edges + self-loops, $\hat{A} = D^{-1/2}(A+I)D^{-1/2}$; live streaming sliding window `20` frames with stride `1`.
* **Architecture & Learned Attention:** `128`-D Conv1D + `16`-D 2-layer Spatial GNN $\rightarrow$ `144`-D manifold $\rightarrow$ `64`-D proj $\rightarrow$ `3`-layer BiGRU (`128`-D) $\rightarrow$ `4`-head `HybridAttention` (`2` unbiased heads $\tau \approx 0.48$, `2` Gaussian proximity heads $\tau \approx 2.52$, learned $\sigma = 9.16$) $\rightarrow$ `301` classes (`364,540` parameters).
* **Dataset & FPS:** `93,798` sequences (`89,883` across 300 ISL signs capped at 300/class via greedy Farthest Point Sampling `_fps_select` + `3,915` negatives; `65,659` train / `28,139` val); `118,114` total in consolidated Zenodo archive.
* **Held-Out 30% Val Split Metrics (`PyTorch models/model.pth`, `n=28,139`, `MEASURED`):**
  * **`93.37%`** overall accuracy (301 classes) | **`95.06%`** Macro F1 (`93.96%` P / `97.04%` R)
  * **`97.36%`** accuracy & **`97.19%`** Macro F1 across the 300 valid ISL signs (`97.96%` webcam, `81.25%` INCLUDE `MVI`)
* **Edge CPU Latency & Size (`Intel Core i5-1235U`, `N=1,000`, `MEASURED`):**
  * PyTorch CPU (11t): **`14.87 ms`** mean (`16.07 ms` p95)
  * ONNX FP32 (`1.77 MB` total): **`3.34 ms`** mean (`2.09 ms` 1-thread = **`478.5 FPS`**, **`4.45×–7.11×` speedup**)
  * ONNX INT8 (`1.29 MB`, **`27.4%` smaller** than ONNX FP32): **`4.11 ms`** mean (**`6.17 ms` p95**, **`3.62×` speedup**)

### Remove or Reword on Slides
* **Replace `94.13%` Acc / `95.81%` F1 / `98.33%` Acc** with the held-out 30% val figures (`93.37%` / `95.06%` F1 on 301 classes; `97.36%` / `97.19%` F1 on 300 signs), noting `94.13%` / `95.81%` came from `evaluate_robustness.py` over `92,519` unsplit samples (70% in training).
* **Reword "Shoulder-normalized"** $\rightarrow$ **"Wrist-centered palm-scale + nose/inter-ocular normalized"** (pose landmarks were intentionally excluded).
* **Remove "Statistical sequence alignment" (or clarify = uniform 20-frame resampling + proximity attention, NOT CTC/DTW).**
* **Disclose DANN & Scheduler state:** DANN + GRL and `CosineAnnealingWarmRestarts` are implemented in `model.py`/`train.py`, while `models/model.pth` was trained via single-split `ReduceLROnPlateau` with `num_domains=0` and source-domain tags (`webcam, MVI, cvae, unknown`).
* **Disclose TTA & Epenthesis state:** Baseline had passive entropy thresholding (`check_ood`) + hysteresis (`StablePredictor`, $\delta=0.10$) + **2-of-3** momentum voting (`PredictionMomentum`), whereas raw `__reject__` recall is `1.62%` and online TENT (`tent.py`) is a post-baseline extension.
* **Clarify "75% storage compression":** `75%` is theoretical `FP32 -> INT8` parameter bit-width reduction (`69.4%` vs AdamW-bloated `.pth`); true ONNX FP32 $\rightarrow$ INT8 disk reduction is **`27.4%`** (`1.77 MB -> 1.29 MB`), and re-exporting ONNX is needed to fix the `-5.60 pp` opset-18 accuracy drop.

---

## 5. Reproduction Commands & Open Limitations

```powershell
# Task 1: Held-out val split (28,139), confusion matrix PNG, and per-class CSV
.\venv\Scripts\python.exe -u audit_icmai\task1_eval_audit.py

# Task 1b: SHA256 + 5,060-D nearest-neighbor leakage audit & domain/manifest stats
.\venv\Scripts\python.exe -u audit_icmai\task1_leakage_and_domains.py

# Task 1c: Exact PyTorch per-domain val accuracy (webcam, MVI, cvae, unknown)
.\venv\Scripts\python.exe -u audit_icmai\pt_domain_and_onnx_diff.py

# Task 3: Latency benchmarks (N=1000), disk/param sizes, per-stage chart PNG, and ONNX FP32 vs INT8 val accuracy
.\venv\Scripts\python.exe -u audit_icmai\task3_benchmarks.py

# Abstract 15 Claims: Exact tensor shapes, learned sigma/temps, and 92,519 vs 28,139 Macro F1 recomputation
.\venv\Scripts\python.exe -u audit_icmai\verify_abstract_15.py

# Task A: Leakage-controlled accuracy (5,060-D cosine thresholds <0.99/<0.95/<0.90 + SHA256-mapped base stem disjointness)
.\venv\Scripts\python.exe -u audit_icmai\task_a_leakage_controlled.py

# Task B: Opset-17 dynamic-batch ONNX re-export, 28,139 val parity, dynamic INT8 quantization & N=1000 latency
.\venv\Scripts\python.exe -u audit_icmai\export_fix\run_export_fix.py

# Task C: Exact 1-epoch CPU wall-clock timing (train_one_epoch + validate) & 50-epoch runtime projection
.\venv\Scripts\python.exe -u audit_icmai\task_c_train_timing.py
```

**Limitations to Disclose:** (1) ~38%–53% exact/near-duplicate leakage across the random 70/30 sample split due to offline augmentation prior to splitting (`52.61%` of val has same-class `cos_sim >= 0.99`); (2) zero signer/session IDs in HDF5 metadata; (3) inactive DANN head (`num_domains=0`) in `models/model.pth`; (4) `1.62%` raw `__reject__` recall; (5) minimal-pair confusions (`his`/`him` `0%`, `good`/`nice` `18.9%`, `5`/`4` `35.6%`); (6) shipped `models/model.onnx` had a `-5.60 pp` PyTorch-to-ONNX opset-18 export accuracy drop (`93.37% -> 87.77%`) and static `batch=1` reshape node (**resolved in `audit_icmai/export_fix/` via `opset_version=17, dynamo=False`**); (7) latent `IndexError` in `src/training/train.py:480,511` when hybrid NPY negatives are indexed directly into `h5["features"]`; (8) per-epoch training curve logs `NOT FOUND`.

---

## 6. Follow-Up Audit: Tasks A, B, and C (`MEASURED`)

### 6.1 Task A — Leakage-Controlled Validation Accuracy (`audit_icmai/task_a_results.json`)

**Command Executed:**
```powershell
.\venv\Scripts\python.exe -u audit_icmai\task_a_leakage_controlled.py
```
**Method (`audit_icmai/task_a_leakage_controlled.py:151-333`):**
1. Evaluated `models/model.pth` on all `28,139` held-out validation samples (`seed=42`, `val_split=0.30`).
2. Computed exact maximum same-class cosine similarity between each validation sample and all same-class training samples (`65,659` total `train_idx`) in the `5,060`-D flattened position space (`20 frames × 253 features`, matching `cleanup_dataset_npy.py`).
3. Mapped **`89,883 / 89,883` (`100.00%`, `0` unmatched)** HDF5 samples back to their exact source `.npy` filenames in `assets/processed/` (and `assets/processed_del/`) via SHA256 digest of each `(20, 506)` float32 array, combined with the `3,915` direct `.npy` paths in `assets/processed_negatives/` (`28,139 / 28,139` val samples mapped).

#### Part A1: `5,060`-D Max Same-Class Cosine Similarity Subsets (`MEASURED`)

> **Note on Macro F1 when filtering removes entire classes:** At stricter thresholds (`< 0.99`, `< 0.95`, `< 0.90`), tightly clustered classes have `0` validation samples remaining (`300`, `296`, and `267` of `301` classes have support $>0$, respectively). Both **Present-Class Macro F1** (averaged over classes present in the subset) and **All-Labels Macro F1** (`labels=0..300` / `0..299` with `zero_division=0`, which assigns `0.0` to absent classes) are reported below.

| Val Subset | `n` (Total) | `n_signs` / `n_reject` | Active Classes (`301` / `300`) | 301-Class Acc (`MEASURED`) | 301 Macro F1 — Present (`All 301`) | 300-Sign Acc (`MEASURED`) | 300-Sign Macro F1 — Present (`All 300`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Held-Out Val (`all_val`)** | `28,139` | `26,965` / `1,174` (`4.17%` rej) | `301` / `300` | **`93.37%`** | **`95.06%`** (`95.06%`) | **`97.36%`** | **`97.19%`** (`97.19%`) |
| **Near-Duplicate (`max_sim >= 0.99`)** | `14,804` | `14,590` / `214` (`1.45%` rej) | `301` / `300` | **`97.65%`** | **`96.84%`** (`96.84%`) | **`99.07%`** | **`98.20%`** (`98.20%`) |
| **Filtered `max_sim < 0.99`** | **`13,335`** | `12,375` / `960` (`7.20%` rej) | `300` / `299` | **`88.61%`** | **`93.08%`** (`92.77%`) | **`95.35%`** | **`96.42%`** (`96.10%`) |
| **Filtered `max_sim < 0.95`** | **`9,245`** | `8,418` / `827` (`8.95%` rej) | `296` / `295` | **`86.12%`** | **`91.36%`** (`89.84%`) | **`94.39%`** | **`95.79%`** (`94.19%`) |
| **Filtered `max_sim < 0.90`** | **`5,988`** | `5,300` / `688` (`11.49%` rej) | `267` / `266` | **`82.80%`** | **`89.51%`** (`79.40%`) | **`93.30%`** | **`94.82%`** (`84.07%`) |

* **Key Takeaway:** Removing near-duplicates reduces **300-sign accuracy** modestly by **`-2.01 pp` at `< 0.99` (`97.36% -> 95.35%`)**, **`-2.97 pp` at `< 0.95` (`94.39%`)**, and **`-4.06 pp` at `< 0.90` (`93.30%`)** — demonstrating strong kinematic generalization on the 300 ISL signs even when all high-similarity samples are purged. Overall 301-class accuracy drops more steeply (`93.37% -> 82.80%`) primarily because diverse `__reject__` clips survive cosine filtering (`11.49%` of the `< 0.90` subset vs `4.17%` of full val), and raw `__reject__` recall is `1.62%`.

#### Part A2: Base Recording Stem Disjointness (`MEASURED`)

| Stem-Stripping Rule | `n` (Total) | `n_signs` / `n_reject` | Active Classes (`301` / `300`) | 301-Class Acc (`MEASURED`) | 301 Macro F1 — Present (`All 301`) | 300-Sign Acc (`MEASURED`) | 300-Sign Macro F1 — Present (`All 300`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strip `_aug` / `_merge` / `_mrg` — Disjoint (`(class, stem) ∉ train`)** | **`20,904`** | `20,126` / `778` | `301` / `300` | **`94.20%`** | **`94.98%`** (`94.98%`) | **`97.79%`** | **`97.18%`** (`97.18%`) |
| **Strip `_aug` / `_merge` / `_mrg` — Disjoint (`stem ∉ train` globally)** | **`20,688`** | `19,918` / `770` | `301` / `300` | **`94.57%`** | **`95.15%`** (`95.15%`) | **`98.18%`** | **`97.38%`** (`97.38%`) |
| **Strip `_aug` / `_merge` / `_mrg` — Overlapping (`(class, stem) ∈ train`)** | `7,235` | `6,839` / `396` | `301` / `300` | `90.96%` | `94.01%` (`94.01%`) | `96.08%` | `96.87%` (`96.87%`) |
| **Strip All Splice Tags to Root Clip ID (`webcam_<id>` / `MVI_<id>`) — Disjoint** | **`13,165`** | `12,852` / `313` | `300` / `299` | **`95.67%`** | **`93.94%`** (`93.63%`) | **`97.99%`** | **`95.73%`** (`95.41%`) |
| **Strip All Splice Tags to Root Clip ID — Overlapping** | `14,974` | `14,113` / `861` | `301` / `300` | `91.34%` | `94.50%` (`94.50%`) | `96.78%` | `97.39%` (`97.39%`) |

* **Why Filename Stem Stripping Alone Under-Detects Feature Leakage (`src/preprocessing/merge_augmentations.py:47-54, 385-418`):**
  1. `merge_augmentations.py:418` writes `f"{base}_{mode}_merge_{i}_{uuid}.npy"`, placing intermediate `{mode}` tags (`_crossfade_splice`, `_hybrid`, `_blend_then_noise`, `_proximity_only_swap`) *before* `_merge_`; stripping those root tags reduces stem-disjoint val samples from `20,904` to `13,165`.
  2. Each merged file splices host clip `a` with a random peer clip `b` (`bname = random.choice(npy_files)` at `line 385`), **whose stem is never recorded in the output filename**.
  3. `cvae_XXXX` synthetic files have distinct numbered stems per generated sample despite high cosine similarity, whereas `__reject__` clips frequently share stems (`861/1,174` overlap), pulling down accuracy on the stem-overlapping subset (`90.96%–91.34%`). Therefore, **the `5,060`-D cosine-filtered metrics (`Part A1`) are the stricter leakage-controlled benchmark**.

---

### 6.2 Task B — ONNX Opset-17 Export Fix, Val Parity & Dynamic INT8 (`audit_icmai/export_fix/export_fix_results.json`)

**Command Executed:**
```powershell
.\venv\Scripts\python.exe -u audit_icmai\export_fix\run_export_fix.py
```
**Artifacts Generated (Strictly in `audit_icmai/export_fix/`):**
* `audit_icmai/export_fix/model_opset17_fp32.onnx` (`1,467,696` bytes = `1.400 MiB` / `1.468 MB` decimal — self-contained single file, no `.onnx.data` sidecar)
* `audit_icmai/export_fix/model_opset17_int8.onnx` (`1,040,989` bytes = `0.993 MiB` / `1.041 MB` decimal)
* `audit_icmai/export_fix/export_fix_results.json`

**Root Cause of Shipped `models/model.onnx` Failure & Exact Fix:**
* In PyTorch `2.10.0+cpu`, `src/inference/export_onnx.py:116` invoked `torch.onnx.export(..., opset_version=18)` without `dynamo=False`, defaulting to the new `torch.export` dynamo exporter with dummy `batch=1`. That exporter (1) constant-folded `batch=1` into internal `Reshape` node `node_view_4` (`{1, 20, 4, 32}`), breaking `batch > 1`, (2) split weights into `model.onnx` + `model.onnx.data` (`1.772 MiB`), and (3) introduced a `2.06` max logit error that degraded held-out val accuracy by **`-5.60 pp` (`93.37% -> 87.77%`)**.
* Re-exporting `models/model.pth` via `torch.onnx.export(..., opset_version=17, dynamo=False)` with dummy `batch=2` (`audit_icmai/export_fix/run_export_fix.py:76-91`) **succeeded cleanly on the first attempt**:
  * **Dynamic Batch Axis Verified (`MEASURED`):** `batch = 1, 4, 64, 128` all execute cleanly (`max_abs_logit_diff` vs PyTorch: `9.54e-6` at `B=1`, `3.24e-5` at `B=4`, `8.77e-5` at `B=64`, `8.39e-5` at `B=128`).

| Model Variant | Disk Size (`MEASURED`) | Held-Out Val Acc (`301` / `300` signs, `n=28,139`) | Macro F1 (`301` / `300`) | Max / Mean `|Logit Diff|` vs PyTorch | Argmax Parity vs PyTorch | Latency `N=1,000` (50 warm-up excl.) — ORT Auto (`1-Thread`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (`models/model.pth`)** | `4.199 MiB` (`1.415 MiB` weights-only) | **`93.37%`** / **`97.36%`** | **`95.06%`** / **`97.19%`** | `0.0` (ref) | `100.00%` (ref) | `14.87 ms` mean / `14.58 ms` med / `16.07 ms` p95 (11t) |
| *Old Shipped ONNX FP32 (`opset 18`)* | *`1.772 MiB` (`2` files)* | *`87.77%` / `91.42%`* | *`89.84%` / `91.90%`* | *`2.06` max* | *— (`B=1` locked)* | *`3.34 ms` mean / `2.96 ms` med / `5.97 ms` p95 (`2.09 ms` 1t)* |
| *Old Shipped ONNX INT8 (`opset 18`)* | *`1.287 MiB`* | *`87.57%` / `91.22%`* | *`89.66%` / `91.73%`* | *—* | *— (`B=1` locked)* | *`4.11 ms` mean / `3.81 ms` med / `6.17 ms` p95* |
| **Fixed ONNX Opset-17 FP32 (`export_fix/`)** | **`1.400 MiB` (`1,467,696 B`)** | **`93.37%`** / **`97.36%`** | **`95.06%`** / **`97.19%`** | **`1.20e-4`** / **`2.03e-6`** | **`100.00%`** (`28,139/28,139`) | **`2.47 ms` mean / `2.37 ms` med / `2.91 ms` p95** (**`1.87 ms` mean / `1.66 ms` med / `2.71 ms` p95** at 1t = **`534.7 FPS`, `7.95×` speedup**) |
| **Fixed ONNX Opset-17 INT8 (`export_fix/`)** | **`0.993 MiB` (`1,040,989 B` = `1.041 MB`)** | **`93.00%`** / **`96.96%`** | **`94.71%`** / **`96.80%`** | `19.28` / `0.290` | **`97.91%`** (`-0.37 pp` acc delta) | **`2.97 ms` mean / `2.96 ms` med / `3.54 ms` p95** (`3.49 ms` mean / `3.15 ms` med / `4.90 ms` p95 at 1t = **`5.00×` speedup**) |

* **Reconciliation of `README.md:45` (`4.2 MB -> 1.05 MB` `STATED`):** Fixed Opset-17 INT8 is **`1,040,989` bytes (`1.041 MB` decimal / `0.993 MiB`)**, matching `README.md:45`'s `1.05 MB` figure and yielding a **`76.36%` reduction vs. the `4.40 MB` (`4.20 MiB`) `models/model.pth` checkpoint** (which includes AdamW state), whereas true **Opset-17 ONNX FP32 $\rightarrow$ INT8 disk reduction is `29.07%`** (`1,467,696 B -> 1,040,989 B`, ratio `0.7093`).

---

### 6.3 Task C — Single-Epoch Wall-Clock Time & `50`-Epoch Projection (`audit_icmai/task_c_results.json`)

**Command Executed:**
```powershell
.\venv\Scripts\python.exe -u audit_icmai\task_c_train_timing.py
```
**Hardware & Training Configuration (`MEASURED`):**
* **Machine:** `12th Gen Intel(R) Core(TM) i5-1235U`, 10 physical / 12 logical cores, `15.71 GB` RAM, Windows 11, CPU-only, `torch_threads = 11`, `batch_size = 8`, `num_workers = 0`, Mixup (`alpha=0.3, p=0.5`), `AdamW(lr=3e-4, weight_decay=1e-3)`, `CrossEntropyLoss(label_smoothing=0.05, class_weights)`, `clip_grad_norm_(1.0)`.
* **Latent Repo Bug Uncovered in `src/training/train.py:480, 511`:** `_BalancedAugSubset.__getitem__` and `_PlainSubset.__getitem__` execute `self.parent.h5["features"][real_idx].copy()` whenever `self.parent.use_hdf5` is `True`, without checking `real_idx < self.parent.num_hdf5_samples` (`89,883`). When hybrid NPY `__reject__` samples (`89,883..93,797`) are drawn, `train.py` raises `IndexError: Index (93214) out of range for (0-89882)`. (`ContinuousDataset` in `src/train_continuous.py:51` avoids this by calling `self.base_dataset[real_idx]`; `audit_icmai/task_c_train_timing.py:32-69` subclasses both wrappers read-only with the bounds check to time the exact `train_one_epoch` and `validate` functions without touching `src/`.)

| Metric | Value | Label | Source / Notes |
| :--- | :---: | :---: | :--- |
| **Dataset + DataLoader Initialization** | **`6.91 s`** | **`MEASURED`** | Hybrid `dataset.h5` (`89,883`) + `processed_negatives` (`3,915`) + stratified split + oversampling |
| **1 Full Training Pass (`train_one_epoch`)** | **`1,163.74 s` (`19.40 min`)** | **`MEASURED`** | `65,741` oversampled train samples (`8,218` batches of `8`; **`141.61 ms/batch`**) |
| **1 Full Validation Pass (`validate`)** | **`90.65 s` (`1.51 min`)** | **`MEASURED`** | `28,139` val samples (`3,518` batches of `8`; **`25.77 ms/batch`**) |
| **Total Wall-Clock Time for `1` Complete Epoch (`train + val`)** | **`1,254.38 s` (`20.91 min` / `20m 54.4s`)** | **`MEASURED`** | Exact end-to-end single-epoch wall-clock runtime on this CPU |
| **Estimated Wall-Clock Time for `50` Epochs (`train.py` setup)** | **`62,719.1 s` (`1,045.3 min` / `17.42 hours`)** | **`MEASURED` × 50** | `50 × 1,254.38 s` (`~17 h 25 min` without early stopping) |
| **Extrapolated `1` Epoch / `50` Epochs for `train_continuous.py` (Phase 1)** | **`1,653.66 s` (`27.56 min`) / `22.97 hours`** | **Extrapolated from `MEASURED`** | Adds `30,000` synthetic transitions (`86,659` train + `37,139` val samples; excludes Phase 2 10-epoch archived fine-tuning) |
| **Legacy Epoch Execution Time in `README.md:47`** | `18.28 s` (`98.58 s -> 18.28 s`) | **`STATED`** | **`68.62×` faster than current 301-class CPU epoch** (`README.md:37,47` was recorded on an Intel Core i7 11th Gen with an earlier smaller dataset/model configuration) |
