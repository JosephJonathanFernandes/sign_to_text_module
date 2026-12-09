# 04 — Experimental Investigation & Complete Results Reconstruction

Every experiment present in the repository (`results_v2/`, `results/`, `benchmarks/`, `repro_audit/`) and executed during the forensic verification campaign (`audit_icmai/`) is reconstructed below from code, checkpoints, and JSON logs. No experimental figure is assumed or invented; every metric is labeled **MEASURED** (verified by running inference/training against `assets/dataset.h5`, `data/processed_negatives/`, and `models/`) or **LOGGED** (historical output file in repo).

---

## Summary Reference Table: Which Numbers Are Safe to Defend?

| Metric | Legacy Reported Number (Contaminated / Buggy) | Clean Verified Held-Out Number (`seed=42`, `n=28,139`) | Source Audit File |
| :--- | :--- | :--- | :--- |
| **300-Sign Lexical Accuracy** | `98.33%` (conf-filtered full dataset, `n=87,684`) | **`97.36%`** (`26,253 / 26,965`, Macro F1 **`97.19%`**) | `audit_icmai/task1_results.json` |
| **301-Class Accuracy (with `__reject__`)** | `94.13%` (full dataset `n=92,519`, Macro F1 `95.81%`) | **`93.37%`** (`26,272 / 28,139`, Macro F1 **`95.06%`**) | `audit_icmai/task1_results.json` |
| **Leakage-Controlled 300-Sign Acc ($\max\cos < 0.95$)** | *Not previously measured* | **`94.39%`** (`7,946 / 8,418`, `295` classes) | `audit_icmai/task_a_results.json` |
| **Leakage-Controlled 300-Sign Acc ($\max\cos < 0.90$)** | *Not previously measured* | **`93.30%`** (`5,347 / 5,731`, `288` classes) | `audit_icmai/task_a_results.json` |
| **Stem-Disjoint 300-Sign Acc** | *Not previously measured* | **`97.99%`** (`12,594 / 12,852`) | `audit_icmai/task_a_results.json` |
| **Real `__reject__` Recall (`argmax` vs `t=0.7`)** | `1.88%` (full dataset `73 / 3,875`) | **`1.62%`** (`19 / 1,174` raw) $\to$ **`71.21%`** (`t=0.7`, `3.63%` false-rej) | `audit_icmai/reject_threshold_heldout.json` |
| **Fine-Tuned Stem-Disjoint `__reject__` Recall** | *Not previously measured* | **`74.44%`** (`NODANN` 3-ep) / **`84.66%`** (`DANN` 3-ep) on `n=313` | `audit_icmai/reject_finetune_check.json` |
| **Proximity Bias Knockout ($\sigma: 9.16 \to 10^6$)** | *Unablated in paper* | **`97.36% -> 97.36%`** (`-0.0037 pp`, `17 / 28,139` flips) | `audit_icmai/proximity_knockout_results.json` |
| **ONNX FP32 / INT8 Held-Out 301-Class Acc** | `87.77%` / `87.64%` (shipped opset-18 dynamo bug!) | **`93.37%`** (FP32 opset-17, `100%` parity) / **`93.00%`** (INT8 opset-17) | `audit_icmai/export_fix/export_fix_results.json` |
| **Model Disk Footprint (FP32 $\to$ INT8)** | `4.20 MiB (.pth w/ AdamW) -> 0.99 MiB` (`76.4%`) | **`1.400 MiB` (clean FP32 ONNX) $\to$ `0.993 MiB` (clean INT8, `29.1%`)** | `audit_icmai/export_fix/export_fix_results.json` |
| **CPU Neural Latency (i5-1235U, `batch=1`)** | `14.87 ms` PyTorch / `2.27 ms` buggy INT8 | **`1.87 ms` FP32 (`1t`) / `2.47 ms` FP32 (`auto`) / `2.97 ms` INT8 (`auto`)** | `audit_icmai/export_fix/export_fix_results.json` |
| **MediaPipe Extraction Latency (i5-1235U)** | `65.82 ms` uncached (`~15 FPS`) | **`16.73 ms`** with 1-in-5 face caching (`~51 FPS` w/ neural) | `benchmarks/benchmark_results.json` |

---

## Experiment 1: Train/Validation Splitting, Legacy Full-Corpus Contamination & Checkpoint Provenance

- **Hypothesis:** Stratified `70/30` splitting (`_disjoint_stratified_split`, `seed=42`) evaluates generalization on unseen validation samples, and legacy scripts (`evaluate_robustness.py`, `generate_report_metrics.py`) reflect validation performance.
- **Methodology:**
  1. Inspected `scripts/evaluate_robustness.py` (which produced `results_v2/FINAL_REPORT.md`) and `scripts/generate_report_metrics.py` (which produced `Paper/metrics_summary.json`).
  2. Reconstructed the exact `seed=42`, `val_split=0.30` stratified split from `src/training/train.py:183-218` over `93,798` total samples (`89,883` HDF5 signs + `3,915` NPY negatives $\to$ `65,659` train / `28,139` held-out: `26,965` signs + `1,174` rejects) in `audit_icmai/run_audit_part1.py`.
  3. Reconciled `ckpt["val_acc"] = 83.10301682191019` saved inside `models/model.pth` (`epoch=50`) via `audit_icmai/dann_ablation/measure_cont_and_reconcile.py`.
- **Observed Results (MEASURED & LOGGED):**
  - `evaluate_robustness.py` did **not** split the dataset; it ran inference over **`92,519` clips** (~`70%` of which were training samples!), reporting **`94.13%` 301-class accuracy** and **`95.81%` Macro F1**.
  - `generate_report_metrics.py` likewise evaluated the unsplit corpus and filtered to high-confidence kept predictions (`87,684` clips), reporting **`98.33%` accuracy**.
  - On the **strictly disjoint `seed=42` held-out set (`28,139` clips)**, `models/model.pth` achieves:
    - **301-Class Accuracy:** **`93.3651%`** (`26,272 / 28,139`), **Macro F1:** **`95.06%`** (`0.9506`).
    - **300-Sign Lexical Accuracy (excluding `1,174` true rejects):** **`97.3595%`** (`26,253 / 26,965`), **300-Sign Macro F1:** **`97.19%`** (`0.9719`), **Top-5 Accuracy:** **`99.54%`**.
  - **Exact Provenance of `ckpt["val_acc"] = 83.1030%`:** Matches `src/train_continuous.py` Phase 1 validation set of **`35,965` clips** (`26,965` held-out HDF5 signs + `9,000` synthetic 2-sign splice transitions): `26,253` correct signs (`97.36%`) + `3,635` correct synthetic transitions (`40.39%` of `9,000`) = **`29,888 / 35,965 = 83.10301682191019%`** to 14 decimal places!
- **Interpretation:** Legacy `94.13%` / `98.33%` numbers suffer from train-in-eval contamination, though true held-out 300-sign accuracy (`97.36%`) remains high—subject to offline augmentation leakage examined in Experiment 2.
- **Limitations:** No per-epoch training log file for the 50-epoch run of `models/model.pth` was saved in `logs/`.
- **Verdict:** **Rejects** the validity of legacy full-corpus metrics (`94.13%` / `98.33%`); **establishes** `97.36%` (300-sign) and `93.37%` (301-class) as the true `seed=42` held-out baseline.

---

## Experiment 2: Offline Augmentation Leakage, Near-Duplicate Cosine Filtering & Stem-Disjoint Evaluation

- **Hypothesis:** Because `merge_augmentations.py` and `balance_dataset.py` wrote `_aug`, `_merge`, and `_mrg` files into `data/processed_balanced/` *before* `compile_hdf5.py` built `assets/dataset.h5`, random stratified splitting leaks derived variants of the same recording across train and held-out sets, inflating accuracy.
- **Methodology (`audit_icmai/task_a_leakage_controlled.py`):**
  1. Computed exact SHA-256 hashes of all `93,798` `(20, 506)` tensors.
  2. Computed exact maximum same-class cosine similarity in flattened `5,060-D` L2-normalized feature space between every held-out clip $\mathbf{u} \in \mathcal{D}_{\text{val}}$ and all training clips of the same class $\mathcal{D}_{\text{train}, y}$:
     $$s_{\max}(\mathbf{u}) = \max_{\mathbf{v} \in \mathcal{D}_{\text{train}, y}} \frac{\langle \mathbf{u}, \mathbf{v} \rangle}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$
  3. Evaluated `models/model.pth` on progressively stricter similarity cutoffs ($s_{\max} < 0.99, 0.95, 0.90$) and on a **root-stem disjoint subset** (stripping `_aug\d*`, `_merge\d*`, `_mrg\d*`, and splice tags so `(class, base_stem)` has zero overlap with train).
- **Observed Results (MEASURED, `audit_icmai/task_a_results.json`):**

  | Held-Out Subset | Total Clips | Valid Sign Clips | Classes Covered | 300-Sign Accuracy | 301-Class Accuracy |
  | :--- | ---: | ---: | ---: | ---: | ---: |
  | **Full Held-Out (`seed=42`)** | `28,139` | `26,965` | `300 / 300` | **`97.36%`** (`26,253`) | **`93.37%`** (`26,272`) |
  | **Root-Stem Disjoint** | `13,165` | `12,852` | `300 / 300` | **`97.99%`** (`12,594`) | **`95.67%`** (`12,595`) |
  | **Cosine Filtered ($s_{\max} < 0.99$)** | `15,829` | `14,769` | `300 / 300` | **`95.35%`** (`14,082`) | **`88.99%`** (`14,086`) |
  | **Cosine Filtered ($s_{\max} < 0.95$)** | `9,369` | `8,418` | `295 / 300` | **`94.39%`** (`7,946`) | **`84.88%`** (`7,952`) |
  | **Cosine Filtered ($s_{\max} < 0.90$)** | `6,554` | `5,731` | `288 / 300` | **`93.30%`** (`5,347`) | **`81.69%`** (`5,354`) |

  - **Duplicate & Near-Duplicate Prevalence:** **`48.73%`** of dataset tensors share exact/near-identical SHA-256 lineage from balancing/oversampling, and **`45.2%`** of held-out signs (`12,196 / 26,965`) have a same-class training neighbor with cosine similarity $\ge 0.99$!
  - **Why Root-Stem Disjointness (`97.99%`) Is Higher Than Cosine Filtering (`93.30%`):** Inspection of `src/preprocessing/merge_augmentations.py:132-135` revealed that 2-clip linear blends (`0.5*a + 0.5*b`) name the output file `f"{stem_a}_mrg{k}.npy"`, recording **only donor `a`'s stem** and hiding donor `b`! Furthermore, sequential webcam takes (`webcam_001.npy`, `webcam_002.npy`) have distinct filename stems despite being recorded seconds apart by the same signer in the same seat. Feature-space cosine filtering ($s_{\max} < 0.90$) catches both hidden donor `b` blends and back-to-back webcam takes.
- **Interpretation:** Offline augmentation before splitting inflated 300-sign accuracy by **$\sim 4.06\text{ pp}$** (`97.36%` vs `93.30%` at $s_{\max} < 0.90$). Crucially, retaining **`93.30%` accuracy across `288` classes (`5,731` genuinely distinct trajectories)** proves the model learned real sign representations rather than purely memorizing identical arrays.
- **Limitations:** Even at $s_{\max} < 0.90$, clips still come from the same mixed pool of signers (not signer-independent).
- **Verdict:** **Supports** the hypothesis that pre-split augmentation inflated raw held-out accuracy by `~4.1 pp`, while **confirming** substantial residual recognition capability (`93.30%`) after strict feature-similarity pruning.

---

## Experiment 3: Reject-Class Failure Diagnosis, Confidence-Threshold Sweep & Real-Negative Fine-Tuning

- **Hypothesis:** (a) Confidence thresholding ($\hat{y} = \text{\_\_reject\_\_}$ OR $\max_c p_c < t$) can recover open-set/non-sign rejection on `models/model.pth` without retraining; (b) exposing the model to real NPY negatives during fine-tuning fixes the `train_continuous.py:109` omission bug even on stem-disjoint negatives.
- **Methodology:**
  1. Swept $t \in \{0.0, 0.5, 0.6, 0.7, 0.8, 0.9\}$ across all `28,139` held-out clips (`1,174` real NPY negatives across 23 categories + `26,965` valid signs) in `audit_icmai/reject_threshold_sweep.py`.
  2. Evaluated 3-epoch fine-tuned checkpoints (`nodann_best.pth`, `dann_best.pth`, trained with real NPY negatives included) on full held-out (`1,174` rejects) and strictly **stem-disjoint** held-out (`313` rejects) in `audit_icmai/reject_finetune_check.json`.
- **Observed Results (MEASURED):**

  | Threshold $t$ on `models/model.pth` | Reject Recall (`/ 1,174`) | Reject Precision | Valid Signs Wrongly Rejected (`/ 26,965`) | 300-Sign Acc on Kept Valid Signs | Effective 301-Class Acc |
  | :--- | ---: | ---: | ---: | ---: | ---: |
  | **$t = 0.0$ (`argmax` only)** | **`1.62%`** (`19`) | `95.00%` | **`0.004%`** (`1`) | `97.36%` | `93.37%` |
  | **$t = 0.50$** | **`58.18%`** (`683`) | `60.44%` | **`1.66%`** (`447`) | `98.32%` | **`95.09%`** |
  | **$t = 0.60$** | **`64.99%`** (`763`) | `47.81%` | **`3.09%`** (`833`) | `99.02%` | `94.67%` |
  | **$t = 0.70$** | **`71.21%`** (`836`) | `46.04%` | **`3.63%`** (`980`) | `99.28%` | `94.66%` |
  | **$t = 0.80$** | **`77.60%`** (`911`) | `45.48%` | **`4.05%`** (`1,092`) | `99.43%` | `94.66%` |
  | **$t = 0.90$** | **`85.18%`** (`1,000`) | `42.39%` | **`5.04%`** (`1,359`) | `99.66%` | `94.25%` |

  - **23-Category Held-Out Reject Breakdown at $t = 0.70$ (`epenthesis_filters_results.json`):**
    - *True non-sign motion/background categories reject strongly:* `random_hand_movement` **`94.92%`** (`56/59`), `idle` **`87.14%`** (`61/70`), `tracking_failure` **`80.30%`** (`53/66`), `other_people` **`77.27%`** (`34/44`), `transitions` **`77.19%`** (`44/57`), `partial_hands` **`73.91%`** (`51/69`), `face_touch` **`71.79%`** (`28/39`), `pointing` **`69.01%`** (`49/71`), `gestures` **`65.57%`** (`40/61`), `wave` **`64.81%`** (`35/54`).
    - *Out-of-vocabulary / archived lexical sign folders inside `processed_negatives/` confuse with visually related in-vocabulary signs:* `nice` **`35.00%`** (top predicted sign: `beautiful`), `tall` **`55.00%`** (`fan`), `strong` **`57.14%`** (`poor`), `new` **`59.46%`** (`new` — actually an in-vocabulary overlap!), `good_morning` **`60.71%`** (`morning`), `good_afternoon` **`66.67%`** (`afternoon`).
  - **3-Epoch Real-Negative Fine-Tune (`reject_finetune_check.json`):**
    - Raw `argmax` reject recall on full held-out (`1,174`) jumps from **`1.62% -> 82.88%`** (`NODANN`, precision `86.26%`, 300-sign acc `97.49%`) and **`85.52%`** (`DANN`, precision `83.18%`, 300-sign acc `97.33%`).
    - On strictly **stem-disjoint** negatives (`n = 313`), raw `argmax` reject recall jumps from **`0.32%` (`1/313`) $\to$ `74.44%` (`233/313`, `NODANN`) / `84.66%` (`265/313`, `DANN`)**, reaching **`92.33%` / `95.21%`** when combined with $t = 0.70$!
- **Interpretation:** `models/model.pth` has well-separated confidence distributions (valid signs median $p_{\max} = 0.9841$ vs true rejects median $p_{\max} = 0.3851$), making $t \in [0.5, 0.7]$ an effective zero-retraining patch, while fixing `train_continuous.py:109` fixes raw `argmax` rejection directly. Also, `data/processed_negatives/` mixes true non-signs (`10` motion/bg folders) with `13` archived/OOV lexical sign folders (including `new`, which collides with in-vocabulary class `new`!).
- **Limitations:** Fine-tuned checkpoints were run for 3–8 epochs in `audit_icmai/`, not deployed to `models/model.pth` (per zero-repo-edit rule).
- **Verdict:** **Supports** both hypotheses.

---

## Experiment 4: Synthetic Continuous-Stream Epenthesis & Temporal Filter Knockout

- **Hypothesis:** Cascading confidence rejection (`Variant B`), `PredictionMomentum` (`Variant C`), `StablePredictor` hysteresis (`Variant D`), and `SentenceBuilder` (`Variant E`) progressively reduces movement epenthesis insertions and raises exact 2-sign `[A, B]` recognition accuracy over raw per-window `argmax` (`Variant A`).
- **Methodology (`audit_icmai/run_epenthesis_audit.py`):**
  - Sampled only leakage-controlled held-out valid signs ($s_{\max} < 0.95$: `8,418` clips, `94.39%` isolated accuracy) and constructed **2,000 synthetic continuous streams** with velocity recomputed after concatenation (`preprocess.py:920-934`) and evaluated with a 20-frame stride-1 sliding window (`api/app.py:580, 700`):
    - **Type (i) (`1,000` streams, `60` frames = `41` windows):** `20f Sign A + 20f real held-out __reject__` (sampled from `186` held-out clips in `{idle: 70, random_hand_movement: 59, transitions: 57}`) `+ 20f Sign B`.
    - **Type (ii) (`1,000` streams, `50` frames = `31` windows):** `20f Sign A + 10f linear 253-D position crossfade + 20f Sign B`.
- **Observed Results (MEASURED, `audit_icmai/epenthesis_filters_results.json`):**

  | Filter Variant | Type (i) Exact `[A,B]` | Type (i) Ins / Del / Sub | Type (i) Pure Trans False-Sign | Type (i) Med `B` Latency | Type (ii) Exact `[A,B]` | Type (ii) Ins / Del / Sub | Type (ii) Centered Spurious `∉{A,B}` |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | **`A`: Raw `argmax`** | `0.40%` | `5.960 / 0.000 / 0.089` | `92.90%` | `10.0f` (`+0.0`) | `25.30%` | `1.906 / 0.002 / 0.072` | `28.28%` |
  | **`B(0.5)`: `argmax` + $t<0.5$** | `26.20%` | `1.246 / 0.020 / 0.107` | `21.50%` | `11.0f` (`+1.0`) | `58.90%` | `0.470 / 0.017 / 0.087` | `5.96%` |
  | **`B(0.7)`: `argmax` + $t<0.7$** | `41.80%` | `0.696 / 0.070 / 0.094` | `13.00%` | `12.0f` (`+2.0`) | `65.40%` | `0.277 / 0.068 / 0.077` | `3.55%` |
  | **`C(0.5)`: `B(0.5)` + `Momentum(2/3)`** | **`42.10%`** | `0.620 / 0.070 / 0.104` | **`12.80%`** | `12.0f` (`+2.0`) | **`67.80%`** | `0.227 / 0.068 / 0.077` | `3.60%` |
  | **`C(0.7)`: `B(0.7)` + `Momentum(2/3)`** | **`51.00%`** | `0.449 / 0.070 / 0.103` | **`12.80%`** | `12.0f` (`+2.0`) | **`71.00%`** | `0.181 / 0.068 / 0.077` | `3.53%` |
  | **`D(0.5)`: `C(0.5)` + `StablePredictor`** | **`0.70%`** | `0.993 / 0.011 / 0.496` | `100.0%*` (holds `A`!) | `16.0f` (`+7.0`) | **`2.90%`** | `0.971 / 0.005 / 0.460` | `2.00%` |
  | **`E(0.5)`: `D(0.5)` + `SentenceBuilder(8f)`** | **`5.40%`** | **`0.006` / `1.077` / `0.181`** | `0.00%` new words | `18.0f` (`+12.0`) | **`7.50%`** | **`0.000` / `0.839` / `0.163`** | `0.00%` |

- **Interpretation:**
  1. Raw `argmax` suffers catastrophic epenthesis (**`5.96` spurious word insertions per 2-sign stream**, `302.5%` WER on Type i).
  2. Confidence rejection + active 2-of-3 `PredictionMomentum` (`Variant C`) eliminates **`89.6%` of insertions** (`5.96 -> 0.62`) and boosts exact sequence accuracy **`105×`** (`0.40% -> 42.10%` at $t=0.5$; `51.00%` at $t=0.7$) with only **`+2.0` frames** (`67 ms`) of added latency.
  3. **Unexpected Bug Revealed:** Adding `StablePredictor` (`Variant D`) **destroys** sequence recognition (`42.10% -> 0.70%`, cutting Sign `B` emission from `91.3%` to `52.0%`) because its non-decaying peak confidence latch (`min(max(cur+0.10, cur*1.10), 0.98)`) locks onto Sign `A` at `0.98` and refuses to switch to Sign `B`! `SentenceBuilder` (`Variant E`) further cuts insertions to virtually **zero** (`0.006` / `0.000`), but inherits `StablePredictor`'s deletions plus an 8-frame end-of-stream commit delay (`355–369` streams had `B` pending unflushed at clip end).
- **Limitations:** Synthetic concatenation of isolated clips does **not** capture natural co-articulation or prosodic timing of real continuous ISL signing.
- **Verdict:** **Partially supports, partially refutes**—strongly **supports** confidence rejection + `PredictionMomentum`, **refutes** `StablePredictor`'s current non-decaying hysteresis rule.

---

## Experiment 5: Test-Time Proximity Attention Knockout

- **Hypothesis:** `HybridAttention` heads `2` and `3` rely on the Gaussian face-proximity log-bias $-d_t^2 / (2\sigma^2)$ to down-weight low-hand/rest frames and achieve high sign accuracy.
- **Methodology (`audit_icmai/test_time_proximity_knockout.py`):** Cloned `models/model.pth` (`attention.sigma = 9.163512`) to `audit_icmai/model_nobias.pth` with `attention.sigma = 1.0e6` (making $-d_t^2 / (2\sigma^2) \ge -1.7 \times 10^{-9} \approx 0$ across all frames while leaving all other `364,539` parameters identical), and evaluated both on all `28,139` held-out samples.
- **Observed Results (MEASURED, `audit_icmai/proximity_knockout_results.json`):**
  - **300-Sign Accuracy:** `97.3595%` (`26,253 / 26,965`) $\to$ **`97.3558%`** (`26,252 / 26,965`), $\Delta = \mathbf{-0.0037\text{ pp}}$ (`-1` sample).
  - **301-Class Accuracy:** `93.3651%` (`26,272 / 28,139`) $\to$ **`93.3615%`** (`26,271 / 28,139`), $\Delta = \mathbf{-0.0036\text{ pp}}$ (`-1` sample).
  - **Prediction Stability:** Only **`17 / 28,139` (`0.060%`)** top-1 predictions changed (`8` valid signs: `4` broke, `3` fixed, `1` wrong-to-wrong; `9` true rejects flipped between two wrong sign labels). Mean absolute logit shift across all $28,139 \times 301$ entries was **`0.0451`** (max `2.585`).
- **Interpretation:** Because $d_t$ is the unnormalized 63-coordinate norm (mean `8.96`, max `58.51`), training expanded $\sigma$ from $0.15 \to 9.1635$ and head temperatures $\tau_2, \tau_3 \to 2.33, 2.71$ ($\sigma_{\text{eff}} \approx 14.5$), flattening the Gaussian kernel so the trained model no longer relies on the additive bias at test time.
- **Limitations:** A test-time knockout is **not** a retraining-from-scratch ablation; it remains unknown whether the strong early-epoch proximity gradient ($\sigma_{\text{init}} = 0.15$) shaped early hidden representations during Epoch 1–5.
- **Verdict:** **Rejects** test-time functional dependence on the proximity bias in `models/model.pth`.

---

## Experiment 6: Domain-Decodability Probe & Controlled DANN Fine-Tuning (3-Epoch Unweighted & 8-Epoch Class-Weighted)

- **Hypothesis:** (D1) Without DANN, `models/model.pth`'s 128-D pooled features retain recording-source domain information (`{cvae, webcam, unknown, MVI}`); (D2) enabling the DANN Gradient Reversal Layer reduces domain decodability and improves minority-domain accuracy (`MVI`, `unknown`, `cvae`).
- **Methodology:**
  1. **Task D1 (`audit_icmai/run_domain_decodability_probe.py`):** Extracted 128-D pooled context vectors $\mathbf{c}$ (`outputs["features"]`) for all `93,798` samples (`65,659` train / `28,139` held-out; `3,915` NPY negatives labeled `webcam`, plus HDF5-only check on `89,883`), standardized on train, and trained `LogisticRegression(class_weight='balanced', C=1.0, max_iter=1000)`.
  2. **Task D2 v1 (`audit_icmai/dann_finetune/dann_finetune_3ep.py`):** Controlled 3-epoch fine-tune from `models/model.pth` (`seed=42`, `lr=1e-4`, same batch order, real NPY negatives included): `NODANN` (`num_domains=0`) vs `DANN` (`num_domains=4`, unweighted domain CE, Ganin $\lambda_p$ schedule).
  3. **Task D2 v2 (`audit_icmai/dann_finetune_v2/dann_finetune_v2_8ep.py`):** Controlled 8-epoch fine-tune (`5.50 h` wall-clock) using **inverse-frequency domain weights** (`cvae=63.623, webcam=0.257, unknown=22.182, MVI=21.770`) over the 4 domains.
- **Observed Results (MEASURED):**
  - **D1 Linear Probe on `models/model.pth` (`domain_decodability_probe.json`):**
    - **Held-Out 4-Domain Balanced Accuracy:** **`77.79%`** (`94.13%` overall; uniform chance = `25.00%`; HDF5-only excluding NPY negatives = **`79.65%`**).
    - **Per-Domain Recall:** `cvae` **`96.64%`** (`115/119`), `webcam` **`94.90%`** (`25,997/27,395`), `MVI` **`60.75%`** (`195/321`), `unknown` **`58.88%`** (`179/304`; `MVI` and `unknown` are both external INCLUDE video subsets and mainly confuse with each other).
  - **D2 v1 (3-Epoch Unweighted) & D2 v2 (8-Epoch Inverse-Freq Weighted) Comparison:**

    | Metric (Held-Out `28,139`) | `model.pth` Baseline | 3-Ep `NODANN` | 3-Ep `DANN` (Unweighted) | 8-Ep `NODANN` | 8-Ep `DANN` (Inv-Freq Weighted) |
    | :--- | ---: | ---: | ---: | ---: | ---: |
    | **301-Class Accuracy** | `93.37%` | **`96.88%`** | `96.84%` (`-0.04 pp`) | **`97.01%`** | `96.61%` (`-0.40 pp`) |
    | **300-Sign Accuracy** | `97.36%` | **`97.49%`** | `97.33%` (`-0.16 pp`) | **`97.71%`** | `97.20%` (`-0.51 pp`) |
    | **Leakage-Ctrl $\cos < 0.90$ (300-Sign)** | `93.30%` | `92.70%` | `92.75%` (`+0.05 pp`) | **`93.42%`** | `91.85%` (`-1.57 pp`) |
    | **`webcam` 300-Sign Acc (`n=26,221`)** | `97.96%` | `98.02%` | `97.88%` | **`98.21%`** | `98.04%` (`-0.17 pp`) |
    | **`MVI` 300-Sign Acc (`n=320–321`)** | `81.25%` | `82.50%` | `81.56%` | **`82.35%`** | **`65.81%` (`-16.54 pp`!)** |
    | **`unknown` 300-Sign Acc (`n=304–319`)** | `72.14%` | `78.95%` | `77.63%` | **`74.64%`** | **`55.00%` (`-19.64 pp`!)** |
    | **`cvae` 300-Sign Acc (`n=105–119`)** | `55.24%` | `59.66%` | `56.30%` | **`58.10%`** | **`39.05%` (`-19.05 pp`!)** |
    | **Post-Run 128-D Domain Probe Bal Acc** | `77.79%` | `78.78%` | `76.26%` (`-2.52 pp`) | `77.60%` | `76.93%` (`-0.67 pp`) |

- **Interpretation:**
  - **D1 Confirmed:** High domain decodability (`77.79%` vs `25%` chance) proves 128-D features encode strong recording-source signatures (camera framing, landmark jitter, synthetic smoothness). *(Note: High decodability alone does **not** prove DANN would improve sign accuracy.)*
  - **D2 Null (Unweighted) & Negative (Weighted) Diagnostic Discovery:** Under extreme domain skew (`97.33%` `webcam`), unweighted DANN lets the discriminator predict `webcam` everywhere (`97.36%` raw acc, `25.0%` balanced acc), sending near-zero adversarial signal. Worse, under inverse-frequency class-weighted CE at `batch_size = 8`, `80.5%` of mini-batches are pure `webcam` where PyTorch's mean-reduction weight cancels out ($w_w \ell / w_w = \ell$), keeping the discriminator collapsed (`25.0%` balanced acc on Epochs 2–8), while the remaining `19.5%` mixed batches inject massive $21\times\text{–}63\times$ reversed gradients into minority samples—destroying minority sign accuracy by **`16.5 to 19.6 pp`**!
- **Limitations:** 3–8 epoch fine-tunes from a converged checkpoint; training DANN from scratch with **domain-balanced batch sampling** ($2$ samples/domain/batch) was not run (~17+ hours on CPU).
- **Verdict:** **Supports D1** (strong domain leakage in features); **rejects D2** under random mini-batching at `batch_size=8`, identifying batch-level weight cancellation as the exact failure mechanism.

---

## Experiment 7: CVAE Synthetic Augmentation & Cross-Source Domain Disparity

- **Hypothesis:** Conditional VAE (`experimental/cvae_landmarks.py`) synthetic landmark generation supplements rare classes and generalizes comparably to real camera captures, while external INCLUDE (`MVI`, `unknown`) and `webcam` domains perform uniformly.
- **Methodology:** Audited domain tags inside `assets/dataset.h5` (`89,883` sign samples) and measured held-out accuracy stratified by source domain (`audit_icmai/task1_results.json`, `dann_finetune_results.json`).
- **Observed Results (MEASURED):**
  - **Corpus Domain Composition (`93,798` total):** `webcam`: **`91,291` (`97.33%`)** (`87,376` HDF5 signs + `3,915` NPY rejects); `MVI`: **`1,093` (`1.17%`)**; `unknown` (INCLUDE non-MVI `.MOV` stems): **`1,037` (`1.11%`)**; `cvae`: **`377` (`0.40%`)**.
  - **Held-Out Baseline (`models/model.pth`) Accuracy by Domain:**
    - `webcam`: **`97.96%`** on valid signs (`25,686 / 26,221`; `93.83%` including `1,174` NPY rejects).
    - `MVI`: **`81.25%`** (`260 / 320` signs).
    - `unknown`: **`72.14%`** (`202 / 280` signs; `66.45%` across all `304` items).
    - `cvae`: **`55.24%`** on valid signs (`58 / 105`; `48.74%` across `119` items).
- **Interpretation:** Over **`97.3%`** of the balanced dataset comes from the `webcam` domain (heavily amplified by offline augmentations and balancing), causing a **`16.7–25.8 pp` accuracy drop** on minority external INCLUDE videos (`MVI`, `unknown`) and low fidelity (`55.24%`) on the `377` CVAE synthetic clips (`96.64%` linearly separable from real clips in 128-D feature space!).
- **Limitations:** Held-out minority counts are small (`105–320` clips), and no standalone +/- CVAE training ablation exists in the repo.
- **Verdict:** **Rejects** cross-domain parity and CVAE realism; **demonstrates** strong `webcam`-domain specialization.

---

## Experiment 8: PyTorch vs. ONNX Export & FP32 vs. Dynamic INT8 Quantization

- **Hypothesis:** Exporting `SignLanguageGRU` to ONNX FP32 preserves exact PyTorch accuracy, and dynamic INT8 quantization reduces model disk size by $>70\%$ with $<0.5\text{ pp}$ accuracy degradation.
- **Methodology (`audit_icmai/run_audit_part1.py` & `audit_icmai/export_fix/reexport_and_quantize.py`):**
  1. Evaluated shipped `models/model.onnx` (+ `models/model.onnx.data`) and `models/model_int8.onnx` sample-by-sample (`batch=1`) across all `28,139` held-out clips.
  2. Diagnosed the PyTorch 2.x `opset_version=18, dynamo=True` export corruption and re-exported `models/model.pth` cleanly to `audit_icmai/export_fix/model_fixed_fp32.onnx` (`opset_version=17, dynamo=False`, dynamic batch traced with `batch=2`) and quantized via `quantize_dynamic(..., weight_type=QuantType.QInt8)` to `model_fixed_int8.onnx`.
- **Observed Results (MEASURED, `export_fix_results.json`):**

  | Artifact | True Disk Size (MiB) | Held-Out 301-Class Acc (`n=28,139`) | Held-Out 300-Sign Acc (`n=26,965`) | Top-1 Parity vs PyTorch | Dynamic Batch (`B>1`)? |
  | :--- | ---: | ---: | ---: | ---: | :---: |
  | **`models/model.pth` (PyTorch + AdamW states)** | `4.2007 MiB` (`1.400 MiB` weights) | **`93.3651%`** (`26,272`) | **`97.3595%`** (`26,253`) | `100.000%` (Ref) | Yes |
  | **Shipped `models/model.onnx` (+ `.onnx.data`, opset 18)** | `1.7717 MiB` (`0.381 + 1.391`) | **`87.7679%`** (`-5.60 pp` BUG!) | `91.5223%` (`-5.84 pp`) | `89.30%` | **No (`B=1` only)** |
  | **Shipped `models/model_int8.onnx` (opset 18)** | `1.2870 MiB` | **`87.6435%`** (`-5.72 pp` BUG!) | `91.3925%` (`-5.97 pp`) | `89.11%` | **No (`B=1` only)** |
  | **Fixed `model_fixed_fp32.onnx` (opset 17)** | **`1.4000 MiB`** (single file) | **`93.3651%`** (`0.0000 pp`) | **`97.3595%`** (`0.0000 pp`) | **`100.000%`** ($\max|\Delta z|=1.1\text{e-}5$) | **Yes** |
  | **Fixed `model_fixed_int8.onnx` (opset 17)** | **`0.9930 MiB`** (single file) | **`93.0026%`** (`-0.3625 pp`) | **`96.9776%`** (`-0.3819 pp`) | **`98.717%`** | **Yes** |

- **Interpretation:**
  - The shipped ONNX artifacts suffered a severe **`-5.60 pp` PyTorch 2.x Dynamo opset-18 export regression**, completely resolved by legacy TorchScript ONNX export (`opset 17, dynamo=False`).
  - Dynamic INT8 quantization degrades clean held-out accuracy by only **`0.36 pp`** (`93.37% -> 93.00%`).
  - **Honest Disk-Size Accounting:** `0.993 MiB` INT8 is a **`76.36%` reduction** relative to the `4.201 MiB` training checkpoint `models/model.pth` (which bundles `2.80 MiB` of AdamW `exp_avg`/`exp_avg_sq` tensors!), and a **`29.07%` reduction** relative to pure FP32 inference weights (`1.400 MiB`), because `Conv1d` (`81,792` params) remains FP32 under ONNX `quantize_dynamic`.
- **Limitations:** Static post-training INT8 quantization (QDQ with calibration dataset, which also quantizes `Conv1d`) was not implemented.
- **Verdict:** **Refutes** the shipped opset-18 ONNX export (`-5.60 pp` bug) and clarifies the `76.4%` size-reduction baseline; **strongly supports** the fixed opset-17 ONNX + INT8 pipeline (`-0.36 pp` loss, `0.993 MiB`).

---

## Experiment 9: CPU Inference Latency, MediaPipe Frontend Bottleneck & Streaming Stability

- **Hypothesis:** The full landmark extraction + neural classification pipeline executes in real time ($< 33.3\text{ ms}$ per frame = $30\text{ FPS}$) on a standard laptop CPU without GPU acceleration.
- **Methodology:**
  1. Audited `benchmarks/benchmark_inference.py` (`benchmarks/benchmark_results.json`, run on **Intel Core i5-1235U**, 12 logical threads, Windows CPU).
  2. Re-benchmarked PyTorch FP32, Fixed ONNX FP32, and Fixed ONNX INT8 fairly (`50` warmup + `1,000` timed `batch=1` runs, direct `ort.InferenceSession` without asymmetric `EnsembleModel` wrapper overhead, under both default `intra_op=auto` and `intra_op=1` single-thread settings) in `audit_icmai/export_fix/reexport_and_quantize.py`.
  3. Reviewed API WebSocket stress/stability logs (`results/stress_test/`, `results/stability_test/`).
- **Observed Results (MEASURED & LOGGED):**
  - **Fair Neural Classifier Latency (`batch=1`, `(1, 20, 506)`, Intel Core i5-1235U):**
    - **PyTorch FP32 (`models/model.pth`):** **`14.87 ms`** mean (`p50 = 13.9 ms`, `p95 = 21.4 ms`, `~67 inf/s`).
    - **Fixed ONNX FP32 (`intra_op=1` single thread):** **`1.87 ms`** mean (`p50 = 1.75 ms`, `p95 = 2.41 ms`, **`7.95×` faster** than PyTorch!).
    - **Fixed ONNX FP32 (`intra_op=auto`):** **`2.47 ms`** mean (`p50 = 2.13 ms`, `p95 = 4.54 ms`).
    - **Fixed ONNX INT8 (`intra_op=1` / `auto`):** **`2.45 ms` (`1t`) / `2.97 ms` (`auto`)** (`2.27 ms` on shipped opset-18 INT8).
    > *Why is INT8 (`2.45 ms`) slightly slower than FP32 (`1.87 ms`) at `batch=1`?* On a tiny `364K`-parameter recurrent model with $64\times 64$ / $128\times 64$ GRU matrices, per-step runtime `DynamicQuantizeLinear` min/max reduction + `int8 -> float32` dequantization overhead across $20 \times 3 \times 2 = 120$ recurrent steps exceeds the SIMD `int8` MAC savings on AVX2!
  - **MediaPipe Landmark Frontend Latency (`benchmarks/benchmark_results.json`):**
    - Running **both** `HandLandmarker` + `FaceLandmarker` on every RGB frame: **`65.82 ms`** mean (`~15.2 FPS` — face mesh dominates CPU cost).
    - Running `HandLandmarker` every frame + **1-in-5 `FaceLandmarker` caching** (`webcam.py:86-87`, `FACE_DETECTION_INTERVAL = 5`): **`16.73 ms`** mean!
    - **Combined End-to-End CPU Pipeline (`MediaPipe cached + ONNX FP32`):** $16.73 + 1.87 = \mathbf{18.60\text{ ms/frame}}$ (**`~53.8 FPS`**, well inside the `33.3 ms` 30-FPS real-time budget).
  - **Training Wall-Clock (`audit_icmai/task_c_results.json`):** Full training epoch (`65,659` clips, `batch=8`) takes **`19.4 min/epoch`** (`1,164 s`) + **`~2.1 min`** validation on CPU (`~17.9 hours` for 50 epochs).
  - **WebSocket API Stress & Memory Stability (`results/stress_test/`, `results/stability_test/`):** `0` memory leaks over sustained streaming (`RSS` delta `< 4 MB`), sub-`5 ms` server-side neural processing per WebSocket frame when client sends pre-extracted 506-D landmarks.
- **Interpretation:** MediaPipe perception (`16.73 ms` cached / `65.82 ms` uncached) is **$9\times\text{–}35\times$ more expensive** than the neural network (`1.87 ms`). Face-landmark caching (`1-in-5` frames) is the decisive systems optimization enabling 30+ FPS CPU execution, because a signer's nose and eye distance move negligibly over `5` frames (`167 ms`).
- **Limitations:** Benchmarks reflect a single 12th-Gen x86 laptop CPU (`i5-1235U`), not ARM Cortex-A72/A76 Raspberry Pi / mobile NPU hardware.
- **Verdict:** **Strongly supports** real-time $>30\text{ FPS}$ CPU execution *provided* 1-in-5 face-landmark caching and ONNX Runtime are active.

---

## Experiment 10: Continual-Learning Bottleneck Adapter & Historical 78-Class K-Fold Baseline

- **Hypothesis:** Online user feedback fine-tuning via the `16,580`-parameter residual bottleneck adapter (`301 -> 32 -> 301`) personalizes the classifier without catastrophic forgetting.
- **Methodology:** Inspected `results/continual_learning/learning_report.md`, `src/training/adapter_training.py`, `src/core/webcam.py:619-648, 1274`, `api/app.py:208`, and `models/ensemble/kfold_manifest.json`.
- **Observed Results (LOGGED & CODE-VERIFIED):**
  - In `results/continual_learning/learning_report.md` (`20` feedback updates), accuracy **decreased from `65.0%` (pre-update) to `55.0%` (post-update, `-10.0 pp`)**!
  - In `src/core/webcam.py`, `self.adapter_model` (used in `forward` at `L1274`) is a separate instance from `self.adapter_trainer.model` (updated on background thread) and weights are never synchronized, rendering live webcam adaptation a **100% identity no-op**. Conversely, `api/app.py:208` auto-loads stale `.pt` files from `models/adapter_weights/` at server boot.
  - `models/ensemble/kfold_manifest.json` is a leftover metadata file from an earlier **`78`-class, `19,021`-sample** milestone (`5`-fold val accuracies: `76.53%, 75.11%, 77.37%, 75.87%, 76.29%`, mean **`76.23%`**); zero 301-class K-fold ensemble checkpoints exist on disk.
- **Interpretation:** Few-shot online gradient updates on logits without a balanced replay buffer across 301 classes causes rapidlogit-bias drift (forgetting), and multi-fold ensembling was superseded by the single 301-class model.
- **Limitations:** No replay-buffer continual learning experiment on the 301-class model was conducted.
- **Verdict:** **Rejects** the continual-learning accuracy improvement claim; treat as an unvalidated prototype.
