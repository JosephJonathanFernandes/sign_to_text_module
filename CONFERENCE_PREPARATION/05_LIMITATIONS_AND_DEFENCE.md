# 05 — Critical Research Audit, Limitations & Conference Defence Guide

This document adopts the perspective of a **critical peer reviewer and conference session chair** at ICMAI-MAC 2026. It separates genuine technical contributions from standard techniques, flags every claim that cannot be defended as originally phrased, dissects the most severe methodological vulnerabilities (particularly **offline augmentation data leakage** and **zero signer-independent validation**), provides word-for-word spoken defense scripts, and outlines the experimental roadmap required to upgrade this undergraduate conference paper to a journal submission.

---

## 1. Novelty Decomposition: Genuine Contributions vs. Established Techniques

Reviewers rapidly penalize undergraduate papers that overclaim standard building blocks as original inventions. Use the classification below to position your contribution accurately.

### 1.1 Established Techniques (Cite Properly, Do Not Claim as Original Algorithms)
1. **MediaPipe Hand & Face Mesh Landmark Extraction** (Lugaresi et al., 2019; Zhang et al., 2020) — Off-the-shelf Google TFLite detectors.
2. **Kipf–Welling Symmetric Normalized Graph Convolution ($\hat{A} = \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$)** (Kipf & Welling, ICLR 2017) and skeletal GCNs for action/sign recognition (Yan et al., ST-GCN, AAAI 2018).
3. **Depthwise-Separable 1D Convolutions & Group Normalization** (Howard et al., MobileNets, 2017; Wu & He, GroupNorm, ECCV 2018).
4. **Bidirectional GRU + Bahdanau Additive Attention** (Cho et al., 2014; Bahdanau et al., ICLR 2015).
5. **Mixup ($\operatorname{Beta}(0.3, 0.3)$), Label Smoothing ($\varepsilon = 0.05$), and AdamW** (Zhang et al., ICLR 2018; Szegedy et al., CVPR 2016; Loshchilov & Hutter, ICLR 2019).
6. **Domain-Adversarial Neural Networks (DANN) & Gradient Reversal Layer** (Ganin et al., JMLR 2016) — Implemented in `model.py`, inactive in `models/model.pth`.
7. **Entropy/Margin Softmax Out-of-Distribution Filtering** (`check_ood` in `ensemble.py`) and **Selective TENT Entropy Minimization** (Wang et al., ICLR 2021; `tent.py`).
8. **ONNX Runtime Dynamic INT8 Quantization** — Standard post-training dynamic affine quantization.

### 1.2 What Is Genuinely Specific / Original in This Engineering & Research Design
1. **Dual-Frame `506-D` ISL Geometric-Kinematic Representation Without Body Pose:**
   Combining **intrinsic wrist-centered unit-span hand coordinates** (`0:126`, capturing pure finger mudra/articulation) with **extrinsic nose-centered 3D inter-ocular-scaled hand coordinates** (`126:252`, capturing sign location relative to facial anchors without running a heavy body-pose model), plus hand-to-face proximity (`252`) and finite-difference velocity (`253:506`).
2. **Asymmetric Split-Head `HybridAttention` Formulation (`2` Unconstrained + `2` Spatial-Prior Heads):**
   Partitioning additive temporal attention heads into unconstrained kinematic heads (`0, 1`, which learned sharp temperatures $\tau \approx 0.45\text{–}0.52$) and Gaussian face-proximity log-biased heads (`2, 3`, $-\frac{d_t^2}{2\sigma^2}$, which learned smooth temperatures $\tau \approx 2.33\text{–}2.71$), fused with a global temporal-mean residual skip—even though our post-hoc knockout audit revealed that the 63-D norm scaling of $d_t$ caused $\sigma$ to relax to `9.1635` at convergence.
3. **Ultra-Compact Dual-Branch CPU Architecture (`364,540` Parameters, `< 1.40 MiB` FP32 / `0.99 MiB` INT8) + `1-in-5` Face-Anchor Caching:**
   Achieving 300-word ISL lexical classification in **`1.87–2.47 ms`** neural CPU latency and reducing MediaPipe perception latency from **`65.82 ms` to `16.73 ms`** (`3.93×` perception speedup) by exploiting the quasi-stationarity of facial anchors across 5-frame (`167 ms`) intervals.
4. **Rigorous Post-Hoc Self-Auditing of Leakage, Epenthesis & Domain Shift:**
   Quantifying pre-split augmentation leakage via `5,060-D` cosine similarity filtering (`93.30%` 300-sign accuracy retained at $\max\cos < 0.90$), synthetic continuous-stream filter knockouts (`2,000` streams), proximity bias knockout, and mini-batch weight-cancellation diagnostics in imbalanced DANN.

### 1.3 Your Actual Defensible Thesis Statement (Use This Framing!)
> *"Our core contribution is a **systems-and-representation co-design** for resource-constrained 300-sign isolated-to-streaming Indian Sign Language recognition on commodity CPUs: pairing a pose-free dual-frame 506-D hand/face-relative feature space and 1-in-5 facial-anchor caching (`16.7 ms`) with a `364.5K`-parameter parallel Conv1D + 21-joint GCN + 3-layer BiGRU classifier (`1.87–2.97 ms` in ONNX Runtime), accompanied by a transparent empirical audit of near-duplicate leakage, reject-threshold calibration, and streaming epenthesis filters."*

---

## 2. Claims That CANNOT Be Defended (Must Be Retracted or Corrected Proactively)

Never try to bluff past an indefensible claim in front of an academic panel. Retracting or qualifying an error with exact measurements earns far more respect than defending a broken metric.

| Indefensible Claim (If Stated Unqualified) | Why a Reviewer Will Tear It Apart | Defensible Replacement Statement |
| :--- | :--- | :--- |
| **"94.13% test accuracy / 95.81% Macro F1 / 98.33% sign accuracy on unseen data"** | `evaluate_robustness.py` (`92,519`) and `generate_report_metrics.py` (`87,684`) evaluated the full dataset (`70%` training samples!). | **"97.36% 300-sign accuracy (97.19% Macro F1) and 93.37% 301-class accuracy (95.06% Macro F1) on the 28,139-clip held-out split, and 93.30% 300-sign accuracy after purging all near-duplicates with cosine similarity $\ge 0.90$."** |
| **"Signer-invariant recognition via DANN"** | Zero signer IDs exist anywhere in the dataset; DANN domains are 4 recording sources (`webcam, MVI, unknown, cvae`); `models/model.pth` has `num_domains = 0` (`use_dann = False`), and 128-D features decode source domain at `77.79%` balanced accuracy. | **"All evaluations are signer-mixed within-corpus. A DANN module over 4 recording sources is implemented in code, inactive in the baseline checkpoint, and our diagnostic fine-tunes show extreme domain skew (`97.3%` webcam) requires domain-stratified batch sampling."** |
| **"Shoulder-normalized features"** | MediaPipe Pose is never imported (`0` git commits); `DOCS/DISSERTATION_HELP_ARCHIVE.md:1522` explicitly excluded pose landmarks. | **"Wrist-centered palm-span normalization plus nose-centered 3D inter-ocular normalization."** |
| **"Statistical sequence alignment"** | Zero CTC, HMM, or DTW alignment exists in the repo; clips use uniform 20-frame index resampling (`np.linspace`). | **"Deterministic 20-frame uniform temporal resampling paired with multi-head temporal attention pooling."** |
| **"Proximity bias significantly boosts accuracy"** | No from-scratch ablation exists, and test-time knockout ($\sigma: 9.1635 \to 10^6$) changes 300-sign accuracy by `-0.0037 pp` (`17 / 28,139` flips). | **"Designed as a spatial prior on 2 of 4 heads; during training $\sigma$ expanded from `0.15` to `9.16` due to the 63-D norm scale of $d_t$, so test-time knockout changes accuracy by `< 0.01 pp`."** |
| **"Dynamic INT8 quantization compresses model weights by 75–76%"** | `4.20 MiB -> 0.99 MiB` compares against `model.pth` containing `2.80 MiB` of AdamW optimizer moments (`exp_avg`, `exp_avg_sq`). Pure FP32 ONNX (`1.40 MiB`) $\to$ INT8 (`0.99 MiB`) is `29.1%` disk reduction (`Conv1d` stays FP32). | **"Reduces deployment artifact size by 76.4% relative to the full PyTorch training checkpoint and by 29.1% (`1.40 MiB -> 0.99 MiB`) relative to pure FP32 ONNX weights, with `-0.36 pp` accuracy change after fixing opset-17 export."** |
| **"18.28 seconds per training epoch on CPU"** | Stale `README.md:47` figure from an older small dataset; true 301-class CPU epoch is **`20.91 minutes`** (`19.40m` train + `1.51m` val, `68.6×` slower). | **"~21 minutes per epoch (~17.4 hours for 50 epochs) on an Intel Core i5-1235U CPU."** |
| **"Online TENT / Continual Learning improves live accuracy"** | `tent.py` is disabled by default (`enable_tent=False`) and post-dates baseline metrics; continual adapter dropped accuracy `65% -> 55%` and is unsynced in `webcam.py`. | **"Included as experimental post-deployment modules; not active in reported baseline benchmarks."** |

---

## 3. Deep Critique of the Two Biggest Scientific Vulnerabilities

### Vulnerability A: Offline Augmentation Before Train/Test Splitting (Data Leakage)
- **What Happened:** Offline scripts (`merge_augmentations.py`, `cleanup_dataset_npy.py`, `balance_dataset.py`) generated geometric perturbations and two-clip blends (`_aug`, `_merge`, `_mrg`) and ran Farthest-Point Sampling (`~300` clips/sign) *before* compiling `assets/dataset.h5` (`89,883` clips). Subsequently, `_disjoint_stratified_split` partitioned indices randomly per class (`70/30`).
- **Why Reviewers Care:** When derived variants (`clip01_aug1`, `clip01_aug2`) land on opposite sides of the train/test split, the test set measures **interpolation around memorized recording instances** rather than generalization to fresh executions. Indeed, **`48.73%`** of held-out HDF5 clips share an exact SHA-256 hash or near-zero L2 match in `train_idx`, and **`52.61%`** of held-out clips have a same-class training neighbor with $5,060\text{-D}$ cosine similarity $> 0.99$ (`99.07%` 300-sign accuracy on that near-duplicate half!).
- **Why Stem Stripping Alone Wasn't Enough:** `merge_augmentations.py:385-418` blends host clip `a` with random peer clip `b` (`0.5*a + 0.5*b`) but names the output solely after `a` (`{base_a}_{mode}_merge_...`), creating hidden graph leakage from donor `b`.
- **How You Defend It Quantitatively:** You did **not** hide the leakage—you ran a **feature-space cosine similarity purge** across all `5,060` dimensions (`audit_icmai/task_a_leakage_controlled.py`). Even when every held-out clip having $\max\cos \ge 0.90$ to *any* same-class training clip is removed (`n = 5,300` signs across `266` classes), 300-sign accuracy is **`93.30%`** (`94.82%` present-class Macro F1; `94.39%` at $\cos < 0.95$; `95.35%` at $\cos < 0.99$). That bounds the leakage inflation on 300-sign accuracy to **`~4.06 percentage points`** (`97.36% -> 93.30%`).

### Vulnerability B: Zero Signer-Independent (LOSO) Validation
- **What Happened:** `src/tools/build_consolidated_hdf5.py:98` explicitly documents that signer identities and session IDs were never recorded in filenames or HDF5 metadata. Furthermore, `97.33%` of the corpus comes from `webcam` recordings (`87,376` sign clips + `3,915` NPY negatives), with only `1,093` `MVI` and `1,037` `unknown` clips from external INCLUDE videos.
- **Why Reviewers Care:** In sign language recognition, within-signer accuracy is routinely **`15–30 pp` higher** than Leave-One-Signer-Out (LOSO) accuracy because signers have idiosyncratic hand proportions, signing speed, resting height, and camera framing. Notice we already see a proxy for this gap inside our own held-out set: `webcam` valid-sign accuracy is **`97.96%`**, whereas minority INCLUDE `MVI` is **`81.25%`** (`-16.7 pp`) and `unknown` is **`72.14%`** (`-25.8 pp`)!
- **How You Defend It Candidly:**
  1. Explicitly label all reported accuracy figures as **within-distribution, signer-mixed recognition**.
  2. Point out that wrist-centering + max-palm-span scaling (`0:126`) and nose-centering + 3D inter-ocular scaling (`126:252`) remove static anatomical hand-size and camera-distance variation geometrically, **but cannot remove kinematic/prosodic signer style**.
  3. Cite the `webcam` (`97.96%`) vs `MVI` (`81.25%`) gap and the `77.79%` 128-D domain-decodability probe as transparent internal evidence of cross-source/cross-signer sensitivity, and state Leave-One-Signer-Out evaluation on a multi-signer re-annotated corpus (such as full INCLUDE-300 with signer tags) as Priority #1 future work.

---

## 4. Other Incomplete Experiments & Error Modes Reviewers Will Spot

1. **Minimal-Pair Lexical Confusions (`audit_icmai/task1_per_class.csv`):**
   - `his`: **`0.00%` recall** (`0 / 90` — systematically confused with `him` / `he` due to near-identical pointing trajectory in 20-frame subsampled landmarks).
   - `good`: **`18.89%` recall** (`17 / 90` — confused with `nice` / `thank_you`; `nice` is `81.11%`).
   - `5`: **`35.56%` recall** (`32 / 90` — open-hand numeral confused with `4` / `stop` / `wave`).
   - `ugly`: **`65.56%` recall** (`59 / 90` — lacks facial expression blendshapes! Non-manual facial disgust distinguishes `ugly` in ISL, and our 506-D vector only uses 3 static geometric anchor points `1, 33, 263` from FaceMesh, discarding eyebrows/mouth!).
2. **Missing True Component Ablation Matrix (Retrained From Scratch):**
   - There is no controlled from-scratch retraining table comparing: `(a) BiGRU only` vs `(b) + Conv1D` vs `(c) + SpatialGNN (520 params)` vs `(d) + Frame Gating` vs `(e) + HybridAttention`. Only test-time knockouts (proximity bias $\sigma \to 10^6$; post-processing filter cascade `A -> E`) and short 3/8-epoch DANN fine-tunes exist.
3. **Synthetic vs. Real Continuous Signing:**
   - Epenthesis evaluation (`2,000` streams) used concatenated isolated clips (`A + reject + B` and `A + 10f crossfade + B`). Real continuous ISL sentences exhibit **co-articulation** (handshape of Sign $B$ begins forming during the hold/retraction of Sign $A$) and lack neat 20-frame uniform boundaries.
4. **Dead / Unsynced Code Modules:**
   - `SpatialAttention` (`8,449` zero-grad params), `use_residual_gru_skip` (`64 != 128`), `BoundaryNoiseInjector` (`fpath=None` no-op), `StablePredictor` (`0.98` non-decaying confidence latch), and `webcam.py`'s `60->20` buffer stride mismatch vs `api/app.py`'s `20`-frame stride-1 buffer.

---

## 5. Word-for-Word Spoken Defence Scripts for Tough Reviewer Attacks

### Attack 1: *"Your offline augmentation happened before train/test splitting—aren't all your 97% results invalid due to data leakage?"*
> **Spoken Response:** *"That is a completely fair concern, and we audited it directly before this presentation. Because offline geometric and merge augmentations were compiled into the HDF5 archive prior to the 70/30 stratified split, roughly half of the raw held-out split has a high-similarity neighbor in training. To measure true generalization without relying on filename stems alone, we computed exact pairwise cosine similarity across the full 5,060-dimensional flattened feature vector between every held-out clip and every same-class training clip. When we purge all held-out samples with cosine similarity $\ge 0.99$, $\ge 0.95$, and $\ge 0.90$, 300-sign accuracy moves smoothly from **97.36%** to **95.35%**, **94.39%**, and **93.30%** across 5,300 distinct sign clips. So pre-split augmentation inflated raw held-out sign accuracy by about **4.1 percentage points**, while a solid **93.3%** accuracy remains on genuinely distinct trajectories."*

### Attack 2: *"Why is your reject-class recall only 1.62%, and how can a streaming system work if it fails on 98% of non-signs?"*
> **Spoken Response:** *"We traced that `1.62%` raw argmax recall to a specific data-loading bug in `train_continuous.py`: Phase 1 indexed `h5['labels']` directly, which dropped the 3,915 real NPY negative clips and trained `__reject__` exclusively on 30,000 synthetic 2-sign splice transitions with a `0.01` inverse-frequency class weight. However, thanks to label smoothing (`0.05`), the model's max-softmax confidence is still well calibrated—median `0.984` on valid signs versus `0.385` on real held-out negatives. Applying a simple `0.70` confidence threshold at inference raises real reject recall from **1.62% to 71.21%** (`87–95%` on idle, random movement, and transitions) while wrongly rejecting only **3.63%** of valid signs. Furthermore, a 3-epoch fine-tune restoring the real NPY negatives raises strictly stem-disjoint raw reject recall to **74.4%–84.7%** (`92%–95%` with $t=0.7$)."*

### Attack 3: *"Your title highlights Proximity-Biased Attention, yet knocking it out changes accuracy by 0.004%. Doesn't that mean your proposed attention doesn't work?"*
> **Spoken Response:** *"Our test-time knockout experiment taught us an important scaling lesson. In our feature extractor, $d_t$ was computed as the L2 norm of all 63 inter-ocular-scaled hand coordinates rather than the mean joint distance, scaling $d_t$ by $\sqrt{21}$ to a mean of `8.96` instead of `[0, 1]`. Because $\sigma$ was initialized at `0.15`—which over-penalized frames at Epoch 1—gradient descent expanded $\sigma$ by $61\times$ to **9.1635** and raised the proximity-head temperatures to **2.33–2.71**, effectively flattening the Gaussian bias at convergence. Consequently, setting $\sigma \to 10^6$ at test time alters 300-sign accuracy by `-0.0037 pp`. We cannot claim test-time accuracy gains from the proximity prior without normalizing $d_t$ by $\sqrt{21}$ and running a from-scratch ablation."*

### Attack 4: *"Why does your model fail completely (`0%`) on 'his' and get only `65.6%` on 'ugly'?"*
> **Spoken Response:** *"Those two failure modes illustrate exact linguistic boundaries of our 506-D representation. First, `'his'` and `'him'` are pronominal pointing signs in ISL whose 20-frame subsampled hand trajectories are nearly indistinguishable without conversational context or subtle wrist-orientation cues. Second, `'ugly'` (`65.6%`) relies heavily on non-manual facial expression markers—specifically brow furrow and mouth grimace—whereas our feature vector intentionally extracts only 3 rigid geometric FaceMesh anchors (nose tip and outer eye corners) for coordinate normalization and discards facial expression blendshapes."*

---

## 6. Prioritized Experimental Roadmap to Strengthen the Paper (Journal Extension)

If asked *"What would you do next to make this publication-ready for an IEEE/Elsevier journal?"*, present these **6 concrete upgrades** in priority order:

1. **Signer-Independent LOSO Benchmark (Raw Video Re-Split Prior to Any Augmentation):**
   Re-collect or re-index raw INCLUDE + multi-signer webcam videos with explicit `signer_id` and `session_id` metadata; split strictly by signer (`Leave-One-Signer-Out` or `70/15/15` disjoint signers) *before* running `merge_augmentations.py` or FPS balancing.
2. **From-Scratch Architectural Ablation Matrix (`5` Seeds):**
   Train cleanly from raw split data comparing: (i) `BiGRU` baseline, (ii) `+ Conv1D`, (iii) `+ LightweightSpatialGNN` (plus testing `21×21` vs `42×42` two-hand graph), (iv) `+ Frame Gating`, and (v) `+ HybridAttention` with properly scaled $d_t / \sqrt{21}$ ($\sigma_{\text{init}} = 1.0$) and dead `SpatialAttention` removed.
3. **Domain-Stratified Mini-Batch DANN (`2` Samples × `4` Domains per Batch):**
   Replace random `batch_size=8` sampling (`80.5%` pure-webcam weight cancellation) with a domain-balanced `Sampler` drawing equal representation per source/signer domain so the discriminator cannot collapse to the majority base rate.
4. **Add Low-Dimensional Non-Manual Facial Blendshapes (`+16-D`):**
   Extract eyebrow elevation, eye aperture, and mouth aspect ratio from the already-computed 1-in-5 `FaceLandmarker` mesh (zero extra MediaPipe cost!) to resolve non-manual minimal pairs like `ugly`, `sick`, `sad`, and `question` markers.
5. **Fix `StablePredictor` Decay & Train End-to-End CTC on Real Continuous ISL Sentences:**
   Add exponential confidence decay ($c_{\text{cur}} \leftarrow 0.95\,c_{\text{cur}}$ per frame, reset on `__reject__`) to eliminate the `0.98` hysteresis latch, and evaluate WER on real unsegmented multi-sign ISL sentence videos rather than synthetic concatenations.
6. **ARM Edge Hardware Profiling & Static QDQ INT8 Quantization:**
   Deploy the fixed opset-17 ONNX graph with calibrated static QDQ INT8 quantization (quantizing `Conv1d` alongside `GRU`/`Linear`) and benchmark latency/power (mW/inference) on a Raspberry Pi 5 (ARM Cortex-A76) and Android XNNPACK/NNAPI.
