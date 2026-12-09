# 06 — 100 Conference Examiner Questions & Grounded Technical Answers

This bank contains **100 complete examiner questions and answers** tailored specifically to **ICMAI-MAC 2026** for *"Spatiotemporal Graph Convolutions and Proximity-Biased Recurrent Attention for Edge-Deployed Indian Sign Language Recognition"*.

**Organization by Difficulty:**
- **Part I — Basic Questions (`Q1–Q30`, 30 questions):** Problem scope, dataset structure, 506-D landmarks, basic model topology, training basics, and deployment overview.
- **Part II — Intermediate Questions (`Q31–Q65`, 35 questions):** Layer-level math, normalization invariants, GNN message passing, attention heads, loss weighting, Mixup, ONNX quantization, and streaming filters.
- **Part III — Advanced Questions (`Q66–Q90`, 25 questions):** Gradient dynamics, spectral/linear algebra subtleties, opset-18 vs opset-17 graph bugs, latency micro-architecture, DANN saddle-point collapse, OOD/TENT mechanics, and subtle implementation bugs.
- **Part IV — Critical Research-Reviewer Questions (`Q91–Q100`, 10 questions):** Data leakage, signer-independence absence, proximity knockout null result, reject-class failure & fix, novelty audit, and statistical validity.

Every answer strictly follows a 5-point structure: **Reasoning**, **Code Reference (`file:line` & function/class)**, **Equations (where applicable)**, **Verified Numerical Results**, and **Unknown / Unsupported Aspects**.

---

## Part I — Basic Examiner Questions (`Q1–Q30`)

### Q1. What specific problem does your system solve, and how does isolated sign recognition differ from continuous sign translation?
- **Reasoning:** The core model (`SignLanguageGRU`) is an **isolated word-level classifier** trained on fixed 20-frame clips mapping a single gesture into one of 301 discrete labels (`300` ISL lexical words + `1` `__reject__` non-sign class). To operate on live continuous video streams without an end-to-end sequence-to-sequence grammar model, the system wraps the isolated classifier inside a stride-1 20-frame sliding window followed by heuristic temporal post-processors (`ConfidenceSmoother`, `PredictionMomentum`, `StablePredictor`, `SentenceBuilder`) that emit word sequences.
- **Code Reference:** `src/training/model.py:408` (`SignLanguageGRU`), `api/app.py:580-582, 700-765` (WebSocket sliding window), `src/inference/sentence_builder.py:34` (`SentenceBuilder`).
- **Equations:** Isolated mapping $f_\theta: \mathbb{R}^{20 \times 506} \to \Delta^{300}$, where $\Delta^{300} = \{\mathbf{p} \in [0,1]^{301} : \sum_{c=0}^{300} p_c = 1\}$.
- **Numerical Results:** Vocabulary covers `300` lexical ISL words + `1` `__reject__` class (`301` total); held-out isolated 300-sign accuracy is **`97.36%`** (`93.30%` after $\max\cos < 0.90$ near-duplicate pruning).
- **Unknown / Unsupported:** True continuous ISL sentence translation (handling ISL SOV-to-English SVO reordering with grammatical inflection on real multi-sign sentence videos) is **not** evaluated on any real continuous sentence benchmark.

### Q2. Why did you choose a landmark-based pipeline instead of feeding RGB video frames directly into a 3D CNN or Video Vision Transformer?
- **Reasoning:** RGB video backbones (I3D, SlowFast, VideoSwin) process millions of pixel values per clip, requiring discrete GPUs for 30 FPS execution and easily overfitting to background clutter, clothing, and lighting. Extracting 3D hand and facial anchor landmarks via MediaPipe compresses each frame to `506` floating-point numbers, achieving background invariance and sub-3-ms CPU classification.
- **Code Reference:** `src/shared/feature_extractor.py:19-134` (`extract_features`), `src/preprocessing/preprocess.py:678-840` (`extract_landmarks_from_video`).
- **Equations:** Compression per 20-frame $640 \times 480$ RGB clip: $\frac{20 \times 640 \times 480 \times 3}{20 \times 506} = \frac{18,432,000}{10,120} \approx \mathbf{1,821.3\times}$ reduction in input scalar count.
- **Numerical Results:** Neural classifier requires only **`364,540` parameters** (`0.993 MiB` clean INT8 ONNX) and runs in **`1.87 ms`** (1-thread ONNX FP32) on an Intel Core i5-1235U CPU (`18.60 ms` end-to-end including 1-in-5 cached MediaPipe).
- **Unknown / Unsupported:** No direct empirical benchmark comparing I3D/VideoSwin on the exact same raw videos exists in the repository because raw RGB videos are not bundled with the HDF5 landmark archive.

### Q3. How many classes and total sequences are in your dataset, and how are they stored on disk?
- **Reasoning:** The active training dataset combines `300` lexical ISL sign classes stored inside an HDF5 tensor archive with `1` `__reject__` class (`index 300`) loaded dynamically from `.npy` files across 23 negative sub-folders. An archival Zenodo build also consolidates deleted/pseudo samples into a larger file that is never loaded during training.
- **Code Reference:** `src/tools/compile_hdf5.py:30-115`, `src/preprocessing/dataset.py:72-155` (`ISLDataset.__init__`), `models/model_metadata.json`.
- **Equations:** $N_{\text{total}} = N_{\text{HDF5}} + N_{\text{neg}} = (299 \times 300 + 183) + 3,915 = 89,883 + 3,915 = \mathbf{93,798}$.
- **Numerical Results:** `assets/dataset.h5` holds **`89,883`** positive samples (`299` signs with exactly `300` clips each; class `clean` has `183` clips); `processed_negatives/` holds **`3,915`** `.npy` clips across `23` folders $\implies$ **`93,798` active clips** (`65,659` train / `28,139` held-out val at `70/30`). `assets/dataset_consolidated.h5` holds `118,114` clips (archival only).
- **Unknown / Unsupported:** Original raw `.mp4`/`.mov` video count prior to augmentation/balancing is not fully preserved inside `assets/dataset.h5`.

### Q4. Why is each sequence fixed at $T = 20$ frames, and how are variable-length videos converted to 20 frames?
- **Reasoning:** Isolated lexical signs typically last `0.7–2.5` seconds (`20–75` frames at 30 FPS). Resampling every isolated video deterministically to $T = 20$ evenly spaced indices normalizes temporal duration across fast and slow signers while keeping recurrent BPTT depth short (`20` steps) for fast CPU inference.
- **Code Reference:** `src/core/config.py:150` (`SEQUENCE_LENGTH = 20`), `src/preprocessing/preprocess.py:854, 918` (`normalize_landmarks_sequence` using `np.linspace(0, total_frames - 1, 20, dtype=int)`).
- **Equations:** Sampled frame indices $k_t = \lfloor \text{linspace}(0, L-1, 20)_t \rfloor$ for raw video length $L \ge 1$ (short clips with $L < 20$ repeat frames via index rounding/padding).
- **Numerical Results:** Every stored clip has exact tensor shape **`(20, 506)`** in `float32` (`40,480` bytes uncompressed; `5,060` position values + `5,060` velocity values = `10,120` floats).
- **Unknown / Unsupported:** No ablation over $T \in \{16, 20, 30, 45\}$ exists in `results/` or `logs/`, so optimality of $T=20$ vs $T=32$ is unmeasured.

### Q5. What is the exact layout of the 506-dimensional per-frame feature vector?
- **Reasoning:** Each frame concatenates a `253-D` spatial position block (`0:253`) and a `253-D` first-order temporal velocity block (`253:506`). The position block encodes intrinsic left/right hand pose (`126-D`), extrinsic face-relative left/right hand location (`126-D`), and a scalar hand-to-face proximity distance (`1-D`).
- **Code Reference:** `src/core/config.py:73-151`, `src/shared/feature_extractor.py:19-134` (`extract_features`), `src/preprocessing/preprocess.py:920-934` (`_add_velocity`).
- **Equations:**
  $$\mathbf{x}_t = \big[\underbrace{\tilde{\mathbf{p}}_{L,t}}_{0:63} \;\|\; \underbrace{\tilde{\mathbf{p}}_{R,t}}_{63:126} \;\|\; \underbrace{\mathbf{r}_{L,t}}_{126:189} \;\|\; \underbrace{\mathbf{r}_{R,t}}_{189:252} \;\|\; \underbrace{d_t}_{252} \;\|\; \underbrace{\mathbf{v}_t}_{253:506}\big] \in \mathbb{R}^{506}$$
- **Numerical Results:** `63 + 63 + 63 + 63 + 1 = 253` position dims; `253 + 253 = 506` total dims per frame.
- **Unknown / Unsupported:** Any documentation claim mentioning `504-D` (`model.py:483` comment) or `475-D` (`Paper/Complete_System_Pipeline_Architecture.md`) is a stale comment—`models/model.pth` `conv_pw.weight` has exact shape `(128, 506, 1)`.

### Q6. Which MediaPipe models are used, and how many raw landmarks do they detect?
- **Reasoning:** The system uses two MediaPipe Tasks vision models: `HandLandmarker` (`num_hands=2`, `21` 3D landmarks per hand) and `FaceLandmarker` (`468` or `478` 3D FaceMesh landmarks, from which **only 3 rigid anchor indices** are read: nose tip `1`, left outer eye corner `33`, right outer eye corner `263`).
- **Code Reference:** `src/core/webcam.py:540-595` (`HandLandmarker`, `FaceLandmarker` setup), `src/shared/feature_extractor.py:52-88` (indices `1, 33, 263`).
- **Equations:** Active raw points actually consumed per frame: $2 \times 21\text{ (hands)} + 3\text{ (face anchors)} = 45$ 3D points ($135$ raw scalars transformed into $253$ spatial + $253$ velocity features).
- **Numerical Results:** MediaPipe `HandLandmarker` takes **`41.45 ms`** mean and `FaceLandmarker` takes **`24.37 ms`** mean on Intel Core i5-1235U (`65.82 ms` uncached; reduced to **`16.73 ms`** with 1-in-5 face caching).
- **Unknown / Unsupported:** MediaPipe Pose / Holistic (shoulders, elbows, torso) is **never** imported or used anywhere in the repository (`0` commits in git history).

### Q7. How are wrist-centered hand coordinates (`0:126`) normalized, and what invariance does this provide?
- **Reasoning:** Subtracting the wrist (`landmark 0`) removes 3D translation in the camera frame, and dividing by the maximum Euclidean distance from the wrist to any of the 21 joints scales the hand to a unit sphere, making the `0:126` block invariant to camera distance and signer hand size.
- **Code Reference:** `src/shared/feature_extractor.py:19-50`, `src/preprocessing/preprocess.py:862-878`.
- **Equations:** $\tilde{P}_{h,i} = \frac{P_{h,i} - P_{h,0}}{\max_{j \in \{0..20\}} \|P_{h,j} - P_{h,0}\|_2}$ (if denominator $> 10^{-6}$, else $0$).
- **Numerical Results:** Every valid coordinate satisfies $\|\tilde{P}_{h,i}\|_2 \le 1.0$, with $\tilde{P}_{h,0} = (0, 0, 0)$ (so indices `0:3` and `63:66` are always zero!).
- **Unknown / Unsupported:** Does **not** provide 3D camera-viewpoint rotation invariance (tilting the camera rotates $\tilde{P}_{h,i}$).

### Q8. How are face-relative hand coordinates (`126:252`) computed, and why are they needed if we already have wrist-centered coordinates?
- **Reasoning:** Wrist-centered coordinates (`0:126`) throw away *where* the hand is in space! In ISL, identical handshapes mean completely different words depending on whether placed at the forehead, chin, chest, or ear. Anchoring raw hand joints to the nose tip (`FaceMesh[1]`) and scaling by 3D inter-ocular distance (`||FaceMesh[33] - FaceMesh[263]||_2`) encodes anatomical location relative to the signer's head.
- **Code Reference:** `src/shared/feature_extractor.py:52-88`, `src/preprocessing/preprocess.py:880-906`.
- **Equations:** $R_{h,i} = \frac{P_{h,i} - F_1}{\max(\|F_{263} - F_{33}\|_2, 10^{-4})}$ for $i \in \{0,\dots,20\}$.
- **Numerical Results:** Produces `63` dims per hand (`126` total). Note that `api/README.md:167` erroneously documents 2D `hypot(rx-lx, ry-ly)`, whereas Python training uses 3D `np.linalg.norm`.
- **Unknown / Unsupported:** Sensitivity of $R_{h,i}$ to large signer head yaw/pitch rotations has not been benchmarked separately.

### Q9. What happens in the feature vector when one hand, both hands, or the face is missing/occluded in a frame?
- **Reasoning:** Landmark detectors frequently drop a hand during fast motion blur or self-occlusion, or miss the face if the signer steps too close. The feature extractor must output a deterministic finite vector without NaNs.
- **Code Reference:** `src/shared/feature_extractor.py:35-49, 75-88, 123-130`.
- **Equations:** Missing left hand $\implies \tilde{\mathbf{p}}_{L,t} = \mathbf{0}_{63}, \mathbf{r}_{L,t} = \mathbf{0}_{63}$; missing face $\implies \mathbf{r}_{L,t} = \mathbf{r}_{R,t} = \mathbf{0}_{126}$ and fallback proximity $d_t = 1.0$.
- **Numerical Results:** Fallback proximity value `1.0` contrasts with valid detected proximity mean `8.96` (`range 0.0..58.51`). Notice that when a hand drops out at frame $t$, velocity $\mathbf{v}_t = \mathbf{0} - \mathbf{f}_{t-1} = -\mathbf{f}_{t-1}$ creates a sharp discontinuity spike!
- **Unknown / Unsupported:** No binary missingness mask channel exists; the network must infer dropout implicitly from exact zeros and velocity spikes (though `tracking_failure` and `partial_hands` categories exist in `processed_negatives/`).

### Q10. How is temporal velocity (`253:506`) computed, and what is its value at frame $t = 0$?
- **Reasoning:** First-order backward finite differences capture instantaneous joint speed and direction of motion between consecutive sampled frames without requiring an extra frame prior to $t=0$.
- **Code Reference:** `src/preprocessing/preprocess.py:920-934` (`_add_velocity`), `src/shared/feature_extractor.py:132-134`.
- **Equations:** $\mathbf{v}_0 = \mathbf{0}_{253}$, and $\mathbf{v}_t = \mathbf{f}_t - \mathbf{f}_{t-1}$ for $t \in \{1, \dots, 19\}$ (no division by $\Delta t$).
- **Numerical Results:** Appends `253` dims per frame (`5,060` floats per 20-frame sequence), where row `0` of velocity (`x[:, 0, 253:506]`) is identically zero across all `93,798` clips.
- **Unknown / Unsupported:** Second-order acceleration ($\mathbf{a}_t = \mathbf{v}_t - \mathbf{v}_{t-1}$) was not explicitly appended (left to the `k=3` depthwise Conv1D kernel).

### Q11. What is the `__reject__` class, and what types of recordings are inside `processed_negatives/`?
- **Reasoning:** In live signing, a user spends significant time resting, scratching their face, waving, transitioning between signs, or performing out-of-vocabulary gestures. Class `300` (`__reject__`) represents non-target movements that should be suppressed rather than misclassified into one of the 300 target words.
- **Code Reference:** `src/preprocessing/dataset.py:135-148`, `src/data_collection/collect_negatives.py`, `audit_icmai/epenthesis_filters_results.json` (23-category inventory).
- **Equations:** Label index $y = 300 \in \{0, \dots, 300\}$.
- **Numerical Results:** `3,915` `.npy` clips (`2,741` train / `1,174` held-out val) spanning **`23` sub-folders**: `10` non-sign motion/failure categories (`idle`, `random_hand_movement`, `transitions`, `tracking_failure`, `partial_hands`, `other_people`, `face_touch`, `pointing`, `gestures`, `wave`) and `13` archived/out-of-vocabulary lexical word folders (`good_morning`, `good_afternoon`, `good_evening`, `good_night`, `nice`, `tall`, `strong`, `new`, etc.—note `new` actually overlaps an active vocabulary word!).
- **Unknown / Unsupported:** Due to `train_continuous.py:109-111`, **zero** of these `3,915` clips were actually loaded when `models/model.pth` was trained (`1.62%` raw argmax recall; `71.21%` with confidence threshold $t=0.7$).

### Q12. What are the main parallel and sequential stages of `SignLanguageGRU` from input to output?
- **Reasoning:** `SignLanguageGRU` uses a dual-branch spatial-temporal frontend (parallel `Conv1D` over all 506 features + `LightweightSpatialGNN` over 126 raw hand features), fuses and gates them at the frame level, models bidirectional sequence context via a 3-layer BiGRU, pools across time via 4-head `HybridAttention` + mean skip, and classifies via a 2-layer MLP.
- **Code Reference:** `src/training/model.py:408-848` (`SignLanguageGRU.__init__` and `forward`).
- **Equations:** $(B,20,506) \to [\text{Conv1D }(B,20,128) \,\|\, \text{GNN }(B,20,16)] = (B,20,144) \xrightarrow{\text{gate+proj}} (B,20,64) \xrightarrow{\text{3L-BiGRU+LN}} (B,20,128) \xrightarrow{\text{HybridAttn+Mean}} (B,128) \xrightarrow{\text{MLP}} (B,301)$.
- **Numerical Results:** **`364,540` total parameters** in `models/model.pth` (`356,091` active + `8,449` in dead `SpatialAttention`).
- **Unknown / Unsupported:** Retraining-from-scratch ablation isolating each branch's standalone accuracy gain was not run.

### Q13. How many total parameters does your model have, and which component contains the majority of them?
- **Reasoning:** Edge deployment requires parameter economy; knowing where parameter mass sits explains both memory footprint and quantization behavior.
- **Code Reference:** `src/training/model.py:486-652`, verified on `models/model.pth` (`audit_icmai/task3_results.json`).
- **Equations:** $82,048\text{ (Conv1D)} + 520\text{ (GNN)} + 4,673\text{ (Gate)} + 9,408\text{ (Proj)} + 199,168\text{ (BiGRU+LN)} + 18,693\text{ (HybridAttn)} + 8,449\text{ (Dead SpatialAttn)} + 41,581\text{ (FC)} = \mathbf{364,540}$.
- **Numerical Results:** The **3-layer BiGRU** (`198,912` params, **`54.57%`**) holds over half of all weights, followed by **Conv1D** (`82,048`, **`22.51%`**) and **FC classifier** (`41,581`, **`11.41%`**), whereas `LightweightSpatialGNN` uses only **`520` parameters (`0.14%`)**! (Optional 4-domain DANN head adds `8,516` $\to 373,056$).
- **Unknown / Unsupported:** Whether shrinking BiGRU from 3 layers to 2 layers preserves the same `97.36%` accuracy was not ablated.

### Q14. Why did you use a Bidirectional GRU instead of a standard RNN, LSTM, or Transformer?
- **Reasoning:** Vanilla RNNs suffer vanishing gradients across 20 steps; LSTMs require 4 gates and dual cell/hidden states (`33%` more parameters than a 3-gate GRU); Transformers lack built-in sequential inductive bias on short `T=20` trajectories and require $O(T^2)$ attention matrices per layer. Bidirectionality allows early preparation frames ($t=0..5$) to be interpreted using future stroke-apex frames ($t=8..14$) and vice versa.
- **Code Reference:** `src/training/model.py:586-594` (`nn.GRU(..., hidden_size=64, num_layers=3, bidirectional=True, dropout=0.30)`).
- **Equations:** Parameter ratio $\frac{\text{Params}(\text{GRU})}{\text{Params}(\text{LSTM})} = \frac{3(d_{\text{in}}d_h + d_h^2 + 2d_h)}{4(d_{\text{in}}d_h + d_h^2 + 2d_h)} = \mathbf{0.75}$ (saves `66,304` parameters here!).
- **Numerical Results:** `198,912` parameters across 3 bidirectional layers (`64` hidden units per direction $\to 128\text{-D}$ output).
- **Unknown / Unsupported:** No controlled head-to-head LSTM or Transformer baseline trained on this exact 301-class HDF5 split exists in `results/`.

### Q15. What is the graph topology used in `LightweightSpatialGNN`?
- **Reasoning:** A human hand has a fixed skeletal tree plus soft-tissue palm couplings across the metacarpophalangeal (MCP) knuckles. Modeling those physical connections lets each joint aggregate 3D positions from its anatomical neighbors.
- **Code Reference:** `src/training/spatial_gnn.py:44-137` (`HAND_EDGES`, `build_hand_adjacency_matrix`).
- **Equations:** $21$ nodes, $24$ undirected edges (`5` wrist-to-base + `15` finger-bone segments + `4` cross-palm MCP edges `(1,5),(5,9),(9,13),(13,17)`) + $21$ self-loops, normalized via $\hat{A} = \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2} \in \mathbb{R}^{21 \times 21}$.
- **Numerical Results:** `69 / 441` (`15.65%`) entries of $\hat{A}$ are non-zero; node degrees (with self-loops) range from `2` (5 fingertips) to `6` (wrist).
- **Unknown / Unsupported:** No inter-hand edges (connecting left hand to right hand) or hand-to-face graph edges exist in `HAND_EDGES`.

### Q16. Does `LightweightSpatialGNN` learn separate weights for the left hand and right hand?
- **Reasoning:** Sharing GCN weights across both hands halves GCN parameter count and ensures a handshape feature detector (e.g., closed fist, index point, pinch) learned on the dominant right hand automatically applies to the left hand, while concatenating `[left_pooled, right_pooled]` afterward preserves handedness for asymmetric two-handed signs.
- **Code Reference:** `src/core/config.py:618` (`gnn_shared_weights = True`), `src/training/spatial_gnn.py:254-258, 308-355`.
- **Equations:** $\mathbf{g}_t = \operatorname{ReLU}([\max_i H_{t,L,i}^{(2)} \,\|\, \max_i H_{t,R,i}^{(2)}] W_{\text{proj}} + \mathbf{b}_{\text{proj}}) \in \mathbb{R}^{16}$.
- **Numerical Results:** Both hands are stacked into batch dimension `(B*20*2, 21, 3)` during GCN layers (`248` shared GCN params), then unstacked to `(B*20, 16)` for `final_proj` (`272` params). *(Note: even the `else` branch at `spatial_gnn.py:257-258` is identical code—separate per-hand GCN weights were never implemented!)*
- **Unknown / Unsupported:** Whether mirroring the x-coordinate of the left hand before weight sharing would improve symmetry invariance was not tested.

### Q17. What is the intuition behind "Proximity-Biased Attention" in Indian Sign Language?
- **Reasoning:** In continuous or loosely trimmed isolated clips, the beginning and end frames often capture the hands rising from or dropping toward a resting position near the waist/lap (large distance $d_t$ from the nose), whereas lexical articulation occurs in the upper signing space near the face/upper chest (smaller $d_t$). Biasing half of the temporal attention heads with a Gaussian decay in $d_t$ encourages those heads to attend to active signing frames while leaving the other 2 heads free to attend anywhere.
- **Code Reference:** `src/training/model.py:75-79` (`_gaussian_log_bias`), `src/training/model.py:196-300` (`HybridAttention`).
- **Equations:** $b_{\text{prox}}(d_t; \sigma) = -\frac{d_t^2}{2\max(\sigma, 10^{-4})^2}$, added to attention logits of heads `2` and `3` (`0` and `1` unbiased).
- **Numerical Results:** Initialized at $\sigma_{\text{init}} = 0.15$; learned in `models/model.pth` as **`\sigma = 9.1635`**; test-time knockout ($\sigma \to 10^6$) changes 300-sign accuracy by **`-0.0037 pp`** (`97.3595% -> 97.3558%`).
- **Unknown / Unsupported:** Because $\sigma$ expanded to `9.1635` (due to $d_t$ having mean `8.96`), empirical benefit over standard 4-head attention is **unproven** without a retrained ablation.

### Q18. How was the dataset split into training and evaluation sets?
- **Reasoning:** `_disjoint_stratified_split` partitions sample indices independently within each of the 301 classes using a fixed PRNG (`np.random.default_rng(42)`), assigning `70%` to training and `30%` to validation so class proportions are preserved identically in both splits.
- **Code Reference:** `src/core/config.py:665-666` (`val_split = 0.30, random_seed = 42`), `src/training/train.py:183-218` (`_disjoint_stratified_split`).
- **Equations:** For class $c$ with $N_c$ clips, $N_{c,\text{val}} = \max(1, \min(N_c - 1, \operatorname{round}(0.30 N_c)))$ and $N_{c,\text{train}} = N_c - N_{c,\text{val}}$.
- **Numerical Results:** Out of `93,798` clips: **`65,659` train** (`210` per 300-sample sign + `128` `clean` + `2,741` `__reject__`) and **`28,139` held-out validation** (`90` per 300-sample sign + `55` `clean` + `1,174` `__reject__`).
- **Unknown / Unsupported:** There is **no** third held-out test split separate from the `30%` validation split used for model selection, and splitting occurred **after** offline augmentation (`48.73%` SHA-256 overlap).

### Q19. What optimizer, batch size, learning rate, and loss function were used to train `models/model.pth`?
- **Reasoning:** Small-batch AdamW with decoupled weight decay, inverse-frequency class-weighted label-smoothed Cross-Entropy, Mixup, and plateau LR halving provides stable CPU optimization on recurrent-convolutional networks.
- **Code Reference:** `src/train_continuous.py:130-195` (actual trainer of `model.pth`), `src/core/config.py:657-700`.
- **Equations:** $\mathcal{L}_{\text{CE}}^{\varepsilon=0.05}$ with `AdamW(lr=5e-4, weight_decay=0.015)` and `ReduceLROnPlateau(mode='max', factor=0.5, patience=5)` at `batch_size = 8`.
- **Numerical Results:** Saved at **`epoch = 50`** (`saved val_acc = 83.1030%` on `35,965` Phase-1 clips = `97.36%` on `26,965` held-out signs + `40.39%` on `9,000` synthetic transitions).
- **Unknown / Unsupported:** Exact per-epoch learning rate trajectory and loss curve of the 50-epoch run are `NOT FOUND` (no training log file persisted in `logs/`).

### Q20. What accuracy and Macro F1-score does `models/model.pth` achieve on the held-out dataset?
- **Reasoning:** Accuracy measures overall hit rate, while Macro F1 averages class-wise $F_1 = \frac{2PR}{P+R}$ equally across all classes so failure on a minority/reject class is visible. Both 301-class (including `__reject__`) and 300-sign (lexical signs only) metrics must be distinguished.
- **Code Reference:** `audit_icmai/task1_eval_audit.py`, `audit_icmai/verify_abstract_15.py` (`audit_icmai/task1_results.json`, `abstract_15_verification.json`).
- **Equations:** $\text{Macro-F1} = \frac{1}{C}\sum_{c=0}^{C-1} \frac{2\,\text{TP}_c}{2\,\text{TP}_c + \text{FP}_c + \text{FN}_c}$.
- **Numerical Results:** On the `28,139` held-out validation split (`seed=42`):
  - **300 Valid ISL Signs (`n = 26,965`):** **`97.36%` Accuracy** (`26,253 / 26,965`), **`97.19%` Macro F1**, **`99.54%` Top-5 Accuracy**.
  - **All 301 Classes (`n = 28,139`):** **`93.37%` Accuracy** (`26,272 / 28,139`), **`95.06%` Macro F1** (`93.96%` Macro P / `97.04%` Macro R).
  - **Leakage-Controlled ($\max\cos < 0.90$, `n = 5,300` signs):** **`93.30%` 300-Sign Accuracy** (`94.82%` present-class Macro F1).
- **Unknown / Unsupported:** Legacy abstract numbers (`94.13%` acc / `95.81%` Macro F1 / `98.33%` webcam acc) came from unsplit full-corpus scripts (`92,519` clips, `70%` train) and must not be cited as held-out test figures.

### Q21. Why did you export the model to ONNX and apply INT8 quantization?
- **Reasoning:** Deploying full PyTorch (`libtorch`) on low-power edge laptops or clinical kiosks carries heavy runtime memory overhead and slow Python dispatch (`14.87 ms`/clip). Exporting to a static ONNX computation graph enables operator fusion in ONNX Runtime (`1.87–2.47 ms`/clip) and dynamic INT8 weight quantization shrinks disk size under `1 MiB`.
- **Code Reference:** `src/inference/export_onnx.py`, `src/training/train.py:984-1029`, `src/inference/quantize_onnx.py`, fixed in `audit_icmai/export_fix/run_export_fix.py`.
- **Equations:** Speedup factor $\frac{14.87\text{ ms (PyTorch)}}{1.87\text{ ms (ONNX FP32 1t)}} = \mathbf{7.95\times}$ (`5.00×` for auto-thread INT8 at `2.97 ms`).
- **Numerical Results:** Clean opset-17 ONNX FP32 is **`1.400 MiB`** (`93.37%` 301-acc, `100.0%` PyTorch parity); clean opset-17 INT8 is **`0.993 MiB`** (`1.041 MB` decimal, `93.00%` 301-acc, `-0.36 pp` delta).
- **Unknown / Unsupported:** Note that the originally committed `models/model.onnx` used `opset 18, dynamo=True`, which caused a `-5.60 pp` bug (`87.77%`); replacing it requires the verified `opset 17, dynamo=False` export.

### Q22. What hardware was used for all latency and training runtime benchmarks, and does the system run in real time on CPU?
- **Reasoning:** "Real-time edge deployment" must be tied to concrete CPU hardware and a `33.33 ms` (`30 FPS`) per-frame budget covering *both* MediaPipe landmark extraction and neural inference.
- **Code Reference:** `results/end_to_end/metadata.json:8-11`, `audit_icmai/task3_results.json`, `audit_icmai/task_c_results.json`.
- **Equations:** End-to-end frame time $T_{\text{frame}} = T_{\text{MediaPipe}} + T_{\text{feat}} + T_{\text{ONNX}} + T_{\text{post}} = 16.73 + 0.12 + 2.47 + 0.10 \approx \mathbf{19.42\text{ ms}} < 33.33\text{ ms}$.
- **Numerical Results:** Benchmarked on a **12th Gen Intel Core i5-1235U** laptop CPU (`10` physical / `12` logical cores, `15.71 GB` RAM, Windows 11, no discrete GPU): **`~51–53 FPS`** end-to-end with 1-in-5 face-landmark caching (`~14.4 FPS` / `69.4 ms` if FaceMesh runs uncached every frame). Training 1 epoch takes **`20.91 min`** on the same CPU.
- **Unknown / Unsupported:** Latency on Raspberry Pi / ARM SBCs or mobile smartphones was **not** measured.

### Q23. What is the difference between the two live inference applications (`api/app.py` vs. `src/core/webcam.py`)?
- **Reasoning:** The repository supports two deployment topologies: (1) a client-server **FastAPI WebSocket backend** (`api/app.py`) where a browser/frontend extracts 506-D features and streams JSON frames to `/ws/translate`, and (2) a standalone **local OpenCV + MediaPipe desktop app** (`src/core/webcam.py`) capturing camera frames directly in Python.
- **Code Reference:** `api/app.py:555-785`, `api/session.py:25-115`, `src/core/webcam.py:450-1395`.
- **Equations:** `api/app.py` slides a `deque(maxlen=20)` by 1 frame (`20` consecutive frames); `webcam.py:473, 1179` buffers `deque(maxlen=60)` and subsamples `20` frames (`stride ~ 3`).
- **Numerical Results:** `api/app.py` loads `models/model_int8.onnx` (via `EnsembleModel`, though `onnx_ensemble.py:104` actually picks FP32 `model.onnx` if present!); `webcam.py` searches `models/ensemble` and `src/core`, misses `models/model.onnx`, and falls back to PyTorch `models/model.pth` (`14.87 ms`).
- **Unknown / Unsupported:** The external Next.js web frontend referenced in `api/README.md:3` lives outside this repository (`NOT FOUND`).

### Q24. Why is `FaceLandmarker` cached every 5 frames in live webcam mode while `HandLandmarker` runs every frame?
- **Reasoning:** During signing, fingers move rapidly at high velocity (`> 1–2 m/s`), requiring 30 FPS tracking, whereas the signer's nose tip (`FaceMesh[1]`) and inter-ocular span (`||FaceMesh[33]-FaceMesh[263]||`) remain virtually stationary over `5` frames (`~167 ms`). Running 478-point FaceMesh every 5th frame removes `80%` of face-detection CPU cost with negligible coordinate drift.
- **Code Reference:** `src/core/webcam.py:86-87` (`FACE_DETECTION_INTERVAL = 5`), `benchmarks/benchmark_results.json`.
- **Equations:** Amortized perception cost $T_{\text{MP}} \approx T_{\text{hand}} + \frac{1}{5} T_{\text{face}}$.
- **Numerical Results:** Cuts MediaPipe per-frame latency from **`65.82 ms` (`15.2 FPS`) down to `16.73 ms` (`59.8 FPS` perception ceiling — a `3.93×` speedup)**!
- **Unknown / Unsupported:** Impact of 1-in-5 face caching on recognition accuracy during rapid head-shake signs (e.g., negation) was not separately quantified.

### Q25. What is "movement epenthesis" in continuous sign language recognition?
- **Reasoning:** Borrowed from phonology, **movement epenthesis** refers to the involuntary transitional hand trajectory connecting the end position of Sign $A$ to the starting position of Sign $B$. Because an isolated sign classifier trained on closed vocabulary partitions $\mathbb{R}^{20 \times 506}$ exhaustively, transitional trajectories passing near intermediate sign manifolds trigger spurious false-word insertions.
- **Code Reference:** `src/augmentations1/transition_generator.py`, `src/inference/temporal_postprocessor.py`, `audit_icmai/run_epenthesis_audit.py`.
- **Equations:** For ground-truth stream $[A, B]$ of length $N=2$, Word Error Rate $\text{WER} = \frac{I + D + S}{2}$ spikes when insertions $I \gg 0$.
- **Numerical Results:** On `1,000` Type (i) synthetic 2-sign streams (`20f A + 20f real reject + 20f B`), raw sliding-window `argmax` emits **`5.960` spurious word insertions per stream** (`302.45%` WER, `92.90%` false-sign rate on pure transition windows, **`0.40%`** exact `[A, B]` accuracy)!
- **Unknown / Unsupported:** Epenthesis rates on natural unsegmented multi-sign ISL video recordings were not measured (only synthetic streams exist).

### Q26. What are the four data source domains in `assets/dataset.h5`, and what share of the dataset comes from each?
- **Reasoning:** `compile_hdf5.py` tags each sample's recording origin by filename prefix into four domain categories: custom/augmented webcam captures (`webcam`), INCLUDE corpus MVI camera files (`MVI`), INCLUDE corpus non-MVI files (`unknown`), and synthetic Conditional VAE sequences (`cvae`).
- **Code Reference:** `src/tools/compile_hdf5.py:72-85`, `audit_icmai/task1_results.json:326-331`, `audit_icmai/domain_decodability_probe.json`.
- **Equations:** $91,291 + 1,093 + 1,037 + 377 = 93,798$ (when `3,915` webcam NPY negatives are included alongside `89,883` HDF5 clips).
- **Numerical Results:**
  - `webcam`: **`91,291` (`97.33%`)** (`87,376` HDF5 signs + `3,915` NPY rejects) — `97.96%` held-out sign acc.
  - `MVI`: **`1,093` (`1.17%`)** — `81.25%` held-out sign acc.
  - `unknown`: **`1,037` (`1.11%`)** — `72.14%` held-out sign acc.
  - `cvae`: **`377` (`0.40%`)** — `55.24%` held-out sign acc.
- **Unknown / Unsupported:** Individual human signer IDs within `webcam`, `MVI`, and `unknown` are **unknown / unrecorded**.

### Q27. What is Farthest Point Sampling (FPS), and how was it used in dataset preparation?
- **Reasoning:** After offline geometric and merge augmentations expanded certain classes past 300 clips while others needed balancing, greedy Farthest Point Sampling (`_fps_select`) selected the most mutually distant `.npy` trajectories in L2-normalized feature space up to the `300`-clip class cap—maximizing intra-class kinematic coverage rather than picking random duplicates.
- **Code Reference:** `src/preprocessing/cleanup_dataset_npy.py:102-153` (`_fps_select`).
- **Equations:** Iteratively add $x^* = \arg\max_{x \in \mathcal{U}} \min_{s \in \mathcal{S}} \|\hat{x} - \hat{s}\|_2$ on L2-normalized flattened clips after pruning exact near-duplicates ($\|\hat{x} - \hat{y}\|_2 < 10^{-3}$).
- **Numerical Results:** Capped `299` of `300` lexical classes at **`300` sequences each** (`clean` had `183` $\to 89,883$ total HDF5 clips); original unaugmented recordings were kept unconditionally before filling remaining slots via FPS on `_aug_`/`_merge_` files. (`3,915` `__reject__` files were **not** FPS-capped).
- **Unknown / Unsupported:** Because FPS ran *before* train/val splitting, diverse boundary variants selected from the same base clip were distributed across both train and val splits.

### Q28. What regularization techniques are active during model training?
- **Reasoning:** Preventing a `364.5K`-parameter recurrent-convolutional model from memorizing `65,659` landmark trajectories requires coordinated spatial, temporal, output, and weight-level regularization.
- **Code Reference:** `src/core/config.py:582, 591, 594, 660-700`, `src/training/model.py:529, 579, 592, 626, 639`, `src/training/train.py:557, 602, 709, 720`.
- **Equations:** Decoupled weight decay $\mu = 0.015$, Label Smoothing $\varepsilon = 0.05$, Mixup $\lambda \sim \operatorname{Beta}(0.3, 0.3)$ ($p=0.5$), global gradient clipping $\|\mathbf{g}\|_2 \le 1.0$.
- **Numerical Results:** Active dropout rates: **`0.10`** (`Conv1D`, `GNN` layer 1, `input_proj`), **`0.30`** (`3-layer BiGRU` inter-layer), **`0.25`** (`pre-FC` and `intra-FC`), plus early stopping (`patience = 15` epochs) and online Gaussian noise/scale/rotation inside `_BalancedAugSubset`.
- **Unknown / Unsupported:** Individual regularization ablation (e.g., Mixup ON vs OFF) was not logged.

### Q29. Which ISL signs perform best and which perform worst on the held-out set, and why?
- **Reasoning:** Signs with distinctive two-handed trajectories or unique head-anchored locations separate cleanly in `506-D` space, whereas pronominal pointing minimal pairs or signs distinguished solely by facial expression collapse without conversational or facial-blendshape cues.
- **Code Reference:** `audit_icmai/task1_per_class.csv`, `audit_icmai/FINDINGS.md:182`.
- **Equations:** Class recall $R_c = \frac{\text{TP}_c}{N_{c,\text{val}}}$ ($N_{c,\text{val}} = 90$ for 299 signs, `55` for `clean`, `1,174` for `__reject__`).
- **Numerical Results:** Over **220 of 300 lexical signs achieve $\ge 97.8\%$ recall** (`88–90 / 90`), whereas the worst lexical classes are: **`his` (`0.00%`, `0/90`, confused with `him`/`he`)**, **`good` (`18.89%`, `17/90`, confused with `nice`)**, **`5` (`35.56%`, `32/90`)**, **`ugly` (`65.56%`, `59/90`, lacks facial disgust expression)**, and **`nice` (`81.11%`)**, alongside raw **`__reject__` (`1.62%`, `19/1,174`)**.
- **Unknown / Unsupported:** Whether adding MediaPipe FaceMesh blendshapes resolves `ugly` and `good/nice` remains untested future work.

### Q30. Does the system perform full grammatical ISL-to-English sentence translation (NLP reordering)?
- **Reasoning:** Indian Sign Language follows Subject-Object-Verb (SOV) and topic-comment ordering without English copulas (*am/is/are*) or articles. The repository includes a rule-based `NLPPostProcessor` (`src/inference/nlp_postprocessor.py`) for basic capitalization, deduplication, and heuristic verb conjugation—**not** a neural Seq2Seq or LLM translator (external Groq/Sarvam/Ollama references in archival docs do not exist in code).
- **Code Reference:** `src/inference/nlp_postprocessor.py:1-180`, `api/session.py:72` (disabled unless requested).
- **Equations:** Rule-based token list transformation $[w_1, \dots, w_m] \mapsto \text{string}$.
- **Numerical Results:** Zero neural parameters; furthermore, our code audit caught a bug at `nlp_postprocessor.py:58` where `'i'` is listed inside `SINGULAR_PRONOUNS`, turning `"i go" -> "I goes"` and `"i have" -> "I has"`!
- **Unknown / Unsupported:** BLEU / ROUGE translation metrics do not exist because no parallel ISL-sentence-to-English corpus exists in the repo.


---

## Part II — Intermediate Examiner Questions (`Q31–Q65`)

### Q31. Why did you use symmetric Kipf–Welling degree normalization $\hat{A} = \tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ instead of raw adjacency $\tilde{A}$ or row-normalized $\tilde{D}^{-1}\tilde{A}$?
- **Reasoning:** Multiplying unnormalized $\tilde{A}$ scales each joint's feature magnitude by its degree ($\text{deg}(\text{wrist}) = 6$ vs $\text{deg}(\text{fingertip}) = 2$), causing multi-layer activation growth at hub joints. Symmetric normalization $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ keeps $\hat{A}$ real symmetric with eigenvalues bounded in $[-1, 1]$ ($\rho(\hat{A}) = 1$) while weighting messages equally by both sender and receiver degrees.
- **Code Reference:** `src/training/spatial_gnn.py:96-111` (`build_hand_adjacency_matrix`).
- **Equations:** $\hat{A}_{ij} = \frac{\tilde{A}_{ij}}{\sqrt{\tilde{D}_{ii} \tilde{D}_{jj}}}$, where $\tilde{A} = A + I_{21}$ and $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$.
- **Numerical Results:** Wrist self-loop entry $\hat{A}_{0,0} = 1/6 \approx 0.1667$; fingertip self-loop entry $\hat{A}_{4,4} = 1/2 = 0.5000$; wrist-to-MCP entry $\hat{A}_{0,5} = 1/\sqrt{6 \times 5} = 1/\sqrt{30} \approx 0.1826$.
- **Unknown / Unsupported:** Row-stochastic mean aggregation $\tilde{D}^{-1}\tilde{A}$ or learnable edge weights were not experimentally compared against $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$.

### Q32. Why did you add the 4 cross-palm edges `(1,5), (5,9), (9,13), (13,17)` to the hand skeleton tree?
- **Reasoning:** In a pure kinematic tree rooted at the wrist (`0`), adjacent MCP knuckles (e.g., index MCP `5` and middle MCP `9`) are 2 hops apart via the wrist (`5-0-9`), and fingertips `8` and `12` are 8 hops apart! Adding transverse metacarpal arch edges directly links adjacent finger bases in 1 hop, encoding palm curvature and finger abduction/spread.
- **Code Reference:** `src/training/spatial_gnn.py:67-73` (`HAND_EDGES` palm connections).
- **Equations:** Graph edge count increases from $|\mathcal{E}_{\text{tree}}| = 20$ to $|\mathcal{E}| = 20 + 4 = 24$ undirected edges (`48` off-diagonal non-zeros).
- **Numerical Results:** Reduces shortest path distance between adjacent MCP bases (`5` and `9`) from `2` hops to `1` hop, and between adjacent PIP joints (`6` and `10`) from `4` hops to `3` hops.
- **Unknown / Unsupported:** Even with cross-palm MCP edges, thumb tip (`4`) and index fingertip (`8`) remain `6` hops apart (`4-3-2-1-5-6-7-8`), exceeding the `2`-hop receptive field of a 2-layer GCN prior to global node max-pooling.

### Q33. In `LightweightSpatialGNN`, `gnn_use_residual` is set to `True` in `config.py`. Are residual connections actually active in the GCN layers?
- **Reasoning:** A standard dimensional-matching guard inside `GraphConvLayer.__init__` disables residual addition whenever input and output feature widths differ. Because layer 1 maps `3 -> 16` and layer 2 maps `16 -> 8`, neither layer satisfies `in_features == out_features`.
- **Code Reference:** `src/core/config.py:617` (`gnn_use_residual = True`), `src/training/spatial_gnn.py:157, 187-188, 238-239` (`self.use_residual = use_residual and (in_features == out_features)`).
- **Equations:** Layer 1: $3 \neq 16 \implies \texttt{use\_residual}=\text{False}$; Layer 2: $16 \neq 8 \implies \texttt{use\_residual}=\text{False}$.
- **Numerical Results:** **`0`** active residual connections inside `LightweightSpatialGNN` (would require a `1x1` linear projection shortcut or `16 -> 16` layer 2 to activate).
- **Unknown / Unsupported:** Effect of enabling projected GCN residuals was never tested (though on a 2-layer shallow GCN, over-smoothing is minimal).

### Q34. Notice `LightweightSpatialGNN`'s docstring says "Max-pool over hands -> per-frame embedding", yet what does `forward()` actually do?
- **Reasoning:** Max-pooling symmetrically across left and right hand embeddings (`max(u_L, u_R)`) would make the GNN blind to *which* hand performed a gesture! Inspecting `forward()` shows the author wisely deviated from the docstring and **concatenated** the 8-D left and 8-D right hand vectors into `16-D` before applying `Linear(16, 16) + ReLU`.
- **Code Reference:** Docstring at `src/training/spatial_gnn.py:206` vs actual `forward()` code at `src/training/spatial_gnn.py:342-355`.
- **Equations:** $\mathbf{u}_h = \max_{i \in \{0..20\}} H_h^{(2)}[i,:] \in \mathbb{R}^8$, followed by $\mathbf{g}_t = \operatorname{ReLU}([\mathbf{u}_L \,\|\, \mathbf{u}_R] W_{\text{proj}} + \mathbf{b}_{\text{proj}}) \in \mathbb{R}^{16}$.
- **Numerical Results:** Preserves distinct weights for left (`cols 0:8` of $W_{\text{proj}}$) and right (`cols 8:16` of $W_{\text{proj}}$) hands inside `272` projection parameters.
- **Unknown / Unsupported:** No handedness-flip augmentation (swapping left/right blocks with mirrored $x$ for left-handed signers) is active in `dataset.py`.

### Q35. How does the depthwise-separable residual `Conv1D` frontend reduce parameters compared to a standard `Conv1D` block?
- **Reasoning:** After the initial `1x1` channel compression (`506 -> 128`), a standard temporal `Conv1d(128, 128, kernel_size=3)` mixes all 128 channels across 3 frames simultaneously (`128 * 128 * 3` weights). Factoring into a channel-wise `groups=128` depthwise `k=3` filter (`128 * 1 * 3`) plus a `1x1` pointwise mixer (`128 * 128 * 1`) separates temporal filtering from cross-channel mixing.
- **Code Reference:** `src/training/model.py:490-516, 728-737`.
- **Equations:** $\text{Params}_{\text{dense}} = C^2 k + C = 128^2(3) + 128 = 49,280$ vs $\text{Params}_{\text{sep}} = Ck + (C^2 + C) = 384 + 16,512 = \mathbf{16,896}$.
- **Numerical Results:** Saves **`32,384` parameters (`65.71%` reduction)** in the `k=3` temporal stage (`82,048` total Conv1D frontend parameters including `conv_pw` `64,896` and `GroupNorm` `256`).
- **Unknown / Unsupported:** Because no ReLU sits between `conv_pw` and `conv_dw`/`conv_pw2`, the two linear stages could theoretically be algebraically fused at inference after training, though ONNX Runtime executes them sequentially in `<0.2 ms`.

### Q36. Why did you choose `GroupNorm(8, 128)` instead of `BatchNorm1d(128)` in the Conv1D frontend?
- **Reasoning:** `BatchNorm1d` estimates mean/variance across the mini-batch (`B = 8` during training, `B = 1` at streaming inference). Small batch size `B = 8` yields noisy batch statistics during training (especially when mixed with Mixup), and `BatchNorm` running statistics fail to adapt or corrupt under single-sample streaming test-time adaptation (`TENT`). `GroupNorm(8, 128)` normalizes purely within each individual sample across `8` groups of `16` channels × `20` frames (`320` values per group).
- **Code Reference:** `src/core/config.py:581` (`use_groupnorm = True`), `src/training/model.py:519-523, 739-743`.
- **Equations:** For group $g \in \{0,\dots,7\}$ covering channels $\mathcal{C}_g$ ($|\mathcal{C}_g|=16$): $\hat{u}_{b,c,t} = \gamma_c \frac{u_{b,c,t} - \mu_{b,g}}{\sqrt{\sigma_{b,g}^2 + \epsilon}} + \beta_c$, where $\mu_{b,g}, \sigma_{b,g}^2$ average over $c \in \mathcal{C}_g, t \in \{0..19\}$.
- **Numerical Results:** `256` affine parameters (`128` $\gamma$ + `128` $\beta$); exact invariance between `batch=1` and `batch=64` verified to $10^{-5}$ in ONNX parity tests.
- **Unknown / Unsupported:** `BatchNorm1d` vs `GroupNorm` vs `LayerNorm` accuracy comparison was not separately logged.

### Q37. How does `frame_weight_scorer` differ mathematically and functionally from `HybridAttention`?
- **Reasoning:** `frame_weight_scorer` operates **before** the BiGRU using elementwise **sigmoid** gates $\omega_t \in (0, 1)$ that do *not* sum to 1 ($\sum_t \omega_t \in (0, 20)$), suppressing noisy/blank frames before recurrent state updates propagate across time. `HybridAttention` operates **after** the BiGRU using **softmax** weights ($\sum_t \alpha_t^{(k)} = 1$) across 4 heads to pool the 20 recurrent states into a fixed-length 128-D vector.
- **Code Reference:** `src/training/model.py:561-570, 767-774` (`frame_weight_scorer`) vs `src/training/model.py:196-300, 792-808` (`HybridAttention`).
- **Equations:** Pre-GRU gate: $\tilde{\mathbf{m}}_t = \sigma(W_2\operatorname{ReLU}(W_1\mathbf{m}_t + \mathbf{b}_1) + b_2)\,\mathbf{m}_t \in \mathbb{R}^{144}$; Post-GRU pool: $\mathbf{c}^{(k)} = \sum_{t=0}^{19} \operatorname{softmax}_t(s_t^{(k)}/\hat{\tau}_k)\,\tilde{\mathbf{h}}_t^{(k)} \in \mathbb{R}^{32}$.
- **Numerical Results:** `frame_weight_scorer` costs **`4,673` parameters** (`1.28%` of model); `HybridAttention` costs **`18,693` parameters** (`5.13%`).
- **Unknown / Unsupported:** Empirical distribution of learned $\omega_t$ values across idle vs active sign frames was not logged in `audit_icmai/`.

### Q38. Walk through the exact parameter calculation of the 3-layer Bidirectional GRU (`198,912` parameters).
- **Reasoning:** PyTorch's `nn.GRU` allocates 3 gates (`reset`, `update`, `new`) with separate input-to-hidden biases $\mathbf{b}_{ih}$ and hidden-to-hidden biases $\mathbf{b}_{hh}$ per direction. Layer 0 takes `64-D` input (`input_proj`), whereas Layers 1 and 2 take `128-D` concatenated bidirectional outputs from the preceding layer!
- **Code Reference:** `src/training/model.py:586-593` (`nn.GRU(input_size=64, hidden_size=64, num_layers=3, bidirectional=True)`).
- **Equations:** For a bidirectional GRU layer with input $d_{\text{in}}$ and hidden size $d_h = 64$:
  $$\text{Params}(\ell) = 2 \times 3 \times \left(d_{\text{in}} d_h + d_h^2 + d_h + d_h\right)$$
- **Numerical Results:**
  - **Layer 0 ($d_{\text{in}}=64, d_h=64$):** $6 \times (4096 + 4096 + 128) = 6 \times 8,320 = \mathbf{49,920}$.
  - **Layer 1 ($d_{\text{in}}=128, d_h=64$):** $6 \times (8192 + 4096 + 128) = 6 \times 12,416 = \mathbf{74,496}$.
  - **Layer 2 ($d_{\text{in}}=128, d_h=64$):** $6 \times 12,416 = \mathbf{74,496}$.
  - **Sum:** $49,920 + 74,496 + 74,496 = \mathbf{198,912}$ (`+ 256` post-GRU `LayerNorm(128)` = `199,168`).
- **Unknown / Unsupported:** PyTorch's double-bias convention ($\mathbf{b}_{ir} + \mathbf{b}_{hr}$, $\mathbf{b}_{iz} + \mathbf{b}_{hz}$) contains `384` redundant additive bias scalars on the reset/update gates, standard in cuDNN/ONNX `GRU` ops.

### Q39. How do the 4 heads inside `HybridAttention` specialize in `models/model.pth` according to their learned temperatures $\tau_0, \dots, \tau_3$?
- **Reasoning:** Dividing attention logits by $\hat{\tau}_k = \operatorname{clamp}(\tau_k, 0.1, 10.0)$ controls Shannon entropy of the temporal attention distribution $\alpha^{(k)}$: $\hat{\tau}_k < 1$ sharpens softmax toward single-keyframe `argmax`, whereas $\hat{\tau}_k > 1$ flattens softmax toward smooth multi-frame averaging.
- **Code Reference:** `src/training/model.py:240-244, 289-290`, measured in `audit_icmai/abstract_15_verification.json:2-12`.
- **Equations:** $\alpha_t^{(k)} = \frac{\exp(s_t^{(k)}/\hat{\tau}_k)}{\sum_j \exp(s_j^{(k)}/\hat{\tau}_k)}$.
- **Numerical Results:** All 4 heads started at `temp_init = 1.0`. In `models/model.pth`:
  - **Unbiased standard heads (`0, 1`):** $\tau_0 = \mathbf{0.4453}$, $\tau_1 = \mathbf{0.5194}$ ($\implies \sim 2\times$ sharper keyframe peak selection!).
  - **Proximity-biased heads (`2, 3`):** $\tau_2 = \mathbf{2.3255}$, $\tau_3 = \mathbf{2.7144}$ ($\implies >2.3\times$ smoother broad-window pooling, further damping the proximity penalty $-\frac{d_t^2}{2\tau_k\sigma^2}$!).
- **Unknown / Unsupported:** Visualization of per-head $\alpha_t^{(k)}$ curves across specific sign categories (static vs dynamic signs) has not been plotted into paper figures yet.

### Q40. Why does `SignLanguageGRU` add `gru_out.mean(dim=1)` to the `HybridAttention` output (`context = context + gru_mean`)?
- **Reasoning:** Early in training (especially when $\sigma_{\text{init}} = 0.15$ caused extreme $-1800$ log-bias spikes in heads 2 and 3!), softmax attention can collapse onto 1–2 frames, starving the remaining 18 BiGRU steps of direct classification gradients. Adding the unweighted temporal average $\frac{1}{20}\sum_{t=0}^{19} \mathbf{h}_t^{\text{out}}$ forms a highway shortcut guaranteeing uniform gradient flow to all 20 frames.
- **Code Reference:** `src/training/model.py:805-808` (`gru_mean = gru_out.mean(dim=1); context = context + gru_mean`).
- **Equations:** $\mathbf{c} = \left[\mathbf{c}^{(0)} \,\|\, \mathbf{c}^{(1)} \,\|\, \mathbf{c}^{(2)} \,\|\, \mathbf{c}^{(3)}\right] + \frac{1}{20}\sum_{t=0}^{19} \mathbf{h}_t^{\text{out}} \in \mathbb{R}^{128}$.
- **Numerical Results:** Zero extra parameters; notice that `gru_out` (`H`) is added directly to `head_proj(H)`-weighted `c_attn`, coupling both spaces.
- **Unknown / Unsupported:** Because `context` always contains `gru_out.mean(dim=1)`, it is unknown how much classification accuracy `gru_out.mean(dim=1)` alone would achieve if `HybridAttention` were zeroed out altogether!

### Q41. Explain why `SpatialAttention` (`8,449` parameters) and `use_residual_gru_skip` in `model.py` have zero effect on predictions.
- **Reasoning:** Code inspection must supersede docstrings. In `SpatialAttention.forward`, after computing `spatial_weights` of shape `(B, 3)`, line `405` literally returns the unmodified input `context` (`# For now, spatial weighting is conceptual`). Immediately below, `use_residual_gru_skip` checks whether `input_proj_pooled` (`64-D`) matches `context` (`128-D`), which evaluates `64 == 128` (`False`) on every forward pass.
- **Code Reference:** `src/training/model.py:361-405, 624, 812` (`SpatialAttention`), `src/training/model.py:631, 818-828` (`use_residual_gru_skip`).
- **Equations:** $\frac{\partial \mathcal{L}}{\partial \theta_{\text{SpatialAttn}}} = \frac{\partial \mathcal{L}}{\partial \text{spatial\_weights}} \frac{\partial \text{spatial\_weights}}{\partial \theta_{\text{SpatialAttn}}} = \mathbf{0} \implies \theta_{\text{SpatialAttn}}^{(t)} = (1 - \eta_t\mu)^t \theta_{\text{SpatialAttn}}^{(0)}$ (decays purely toward zero under AdamW weight decay, except `temperature` if uncoupled or zero-grad!).
- **Numerical Results:** Confirmed in `models/model.pth`: `spatial_attention.temperature == 1.0000` (`audit_icmai/abstract_15_verification.json:12`), wasting **`8,449` parameters (`2.32%` of checkpoint)** and `~33 KiB` of FP32 weights.
- **Unknown / Unsupported:** What accuracy a properly wired group-wise channel attention over `(128-D Conv1D, 16-D GNN)` would achieve is untested.

### Q42. How does Label Smoothing ($\varepsilon = 0.05$) change the target distribution and optimal logit gap for $C = 301$ classes?
- **Reasoning:** Hard one-hot cross-entropy pushes the winning logit to $+\infty$, causing overconfident softmax spikes ($0.9999$) even on ambiguous transitions—ruining confidence-threshold rejection! Label smoothing assigns $1 - \varepsilon + \varepsilon/C$ to the true class and $\varepsilon/C$ equally to all 300 non-target classes, bounding the Bayes-optimal logit margin.
- **Code Reference:** `src/core/config.py:661` (`label_smoothing = 0.05`), `src/training/train.py:709` (`nn.CrossEntropyLoss(..., label_smoothing=LABEL_SMOOTHING)`).
- **Equations:** $q_y = 0.95 + \frac{0.05}{301} = 0.950166$, $q_{c \neq y} = \frac{0.05}{301} = 0.0001661$; optimal logit gap $\Delta z^* = \ln(q_y / q_{c \neq y}) = \ln(5719.9) \approx \mathbf{8.6517}$.
- **Numerical Results:** Produces well-separated held-out max-softmax distributions on `models/model.pth`: valid signs median **`0.9841`** (`p05 = 0.8966`) vs real NPY rejects median **`0.3851`** (`audit_icmai/reject_threshold_heldout.json`), enabling $t=0.70$ thresholding (`71.21%` reject recall at `3.63%` false-reject cost).
- **Unknown / Unsupported:** Calibration Expected Calibration Error (ECE) with vs without $\varepsilon = 0.05$ was not ablated.

### Q43. How are inverse-frequency class weights normalized in `_compute_inverse_class_weights`, and why did `__reject__` receive weight `~0.01` in `train_continuous.py` vs `~3.78` in `train.py`?
- **Reasoning:** `_compute_inverse_class_weights` computes $1 / n_c^{\text{power}}$, optionally multiplies `class_weights[reject_idx]` by `reject_multiplier = 50.0`, and rescales so the mean weight across all valid classes equals `1.0`. `train.py:403` passes `reject_idx=300, reject_multiplier=50.0` on `2,741` real negatives, whereas `train_continuous.py:157` omitted `reject_idx` (`default -1`) while feeding `21,000` synthetic transition clips into class `300`!
- **Code Reference:** `src/training/train.py:57-86, 402-404` vs `src/train_continuous.py:157-159`.
- **Equations:** $w_c = \frac{C_{\text{valid}} \cdot \tilde{w}_c}{\sum_{j=0}^{C_{\text{valid}}-1} \tilde{w}_j}$. With $n_{\text{sign}} \approx 210$ and $n_{300} = 21,000$ (`reject_idx=-1`), $\tilde{w}_{300} / \tilde{w}_{\text{sign}} = \frac{210}{21,000} = \mathbf{0.0100}$.
- **Numerical Results:** In `train_continuous.py` Phase 1, a misclassified `__reject__` clip incurred **`100×` less loss penalty** than a misclassified lexical sign (`w_300 ≈ 0.010` vs `w_sign ≈ 1.003`), directly explaining why `model.pth` predicts lexical signs almost everywhere (`97.36%` sign acc, `1.62%` real reject recall).
- **Unknown / Unsupported:** What Phase-1 accuracy `train_continuous.py` would have reached had `reject_idx=300` and real NPY negatives been included for all 50 epochs (our 3-ep and 8-ep fine-tunes reached `97.01%` 301-acc and `82.9–85.5%` reject recall!).

### Q44. Why does `config.py` specify `lr_scheduler = "cosine"`, yet `models/model.pth` was trained with `ReduceLROnPlateau`?
- **Reasoning:** A classic research-codebase divergence: `TrainingConfig` defined `lr_scheduler: str = "cosine"`, and the author wired `if LR_SCHEDULER == "cosine": CosineAnnealingWarmRestarts(...)` inside `_train_fold()` (`train_kfold`), **but forgot to wire it inside single-split `train()` and `train_continuous.py`**, both of which unconditionally instantiate `ReduceLROnPlateau(mode="max", factor=0.5, patience=5)`.
- **Code Reference:** `src/core/config.py:678` vs `src/training/train.py:727-730` (single-split), `src/train_continuous.py:165` (continuous), and `src/training/train.py:919-929` (K-fold).
- **Equations:** Active rule: $\eta_{e+1} = 0.5\,\eta_e$ if $\max_{k \in [e-4, e]} \text{Acc}_{\text{val}}(k) \le \text{Acc}_{\text{best}}$.
- **Numerical Results:** Initial LR $\eta_0 = 5 \times 10^{-4}$, halving (`2.5e-4`, `1.25e-4`, ...) after 5 non-improving validation epochs (`patience = 5`), with early stopping at `patience = 15`.
- **Unknown / Unsupported:** Whether `CosineAnnealingWarmRestarts` would improve single-model convergence over `ReduceLROnPlateau` on the 301-class dataset is untested.

### Q45. Explain how Mixup (`mixup_data`) interacts with 20-frame landmark trajectories—is linear interpolation of two different sign trajectories physically valid?
- **Reasoning:** Geometrically, $\lambda X_a + (1-\lambda) X_b$ blends two wrist-centered and nose-centered 3D hand skeletons frame-by-frame (`t = 0..19`). When $\lambda \approx 0.5$, the interpolated coordinates need not preserve rigid bone lengths! However, because $\alpha = 0.30$ produces a U-shaped $\operatorname{Beta}(0.3, 0.3)$ distribution concentrated near $\lambda \in [0, 0.15] \cup [0.85, 1.0]$ and applies to only `50%` of batches, Mixup acts primarily as **directional Vicinal Risk Minimization (manifold directional noise + soft target smoothing)** rather than midpoint skeleton synthesis.
- **Code Reference:** `src/training/train.py:160-175, 557-580`, `src/core/config.py:694-700`.
- **Equations:** $\tilde{X} = \lambda X_a + (1-\lambda) X_b$, $\lambda \sim \operatorname{Beta}(0.3, 0.3)$ ($\mathbb{E}[\lambda] = 0.5, \operatorname{Var}(\lambda) = 0.15625$). Notice linearity of finite differences holds: $\lambda(f_{a,t}-f_{a,t-1}) + (1-\lambda)(f_{b,t}-f_{b,t-1}) = \tilde{f}_t - \tilde{f}_{t-1}$, **except** `train.py:560` passes unmixed `proximity` of $X_a$!
- **Numerical Results:** Applied on ~`50%` of the `8,218` mini-batches per epoch.
- **Unknown / Unsupported:** Bone-length distortion impact of $\alpha=0.3$ vs manifold mixup in hidden space was not measured.

### Q46. What online augmentations does `ISLDataset._augment()` apply during training, and what geometric bug exists in that function?
- **Reasoning:** To improve robustness to MediaPipe jitter, signer scale differences, and slight camera roll, `_BalancedAugSubset` calls `_augment()` on training clips. However, inspecting `dataset.py:450-536` reveals two geometric inconsistencies in how the `506-D` array is mutated directly.
- **Code Reference:** `src/preprocessing/dataset.py:450-536` (`_augment`).
- **Equations & Bugs:**
  1. **Direct velocity noise & off-by-one slice:** Adds independent i.i.d. Gaussian noise to columns `0:505` (missing column `505` and corrupting velocity `253:506` independently of $f_t - f_{t-1}$!).
  2. **Inconsistent 2D rotation:** Rotates `(x, y)` coordinates of wrist-centered hands (`0:126`) by angle $\theta$, **without** rotating face-relative hand coordinates (`126:252`) or recomputing velocity!
- **Numerical Results:** Affects `100%` of online-augmented samples drawn via `_BalancedAugSubset` (`65,741` oversampled training items per epoch).
- **Unknown / Unsupported:** How much cleaner accuracy (especially on minority `MVI` / `unknown` videos) would be gained by augmenting `253-D` positions consistently and recomputing velocity $v_t = f_t - f_{t-1}$ afterward is untested.

### Q47. How does `_BalancedAugSubset` handle class oversampling on the training split?
- **Reasoning:** If one class has fewer training clips than the largest class (e.g., `clean` has `128` train clips vs `210` for standard signs, and `__reject__` has `2,741` if included or `21,000` synthetic transitions in `train_continuous.py`), `_BalancedAugSubset` repeats minority-class indices up to `max_count` (or caps/balances positive classes) so every sign class appears equally often per epoch.
- **Code Reference:** `src/training/train.py:423-495` (`_BalancedAugSubset`).
- **Equations:** On the standard `93,798` dataset (`299` signs × `210`, `clean` × `128`, `__reject__` × `2,741`), `clean` (`128 -> 210`, `+82` repeats) brings total train samples from `65,659` to **`65,741`** (`8,218` batches of `8`; `__reject__` is excluded from setting the sign `max_count` target!).
- **Numerical Results:** Verified in `audit_icmai/task_c_results.json`: `65,741` oversampled training samples (`8,218` batches × `141.61 ms/batch = 1,163.74 s/epoch`).
- **Unknown / Unsupported:** Note that unmodified `_BalancedAugSubset.__getitem__` (`train.py:480`) crashes with `IndexError` on NPY indices $\ge 89,883$ unless patched with a bounds check (`orig_idx < num_hdf5_samples`).

### Q48. Why is `models/model.pth` `4.20 MiB` on disk while `model_opset17_fp32.onnx` is `1.40 MiB`—did ONNX compress FP32 weights by 67%?
- **Reasoning:** **No!** Both store `364,540` parameters in 32-bit IEEE-754 floating point (`364,540 × 4 bytes = 1,458,160 bytes = 1.3906 MiB` raw weights). `models/model.pth` is $3\times$ larger because `train_continuous.py` saved a **training resumption dictionary** containing `'model_state_dict'` (`1.39 MiB`), `'optimizer_state_dict'` (AdamW first moment `exp_avg` `1.39 MiB` + second moment `exp_avg_sq` `1.39 MiB` = `2.78 MiB`!), `'epoch'`, and `'val_acc'`.
- **Code Reference:** `src/train_continuous.py:182-190`, `src/training/train.py:752-760`, verified in `audit_icmai/task3_results.json:18-39` and `export_fix_results.json`.
- **Equations:** $\text{Size}(\texttt{model.pth}) \approx 3 \times (364,540 \times 4\text{ B}) + \text{pickle overhead} = 4,402,489\text{ B} = \mathbf{4.199\text{ MiB}}$ (`4.402 MB` decimal).
- **Numerical Results:**
  - Full `.pth` checkpoint (with AdamW moments): **`4.199 MiB`** (`4,402,489 B`)
  - Weights-only `.pth`: **`1.415 MiB`** (`1,483,641 B`)
  - Clean Opset-17 ONNX FP32: **`1.400 MiB`** (`1,467,696 B`)
  - Clean Opset-17 ONNX INT8: **`0.993 MiB`** (`1,040,989 B` = **`29.07%` smaller** than ONNX FP32; **`76.36%` smaller** than full `.pth`).
- **Unknown / Unsupported:** Earlier docs (`README.md:45`, Abstract Claim 13) mistakenly attributed the AdamW state stripping to INT8 quantization!

### Q49. Why does dynamic INT8 quantization reduce the `1.400 MiB` FP32 ONNX file by only `29.07%` (`0.993 MiB`) instead of the theoretical `75%` (`32-bit -> 8-bit`)?
- **Reasoning:** ONNX Runtime's `quantize_dynamic` only converts `MatMul`/`Gemm` (`nn.Linear`) and `GRU` matrix weights to 8-bit integers (`281,951` active + `8,448` dead = `290,399` weights, saving `3 bytes × 290,399 ≈ 850.8 KiB` gross). It **does not quantize `Conv1d`** (`conv_pw`, `conv_dw`, `conv_pw2` = `81,792` weights = `319.5 KiB` left in FP32!), leaves all bias/LayerNorm/GroupNorm vectors (`~8 KiB`) in FP32, and adds `DynamicQuantizeLinear` scale/zero-point/reshape graph nodes and protobuf overhead!
- **Code Reference:** `src/inference/quantize_onnx.py:35-55` (`quantize_dynamic(..., weight_type=QuantType.QInt8)`), `audit_icmai/export_fix/export_fix_results.json`.
- **Equations:** $\text{Expected INT8 size} \approx 319.5\text{ KiB (FP32 Conv1d)} + 283.6\text{ KiB (INT8 Linear/GRU)} + \sim 413\text{ KiB (biases, norms, ORT quant nodes/protobuf)} \approx \mathbf{1,016.6\text{ KiB} = 0.993\text{ MiB}}$.
- **Numerical Results:** Exact measured ratio: `1,040,989 / 1,467,696 = 0.7093` (**`29.07%` reduction** on opset-17; `27.36%` on shipped opset-18 `1.772 -> 1.287 MiB`). Removing the dead `SpatialAttention` (`8,449` params) and running static QDQ quantization on `Conv1d` would shrink INT8 closer to `~0.48 MiB`.
- **Unknown / Unsupported:** Static QDQ INT8 accuracy on `Conv1d` was not tested.

### Q50. Why did `quantize_onnx.py` print a nonsensical `-211.2%` size reduction when generating the shipped `models/model_int8.onnx`?
- **Reasoning:** PyTorch 2.x's `opset 18, dynamo=True` exporter split the FP32 model across **two files**: a `433,613`-byte graph skeleton `models/model.onnx` and a `1,424,024`-byte external tensor binary `models/model.onnx.data` (`1,857,637` bytes total). `quantize_onnx.py` packed all quantized weights into a **single** `1,349,391`-byte `models/model_int8.onnx`, then computed `(os.path.getsize("model.onnx") - os.path.getsize("model_int8.onnx")) / os.path.getsize("model.onnx")`, ignoring `model.onnx.data`!
- **Code Reference:** `src/inference/quantize_onnx.py:58-66`, `audit_icmai/task3_results.json:18-39`.
- **Equations:** $\frac{433,613 - 1,349,391}{433,613} = \mathbf{-2.1120} \quad (-211.2\%)$, whereas true 2-file comparison is $\frac{1,857,637 - 1,349,391}{1,857,637} = \mathbf{+27.36\%}$!
- **Numerical Results:** Fixed opset-17 export eliminates the `.onnx.data` sidecar altogether (`1` clean `1,467,696`-byte FP32 file $\to$ `1` clean `1,040,989`-byte INT8 file, `+29.07%`).
- **Unknown / Unsupported:** None—100% resolved and verified.

### Q51. How much accuracy is lost when quantizing from FP32 to Dynamic INT8 ONNX?
- **Reasoning:** Dynamic `QInt8` maps each static weight tensor to 256 discrete levels and computes per-step activation min/max ranges dynamically. Small rounding errors accumulate across the 3 bidirectional GRU layers (`120` recurrent matrix multiplications), slightly perturbing boundary margins on low-confidence clips.
- **Code Reference:** `audit_icmai/export_fix/run_export_fix.py`, `audit_icmai/export_fix/export_fix_results.json`.
- **Equations:** $\Delta \text{Acc}_{301} = 93.0026\% - 93.3651\% = \mathbf{-0.3625\text{ pp}}$; $\Delta \text{Acc}_{300} = 96.9553\% - 97.3595\% = \mathbf{-0.4042\text{ pp}}$.
- **Numerical Results:** On the `28,139` held-out split (`opset 17`):
  - **FP32 ONNX:** `93.37%` (301-acc) / `97.36%` (300-sign acc) / `95.06%` Macro F1 (`100.00%` top-1 parity with PyTorch).
  - **INT8 ONNX:** **`93.00%`** (301-acc) / **`96.96%`** (300-sign acc) / **`94.71%`** Macro F1 (**`97.91%` top-1 prediction agreement** with PyTorch; mean $|\Delta z| = 0.290$).
- **Unknown / Unsupported:** Per-channel vs per-tensor GRU weight quantization differences were not tuned beyond ORT defaults.

### Q52. Explain the four temporal post-processing modules in `api/session.py` (`ConfidenceSmoother`, `PredictionMomentum`, `StablePredictor`, `SentenceBuilder`) and their active configuration parameters.
- **Reasoning:** Each stage targets a different timescale of streaming noise:
  1. `ConfidenceSmoother`: 1-step EMA over the 301-D probability vector to damp frame-to-frame softmax jitter.
  2. `PredictionMomentum`: Short-window (`3` frames) majority vote requiring `2-of-3` consensus above `0.60` confidence.
  3. `StablePredictor`: Confidence hysteresis holding the current word unless a new word beats it by margin `delta = 0.10` (capped at `0.98`).
  4. `SentenceBuilder`: Word-level state machine requiring `8` consecutive stable frames (`confidence >= 0.60`), enforcing a `5`-frame inter-word gap and `45`-frame same-word cooldown before appending to the output sentence.
- **Code Reference:** `api/session.py:53-91`, `src/core/config.py:754-800`, `src/inference/temporal_postprocessor.py:20-388`, `src/inference/sentence_builder.py:53-160`.
- **Equations:** EMA: $\tilde{\mathbf{p}}^{(w)} = 0.5\mathbf{p}^{(w)} + 0.5\tilde{\mathbf{p}}^{(w-1)}$; Momentum: $\operatorname{count}_{W=3}(y^*) \ge 2 \land \bar{c}_{y^*} \ge 0.60$; Hysteresis: $c_{\text{new}} > \min(\max(c_{\text{cur}}+0.10, 1.10 c_{\text{cur}}), 0.98)$.
- **Numerical Results:** Note discrepancy with Abstract Claim 10/12: class default in `PredictionMomentum` is `3-of-5`, but active `config.py:789-796` is **`2-of-3`**.
- **Unknown / Unsupported:** Optimal joint tuning of all 4 filter hyperparameters on real continuous signing videos has not been performed.

### Q53. Why did `StablePredictor` collapse synthetic continuous 2-sign accuracy from `42.10%` down to `0.70%` in our knockout audit?
- **Reasoning:** In `StablePredictor.update()` (`temporal_postprocessor.py:254-278`), whenever the current class repeats, `self.current_confidence = max(self.current_confidence, confidence)` ratchets upward toward `0.98–0.99` and **never decays over time or resets when `__reject__` / `None` frames arrive**! Once Sign $A$ peaks above `0.891`, the required threshold to switch to Sign $B$ hits the hard ceiling $\min(0.891 \times 1.10, 0.98) = \mathbf{0.9800}$. Any Sign $B$ whose post-momentum confidence peaks at `0.95` or `0.97` is permanently ignored!
- **Code Reference:** `src/inference/temporal_postprocessor.py:224-278`, measured in `audit_icmai/epenthesis_filters_results.json`.
- **Equations:** $c_{\text{req}} = \min(\max(c_{\text{peak}}(A) + 0.10,\; 1.10\,c_{\text{peak}}(A)),\; 0.98) \to 0.98$ whenever $c_{\text{peak}}(A) \ge 0.8909$.
- **Numerical Results:** On Type (i) synthetic streams (`A + reject + B`), adding `StablePredictor` (`Variant C -> D`) drops Sign $B$ emission rate from **`91.3%` down to `52.0%`**, drops exact `[A, B]` accuracy from **`42.10%` to `0.70%`** (`67.80% -> 2.90%` on Type ii crossfade), and increases median `B` latency from `12.0` to `16.0` frames (`+7.0` added frames).
- **Unknown / Unsupported:** Fixing `StablePredictor` via per-frame decay ($c_{\text{cur}} \leftarrow 0.95 c_{\text{cur}}$) and reset-on-reject was diagnosed but not edited into `src/` (per zero-repo-edit audit rule).

### Q54. How much latency do the effective anti-epenthesis filters (`t=0.5/0.7` + `PredictionMomentum`) add in frames and milliseconds?
- **Reasoning:** Every causal temporal voting filter trades off false-positive suppression against detection delay: requiring `2-of-3` frames above $t \in \{0.5, 0.7\}$ shifts word commitment until enough Sign-$B$ frames enter the 20-frame sliding window to cross the confidence threshold twice.
- **Code Reference:** `audit_icmai/run_epenthesis_audit.py`, `audit_icmai/epenthesis_filters_results.json`.
- **Equations:** Added frame delay $\Delta L = \operatorname{median}(w_{\text{emit}}(B) - w_{\text{onset}}(B)) - \operatorname{median}_{\text{raw}}(w_{\text{emit}}(B) - w_{\text{onset}}(B))$.
- **Numerical Results:** On `1,000` Type (i) streams (`30 FPS` = `33.3 ms/frame`):
  - `Variant A` (raw `argmax`): median `10.0` frames after $B$ starts (`0` added delay, i.e., once window is half filled with $B$).
  - `Variant B(0.5)` ($t=0.5$): median `11.0` frames (**`+1.0` frame = `~33 ms`** added latency).
  - `Variant C(0.5)` ($t=0.5$ + `2-of-3 Momentum`): median **`12.0` frames** (**`+2.0` frames = `~67 ms`** added latency, while cutting insertions `10×` from `5.96 -> 0.62`!).
  - `Variant E` (+ `SentenceBuilder` 8-frame hold): median **`18.0` frames** (`+8` to `+12` frames = `~267–400 ms` added latency).
- **Unknown / Unsupported:** Human user perceptual tolerance threshold for latency in live ISL feedback was not evaluated via user study.

### Q55. Why is there a `3×` velocity scale mismatch between `src/core/webcam.py` and `api/app.py`?
- **Reasoning:** `api/app.py` appends every incoming frame into `deque(maxlen=20)` (`stride = 1`), so velocity $\mathbf{v}_t = \mathbf{f}_t - \mathbf{f}_{t-1}$ spans `1` camera frame (`~33.3 ms` at 30 FPS). In contrast, `src/core/webcam.py:473, 1179` stores `60` raw frames (`~2.0 s`, matching typical isolated sign video duration!) and resamples `20` frames via `np.linspace(0, len-1, 20)` (`step ≈ 3` frames = `~100 ms`), matching offline `preprocess.py`!
- **Code Reference:** `api/app.py:580-582` (`deque(maxlen=20)`) vs `src/core/webcam.py:473, 1179` (`deque(maxlen=60)` resampled to `20`) vs `src/preprocessing/preprocess.py:854, 918`.
- **Equations:** If a hand moves at constant speed $\dot{\mathbf{f}}$, then $\mathbf{v}_t^{\text{webcam}} \approx 3\Delta t \cdot \dot{\mathbf{f}} \approx \mathbf{3 \times \mathbf{v}_t^{\text{API}}}$!
- **Numerical Results:** Offline training clips (`60–90` raw frames $\to 20$ sampled frames) match `webcam.py`'s `~3-frame` temporal span (`~2.0 s`), whereas `api/app.py`'s 20-frame buffer covers only `0.67 s` at 30 FPS (unless the browser client throttles frame transmission to `~10–15 FPS`!).
- **Unknown / Unsupported:** Because the external browser client repo is absent (`api/README.md:3`), the exact FPS at which the browser sends frames to `/ws/translate` is unknown.

### Q56. What bug exists in `src/inference/onnx_ensemble.py` when aggregating predictions across ONNX models?
- **Reasoning:** The exported ONNX wrapper (`export_onnx.py` / `train.py:990`) **already applies `F.softmax(logits, dim=-1)`** inside the ONNX graph! When `EnsembleModel.predict()` receives those multi-class softmax probabilities $p_c \in (0,1)$, line `70` calls binary `scipy.special.logit(preds)` ($\ln\frac{p_c}{1-p_c}$) and later applies `F.softmax()` *again*! Binary `logit` is **not** the inverse of multi-class `softmax` ($\ln p_c + \text{const}$ is!), non-linearly warping probability ratios!
- **Code Reference:** `src/inference/onnx_ensemble.py:66-78` (`scipy.special.logit` + `softmax`), plus `L104-112` (loads FP32 priority `0` ahead of INT8 priority `1`!).
- **Equations:** $\operatorname{softmax}\!\left(\ln\frac{p_c}{1-p_c}\right)_c = \frac{p_c / (1-p_c)}{\sum_j p_j / (1-p_j)} \neq p_c$! For example, if $p = (0.70, 0.20, 0.10)$, $p/(1-p) = (2.333, 0.250, 0.111) \xrightarrow{\text{norm}} (\mathbf{0.866}, 0.093, 0.041)$ — **artificially inflating confidence from `0.70` to `0.866`**!
- **Numerical Results:** Inflates `0.70` softmax confidence by `+0.166`, weakening confidence-threshold rejection (`min_conf = 0.60 / 0.70`) whenever `EnsembleModel` runs!
- **Unknown / Unsupported:** How many live API false-accepts were caused by `logit()` confidence inflation was not logged separately (our clean held-out benchmarks evaluated `ort.InferenceSession` / PyTorch logits directly without `EnsembleModel`'s `logit` bug).

### Q57. Why does `POST /predict` in `api/app.py` crash if called, while `/ws/translate` works?
- **Reasoning:** On line `407` inside the REST endpoint `POST /predict`, the handler executes `probs = state.ensemble(tensor)` as if `state.ensemble` were a `torch.nn.Module` implementing `__call__`. However, `state.ensemble` is an `EnsembleModel` Python object (`src/inference/onnx_ensemble.py:32`) which defines `.predict(x)` and **does not implement `__call__`**, whereas `/ws/translate` correctly calls `state.ensemble.predict(...)`!
- **Code Reference:** `api/app.py:407` (`POST /predict` bug) vs `api/app.py:708` (`/ws/translate` `.predict()`), `src/inference/onnx_ensemble.py:32-90`.
- **Equations:** N/A (runtime Python dispatch error: `TypeError: 'EnsembleModel' object is not callable`).
- **Numerical Results:** `100%` crash rate on `POST /predict` unless `EnsembleModel.__call__` is aliased to `.predict`.
- **Unknown / Unsupported:** Whether any external client used `POST /predict` instead of `/ws/translate` is unknown.

### Q58. How does the Out-of-Distribution (`check_ood`) filter in `src/inference/ensemble.py` work, and where is it actually active?
- **Reasoning:** Closed-set softmax classifiers can assign moderate peak probability to unfamiliar gestures when probabilities spread across multiple classes. `check_ood` (`src/inference/ensemble.py:248-288`) applies a **3-gate probability-space check** rejecting any frame failing minimum peak confidence, top-2 probability margin, or maximum normalized Shannon entropy.
- **Code Reference:** `src/inference/ensemble.py:248-288` (`check_ood`), `src/core/config.py:411-418` (`InferenceConfig`), `src/core/webcam.py:1282` (active), `api/app.py:41` (imported, **never called**!).
- **Equations:** Flag OOD if $\max_c p_c < \tau_{\text{conf}}$ OR $(p_{(1)} - p_{(2)}) < \tau_{\text{margin}}$ OR $-\sum_{c=0}^{300} p_c \ln(p_c + 10^{-9}) > \tau_H \ln(301)$.
- **Numerical Results:** Active thresholds in `config.py:411-418`: **`ood_confidence_threshold = 0.40`**, **`ood_margin_threshold = 0.05`**, **`ood_entropy_threshold_ratio = 0.70`** ($0.70 \ln 301 = 3.9950$). Active only in desktop `webcam.py`; imported at `api/app.py:41` without ever being called in `/ws/translate`!
- **Unknown / Unsupported:** Helmholtz Energy and Mahalanobis OOD mentioned in manuscript drafts do **not** exist in `src/` (`NOT FOUND`), and held-out AUROC of `check_ood` vs simple $t=0.70$ thresholding on the `1,174` real NPY rejects was not separately logged.

### Q59. What is the Conditional VAE (`experimental/cvae/`) architecture in this repository, and how well did its synthetic samples perform?
- **Reasoning:** To augment rare classes synthetically, `experimental/cvae_landmarks.py` implements a class-conditioned Variational Autoencoder encoding flattened or sequential landmark clips with class one-hot / embedding condition $y$ into a Gaussian latent $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$ trained via reconstruction MSE + $\beta D_{\text{KL}}(\mathcal{N}(\boldsymbol{\mu},\boldsymbol{\sigma}^2)\,\|\,\mathcal{N}(\mathbf{0},I))$.
- **Code Reference:** `experimental/cvae_landmarks.py`, `experimental/generate_cvae_samples.py`, domain evaluation in `audit_icmai/task1_results.json` and `domain_decodability_probe.json`.
- **Equations:** $\mathcal{L}_{\text{CVAE}} = \|X - \hat{X}\|_2^2 - \frac{\beta}{2}\sum_{j=1}^{d_z} (1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2)$.
- **Numerical Results:** Only **`377` `cvae_*` clips (`0.40%` of corpus)** made it into `assets/dataset.h5` (`119` in held-out val: `105` signs + `14` rejects). Held-out `models/model.pth` achieves only **`55.24%` valid-sign accuracy** (`48.74%` overall) on `cvae` clips, and our 128-D linear probe distinguishes `cvae` from real recordings with **`96.64%` recall (`115/119`)**!
- **Unknown / Unsupported:** CVAE training loss logs and saved CVAE generator `.pth` weights are not present in `models/` (`experimental/` prototype).

### Q60. What are the 23 categories inside `processed_negatives/`, and why do some reject categories fail much more often than others at threshold $t = 0.70$?
- **Reasoning:** Inspecting the 23 negative sub-folders reveals two fundamentally different populations: (A) **10 genuine non-sign / background / failure categories** (where the model outputs flat, uncertain softmax vectors $\implies$ high rejection at $t=0.70$), and (B) **13 archived / out-of-vocabulary lexical ISL signs** (which share crisp, well-formed ISL phonology and handshapes with nearby in-vocabulary signs $\implies$ lower rejection!).
- **Code Reference:** `audit_icmai/epenthesis_filters_results.json` (Task 3 per-category table across `1,174` held-out rejects).
- **Equations:** Reject hit at $t$: $\mathbb{1}[\arg\max_c p_c = 300 \;\lor\; \max_c p_c < t]$.
- **Numerical Results:**
  - **Genuine non-signs (`t = 0.70` recall):** `random_hand_movement` **`94.92%`** (`56/59`), `idle` **`87.14%`** (`61/70`), `tracking_failure` **`80.30%`** (`53/66`), `other_people` **`77.27%`** (`34/44`), `transitions` **`77.19%`** (`44/57`), `partial_hands` **`73.91%`** (`51/69`), `face_touch` **`71.79%`** (`28/39`).
  - **Lexical sign folders placed in `processed_negatives/` (`t = 0.70` recall):** `nice` **`35.00%`** (confused with `beautiful`), `tall` **`55.00%`** (`fan`), `strong` **`57.14%`** (`poor`), `new` **`59.46%`** (predicted as `new`—**label collision** because `new` is ALSO one of the 300 active classes in `models/model_metadata.json`!).
- **Unknown / Unsupported:** Why `new` and `nice` (both active classes in `model_metadata.json`!) also had folders left inside `processed_negatives/` is an uncleaned dataset curation artifact (`37` held-out `new` clips + `20` held-out `nice` clips in `processed_negatives/`!).

### Q61. Wait—`nice` and `new` appear BOTH as positive classes in `models/model_metadata.json` AND as sub-folders in `processed_negatives/`?! What impact does that label collision have?
- **Reasoning:** During iterative vocabulary expansion from 78 $\to$ 300 classes, archived word folders moved into `processed_negatives/` included words (`nice`, `new`) that were also present in the 300-word HDF5 vocabulary! Thus, when `models/model.pth` correctly recognizes a clip in `processed_negatives/new/` as `"new"` (with high confidence $>0.70$), the 301-class evaluation scores it as a **false positive on `__reject__`**!
- **Code Reference:** `models/model_metadata.json`, `audit_icmai/epenthesis_filters_results.json` (Task 3 per-category top confusions: `new -> new`, `nice -> beautiful/nice`).
- **Equations:** Contaminates `__reject__` ground truth with $N_{\text{collide,val}} \ge 57$ (`37` `new` + `20` `nice`) in-vocabulary or near-synonym clips out of `1,174` (`~4.9%` of held-out negatives).
- **Numerical Results:** Explains why `nice` had the lowest reject recall of all 23 negative folders (`35.0%` at $t=0.7$) and `new` predicted `"new"`!
- **Unknown / Unsupported:** Full deduplication audit across all 13 lexical folders in `processed_negatives/` against all 300 names in `models/model_metadata.json` was not altered on disk (read-only dataset rule).

### Q62. How does `SentenceBuilder` use `data/similar_signs.json`?
- **Reasoning:** Certain ISL minimal pairs share almost identical trajectories (`good/nice`, `mother/woman`, `his/him`). `SentenceBuilder` loads `data/similar_signs.json` (curated confusion groups) and checks whether the top-1 and top-2 predicted classes belong to the same confusion pair with probability margin $p_{(1)} - p_{(2)} < 0.15$; if so, it exposes disambiguation alternatives / holds commitment for clearer evidence.
- **Code Reference:** `src/inference/sentence_builder.py:68-105, 185-230`, `data/similar_signs.json`.
- **Equations:** Ambiguity flag triggered when $(y_{(1)}, y_{(2)}) \in \mathcal{S}_{\text{sim}}$ and $p_{(1)} - p_{(2)} < 0.15$.
- **Numerical Results:** `0.15` margin threshold; requires `top-k` probability vector (not just `argmax` label) to be passed into `SentenceBuilder.update()`.
- **Unknown / Unsupported:** Because no downstream LLM disambiguator is active, `SentenceBuilder` ultimately still commits top-1 once stability frames (`8`) pass, so `his` (`0%` top-1 recall) is not rescued automatically without top-2 UI selection.

### Q63. Why did `BoundaryNoiseInjector` in `src/train_continuous.py` do nothing during training?
- **Reasoning:** `train_continuous.py` wraps training samples with `BoundaryNoiseInjector` (`src/augmentations1/boundary_noise.py`) to perturb the first and last few frames of positive signs (simulating messy stream boundaries). However, line `41` of `boundary_noise.py` begins with `if not fpath or "__reject__" in str(fpath): return seq`. For every single sample loaded from `assets/dataset.h5`, `ISLDataset` stores `fpath = None` (or empty), triggering an immediate early return!
- **Code Reference:** `src/augmentations1/boundary_noise.py:38-45`, `src/preprocessing/dataset.py:98-115` (`fpath=None` for HDF5 items), `src/train_continuous.py:135`.
- **Equations:** `bool(None) == False` $\implies \text{output} \equiv \text{input}$ on `100.0%` of the `89,883` HDF5 clips!
- **Numerical Results:** `0 / 62,918` training sign clips received boundary noise during the 50-epoch training of `models/model.pth`.
- **Unknown / Unsupported:** How much real-stream boundary robustness would improve if line `41` checked `label == reject_idx` instead of `if not fpath` is untested.

### Q64. What are the two Synthetic Transition types used in our Epenthesis Audit, and why was it essential to recompute velocity *after* concatenation?
- **Reasoning:** In `506-D` clips, columns `253:506` store $v_t = f_t - f_{t-1}$ with $v_0 = \mathbf{0}$. If you simply stack pre-computed `(20, 506)` arrays `[A, trans, B]` along time without recomputing `253:506`, frame `20` and frame `40` retain artificial `v_0 = 0` resets instead of true cross-boundary hand velocity $f_{20} - f_{19}$! Recomputing velocity over the full `50`- or `60`-frame position trajectory reproduces real `api/app.py` streaming feature extraction.
- **Code Reference:** `audit_icmai/run_epenthesis_audit.py`, matching `src/preprocessing/preprocess.py:920-934`.
- **Equations:** Type (i): $F = [F_A(20) \,\|\, F_{\text{rej}}(20) \,\|\, F_B(20)] \in \mathbb{R}^{60 \times 253}$; Type (ii): $F_{\text{xfade},k} = (1 - \alpha_k) F_{A,19} + \alpha_k F_{B,0}$ for $\alpha_k = \frac{k+1}{11}$ ($k=0..9$) $\implies F \in \mathbb{R}^{50 \times 253}$; then $V_0 = \mathbf{0}, V_t = F_t - F_{t-1}$ for all $t \ge 1$.
- **Numerical Results:** `1,000` Type (i) streams (`41` windows each = `41,000` inferences) + `1,000` Type (ii) streams (`31` windows each = `31,000` inferences) = `72,000` sliding-window evaluations on leakage-filtered ($s_{\max} < 0.95$) held-out clips.
- **Unknown / Unsupported:** Linear crossfade in normalized `253-D` coordinate space interpolates `d_t` (`col 252`) linearly rather than recomputing Euclidean norm $\|\mathbf{r}_h\|_2$, a minor approximation over 10 frames (`0.33 s`).

### Q65. Why did the 5-fold cross-validation manifest (`models/ensemble/kfold_manifest.json`) show `~76.2%` accuracy, and why is it not used?
- **Reasoning:** Inspecting `models/ensemble/kfold_manifest.json` reveals `"num_classes": 78, "dataset_size": 19021`—it is a historical artifact from an early 78-sign version of the project prior to expanding the dataset to 301 classes (`93,798` clips) and upgrading `SignLanguageGRU` with the Conv1D + GNN + HybridAttention phases. Zero fold `.pth` or `.onnx` files exist inside `models/ensemble/`.
- **Code Reference:** `models/ensemble/kfold_manifest.json`, `src/inference/onnx_ensemble_integration.py:69`.
- **Equations:** Mean 5-fold accuracy on 78-class milestone: $\frac{76.53 + 75.11 + 77.37 + 75.87 + 76.29}{5} = \mathbf{76.234\%}$.
- **Numerical Results:** Training a 5-fold ensemble on the full 301-class dataset on CPU would take $5 \times 17.42\text{ h} \approx \mathbf{87.1\text{ hours}}$ (`3.6` days of continuous CPU compute) and multiply inference latency $5\times$ (`~10–12 ms`).
- **Unknown / Unsupported:** 5-fold cross-validation variance ($\mu \pm \sigma$) of the final 301-class architecture is unknown because only single-seed (`seed=42`) training was completed.


---

## Part III — Advanced Examiner Questions (`Q66–Q90`)

### Q66. Look at `Conv1D` in `model.py:728-736`: `x_t = self.conv_pw(x_t)` is immediately followed by `x_t + self.conv_pw2(self.conv_dw(x_t))` with NO non-linearity or normalization in between. What is the algebraic consequence of composing those linear convolutions?
- **Reasoning:** Because discrete convolution is a linear operator, applying $W_{\text{pw2}} * (W_{\text{dw}} * (W_{\text{pw1}} * X))$ without an intervening ReLU collapses at inference into a **single linear 1D convolution of kernel size $k = 3$** mapping $506 \to 128$! During training, however, parameterizing a $128 \times 506 \times 3$ kernel (`194,304` params) as $W_{\text{pw1}} + W_{\text{pw2}} W_{\text{dw}} W_{\text{pw1}}$ (`81,792` params) acts as a **low-rank / structured factorization** with distinct gradient landscapes and weight-decay penalty $\mu(\|W_{\text{pw1}}\|_F^2 + \|W_{\text{dw}}\|_F^2 + \|W_{\text{pw2}}\|_F^2)$.
- **Code Reference:** `src/training/model.py:490-531, 728-744`.
- **Equations:** $(I_{128} \delta_0 + W_{\text{pw2}} W_{\text{dw}}) * (W_{\text{pw1}} * X^{\top} + \mathbf{b}_1) + \mathbf{b}_2 = W_{\text{eff}}^{(k=3)} * X^{\top} + \mathbf{b}_{\text{eff}}$, followed by `GroupNorm(8, 128) -> ReLU`.
- **Numerical Results:** Factorized linear block uses **`81,792` conv params** vs `194,432` for an unfactorized `Conv1d(506, 128, k=3)` (`57.9%` parameter savings), though inserting `GroupNorm + ReLU` after `conv_pw` would strictly increase non-linear functional capacity at a negligible `+256` parameter cost.
- **Unknown / Unsupported:** Accuracy delta of inserting an activation after `conv_pw` was not tested.

### Q67. In a 2-layer GCN with symmetric node max-pooling (`torch.max(h, dim=1)`), does permutation invariance erase joint identity (e.g., index fingertip vs pinky fingertip)?
- **Reasoning:** If all nodes had identical degrees and identical initial coordinates, $\max_{i \in \{0..20\}} H^{(2)}_{i,c}$ would be permutation-equivariant/invariant and unable to tell *which* finger triggered channel $c$. Two asymmetries partially preserve joint identity: (1) degree heterogeneity ($\text{deg}(\text{wrist})=6$, $\text{deg}(\text{MCP})=4\text{ or }5$, $\text{deg}(\text{PIP/DIP})=3$, $\text{deg}(\text{TIP})=2$) scales $\hat{A}_{ii}$ differently, and (2) directional 3D coordinates $(x_i, y_i, z_i)$ relative to the wrist occupy distinct spatial octants (`thumb` vs `pinky`). Crucially, any fine joint-index ambiguity lost by GNN max-pooling is preserved losslessly by the parallel `Conv1D` branch (`conv_pw`), which assigns dedicated weights to each exact index `0..505`!
- **Code Reference:** `src/training/spatial_gnn.py:321-340` (`torch.max(h_out, dim=1)`), `src/training/model.py:728, 761`.
- **Equations:** $(\hat{A} X)_{i,:} = \frac{1}{\tilde{D}_{ii}} X_{i,:} + \sum_{j \in \mathcal{N}(i)} \frac{1}{\sqrt{\tilde{D}_{ii}\tilde{D}_{jj}}} X_{j,:}$.
- **Numerical Results:** GNN outputs `16` dims (`11.1%` of the `144-D` fused manifold), while index-aware `Conv1D` outputs `128` dims (`88.9%`).
- **Unknown / Unsupported:** Replacing symmetric `max(dim=1)` with node-concatenation + linear projection (`21 × 8 = 168 -> 16`) was not ablated.

### Q68. Derive the exact gradient $\frac{\partial \mathcal{L}}{\partial \sigma}$ of the loss with respect to the proximity bandwidth parameter $\sigma$ in `HybridAttention`, and explain mathematically why $\sigma$ grew from `0.15` to `9.1635`.
- **Reasoning:** At $\sigma_{\text{init}} = 0.15$ and typical $d_t \approx 9$, the log-bias $b_t = -\frac{d_t^2}{2\sigma^2} \approx -1800$ forces softmax in heads `2, 3` to collapse onto the single frame $t^* = \arg\min_t d_t$ ($\alpha_{t^*} \approx 1$). Whenever a sign's discriminative stroke apex occurs at a frame $t \neq t^*$ (e.g., a chest-level sign where $d_t > d_{t^*}$), increasing attention on frame $t$ requires reducing the penalty $|b_t - b_{t^*}|$, creating a strong positive gradient $\frac{\partial (-\mathcal{L})}{\partial \sigma} > 0$ once $\sigma$ enters the active softmax regime!
- **Code Reference:** `src/training/model.py:75-79, 247-250, 284-294`, `src/core/config.py:338` (`PROXIMITY_SIGMA = 0.15`).
- **Equations:** For head $k \in \{2, 3\}$ with $\sigma > 10^{-4}$ and $b_t = -\frac{d_t^2}{2\sigma^2}$, $\frac{\partial b_t}{\partial \sigma} = +\frac{d_t^2}{\sigma^3}$. By chain rule through $\alpha_t^{(k)} = \operatorname{softmax}_t((e_t^{(k)} + b_t)/\hat{\tau}_k)$:
  $$\frac{\partial \mathcal{L}}{\partial \sigma} = \sum_{k \in \{2,3\}} \frac{1}{\hat{\tau}_k \sigma^3} \sum_{t=0}^{19} \alpha_t^{(k)} \left(\frac{\partial \mathcal{L}}{\partial \mathbf{c}^{(k)}} \cdot \tilde{\mathbf{h}}_t^{(k)}\right) \left(d_t^2 - \sum_{j=0}^{19} \alpha_j^{(k)} d_j^2\right)$$
  Whenever frames with larger $d_t^2$ than the attention-weighted average $\mathbb{E}_{\alpha^{(k)}}[d^2]$ reduce classification loss ($\frac{\partial \mathcal{L}}{\partial \mathbf{c}^{(k)}} \cdot \tilde{\mathbf{h}}_t^{(k)} < 0$), $\frac{\partial \mathcal{L}}{\partial \sigma} < 0$, so gradient descent ($\sigma \leftarrow \sigma - \eta \frac{\partial \mathcal{L}}{\partial \sigma}$) **increases $\sigma$**!
- **Numerical Results:** $\sigma$ expanded **$61.09\times$** (`0.1500 -> 9.1635`), matching the empirical dataset distribution of $d_t$ (`mean = 8.96`, `RMS = 11.98` due to summing 21 3D points without dividing by $\sqrt{21} \approx 4.583$).
- **Unknown / Unsupported:** Notice also a subtle danger at Epoch 1: at exact $\sigma = 0.15$ and $d_{t_1} = 8, d_{t_2} = 9$, $(b_{t_2} - b_{t_1}) = -(81 - 64)/0.045 = -377.8$, which underflows `float32` $\exp(-377.8) = 0.0$ (`exp` underflows below `-88.7` in IEEE-754 FP32!), meaning early updates to $\sigma$ came solely from clips where two frames had nearly tied minimum $d_t$ (`|\Delta d^2| < 4.0`)!

### Q69. Prove mathematically how `GradientReversalLayer` turns standard single-pass SGD/AdamW minimization of $\mathcal{L}_{\text{sign}} + \mathcal{L}_{\text{dom}}$ into saddle-point minimax optimization.
- **Reasoning:** Standard PyTorch optimizers only perform descent ($\theta \leftarrow \theta - \eta\,\text{grad}$). Inserting $\tilde{\mathbf{c}} = \mathcal{R}_\lambda(\mathbf{c})$ between feature extractor $G_f(\cdot;\theta_f)$ and domain classifier $G_d(\cdot;\theta_d)$ leaves forward activations untouched ($\tilde{\mathbf{c}} = \mathbf{c}$) so $\mathcal{L}_{\text{dom}}$ is evaluated accurately, while multiplying the Jacobian $\frac{\partial \tilde{\mathbf{c}}}{\partial \mathbf{c}} = -\lambda I$ during `autograd.backward()` flips the sign of the domain gradient *only* upstream of $\mathcal{R}_\lambda$!
- **Code Reference:** `src/training/model.py:82-104` (`GradientReversalLayer`), `src/training/model.py:836-840`, `src/training/train.py:575, 594`.
- **Equations:** Define code loss $\mathcal{L}_{\text{code}} = \mathcal{L}_{\text{sign}}(\theta_f, \theta_y) + \mathcal{L}_{\text{dom}}(\mathcal{R}_\lambda(G_f(X;\theta_f)), \theta_d)$. Autograd yields:
  $$\mathbf{g}_{\theta_y} = \nabla_{\theta_y}\mathcal{L}_{\text{sign}}, \qquad \mathbf{g}_{\theta_d} = \nabla_{\theta_d}\mathcal{L}_{\text{dom}}, \qquad \mathbf{g}_{\theta_f} = \nabla_{\theta_f}\mathcal{L}_{\text{sign}} - \lambda\,\nabla_{\theta_f}\mathcal{L}_{\text{dom}}$$
  which is identical to simultaneous gradient descent-ascent on $\min_{\theta_f,\theta_y}\max_{\theta_d} \left[\mathcal{L}_{\text{sign}} - \lambda\mathcal{L}_{\text{dom}}\right]$!
- **Numerical Results:** $\lambda_p = \frac{2}{1 + e^{-10p}} - 1$ ramps smoothly from `0.000` ($p=0$) to `0.9999` ($p=1$).
- **Unknown / Unsupported:** Note that AdamW normalizes $\mathbf{g}_{\theta_f}$ by its running second moment $\sqrt{\hat{\mathbf{v}}_t}$, so large noisy reversed domain gradients also rescale the effective learning rate of $\nabla_{\theta_f}\mathcal{L}_{\text{sign}}$!

### Q70. Derive the exact mini-batch weight cancellation equation that caused our 8-epoch inverse-frequency weighted DANN experiment (`dann_finetune_v2`) to collapse to `25.0%` discriminator balanced accuracy and degrade minority sign accuracy by `16.5–19.6 pp`.
- **Reasoning:** Many practitioners assume passing inverse-frequency weights $w_d \propto 1/N_d$ to `nn.CrossEntropyLoss(weight=w, reduction='mean')` fixes class imbalance at any batch size. In PyTorch, weighted `mean` reduction divides by the **sum of weights present in the current mini-batch**, *not* the dataset average weight!
- **Code Reference:** `audit_icmai/dann_finetune_v2/dann_finetune_v2_8ep.py`, `audit_icmai/dann_finetune_v2/dann_finetune_v2_results.json`.
- **Equations:** For mini-batch $\mathcal{B} = \{1,\dots,B\}$ ($B=8$):
  $$\mathcal{L}_{\text{dom}}(\mathcal{B}) = \frac{\sum_{i=1}^8 w_{d_i} \ell_{\text{CE}}(\mathbf{z}_{\text{dom},i}, d_i)}{\sum_{i=1}^8 w_{d_i}}$$
  With $P(d_i = \text{webcam}) = \frac{63,907}{65,659} = 0.97332$, the probability of drawing a **pure-webcam batch** ($d_1 = \dots = d_8 = \text{webcam}$) is:
  $$P(\text{pure webcam}) = (0.97332)^8 = \mathbf{0.80545} \quad (80.55\%\text{ of all batches!})$$
  On every pure-webcam batch, $w_{\text{webcam}} = 0.2569$ factors out completely:
  $$\mathcal{L}_{\text{dom}}(\mathcal{B}_{\text{pure}}) = \frac{w_{\text{webcam}} \sum_{i=1}^8 \ell_i}{8\,w_{\text{webcam}}} = \frac{1}{8}\sum_{i=1}^8 \ell_i$$
  Thus `80.55%` of optimizer steps push the discriminator at **full unweighted strength** toward predicting `webcam` everywhere! Meanwhile, when a single `cvae` ($w = 63.623$) or `MVI` ($w = 21.770$) sample enters a batch ($63.623 / (63.623 + 7 \times 0.2569) = \mathbf{97.25\%}$ of that batch's domain gradient!), `GradientReversalLayer` slams that single minority sample's hidden states with a violent adversarial gradient against a collapsed discriminator—corrupting minority features without achieving domain invariance!
- **Numerical Results:** Discriminator validation balanced accuracy sat at **`25.00%`** (`100%` webcam recall, `0%` minority recall on Epochs 2–8); 128-D probe barely moved (`77.60% -> 76.93%`), while 300-sign accuracy dropped **`82.35% -> 65.81%` (`-16.54 pp`) on `MVI`**, **`74.64% -> 55.00%` (`-19.64 pp`) on `unknown`**, and **`58.10% -> 39.05%` (`-19.05 pp`) on `cvae`**.
- **Unknown / Unsupported:** Re-running DANN with a domain-stratified batch sampler (`2` per domain per batch of `8`, or `reduction='sum'` scaled by fixed $1/B$) would eliminate weight cancellation; this remains future work.

### Q71. What exactly went wrong inside PyTorch 2.x's `opset_version=18` Dynamo ONNX exporter on `models/model.onnx` (`-5.60 pp` drop), and why did `opset_version=17, dynamo=False` with `batch=2` fix both accuracy and dynamic batching?
- **Reasoning:** In PyTorch `2.10`, `torch.onnx.export(..., opset_version=18)` defaults to the new FX/`torch.export` Dynamo graph capture (`dynamo=True`). Tracing `SignLanguageGRU` with dummy shape `(1, 20, 506)`: (1) specialized `batch=1` as a static constant inside `HybridAttention`'s 4-head `.reshape(batch_size, seq_len, 4, 32)` (`node_view_4` baked `{1, 20, 4, 32}`), crashing `B > 1`; and (2) decomposed the 3-layer bidirectional `nn.GRU` + inter-layer dropout/reverse-time scan improperly under opset-18 ATen lowering, introducing up to `2.06` absolute logit error. Switching to `opset_version=17, dynamo=False` invokes the battle-tested C++ TorchScript symbolic ONNX exporter (emitting native fused ONNX `GRU` operator nodes!) and tracing with `batch=2` prevents `size == 1` broadcast/view constant-folding.
- **Code Reference:** `src/inference/export_onnx.py:116`, `src/training/train.py:998-1009` vs `audit_icmai/export_fix/run_export_fix.py:76-91`.
- **Equations:** Max absolute logit discrepancy $\max_{i,c} |z^{\text{PyTorch}}_{i,c} - z^{\text{ONNX}}_{i,c}|$: drops from **`2.06`** (`opset 18 dynamo=True`) down to **`1.20 \times 10^{-4}`** (`9.54 \times 10^{-6}` at `B=1`, `opset 17 dynamo=False`).
- **Numerical Results:** Restores held-out 301-class accuracy from **`87.77%` back to `93.37%` (`28,139 / 28,139 = 100.00%` argmax parity)**, raises INT8 accuracy from **`87.57%` to `93.00%`**, and reduces single-thread FP32 latency from `2.09 ms` to **`1.87 ms`**!
- **Unknown / Unsupported:** Upstream PyTorch `2.10` Dynamo `GRU` decomposition bug ticket specificity was bypassed via `dynamo=False`.

### Q72. Why is ONNX Dynamic INT8 (`2.97 ms` auto / `3.49 ms` 1-thread) *slower* than ONNX FP32 (`2.47 ms` auto / `1.87 ms` 1-thread) at `batch = 1` on your Intel Core i5-1235U CPU?
- **Reasoning:** Dynamic INT8 speeds up large matrix-matrix multiplications (`M, N, K >= 512`, e.g., BERT/LLM layers) where memory bandwidth and `VNNI` INT8 dot-products dominate. Here, at `batch = 1`, every recurrent step of the 3-layer BiGRU executes tiny **`1 × 64` by `64 × 192`** (or `1 × 128` by `128 × 192`) matrix-vector products (`120` sequential time-direction-layer steps!) that already fit comfortably in **L1/L2 CPU cache (`1.4 MiB`)**! Under `quantize_dynamic`, ONNX Runtime must execute `DynamicQuantizeLinear` (scanning activations to find `min`, `max`, `scale`, `zero_point` and casting `float32 -> uint8`) *on every input step* and dequantize `int32 -> float32` before non-linearities ($\sigma, \tanh$). That per-step quantization/dequantization barrier costs more CPU cycles than AVX2 fused multiply-add (`FMA`) on cached FP32! Also, spawning 11 intra-op threads (`auto`) for a `64×64` matvec incurs thread-pool synchronization overhead (`2.47 ms` auto vs **`1.87 ms` single-thread**!).
- **Code Reference:** `audit_icmai/export_fix/export_fix_results.json` (`N=1,000` latency table).
- **Equations:** Per-step ops in BiGRU layer 1: $2 \times (128 \times 192 + 64 \times 192) \approx 73.7\text{K}$ MACs $\implies$ L1-resident compute where thread wakeup + dynamic min/max scan ($\sim 5\text{–}10\;\mu\text{s}$) dominates.
- **Numerical Results:** Fixed ONNX FP32 1-thread: **`1.87 ms`** (`534.7 inf/s`); FP32 auto-thread: **`2.47 ms`**; INT8 auto-thread: **`2.97 ms`**; INT8 1-thread: **`3.49 ms`**; PyTorch FP32: **`14.87 ms`**.
- **Unknown / Unsupported:** At larger server batch sizes (`B = 64` or `128`) or on ultra-tiny cache-starved microcontrollers, INT8 memory bandwidth savings may overtake dynamic quantization overhead (unbenchmarked at `B=64`).

### Q73. Explain the exact `IndexError` bug in `src/training/train.py:480, 511` (`_BalancedAugSubset` and `_PlainSubset`) when loading hybrid HDF5 + NPY datasets.
- **Reasoning:** `ISLDataset` builds a unified `self.samples` list of length `93,798`: indices `0..89,882` reside inside `self.h5["features"]` (`fpath=None`), whereas indices `89,883..93,797` (`3,915` `__reject__` samples) reside on disk as `.npy` files (`fpath=".../processed_negatives/..."`). `ISLDataset.__getitem__` checks `if idx < self.num_hdf5_samples: ... else: np.load(fpath)`. However, `_BalancedAugSubset.__getitem__` (`L480`) and `_PlainSubset.__getitem__` (`L511`) bypassed `parent[orig_idx]` for speed and wrote `if self.parent.use_hdf5: raw = self.parent.h5["features"][orig_idx]`, forgetting the `< self.parent.num_hdf5_samples` guard!
- **Code Reference:** `src/preprocessing/dataset.py:160-205` vs `src/training/train.py:478-484, 509-515`, documented and cleanly wrapped in `audit_icmai/task_c_train_timing.py:32-69`.
- **Equations:** Valid HDF5 index range $[0, 89882]$; hybrid NPY index range $[89883, 93797] \implies \texttt{IndexError}$ whenever $i \ge 89,883$.
- **Numerical Results:** Crashes `100%` of `train.py` runs whenever `neg_root` is passed (`3,915` negatives present). `train_continuous.py` avoided this crash only because `ContinuousDataset` called `self.base_dataset[idx]` (and because its own bug at `L109` accidentally dropped indices $\ge 89,883$ anyway!).
- **Unknown / Unsupported:** None—exact root cause and 2-line subclass fix verified.

### Q74. How did you forensically prove to 14 decimal places that `models/model.pth` was produced by `src/train_continuous.py` Phase 1 rather than `src/training/train.py`?
- **Reasoning:** `models/model.pth` stores metadata keys `epoch = 50` and `val_acc = 83.10301682191019`, yet evaluating `models/model.pth` on the `28,139` held-out validation split yields `93.3651%` (`97.3595%` on `26,965` signs). Where did `83.10301682191019%` come from? Checking integer rational denominators $K / N \times 100$:
- **Code Reference:** `src/train_continuous.py:92-190`, `audit_icmai/dann_ablation/measure_cont_and_reconcile.py`.
- **Equations:** In `train_continuous.py` Phase 1:
  - `labels = np.array(full_ds.h5["labels"])` (`89,883` signs) $\xrightarrow{30\%\text{ val split}} 26,965$ validation signs.
  - Plus `30,000` synthetic transitions split `21,000` train / `9,000` validation $\implies N_{\text{val}} = 26,965 + 9,000 = \mathbf{35,965}$.
  - Computing $0.8310301682191019 \times 35,965 = \mathbf{29,888.000000000000}$!
  - And running `models/model.pth` on those exact `26,965` held-out signs (`26,253` correct) + `9,000` regenerated `seed=42` synthetic transitions (`3,635` correct = `40.39%`) gives $26,253 + 3,635 = \mathbf{29,888}$, reproducing `29,888 / 35,965 * 100.0 == 83.10301682191019` bit-for-bit in IEEE-754 float64!
- **Numerical Results:** Exact rational match **`29,888 / 35,965`**, proving beyond doubt that `models/model.pth` is the Epoch-50 Phase-1 checkpoint of `src/train_continuous.py` (and that Phase 2 30-epoch archived fine-tuning was either not run or did not overwrite `models/model.pth`).
- **Unknown / Unsupported:** Wall-clock date when `models/model.pth` was originally trained is only reflected by git commit history (`as-presented-empower` tag).

### Q75. What two methodological bugs exist in how `src/train_continuous.py` generated and split its `30,000` synthetic transition clips?
- **Reasoning:** Synthetic 2-sign splice transitions (`TransitionGenerator`) combine the tail of donor clip $A$ with the head of donor clip $B$. To prevent data leakage and distribution skew, donors for validation transitions must come exclusively from `val_idx`, and transitions must be shuffled before slicing `70/30`. `train_continuous.py` violated both rules!
- **Code Reference:** `src/train_continuous.py:92-125`, `src/augmentations1/transition_generator.py`.
- **Equations:**
  1. **Donor Leakage (`L95`):** Sampled donors from unsplit `full_ds` (`89,883` clips), so $1 - 0.70^2 = \mathbf{51\%}$ of training transitions contained at least one validation donor clip (and $1 - 0.30^2 = \mathbf{91\%}$ of validation transitions contained at least one training donor clip)!
  2. **Unshuffled Class-Ordered Slicing (`L118-122`):** Generated transitions while iterating sequentially through class-ordered HDF5 indices, then sliced `train_trans = all_transitions[:21000]` and `val_trans = all_transitions[21000:]` **without shuffling** (`296` donor classes in train transitions vs `157` donor classes in val transitions)!
- **Numerical Results:** Produced `40.39%` validation recall (`3,635 / 9,000`) on synthetic transitions while leaving real NPY `__reject__` recall at **`1.62%`** (`19 / 1,174`).
- **Unknown / Unsupported:** How well `TransitionGenerator` would aid real streaming epenthesis if combined *alongside* the `3,915` real NPY negatives with `reject_multiplier=50.0` and clean split hygiene was not retrained from scratch.

### Q76. Why did root-stem disjoint validation (`97.99%` 300-sign acc on `n=12,852`) score *higher* than full held-out validation (`97.36%`) and much higher than cosine-filtered validation (`93.30%` at $\cos < 0.90$)?
- **Reasoning:** At first glance, one expects stem-disjoint validation to drop in accuracy. Three concrete mechanisms in `merge_augmentations.py` and dataset composition explain why filename-stem stripping is a **leaky detector** compared to feature-space cosine similarity:
  1. **Unrecorded Peer Donor `b` (`merge_augmentations.py:385, 418`):** Each merged clip blends host `a` with `bname = random.choice(npy_files)` (`~50/50` crossfade or splice) but names the output `f"{base_a}_{mode}_merge_{i}_{uuid}.npy"`. Even when `base_a` has zero occurrences in `train_idx`, donor `b` is in `train_idx` `~70%` of the time!
  2. **Sequential Same-Session Webcam Takes:** Back-to-back recordings (`webcam_..._001.npy`, `webcam_..._002.npy`) by the same signer within seconds have completely distinct base IDs, passing stem-disjointness while having $>0.95$ cosine similarity!
  3. **Domain Selection Bias:** Stem-overlapping clips disproportionately contain hard external/reject/multi-augmented boundary classes (`861 / 1,174` `__reject__` clips overlap stems, leaving only `313` rejects in root-stem-disjoint val, and high-performing clean single-take `webcam` clips dominate the stem-disjoint sign subset).
- **Code Reference:** `src/preprocessing/merge_augmentations.py:47-54, 385-418`, `audit_icmai/task_a_leakage_controlled.py`, `audit_icmai/FINDINGS.md:365-379`.
- **Equations:** $s_{\max}(\mathbf{u}) = \max_{\mathbf{v} \in \mathcal{D}_{\text{train},y}} \frac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|_2\|\mathbf{v}\|_2} < \tau_{\cos}$ directly bounds maximum geometric proximity regardless of filename provenance.
- **Numerical Results:** Root-stem disjoint 300-sign acc = **`97.99%`** (`n=12,852`), whereas `5,060-D` cosine filtering gives **`95.35%`** ($<0.99$, `n=12,375`), **`94.39%`** ($<0.95$, `n=8,418`), and **`93.30%`** ($<0.90$, `n=5,300`). Always present the **cosine-filtered** curve as the rigorous leakage-controlled metric!
- **Unknown / Unsupported:** True donor-graph transitive closure cannot be reconstructed post-hoc because `bname` was never logged during `merge_augmentations.py`.

### Q77. Why does Macro F1 across "all 300 labels" drop to `84.07%` at $\max\cos < 0.90$ while "present-class" Macro F1 is `94.82%` and 300-sign accuracy is `93.30%`?
- **Reasoning:** Tightly articulated static or low-variance signs (where *every* recording in the dataset has cosine similarity $\ge 0.90$ to at least one of the `210` training clips of that class) end up with **`0` validation samples left** after the $\max\cos < 0.90$ filter (`34` of `300` sign classes have support `0`, leaving `266` active sign classes). In `scikit-learn`, calling `f1_score(..., labels=range(300), zero_division=0)` assigns **`F1 = 0.000`** to all `34` empty classes and averages `34` zeros into the denominator (`266/300 × 94.82% ≈ 84.07%`)!
- **Code Reference:** `audit_icmai/task_a_leakage_controlled.py`, `audit_icmai/FINDINGS.md:353-361`.
- **Equations:** $\text{F1}_{\text{all-300}} \approx \frac{|\mathcal{C}_{\text{present}}|}{300} \cdot \text{F1}_{\text{present}} = \frac{266}{300} \times 94.82\% = \mathbf{84.07\%}$ (exact!).
- **Numerical Results:** At `< 0.99`: `299/300` signs present (`96.42%` present vs `96.10%` all-300); at `< 0.95`: `295/300` signs present (`95.79%` present vs `94.19%` all-300); at `< 0.90`: `266/300` signs present (**`94.82%` present** vs `84.07%` all-300).
- **Unknown / Unsupported:** Collecting higher-diversity multi-signer takes for those `34` tightly clustered classes is needed to evaluate them below $\cos < 0.90$.

### Q78. How does the `128-D` domain-decodability linear probe (`Task D1`) work, and why must you report **balanced accuracy (`77.79%`)** rather than raw accuracy (`94.13%`)?
- **Reasoning:** Because `webcam` comprises **`97.36%`** (`27,395 / 28,139`) of the held-out set, a trivial majority-class dummy classifier achieves `97.36%` raw accuracy while having `0%` recall on `MVI`, `unknown`, and `cvae` (`25.00%` balanced accuracy)! Training `LogisticRegression(class_weight='balanced')` on standardized 128-D pre-FC features $\mathbf{c}$ (`outputs["features"]`) of `models/model.pth` and averaging recall equally across all 4 domains measures true linear separability of recording source in the representation space.
- **Code Reference:** `audit_icmai/run_domain_decodability_probe.py`, `audit_icmai/domain_decodability_probe.json`.
- **Equations:** $\text{BalAcc} = \frac{1}{4}\sum_{d \in \{\text{cvae,webcam,unk,MVI}\}} \frac{\text{TP}_d}{N_{d,\text{val}}}$.
- **Numerical Results:** **`77.79%` balanced accuracy** (`3.11×` uniform chance `25.00%`; **`79.65%`** on HDF5-only excluding `3,915` NPY negatives): `cvae` `96.64%` (`115/119`), `webcam` `94.90%` (`25,997/27,395`), `MVI` `60.75%` (`195/321`), `unknown` `58.88%` (`179/304`).
- **Unknown / Unsupported:** High domain decodability proves source cues remain encoded in $\mathbf{c}$, **not** that removing them via DANN would automatically raise target accuracy (indeed, if sign priors or kinematics correlate with source quality, naive adversarial stripping can hurt accuracy).

### Q79. Explain how Selective Test-Time Entropy Minimization (`TENT` in `src/inference/tent.py`) works mathematically and what catastrophic risk arises in continuous streaming sign recognition.
- **Reasoning:** Following Wang et al. (ICLR 2021), `tent.py` freezes all convolutional, recurrent, and linear weights (`99.8%` of parameters) and updates only the affine scale/shift parameters $(\gamma, \beta)$ of `GroupNorm(8, 128)` and `LayerNorm` layers online via `Adam(lr=1e-5)` on prediction Shannon entropy $H(\mathbf{p}) = -\sum_c p_c \ln p_c$, gated to confident low-entropy predictions ($p_{\max} \ge 0.75, H(\mathbf{p}) \le 0.25\ln 301 = 1.427$) with an L2 anchor penalty ($\lambda_{\text{anchor}} = 10^{-2}$) pulling $(\gamma, \beta)$ back toward pretrained weights. **Risk at `batch = 1` in streaming video:** During sustained holds or repetition, `30–60` consecutive correlated frames of a single sign push $(\gamma, \beta)$ toward mode collapse (confirmation bias), and note TENT requires PyTorch `autograd` (it **cannot** update static ONNX Runtime `InferenceSession` graphs!).
- **Code Reference:** `src/inference/tent.py:7-119` (`setup_tent`, `tent_adapt_step`).
- **Equations:** $\mathcal{L}_{\text{TENT}}(\theta_{\text{norm}}) = -\sum_{c=0}^{300} p_c \ln(p_c + 10^{-6}) + 10^{-2}\|\theta_{\text{norm}} - \theta_0\|_2^2$ on frames satisfying $\max_c p_c \ge 0.75 \land H(\mathbf{p}) \le 0.25\ln 301$.
- **Numerical Results:** Inactive in all baseline evaluations (`93.37%` / `97.36%`) and added on branch `icmai-tent-eval` (`commits 467b29f82, 5c3efb389`) post-baseline.
- **Unknown / Unsupported:** Quantitative gain of TENT on a genuine cross-signer out-of-domain test video stream has not been validated with signer-disjoint data.

### Q80. Why did the Continual-Learning Bottleneck Adapter (`src/training/adapter_model.py`) drop accuracy from `65.0%` to `55.0%` (`-10.0 pp`), and what TWO deployment bugs surround it in `webcam.py` and `api/app.py`?
- **Reasoning:** `BottleneckAdapter` adds a `16,580`-parameter residual MLP (`301 -> 32 -> 301`, zero-initialized up-projection) directly on top of the 301 output logits $\mathbf{z}$ (not on 128-D semantic features!). Fine-tuning a logit-to-logit adapter on `20` user feedback examples over a tiny subset of classes—even with KL knowledge-distillation weight $\alpha_{\text{kd}}$—skews output biases $\mathbf{b}_{\text{up}}$ toward the recently corrected classes, causing catastrophic forgetting across the remaining ~295 classes!
- **Code Reference:** `src/training/adapter_model.py`, `src/training/adapter_training.py`, `results/continual_learning/learning_report.md`, `src/core/webcam.py:619-648, 1274`, `api/app.py:208`.
- **Equations:** $\mathbf{z}' = \mathbf{z} + W_{\text{up}}\operatorname{Dropout}_{0.1}(\operatorname{GELU}(\operatorname{LN}_{32}(W_{\text{down}}\mathbf{z}+\mathbf{b}_{\text{down}}))) + \mathbf{b}_{\text{up}}$.
- **Numerical Results & Deployment Bugs:**
  1. Logged evaluation (`results/continual_learning/learning_report.md`): **`65.0%` pre-update $\to$ `55.0%` post-update (`-10.0 pp` degradation)** after 20 updates.
  2. **Bug 1 (`webcam.py:619-648, 1274`):** `webcam.py` trains `self.adapter_trainer.model` on a background thread without copying updated weights into `self.adapter_model`, so live webcam inference runs a permanent zero-weight identity pass!
  3. **Bug 2 (`api/app.py:208`):** `api/app.py` auto-loads any leftover `adapter_weights/*.pt` checkpoint at server boot, silently perturbing production API logits if stale test weights are on disk!
- **Unknown / Unsupported:** Feature-space LoRA / bottleneck adaptation with a class-balanced episodic replay buffer was not tested.

### Q81. Compare normalized Shannon Entropy + Top-2 Margin OOD detection (`check_ood` in `src/inference/ensemble.py:248-288`) against theoretical Helmholtz Free Energy ($E(\mathbf{z}) = -\ln\sum_c e^{z_c}$), and explain why `api/app.py`'s ONNX graph cannot compute Energy OOD!
- **Reasoning:** `check_ood` operates purely on post-softmax probabilities $\mathbf{p}$ (`max(p) < 0.40`, `top1 - top2 < 0.05`, or $H(\mathbf{p}) > 0.70\ln 301$). Because softmax is shift-invariant ($\operatorname{softmax}(\mathbf{z} + k\mathbf{1}) = \operatorname{softmax}(\mathbf{z})$), probability-based checks discard total logit evidence $\ln\sum_c e^{z_c}$: an in-distribution minimal-pair tie (*good/nice*, $z_1 = 8.5, z_2 = 8.4 \implies p_1 = 0.50, p_2 = 0.45$, margin `0.05`) has small margin despite massive total evidence ($E = -9.14$), whereas an OOD input with one mild positive logit ($z_1 = 1.0, z_{j\neq 1} = -5.0 \implies p_1 = 0.574$, margin `0.57`) passes margin/confidence checks despite weak evidence ($E = -1.55$)!
- **Code Reference:** `src/inference/ensemble.py:248-288` (`check_ood`), `src/inference/export_onnx.py` (bakes `F.softmax` into final ONNX output).
- **Equations:** $-E(\mathbf{z}) = \ln\sum_{c=0}^{300} e^{z_c} = z_{\max} + \ln\!\left(1 + \sum_{c \neq c^*} e^{z_c - z_{\max}}\right)$, lost irreversibly once `F.softmax` normalizes $\mathbf{z} \mapsto \mathbf{p}$.
- **Numerical Results:** Because `export_onnx.py` appended `Softmax` inside the ONNX graph, ONNX Runtime only outputs $\mathbf{p} \in \Delta^{300}$ (neither raw logits $\mathbf{z}$ nor 128-D features $\mathbf{c}$), preventing Energy or Mahalanobis OOD at the ONNX API layer without re-exporting raw logits.
- **Unknown / Unsupported:** Comparative AUROC of `check_ood` vs Energy OOD on `processed_negatives/` has not been experimentally benchmarked.

### Q82. Why is `_HAND_ADJACENCY` moving via `.to(x.device)` on every `forward()` call in `LightweightSpatialGNN` suboptimal PyTorch design, and how does it behave during ONNX export?
- **Reasoning:** In `src/training/spatial_gnn.py:137, 317`, `_HAND_ADJACENCY` is stored as a module-level Python global tensor on CPU rather than registered on the `nn.Module` via `self.register_buffer("adj", build_hand_adjacency_matrix())`. On CPU training, `.to(cpu)` is a cheap pointer no-op, but on GPU training `.to(cuda)` allocates/copies `21×21×4 = 1,764` bytes across PCIe on *every single forward batch*! During TorchScript ONNX export (`opset 17`), `_HAND_ADJACENCY` is captured cleanly as a constant `Initializer` tensor (`(21, 21)` `float32`).
- **Code Reference:** `src/training/spatial_gnn.py:137, 316-318`.
- **Equations:** `adj = _HAND_ADJACENCY.to(x.device)` (`441` `float32` constants).
- **Numerical Results:** Zero accuracy bug on CPU or ONNX, negligible CPU overhead (`< 2 µs`), suboptimal GPU pattern if ported to CUDA.
- **Unknown / Unsupported:** None.

### Q83. What happens to `ISLDataset.domains` when `neg_root="data/processed_negatives"` is loaded without fixing `src/preprocessing/dataset.py:120-134`?
- **Reasoning:** For HDF5 samples, `dataset.py` reads the clean 4-category domain byte strings `{'cvae', 'webcam', 'unknown', 'MVI'}` saved by `compile_hdf5.py`. For `.npy` files loaded from `neg_root`, however, lines `120-134` split the `.npy` filename stem on underscores and construct `domain_str = f"{parts[0]}_{parts[1]}"` (e.g., `idle_1709482`, `random_hand`, `transitions_0042`), registering a **brand-new domain ID for almost every negative file timestamp**!
- **Code Reference:** `src/preprocessing/dataset.py:120-134`, diagnosed in `audit_icmai/run_domain_decodability_probe.py` and `dann_finetune_3ep.py`.
- **Equations:** Inflates $|\mathcal{D}_{\text{domains}}|$ from $4$ to $\mathbf{1,373}$ pseudo-domains (`domain_classifier` output layer balloons from `64×4 + 4 = 260` params to `64×1373 + 1373 = 89,245` params, and `1,369` pseudo-domains uniquely identify class `__reject__`, leaking label `300` directly into the domain discriminator!).
- **Numerical Results:** Verified `len(full_ds.domains) == 1,373` on unpatched `ISLDataset` vs `4` once NPY negatives are mapped to their true recording source (`webcam`).
- **Unknown / Unsupported:** Another reason `use_dann = False` was left off in `config.py:725`.

### Q84. During Mixup in `src/training/train.py:559-560`, `outputs = model(mixed_x, proximity=proximity)` passes unmixed `proximity`. Trace exactly what happens inside `SignLanguageGRU`!
- **Reasoning:** Inside `mixed_x = lam * x_a + (1 - lam) * x_b`, feature index `252` (`mixed_x[:, :, 252]`) contains the linearly interpolated proximity $\tilde{d}_t = \lambda d_{a,t} + (1-\lambda) d_{b,t}$, which feeds into **`conv_pw`**! However, because `train.py:560` explicitly passes keyword `proximity=proximity` (which is $d_{a,t}$ before permutation!), `SignLanguageGRU.forward` skips `_frame_proximity_from_features(mixed_x)` and feeds **unmixed $d_{a,t}$** into `HybridAttention` heads `2` and `3`, even when $\lambda = 0.05$ so `mixed_x` is `95%` sample $b$!
- **Code Reference:** `src/training/train.py:544-560`, `src/training/model.py:667-715`.
- **Equations:** `Conv1D` sees $\tilde{d}_t = \lambda d_{a,t} + (1-\lambda)d_{b,t}$, while `HybridAttention` sees $b_{\text{prox}}(d_{a,t}; \sigma) = -d_{a,t}^2 / (2\sigma^2) \neq -\tilde{d}_t^2 / (2\sigma^2)$.
- **Numerical Results:** Occurs on `50%` of training batches (`MIXUP_PROB = 0.5`), further encouraging `HybridAttention` to increase $\sigma \to 9.1635$ so mismatched $d_{a,t}$ penalties don't corrupt mixed-sample classification of $y_b$!
- **Unknown / Unsupported:** Passing `proximity=None` (so `_frame_proximity_from_features(mixed_x)` extracts `mixed_x[:, :, 252]` automatically) would align Mixup cleanly; effect on learned $\sigma$ is untested.

### Q85. Analyze the discontinuous velocity artifact when MediaPipe loses hand tracking for a single frame $t_0$ in a 20-frame window.
- **Reasoning:** Suppose the right hand is tracked cleanly at frames $t_0 - 1$ ($\mathbf{f}_{t_0-1} \neq \mathbf{0}$) and $t_0 + 1$ ($\mathbf{f}_{t_0+1} \approx \mathbf{f}_{t_0-1}$), but drops below MediaPipe's detection threshold at frame $t_0$, setting $\mathbf{f}_{t_0} = \mathbf{0}$. Finite differencing creates **two equal-and-opposite huge velocity impulses**: $\mathbf{v}_{t_0} = -\mathbf{f}_{t_0-1}$ and $\mathbf{v}_{t_0+1} = +\mathbf{f}_{t_0+1}$, plus `conv_dw` (`k=3`) smears that impulse across frames $\{t_0-1, t_0, t_0+1\}$!
- **Code Reference:** `src/shared/feature_extractor.py:35-49, 132-134`, `src/preprocessing/preprocess.py:920-934`.
- **Equations:** $\|\mathbf{v}_{t_0}\|_2 = \|\mathbf{f}_{t_0-1}\|_2 \gg \|\mathbf{f}_{t_0+1} - \mathbf{f}_{t_0-1}\|_2$, inflating single-step kinetic energy $\|\mathbf{v}\|_2^2$ by orders of magnitude.
- **Numerical Results:** In `HybridAttention` + `frame_weight_scorer`, sigmoid gating $\omega_{t_0} \in (0,1)$ can attenuate frame $t_0$ (`m_{t_0}`), **after** `conv_dw` (`k=3`) has already mixed $t_0$ into $t_0-1$ and $t_0+1$ (`model.py:735` runs *before* `frame_weight_scorer` at `L769`!). Held-out `tracking_failure` reject recall at $t=0.70$ is **`80.30%`** (`53/66`), meaning `19.70%` (`13/66`) still trigger false sign predictions above `0.70` confidence!
- **Unknown / Unsupported:** Short-gap linear landmark interpolation (`1–2` missing frames) prior to velocity differencing is not implemented in `feature_extractor.py`.

### Q86. Why can't a Bidirectional GRU cache recurrent hidden states frame-by-frame in live streaming (`stride = 1`), and what is the computational complexity per arriving frame?
- **Reasoning:** In a causal unidirectional GRU, arriving frame $\mathbf{x}_{w}$ only updates $\overrightarrow{\mathbf{h}}_w = \text{GRU}(\mathbf{x}_w, \overrightarrow{\mathbf{h}}_{w-1})$ in $O(L \cdot d^2)$ time (`1` step instead of `20`!). In `SignLanguageGRU`, three components break causal state reuse across sliding windows: (1) `conv_dw` (`k=3, pad=1`) at $t=18$ depends on new $t=19$; (2) Layer-1 backward GRU $\overleftarrow{\mathbf{h}}_{t}^{(1)}$ for *all* $t \in \{0..19\}$ changes whenever $t=19$ changes; and (3) Layers 2 and 3 forward GRUs consume $\overleftarrow{\mathbf{h}}_t^{(1)}$, invalidating all forward states in Layers 2 and 3 too!
- **Code Reference:** `src/training/model.py:586-594, 728-787`, `api/app.py:700-710`.
- **Equations:** Full 20-frame window recomputation costs $20 \times$ single-step causal FLOPs: $\sim 2 \times 20 \times (82\text{K}_{\text{conv}} + 14\text{K}_{\text{proj}} + 199\text{K}_{\text{gru}}) + 2\times 60\text{K}_{\text{attn+fc}} \approx \mathbf{11.9\text{ MFLOPs}}$ per sliding-window inference.
- **Numerical Results:** Because `11.9 MFLOPs` executes in just **`1.87 ms`** (1-thread ONNX FP32 on i5-1235U = `~6.4 GFLOP/s` effective), full 20-frame bidirectional recomputation easily fits inside the `33.3 ms` 30-FPS budget (`5.6%` of frame budget).
- **Unknown / Unsupported:** Causal unidirectional GRU accuracy drop vs 20× compute savings on ultra-low-power MCUs (e.g., Cortex-M7) was not evaluated.

### Q87. Trace the exact floating-point FLOPs / MACs of a single `(1, 20, 506)` forward pass through `SignLanguageGRU`.
- **Reasoning:** Edge hardware reviewers frequently ask for MACs (Multiply-Accumulate operations), not just parameter count, because temporal layers multiply parameters by $T=20$ (or $2T=40$ for shared 2-hand GNN), whereas post-pooling layers execute only once ($T=1$).
- **Code Reference:** `src/training/model.py:715-845`, `src/training/spatial_gnn.py:290-358`.
- **Equations & Layer-by-Layer MAC Breakdown ($B=1, T=20$):**
  1. `Conv1D` (`conv_pw` `64,768` + `conv_dw` `384` + `conv_pw2` `16,384`) × `20`: **`1,630,720` MACs**
  2. `SpatialGNN` (`adj @ X`: `21×21×3 + 21×21×16 = 8,379` + `Linear`: `21×(48 + 128) = 3,696` per hand × `2` hands + `final_proj` `256`) × `20`: **`488,120` MACs**
  3. `frame_weight_scorer` (`4,640`) + `input_proj` (`9,216`) × `20`: **`277,120` MACs**
  4. `3-Layer BiGRU` (`198,912` weights × `20` steps): **`3,978,240` MACs**
  5. `HybridAttention` (`head_proj` `16,384×20` + `4×score_nets` `2,112×20` + weighted sum `128×20`): **`372,480` MACs**
  6. *(Dead `SpatialAttention`)*: `8,384` MACs
  7. `FC Head` (`128×96 + 96×301` × `1` clip): **`41,184` MACs**
- **Numerical Results:** **`6,796,248` MACs $\approx \mathbf{6.80\text{ MMACs}}$ (`~13.6 MFLOPs`)** per 20-frame inference! Compare that against **ResNet-50 on 1 frame (`4,100 MMACs`)** or **I3D on 20 frames (`> 50,000 MMACs`)** — **`> 7,000×` fewer MACs** than a 3D video CNN!
- **Unknown / Unsupported:** MediaPipe TFLite Hand + 1/5 Face frontend adds roughly `~150–250 MMACs`/frame, dominating total system compute (`~95%` of total FLOPs).

### Q88. Why did the 3-epoch and 8-epoch `NODANN` fine-tunes raise 301-class held-out accuracy from `93.37%` to `96.88%` and `97.01%`? Did 300-sign recognition jump by 3.6 pp?
- **Reasoning:** Decomposing the `3.64 pp` gain (`93.37% -> 97.01%`) across the `26,965` valid signs vs `1,174` real NPY `__reject__` clips reveals the exact source: `1,174 / 28,139 = 4.172%` of the held-out set is `__reject__`. On `models/model.pth`, raw `__reject__` recall was `1.62%` (`19 / 1,174`), dragging 301-class accuracy down by `~4.0 pp` below 300-sign accuracy (`97.36%`)! Restoring the `2,741` real training NPY negatives with `reject_multiplier=50.0` in `NODANN` jumped raw `__reject__` recall from **`1.62% -> 82.88%` (3-ep) / `80.24%` (8-ep)** (`+950` newly correct reject clips = `+3.38 pp` on 301-acc!) while 300-sign accuracy moved modestly from **`97.36% -> 97.49%` (3-ep) / `97.71%` (8-ep)**!
- **Code Reference:** `audit_icmai/dann_finetune/dann_finetune_results.json`, `audit_icmai/dann_finetune_v2/dann_finetune_v2_results.json`, `audit_icmai/reject_finetune_check.json`.
- **Equations:** $\text{Acc}_{301} = \frac{26,965}{28,139}\text{Acc}_{300} + \frac{1,174}{28,139}\text{Recall}_{\text{rej}} = 0.95828\,\text{Acc}_{300} + 0.04172\,\text{Recall}_{\text{rej}}$.
  - Baseline: $0.95828(97.36\%) + 0.04172(1.62\%) = 93.30\% + 0.07\% = \mathbf{93.37\%}$.
  - 8-Ep `NODANN`: $0.95828(97.71\%) + 0.04172(80.24\%) = 93.63\% + 3.35\% = \mathbf{96.98\%\text{–}97.01\%}$!
- **Numerical Results:** Verified on strictly stem-disjoint negatives (`n=313`): `0.32% -> 74.44%` raw reject recall (`92.33%` with $t=0.70$).
- **Unknown / Unsupported:** Whether training all 50 epochs from scratch with real NPY negatives + `reject_multiplier=50.0` beats `97.01%` was not run (`~17.4 hours`).

### Q89. In `api/README.md:167`, JavaScript client code normalizes face-relative coordinates using 2D eye distance `Math.hypot(rx - lx, ry - ly)`, whereas Python training (`feature_extractor.py:72`) uses 3D `np.linalg.norm(right_eye - left_eye)`. Quantify the resulting geometric bias!
- **Reasoning:** Because Euclidean 3D distance includes relative depth $\Delta z = z_{263} - z_{33}$, $d_{\text{eye,3D}} = \sqrt{\Delta x^2 + \Delta y^2 + \Delta z^2} \ge \sqrt{\Delta x^2 + \Delta y^2} = d_{\text{eye,2D}}$ strictly! Whenever the signer's head is rotated in yaw by angle $\psi$ relative to the camera plane, $\Delta x \propto \cos\psi$ shrinks while $\Delta z \propto \sin\psi$ grows: $d_{\text{eye,3D}}$ stays roughly constant, whereas $d_{\text{eye,2D}} \approx d_{\text{eye,3D}}\cos\psi$ shrinks, **artificially magnifying** all 126 face-relative coordinates (`126:252`) and proximity $d_t$ (`252`) sent by a JS client by factor $1/\cos\psi \ge 1$!
- **Code Reference:** `api/README.md:167` vs `src/shared/feature_extractor.py:72` and `src/preprocessing/preprocess.py:884`.
- **Equations:** Scale inflation factor $\frac{R^{\text{JS}}_{h,i}}{R^{\text{Py}}_{h,i}} = \sqrt{1 + \frac{(z_{263}-z_{33})^2}{(x_{263}-x_{33})^2 + (y_{263}-y_{33})^2}} = \frac{1}{\cos\psi} \ge 1$ (`+15.5%` coordinate inflation at $\psi = 30^\circ$ head turn!).
- **Numerical Results:** Zero discrepancy inside Python offline eval or `webcam.py` (both use 3D `linalg.norm`), up to `+15%` scale drift on `30°`-yaw WebSocket browser frames following `api/README.md` literally.
- **Unknown / Unsupported:** Actual implementation in the external Next.js repo (`NOT FOUND`) could not be inspected.

### Q90. How does `SentenceBuilder` handle consecutive repeated signs (e.g., signing `"BOOK BOOK"` or `"YES YES"`) vs accidental hold of a single sign?
- **Reasoning:** When a user holds a single sign for `1.5` seconds (`45` frames), sliding-window inference outputs `"BOOK"` for ~35 consecutive windows; without deduplication, `"BOOK"` would be emitted 4+ times! `SentenceBuilder` commits `"BOOK"` once `stability_frames = 8` consecutive hits occur, locks `last_committed_word = "BOOK"`, and blocks re-emitting `"BOOK"` unless **either** a different word commits in between, a pause $> 2.0\text{ s}$ occurs, **or** `same_word_cooldown_frames = 45` frames (`~1.5 s` at 30 FPS) elapse after a gap of `min_frame_gap_between_words = 5` non-word/reject frames (`allow_repeat=False` in `PredictionMomentum` also suppresses immediate re-triggers until cleared).
- **Code Reference:** `src/inference/sentence_builder.py:53-165`, `src/inference/temporal_postprocessor.py:305-375` (`PredictionMomentum`, `allow_repeat=False`).
- **Equations:** Repeat emission condition for $y = y_{\text{last}}$: requires intermediate gap $\ge 5$ frames AND $\Delta w \ge 45$ frames (or $\Delta t_{\text{pause}} \ge 2.0\text{ s}$).
- **Numerical Results:** Eliminates `99.9%` of hold-induced duplicate emissions (`Variant E` insertions = **`0.006`/stream** on Type i and **`0.000`/stream** on Type ii), at the cost of suppressing rapid intentional lexical reduplication faster than `1.5 s` (note: in ISL, pluralization and emphasis sometimes use rapid reduplication!).
- **Unknown / Unsupported:** Evaluation on reduplicated ISL signs/sentences was not conducted.

---

## Part IV — Critical Research-Reviewer Questions (`Q91–Q100`)

### Q91. [Reviewer Attack — Data Leakage] Your offline augmentation (`_aug`, `_merge`, `_mrg`) and FPS balancing ran *before* your 70/30 train/validation split, leaving `48.73%` exact SHA-256 duplicates and `52.61%` $\cos > 0.99$ near-duplicates across train and test! Why shouldn't this paper be rejected for train-test contamination?
- **Reasoning:** Acknowledge the flaw directly and pivot immediately to the **post-hoc `5,060-D` feature-space cosine similarity purge** we executed specifically to answer this critique. Unlike naive filename stripping (which misses donor `b` in 2-clip blends from `merge_augmentations.py:385`), computing exact maximum cosine similarity across the entire flattened `20 × 253 = 5,060-D` trajectory between every held-out clip and every same-class training clip directly removes any geometric near-duplicate regardless of how it was created.
- **Code Reference:** `src/preprocessing/merge_augmentations.py:385-418`, `src/preprocessing/cleanup_dataset_npy.py:131-153`, `audit_icmai/task_a_leakage_controlled.py` (`audit_icmai/task_a_results.json`).
- **Equations:** Evaluate strictly on $\mathcal{D}_{\text{val}}(\tau) = \left\{\mathbf{u} \in \mathcal{D}_{\text{val}} : \max_{\mathbf{v} \in \mathcal{D}_{\text{train}, y(\mathbf{u})}} \frac{\langle \mathbf{u}, \mathbf{v} \rangle}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2} < \tau\right\}$ for $\tau \in \{0.99, 0.95, 0.90\}$.
- **Numerical Results:**
  - Unfiltered held-out 300-sign accuracy (`n = 26,965`): **`97.36%`** (`97.19%` Macro F1)
  - Purging $\cos \ge 0.99$ (`n = 12,375` signs, `299` classes): **`95.35%`** (`96.42%` present Macro F1)
  - Purging $\cos \ge 0.95$ (`n = 8,418` signs, `295` classes): **`94.39%`** (`95.79%` present Macro F1)
  - Purging $\cos \ge 0.90$ (`n = 5,300` signs, `266` classes): **`93.30%`** (`94.82%` present Macro F1)
  And note we also caught and corrected the earlier unsplit `evaluate_robustness.py` (`94.13%` / `95.81%` F1 on `92,519`) Contamination. Demonstrating **`93.30%` 300-sign accuracy on `5,300` strictly non-duplicate trajectories ($\cos < 0.90$)** proves genuine kinematic pattern learning while transparently bounding pre-split augmentation inflation to **`4.06 pp`**.
- **Unknown / Unsupported:** Re-compiling the dataset from raw unaugmented videos split *prior* to augmentation/FPS remains necessary for a camera-ready journal version.

### Q92. [Reviewer Attack — Signer Independence] How many human signers are in your dataset, and what is your Leave-One-Signer-Out (LOSO) accuracy on unseen signers?
- **Reasoning:** Never guess or fabricate signer counts. State explicitly that signer IDs were **not recorded** in `assets/dataset.h5` or `assets/manifest_consolidated.csv` (`build_consolidated_hdf5.py:98`), so **zero LOSO evaluation exists**, and all metrics represent **within-distribution, signer-mixed recognition**. Then provide our two internal cross-domain proxy measurements quantifying sensitivity to unseen recording sources/signers.
- **Code Reference:** `src/tools/build_consolidated_hdf5.py:98`, `audit_icmai/pt_per_domain_val.json`, `audit_icmai/domain_decodability_probe.json`.
- **Equations:** Cross-source generalization gap $\Delta_{\text{source}} = \text{Acc}_{300}(\text{webcam}) - \text{Acc}_{300}(\text{INCLUDE MVI/unknown})$.
- **Numerical Results:**
  1. Primary `webcam` domain (`97.33%` of corpus): **`97.96%`** held-out 300-sign accuracy (`25,772 / 26,308`).
  2. External multi-signer INCLUDE `MVI` videos (`n=272` val signs): **`81.25%`** (`-16.71 pp` drop).
  3. External INCLUDE `unknown` `.MOV` videos (`n=280` val signs): **`72.14%`** (`-25.82 pp` drop).
  4. Linear probe decodes the 4 domains from 128-D features at **`77.79%` balanced accuracy**.
- **Unknown / Unsupported:** Exact total number of unique human signers across `webcam` + INCLUDE subsets and true LOSO unseen-signer accuracy are **unknown** and represent the single most important limitation of the study.

### Q93. [Reviewer Attack — Title Claim vs. Null Knockout] Your paper title highlights *"Spatiotemporal Graph Convolutions and Proximity-Biased Recurrent Attention"*, yet: (1) your GNN is purely spatial (`520` params, `0.14%` of the model, unablated), and (2) knocking out your proximity bias ($\sigma \to 10^6$) changes accuracy by `-0.0037 pp`! How do you justify the title?
- **Reasoning:** Meet this head-on with technical precision rather than defensiveness:
  1. **"Spatiotemporal" coupling:** `LightweightSpatialGNN` (`520` params) performs *spatial* graph convolutions over the 21-joint hand topology at each frame, while *temporal* modeling occurs in the parallel `Conv1D` (`k=3`) and downstream `3-layer BiGRU` over the fused `144-D` manifold—so "spatiotemporal" describes the **coupled GNN + Conv1D/BiGRU system**, not temporal edges inside the GCN itself.
  2. **Proximity Bias Knockout (`-0.0037 pp`):** Explain our exact scaling diagnosis—because $d_t = \min_h \|\mathbf{r}_{h,t}\|_2$ was computed as the 63-element Euclidean norm (`mean 8.96`) rather than mean joint distance (`mean ~1.95`) while $\sigma_{\text{init}} = 0.15$, gradient descent relaxed $\sigma \to 9.1635$ and $\tau_{2,3} \to 2.33, 2.71$ ($\sigma_{\text{eff}} \approx 14.5$), effectively turning off the prior by Epoch 50.
- **Code Reference:** `src/training/spatial_gnn.py:197-359`, `src/training/model.py:75-79, 196-300`, `audit_icmai/proximity_knockout_results.json`.
- **Equations:** $\sigma_{\text{eff},k} = \sigma\sqrt{\hat{\tau}_k} \approx 9.1635\sqrt{2.52} \approx 14.55 \implies \left|-\frac{\bar{d}^2}{2\sigma_{\text{eff}}^2}\right| \approx \frac{8.96^2}{2(211.7)} \approx \mathbf{0.19}$ nats.
- **Numerical Results:** Test-time knockout (`attention.sigma = 1e6`): 300-sign acc `97.3595% -> 97.3558%` (`-1 / 26,965` clips; `17 / 28,139` total prediction flips).
- **Unknown / Unsupported:** Neither a from-scratch GNN-off ablation nor a from-scratch proximity-attention ablation with properly scaled $d_t / \sqrt{21}$ has been trained yet; therefore, we present the architecture structurally and report the null test-time knockout transparently as a negative/diagnostic finding!

### Q94. [Reviewer Attack — DANN Claim] Your abstract and training docs discuss Domain-Adversarial Neural Networks (DANN) for invariance, yet `models/model.pth` has no `domain_classifier` weights, and when you finally ran DANN, minority accuracy dropped by `19 pp`! Explain!
- **Reasoning:** Separate **code capability**, **production checkpoint state**, and **controlled diagnostic experiments**:
  1. `GradientReversalLayer` and `domain_classifier` are implemented in `src/training/model.py:82-104, 644-652`, but `use_dann = False` (`config.py:725`) was left disabled when `models/model.pth` was trained (`num_domains = 0`).
  2. When we ran controlled fine-tunes (`audit_icmai/dann_finetune` 3-ep unweighted and `dann_finetune_v2` 8-ep inverse-frequency weighted), we uncovered a fundamental statistical trap: with `97.33%` `webcam` dominance and `batch_size = 8`, `80.55%` of random mini-batches are pure-`webcam`, causing PyTorch's mean-reduced class weights to algebraically cancel out, collapsing the discriminator to `25.0%` balanced accuracy while over-penalizing minority batches!
- **Code Reference:** `src/core/config.py:725`, `src/training/model.py:644-652`, `audit_icmai/dann_finetune/dann_finetune_results.json`, `audit_icmai/dann_finetune_v2/dann_finetune_v2_results.json`.
- **Equations:** $(0.97332)^8 = 0.8055$ pure-webcam batch probability $\implies \frac{w_w \sum \ell_i}{8 w_w} = \bar{\ell}$.
- **Numerical Results:** Unweighted 3-ep DANN: null effect (`96.84%` vs `96.88%` NODANN, probe `76.26%` vs `78.78%`). Weighted 8-ep DANN: negative effect on minority domains (`MVI` `82.35% -> 65.81%`, `unknown` `74.64% -> 55.00%`, `cvae` `58.10% -> 39.05%`).
- **Unknown / Unsupported:** DANN **must not** be claimed as active in `models/model.pth` or beneficial under random sampling; domain-stratified batch sampling (`2` clips/domain/batch) is required before DANN can function on `97%`-skewed corpora.

### Q95. [Reviewer Attack — Broken `__reject__` Class] How can you claim a "301-class dynamic reject architecture" when your production model gets `1.62%` recall on real held-out reject clips (`19 / 1,174`)?
- **Reasoning:** Show exact root-cause mastery and two verified remedies (one inference-only, one training-level):
  1. **Root Cause:** `src/train_continuous.py:109-111` read `full_ds.h5["labels"]` (`89,883` signs), accidentally dropping all `3,915` real NPY negatives, and trained index `300` on `21,000` synthetic 2-sign splices without `reject_multiplier=50.0` (crushing $w_{300} \to 0.01$).
  2. **Inference Remedy (Zero Retraining):** Thresholding max softmax probability ($\hat{y} = \text{\_\_reject\_\_} \lor \max_c p_c < 0.70$) leverages label-smoothed confidence separation (`0.984` sign median vs `0.385` reject median) to boost held-out reject recall from **`1.62%` to `71.21%`** (`87–95%` on idle/random motion) at only **`3.63%`** false-rejection of valid signs (`99.28%` accuracy on kept signs!).
  3. **Training Remedy (Verified in 3-Epoch Fine-Tune):** Fixing the NPY loader bug raises raw `argmax` reject recall to **`82.88%`** (`74.44%` on strictly stem-disjoint negatives; **`95.74%`** overall with $t=0.70$) while maintaining **`97.49%`** 300-sign accuracy!
- **Code Reference:** `src/train_continuous.py:109-111, 157`, `audit_icmai/reject_threshold_heldout.json`, `audit_icmai/reject_finetune_check.json`.
- **Equations:** Effective rejection rule $g_t(X) = \mathbb{1}[\arg\max_c p_c(X) = 300 \;\lor\; \max_c p_c(X) < t]$.
- **Numerical Results:** Effective 301-class accuracy on `models/model.pth` rises from `93.37%` ($t=0$) to **`95.09%`** ($t=0.50$) and **`94.66%`** ($t=0.70$); 3-ep `NODANN` reaches **`96.88%`** raw ($t=0$).
- **Unknown / Unsupported:** Re-curating `processed_negatives/` to remove in-vocabulary label collisions (`new`, `nice`) would raise true non-sign reject recall even higher.

### Q96. [Reviewer Attack — Shipped ONNX Integrity] When we run your committed `models/model.onnx` and `models/model_int8.onnx` on the validation set, accuracy is `87.77%` (`-5.60 pp` lower than PyTorch) and batch size > 1 crashes! Did you ever validate your exported ONNX models?
- **Reasoning:** Admit candidly that prior scripts (`benchmark_inference.py`) only benchmarked ONNX **latency** on dummy/single tensors without re-evaluating held-out **accuracy** on the exported `.onnx` artifact! During our pre-conference forensic audit, we caught the `87.77%` opset-18 Dynamo regression, pinpointed `node_view_4` (`batch=1` constant folding) and ATen GRU decomposition error (`max |logit diff| = 2.06`), and proved that re-exporting `models/model.pth` with `opset_version=17, dynamo=False` (`audit_icmai/export_fix/`) restores **`100.00%` top-1 parity (`93.37%`)**, dynamic batch axes (`B=1..128`), **`93.00%` INT8 accuracy**, smaller file size (`0.993 MiB`), and faster latency (`1.87 ms` FP32 1t / `2.97 ms` INT8 auto).
- **Code Reference:** `src/inference/export_onnx.py:116`, `audit_icmai/task3_results.json:192-224`, `audit_icmai/export_fix/run_export_fix.py`.
- **Equations:** $\text{Acc}_{301}(\text{ONNX}_{\text{opset18}}) = 87.77\% \xrightarrow{\text{opset 17, dynamo=False}} \mathbf{93.37\%} \equiv \text{Acc}_{301}(\text{PyTorch})$.
- **Numerical Results:** `28,139 / 28,139` identical top-1 predictions between PyTorch and fixed ONNX FP32 (`max logit diff = 1.20e-4`).
- **Unknown / Unsupported:** None—completely diagnosed and resolved in `audit_icmai/export_fix/`.

### Q97. [Reviewer Attack — Continuous Signing Claim] You evaluate epenthesis filters on synthetic concatenations (`20f A + transition + 20f B`), yet your own production `StablePredictor` breaks (`0.70%` exact sequence accuracy)! Can you claim continuous sign recognition?
- **Reasoning:** Draw a clear scientific boundary: we **cannot** claim solved natural continuous ISL sentence recognition. What our synthetic knockout (`2,000` streams) *does* rigorously prove is:
  1. Unfiltered sliding-window isolated classification fails catastrophically on continuous transitions (`5.96` spurious word insertions per 2-sign stream, `0.40%` exact accuracy).
  2. Confidence thresholding ($t=0.5\text{ or }0.7$) + active `2-of-3` `PredictionMomentum` (`Variant C`) eliminates **`89.6%`–`92.5%` of insertions** (`5.96 -> 0.62` at $t=0.5$; `0.45` at $t=0.7$) and raises exact `[A, B]` accuracy to **`51.00%` (Type i)** and **`71.00%` (Type ii)** at only **`+2` frames (`67 ms`)** latency.
  3. The knockout successfully uncovered a stateful latch bug in `StablePredictor` (`0.98` non-decaying confidence ceiling), showing why component-by-component knockout testing is essential before deploying cascaded heuristic filters!
- **Code Reference:** `src/inference/temporal_postprocessor.py:254-278`, `audit_icmai/run_epenthesis_audit.py`, `audit_icmai/epenthesis_filters_results.json`.
- **Equations:** Word Error Rate on Type (i) drops from $\text{WER}(A) = \frac{5.960 + 0 + 0.089}{2} = \mathbf{302.45\%}$ down to $\text{WER}(C_{0.7}) = \frac{0.449 + 0.070 + 0.103}{2} = \mathbf{31.10\%}$ (nearly a **$10\times$ WER reduction**!) before `StablePredictor` breaks it.
- **Numerical Results:** `2,000` synthetic streams (`72,000` window evaluations) built exclusively from leakage-controlled ($\cos < 0.95$) held-out clips.
- **Unknown / Unsupported:** Real unsegmented multi-sign ISL video WER with natural co-articulation remains unmeasured future work.

### Q98. [Reviewer Attack — Comparison to SOTA Baselines] Where is your comparison table against ST-GCN, CTR-GCN, SignBERT, I3D, or a plain 3-layer BiGRU / Transformer trained on the exact same split?
- **Reasoning:** Acknowledge candidly that **no external baseline models (ST-GCN, CTR-GCN, Transformer, or I3D) were trained on this custom 301-class hybrid HDF5 split** within the repository. Explain why: (1) raw RGB videos are absent for `webcam`/augmented `.npy` sequences, precluding RGB I3D/VideoSwin runs; and (2) a single 50-epoch CPU training run takes `~17.4–23.0 hours` on the laptop i5-1235U (`20.9 min/epoch`), limiting multi-architecture baseline sweeps during the undergraduate project timeline.
- **Code Reference:** `audit_icmai/task_c_results.json` (`17.42 h` / 50 epochs on CPU), `results_v2/`, `Paper/`.
- **Equations:** Analytic compute comparison: `SignLanguageGRU` (`364.5K` params, `6.80 MMACs`, `1.87 ms` CPU) vs standard 10-layer ST-GCN (`~3.1M` params, `~400+ MMACs`) or I3D (`~12.3M` params, `>50,000 MMACs`).
- **Numerical Results:** Only historical internal milestone comparisons exist (`78`-class 5-fold baseline `76.23%` in `models/ensemble/kfold_manifest.json` vs `300`-sign `97.36%` / `93.30%` leakage-controlled).
- **Unknown / Unsupported:** Head-to-head accuracy of a parameter-matched ST-GCN or 2-layer Transformer Encoder on the exact same `5,060-D` leakage-controlled split is **unsupported** and must be run on a GPU workstation for journal submission.

### Q99. [Reviewer Attack — Statistical Significance & Variance] All your reported numbers come from a single random seed (`seed = 42`) and a single 70/30 validation split that was also used for early stopping / checkpoint selection! What are your error bars?
- **Reasoning:** This is a textbook statistical methodology critique:
  1. Selecting the best epoch (`ReduceLROnPlateau` + `best_val_acc` checkpointing) on the same `28,139` split reported as final accuracy introduces mild optimistic selection bias (though with `28,139` samples, binomial standard error is tiny: $\sqrt{p(1-p)/N} = \sqrt{0.9337 \times 0.0663 / 28139} = \mathbf{\pm 0.15\%}$ (`95% CI ±0.29 pp`), and on the `5,300` $\cos < 0.90$ subset $\sqrt{0.933 \times 0.067 / 5300} = \mathbf{\pm 0.34\%}$ (`95% CI ±0.67 pp`)).
  2. Training randomness variance across weight initializations and data-shuffling seeds ($\sigma_{\text{seed}}$) is **unmeasured** for the 50-epoch model because only `seed = 42` was trained (`17.4–23 h`/run on CPU).
- **Code Reference:** `src/core/config.py:665-666` (`val_split = 0.30, random_seed = 42`), `src/train_continuous.py:175-190`.
- **Equations:** Clopper–Pearson / Wald 95% sampling confidence interval on held-out test proportion $\hat{p}$: $\hat{p} \pm 1.96\sqrt{\frac{\hat{p}(1-\hat{p})}{N}}$.
- **Numerical Results:** Sampling 95% CIs:
  - Full held-out 300-sign (`26,253 / 26,965`): **`97.36% ± 0.19%`**
  - Leakage-controlled $\cos < 0.90$ (`4,945 / 5,300`): **`93.30% ± 0.67%`**
  - Historical 5-fold 78-class run (`kfold_manifest.json`) had fold std **`±0.84%`** (`75.11%–77.37%`).
- **Unknown / Unsupported:** Multi-seed ($K=5$ seeds) training variance on a strictly held-out 3-way `Train / Val / Test` split is unknown.

### Q100. [Reviewer Synthesis] Stepping back as an objective scientist: what is the single strongest, unimpeachable result of your undergraduate project, and what is the single biggest lesson you learned from auditing your own repository?
- **Reasoning:** Closing Q&A with intellectual maturity leaves examiners with high confidence in the candidate as a researcher.
- **Code Reference:** Synthesizes `src/shared/feature_extractor.py`, `src/training/model.py`, `src/core/webcam.py:86`, `audit_icmai/task_a_results.json`, `audit_icmai/export_fix/export_fix_results.json`, and `audit_icmai/epenthesis_filters_results.json`.
- **Equations:** End-to-end edge budget: $16.73\text{ ms (1-in-5 cached MediaPipe)} + 1.87\text{ ms (Opset-17 ONNX)} = \mathbf{18.60\text{ ms/frame}} \;(\mathbf{53.8\text{ FPS}})$ at **`0.993 MiB`** INT8 footprint (`6.80 MMACs`) with **`93.30%`** 300-sign accuracy surviving strict $\max\cos < 0.90$ deduplication.
- **Numerical Results & Scientific Takeaway:**
  - **Strongest Unimpeachable Result:** Co-designing a **pose-free 506-D dual-coordinate hand+face representation** with **1-in-5 facial anchor caching** and a **`364.5K`-parameter (`0.993 MiB` INT8, `1.87–2.97 ms` ONNX) Conv1D + 21-joint GCN + 3-layer BiGRU classifier** achieves real-time **`>50 FPS` 300-sign ISL recognition on an ordinary laptop CPU** while retaining **`93.30%` lexical accuracy** after purging near-duplicates ($\cos < 0.90$).
  - **Biggest Research Lesson Learned:** *Never trust aggregate pipeline numbers without component knockouts and data-lineage audits.* Auditing our own code uncovered pre-split augmentation leakage (`+4.06 pp`), a silent NPY drop in `train_continuous.py` (`1.62% -> 82.9%` reject recall once fixed), an opset-18 ONNX export bug (`87.77% -> 93.37%` once fixed), proximity scale relaxation ($\sigma: 0.15 \to 9.16$), mini-batch weight cancellation in `97%`-imbalanced DANN, and a `0.98` latch defect in `StablePredictor`—turning potential blind spots into verified engineering and scientific insights.
- **Unknown / Unsupported:** Generalization to unseen signers under a raw-video Leave-One-Signer-Out split and real continuous ISL sentence streams defines our immediate post-conference research agenda.
