# 02 — Architecture & Mathematical Specification

This document provides a complete, code-verified mathematical and structural breakdown of all **10 architectural and post-processing components** of the ISL recognition system (`SignLanguageGRU` + streaming temporal filters). Every formula, tensor shape, and hyperparameter is extracted directly from `src/` and cross-checked against the production checkpoint `models/model.pth` (`364,540` total parameters: `356,091` active + `8,449` dead no-op).

---

## Global Dataflow Summary

```
Input x ∈ ℝ^(B × 20 × 506)
  ├── [Conv1D Frontend on all 506 dims] ────────────────────────► C ∈ ℝ^(B × 20 × 128)  [82,048 params]
  ├── [Spatial GNN on raw hands x[:,:,0:126]] ──────────────────► G ∈ ℝ^(B × 20 × 16)   [   520 params]
  └── [Proximity slice d = x[:,:,252]] ─────────────────────────► d ∈ ℝ^(B × 20)        [     0 params]
         │
         ▼  Concatenate [C || G]
  M ∈ ℝ^(B × 20 × 144)
         │
         ▼  Frame Gating: M_gated = M ⊙ ω,  ω = σ(W₂ ReLU(W₁ M + b₁) + b₂)            [ 4,673 params]
         ▼  Input Projection: P = Dropout(ReLU(LN(W_p M_gated + b_p)))                 [ 9,408 params]
  P ∈ ℝ^(B × 20 × 64)
         │
         ▼  3-Layer Bidirectional GRU (64 per dir) + LayerNorm(128)                    [199,168 params]
  H ∈ ℝ^(B × 20 × 128)
         │
         ▼  4-Head HybridAttention (2 standard + 2 Gaussian proximity heads on d)      [18,693 params]
  c_attn ∈ ℝ^(B × 128)
         │
         ▼  Phase 9 Temporal-Mean Skip: c = c_attn + mean_t(H)                         [     0 params]
         ▼  [DEAD NO-OP: SpatialAttention returns c unchanged]                         [ 8,449 DEAD]
         ▼  [DEAD BRANCH: use_residual_gru_skip skipped since 64 ≠ 128]                [     0 params]
         ▼  Classification MLP Head: Dropout(0.25) -> Linear(128,96) -> ReLU ->
                                     Dropout(0.25) -> Linear(96,301)                   [41,581 params]
  z ∈ ℝ^(B × 301)  ──► Softmax ──► Temporal Smoothing / Momentum / Hysteresis / SentenceBuilder
```

---

## Component 1: 506-Dimensional Geometric-Kinematic Feature Representation

### 1.1 Purpose
Transform raw RGB video frames of arbitrary resolution, camera distance, and background clutter into a compact, camera-translation-invariant and scale-normalized skeletal sequence encoding **(a)** intrinsic finger articulation, **(b)** extrinsic hand-to-face spatial location (critical in ISL, where signs like *mother/father/think/eat/morning* are anchored near specific facial regions), **(c)** hand-to-face proximity scalar, and **(d)** frame-to-frame kinematics (velocity).

### 1.2 Mathematical Formulation
For each sampled frame $t \in \{0, 1, \dots, T-1\}$ with $T = 20$:
Let MediaPipe detect 3D hand landmarks $P_{L,t}, P_{R,t} \in \mathbb{R}^{21 \times 3}$ (with index $0$ = wrist) and 3D face mesh landmarks $F_t \in \mathbb{R}^{N_f \times 3}$ ($N_f \in \{468, 478\}$, with index $1$ = nose tip, index $33$ = left outer eye corner, index $263$ = right outer eye corner).

1. **Intrinsic Wrist-Centered Unit-Span Hand Coordinates (`126-D`):**
   For each hand $h \in \{L, R\}$, if detected:
   $$P'_{h,t,i} = P_{h,t,i} - P_{h,t,0}, \quad s_{h,t} = \max_{i \in \{0,\dots,20\}} \left\| P'_{h,t,i} \right\|_2$$
   $$\tilde{P}_{h,t,i} = \begin{cases} \dfrac{P'_{h,t,i}}{s_{h,t}}, & \text{if } s_{h,t} > 10^{-6} \\ P'_{h,t,i}, & \text{otherwise} \end{cases}$$
   Flattening row-wise yields $\tilde{\mathbf{p}}_{L,t} = \operatorname{vec}(\tilde{P}_{L,t}) \in \mathbb{R}^{63}$ (indices `0:63`) and $\tilde{\mathbf{p}}_{R,t} = \operatorname{vec}(\tilde{P}_{R,t}) \in \mathbb{R}^{63}$ (indices `63:126`). Undetected hands produce $\mathbf{0}_{63}$.

2. **Extrinsic Nose-Centered Inter-Ocular-Normalized Hand Coordinates (`126-D`):**
   Using nose tip $\mathbf{n}_t = F_{t,1} \in \mathbb{R}^3$ and 3D inter-ocular distance
   $$d_{\text{eye},t} = \max\!\left(\left\| F_{t,263} - F_{t,33} \right\|_2,\; 10^{-4}\right)$$
   for each detected hand $h \in \{L, R\}$ when a face is present:
   $$R_{h,t,i} = \frac{P_{h,t,i} - \mathbf{n}_t}{d_{\text{eye},t}}, \quad i \in \{0,\dots,20\}$$
   Flattening yields $\mathbf{r}_{L,t} = \operatorname{vec}(R_{L,t}) \in \mathbb{R}^{63}$ (indices `126:189`) and $\mathbf{r}_{R,t} = \operatorname{vec}(R_{R,t}) \in \mathbb{R}^{63}$ (indices `189:252`). If face or hand $h$ is absent, $\mathbf{r}_{h,t} = \mathbf{0}_{63}$.
   > **Audit Warning:** `api/README.md:167` documents 2D `Math.hypot(rx-lx, ry-ly)`, whereas Python training code (`feature_extractor.py:72`, `preprocess.py:884`) uses full **3D** Euclidean norm `np.linalg.norm(right_eye - left_eye)`. Zero shoulder or body-pose landmarks exist anywhere in the codebase.

3. **Hand-to-Face Proximity Scalar (`1-D`, index `252`):**
   $$d_t = \begin{cases} \min_{h \in \mathcal{D}_t} \left\| \mathbf{r}_{h,t} \right\|_2, & \text{if face detected and } \mathcal{D}_t \neq \emptyset \\ 1.0, & \text{otherwise} \end{cases}$$
   where $\mathcal{D}_t \subseteq \{L, R\}$ is the set of detected hands at frame $t$. Note that $\|\mathbf{r}_{h,t}\|_2 = \sqrt{\sum_{i=0}^{20} \|R_{h,t,i}\|_2^2} \approx \sqrt{21}\,\overline{\|R_{h,t}\|_2}$, which explains why empirical dataset values span $[0.0, 58.51]$ (held-out mean $8.96$, RMS $11.98$) rather than $[0, 1]$.

4. **Static Position Vector (`253-D`) and Temporal Velocity (`253-D`, indices `253:506`):**
   $$\mathbf{f}_t = \left[\tilde{\mathbf{p}}_{L,t} \;\|\; \tilde{\mathbf{p}}_{R,t} \;\|\; \mathbf{r}_{L,t} \;\|\; \mathbf{r}_{R,t} \;\|\; d_t\right] \in \mathbb{R}^{253}$$
   $$\mathbf{v}_0 = \mathbf{0}_{253}, \qquad \mathbf{v}_t = \mathbf{f}_t - \mathbf{f}_{t-1} \quad (t = 1, \dots, 19)$$
   $$\mathbf{x}_t = \left[\mathbf{f}_t \;\|\; \mathbf{v}_t\right] \in \mathbb{R}^{506}$$

### 1.3 Input and Output Dimensions
- **Raw Landmark Input per Frame:** Two hands $(2, 21, 3)$ + Face mesh $(468 \text{ or } 478, 3)$.
- **Single-Frame Feature Output:** $\mathbf{x}_t \in \mathbb{R}^{506}$.
- **Clip Tensor Input to `SignLanguageGRU`:** $X \in \mathbb{R}^{B \times 20 \times 506}$ (`5,060` floats = `20,240` bytes per clip in FP32).

### 1.4 Why Selected
- Compresses a $20 \times 640 \times 480 \times 3$ RGB clip (`18.43M` values) to `10,120` floats (**$\sim 1,820\times$ dimensionality reduction**), making real-time CPU inference feasible.
- Dual coordinate systems resolve a classic tension: wrist-centered coordinates (`0:126`) isolate finger shape regardless of where the arm moves, while face-relative coordinates (`126:252`) preserve sign placement relative to the head/torso without requiring MediaPipe Pose.
- Explicit velocity (`253:506`) provides instantaneous motion cues at frame $t$ before temporal convolutions or recurrence.

### 1.5 Actual Implementation Location
- Dimension constants: `src/core/config.py:73-151` (`RAW_HAND_DIM=126`, `FACE_REL_DIM=126`, `PROXIMITY_DIM=1`, `FRAME_FEAT_DIM=253`, `INPUT_SIZE=506`, `SEQUENCE_LENGTH=20`).
- Live extraction: `src/shared/feature_extractor.py:19-134` (`extract_features`).
- Offline batch video extraction & sequence resampling: `src/preprocessing/preprocess.py:678-840` (`extract_landmarks_from_video`) and `L843-957` (`normalize_landmarks_sequence`, uniform 20-frame sampling via `np.linspace(0, len(frames)-1, 20, dtype=int)` at `L918`).

### 1.6 Important Design Alternatives
- **MediaPipe Holistic / Upper-Body Pose Anchors:** Normalizing by shoulder midpoint and bi-acromial shoulder width avoids head-turn sensitivity when the signer rotates their head (which shifts nose tip $F_1$ and foreshortens 3D eye distance $d_{\text{eye}}$).
- **Bone-Vector & Joint-Angle Features:** Explicit finger bone vectors ($P_{\text{tip}} - P_{\text{MCP}}$) and cosine joint angles provide rotation invariance, commonly used in CTR-GCN / ST-GCN sign models.
- **Facial Expression / Lip Aperture Features:** Adding mouth/eyebrow blendshapes captures non-manual grammatical markers in ISL.

### 1.7 Potential Examiner Questions
- *Why do you omit facial expression landmarks and shoulder landmarks if ISL relies on non-manual markers and torso placement?*
- *What happens to your face-relative coordinates (`126:252`) when the signer turns their head or when the face is momentarily occluded (`0.0` fill + `d_t = 1.0`)?*
- *Since offline clips use `np.linspace` over variable-length videos whereas the FastAPI WebSocket uses a 20-frame stride-1 buffer (`~0.67 s` at 30 FPS) and `webcam.py` subsamples a 60-frame buffer (`~2.0 s`), doesn't the magnitude of velocity $\mathbf{v}_t = \mathbf{f}_t - \mathbf{f}_{t-1}$ change by up to $3\times$ at test time?*

---

## Component 2: 21-Node Hand Landmark Graph Topology

### 2.1 Purpose
Encode the anatomical kinematic tree and palm-arch constraints of the human hand as a static normalized adjacency matrix $\hat{A} \in \mathbb{R}^{21 \times 21}$ so graph convolutions pass messages strictly between physically connected or adjacent joints rather than mixing all 63 coordinates densely.

### 2.2 Mathematical Formulation
Let $V = \{0, 1, \dots, 20\}$ be the 21 MediaPipe hand landmarks:
- Wrist: $\{0\}$
- Thumb: $\{1\text{ (CMC)}, 2\text{ (MCP)}, 3\text{ (IP)}, 4\text{ (TIP)}\}$
- Index: $\{5\text{ (MCP)}, 6\text{ (PIP)}, 7\text{ (DIP)}, 8\text{ (TIP)}\}$
- Middle: $\{9, 10, 11, 12\}$; Ring: $\{13, 14, 15, 16\}$; Pinky: $\{17, 18, 19, 20\}$.

The undirected edge set $\mathcal{E}$ contains **$|\mathcal{E}| = 24$ undirected edges** (`48` directed off-diagonal entries):
1. **5 Wrist-to-Base Edges:** $(0,1), (0,5), (0,9), (0,13), (0,17)$
2. **15 Intra-Finger Phalangeal Chain Edges:** $(1,2),(2,3),(3,4)$; $(5,6),(6,7),(7,8)$; $(9,10),(10,11),(11,12)$; $(13,14),(14,15),(15,16)$; $(17,18),(18,19),(19,20)$
3. **4 Cross-Palm Metacarpal Arch Edges:** $(1,5), (5,9), (9,13), (13,17)$

With self-loops ($I_{21}$), the binary adjacency matrix $\tilde{A} \in \{0,1\}^{21 \times 21}$ and Kipf–Welling symmetric normalization are:
$$\tilde{A}_{ij} = \begin{cases} 1, & \text{if } i = j \text{ or } (i,j) \in \mathcal{E} \\ 0, & \text{otherwise} \end{cases}, \qquad \tilde{D}_{ii} = \sum_{j=0}^{20} \tilde{A}_{ij}$$
$$\hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} \in \mathbb{R}^{21 \times 21}$$
Node degrees $\tilde{D}_{ii}$ (including self-loop) range from $2$ (fingertips `4,8,12,16,20`, weight $1/2$ self-loop) to $6$ (wrist `0`, weight $1/6$ self-loop). Total non-zeros in $\hat{A}$: $48 + 21 = 69$ out of $441$ entries ($15.65\%$ density).

### 2.3 Input and Output Dimensions
- **Graph Adjacency Tensor:** Static module-level constant `_HAND_ADJACENCY` $\hat{A} \in \mathbb{R}^{21 \times 21}$ (non-trainable `float32`).
- **Per-Hand Node Feature Matrix at Frame $t$:** $X_{b,t,h} \in \mathbb{R}^{21 \times 3}$ extracted by reshaping `x[:, :, 0:63]` (left) and `x[:, :, 63:126]` (right).

### 2.4 Why Selected
- Standard anatomical hand skeleton plus the 4 cross-palm knuckle edges `(1,5),(5,9),(9,13),(17,13)` allows a 2-hop receptive field to capture finger spread/abduction (e.g., distinguishing 'V'/'2' vs 'U' or open-palm vs closed-fist configurations).
- Symmetric degree normalization $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$ bounds the spectral radius $\rho(\hat{A}) = 1$, preventing feature explosion across layers without learnable adjacency parameters.

### 2.5 Actual Implementation Location
- Edge list & adjacency builder: `src/training/spatial_gnn.py:44-137` (`HAND_EDGES`, `build_hand_adjacency_matrix()`, `_HAND_ADJACENCY = build_hand_adjacency_matrix()`).
- Landmark extraction helper: `src/training/spatial_gnn.py:263-288` (`LightweightSpatialGNN._extract_landmarks`).

### 2.6 Important Design Alternatives
- **Adaptive / Learnable Adjacency ($\hat{A} + B_{\text{learned}}$ or Attention-based GAT):** Allows direct fingertip-to-thumb-tip edges `(4,8), (4,12)` critical for pinch/mudra shapes in ISL without needing 6+ hops through the wrist.
- **Two-Hand Joint Graph ($42 \times 42$ + Face Anchors):** Connects left and right fingertips directly to model two-handed contact signs (very common in ISL alphabets and lexical signs).

### 2.7 Potential Examiner Questions
- *In a 2-layer GCN on your 24-edge graph, the thumb tip (node 4) and index fingertip (node 8) are 6 hops apart (`4-3-2-1-5-6-7-8`). How can a 2-layer GCN detect thumb-index pinching?* (Answer: Individual node embeddings don't reach 6 hops, so pinch detection relies on global node max-pooling + the parallel `Conv1D` branch over all `506` coordinates!)
- *Why is `_HAND_ADJACENCY` kept as a CPU module global and moved via `.to(x.device)` on every `forward()` call (`spatial_gnn.py:317`) instead of `self.register_buffer`?*

---

## Component 3: Graph Convolutional Network (`LightweightSpatialGNN`)

### 3.1 Purpose
Extract a compact `16-D` per-frame structural hand-pose descriptor ($8\text{-D}$ per hand projected jointly to $16\text{-D}$) from the raw wrist-normalized 3D joint positions using weight-shared spatial graph convolutions across left and right hands.

### 3.2 Mathematical Formulation
Given input $X \in \mathbb{R}^{B \times T \times 506}$, slice `X[:, :, 0:126]` and reshape all $(B, T)$ frames and $2$ hands into $N_{\text{bt}} = B \cdot T$:
$$X_L \in \mathbb{R}^{(BT) \times 21 \times 3}, \qquad X_R \in \mathbb{R}^{(BT) \times 21 \times 3}$$
Using **shared weights** across both hands ($h \in \{L, R\}$):
- **GCN Layer 1 ($3 \to 16$, dropout $p = 0.1$):**
  $$H_h^{(1)} = \operatorname{Dropout}_{0.1}\!\left(\operatorname{ReLU}\!\left(\operatorname{LayerNorm}_{16}\!\left(\hat{A} X_h W_{\text{gcn}}^{(1)} + \mathbf{b}_{\text{gcn}}^{(1)}\right)\right)\right) \in \mathbb{R}^{(BT) \times 21 \times 16}$$
- **GCN Layer 2 ($16 \to 8$, dropout $p = 0.0$):**
  $$H_h^{(2)} = \operatorname{ReLU}\!\left(\operatorname{LayerNorm}_{8}\!\left(\hat{A} H_h^{(1)} W_{\text{gcn}}^{(2)} + \mathbf{b}_{\text{gcn}}^{(2)}\right)\right) \in \mathbb{R}^{(BT) \times 21 \times 8}$$
  *(Code note: `gnn_use_residual = True` in `config.py:617`, but `spatial_gnn.py:157,239` checks `in_features == out_features`. Since $3 \neq 16$ and $16 \neq 8$, residual connections are **inactive** on both layers.)*
- **Node-wise Max Pooling & Bilateral Fusion ($16 \to 16$):**
  $$\mathbf{u}_{h,k} = \max_{i \in \{0,\dots,20\}} \left(H_h^{(2)}\right)_{i,k} \implies \mathbf{u}_h \in \mathbb{R}^{(BT) \times 8}$$
  $$\mathbf{g}_{\text{flat}} = \operatorname{ReLU}\!\left(\left[\mathbf{u}_L \;\|\; \mathbf{u}_R\right] W_{\text{proj}} + \mathbf{b}_{\text{proj}}\right) \in \mathbb{R}^{(BT) \times 16}$$
  Reshaping back over $(B, T)$ yields $G \in \mathbb{R}^{B \times 20 \times 16}$.

### 3.3 Input and Output Dimensions
- **Input:** $X \in \mathbb{R}^{B \times 20 \times 506}$ (internally slices `X[:, :, 0:126]` $\to (B, 20, 2, 21, 3)$).
- **Intermediate Shapes:** $(20B, 21, 3) \xrightarrow{\text{GCN}_1} (20B, 21, 16) \xrightarrow{\text{GCN}_2} (20B, 21, 8) \xrightarrow{\max_{21}} (20B, 8) \times 2 \xrightarrow{\text{concat}} (20B, 16) \xrightarrow{\text{Linear+ReLU}} (20B, 16)$.
- **Output:** $G \in \mathbb{R}^{B \times 20 \times 16}$.
- **Exact Parameter Count:** Layer 1 (`3*16+16 + 32 = 96`) + Layer 2 (`16*8+8 + 16 = 152`) + `final_proj` (`16*16+16 = 272`) = **`520` parameters** (`0.14%` of total model parameters).

### 3.4 Why Selected
- Ultra-lightweight (`520` parameters!) topological regularizer that enforces weight sharing across the 21 joints and across left/right hands, complementing the channel-dense `Conv1D` branch without blowing up CPU FLOPs.

### 3.5 Actual Implementation Location
- `GraphConvLayer`: `src/training/spatial_gnn.py:140-191`.
- `LightweightSpatialGNN`: `src/training/spatial_gnn.py:197-359` (docstrings on `L206` mention "Max-pool over hands", whereas actual `forward()` on `L342-354` **concatenates** `[left_pooled, right_pooled]` to preserve handedness!).
- Config settings: `src/core/config.py:610-622` (`use_gnn=True`, `gnn_hidden_dim=16`, `gnn_num_layers=2`, `gnn_output_dim=8`, `gnn_dropout=0.1`, `gnn_shared_weights=True`).

### 3.6 Important Design Alternatives
- **ST-GCN / CTR-GCN:** Jointly convolving over space and time $(B, C, T, V)$ before pooling, rather than collapsing the 21 nodes via permutation-invariant `max(dim=1)` at every frame (notice symmetric max-pooling over nodes loses *which* node achieved the maximum unless encoded in the learned channel filters).
- **Feeding Face-Relative & Velocity Coordinates (`6-D` or `12-D` per node):** Currently `LightweightSpatialGNN` only sees static wrist-centered `(x, y, z)` (`0:126`), ignoring face-relative coords and joint velocities (`126:506`).

### 3.7 Potential Examiner Questions
- *Symmetric max-pooling across all 21 joints (`torch.max(dim=1)`) is permutation-invariant once node features are computed—doesn't that discard whether an activation came from the index finger versus the ring finger?* (Great technical nuance: because $\hat{A}$ is fixed, nodes have different degrees, and the Conv1D branch simultaneously preserves exact coordinate indices `0..125`, the GNN acts as an auxiliary `16-D` handshape summary alongside the `128-D` index-ordered Conv1D branch.)
- *Your title highlights "Spatiotemporal Graph Convolutions", yet `LightweightSpatialGNN` has only `520` parameters (`0.14%` of the model) and applies purely spatial 2D graph convolutions per frame with no temporal edges inside the GNN. Is calling it "Spatiotemporal Graph Convolutions" accurate?*

---

## Component 4: Conv1D Temporal Feature Extractor Branch

### 4.1 Purpose
Project the full `506-D` multimodal per-frame vector (intrinsic hand coords, face-relative coords, proximity, and all 253 velocities) into a `128-D` latent space and capture short-range local 3-frame kinematic patterns (acceleration / local curvature over $\{t-1, t, t+1\}$) via a parameter-efficient residual depthwise-separable 1D convolution.

### 4.2 Mathematical Formulation
Given input $X \in \mathbb{R}^{B \times 20 \times 506}$, transpose to channel-first $X^{\top} \in \mathbb{R}^{B \times 506 \times 20}$:
1. **Pointwise Channel Mixing ($1 \times 1$ Conv1d, $506 \to 128$):**
   $$U = \operatorname{Conv1d}_{1\times 1}\!\left(X^{\top};\; W_{\text{pw1}}, \mathbf{b}_{\text{pw1}}\right) \in \mathbb{R}^{B \times 128 \times 20}$$
2. **Residual Depthwise-Separable Temporal Convolution ($k = 3$, $\text{pad} = 1$, $\text{groups} = 128$):**
   $$U_{\text{dw}} = \operatorname{Conv1d}_{k=3,\text{groups}=128,\text{no-bias}}\!\left(U;\; W_{\text{dw}}\right) \in \mathbb{R}^{B \times 128 \times 20}$$
   $$U_{\text{sep}} = \operatorname{Conv1d}_{1\times 1}\!\left(U_{\text{dw}};\; W_{\text{pw2}}, \mathbf{b}_{\text{pw2}}\right) \in \mathbb{R}^{B \times 128 \times 20}$$
   $$U_{\text{res}} = U + U_{\text{sep}}$$
3. **Group Normalization, Activation & Dropout:**
   $$C = \left(\operatorname{Dropout}_{0.1}\!\left(\operatorname{ReLU}\!\left(\operatorname{GroupNorm}_{G=8}\!\left(U_{\text{res}}\right)\right)\right)\right)^{\top} \in \mathbb{R}^{B \times 20 \times 128}$$
   where `GroupNorm(8, 128)` normalizes each sample independently across $8$ groups of $16$ channels × $20$ time steps ($320$ elements per group).

### 4.3 Input and Output Dimensions
- **Input:** $X \in \mathbb{R}^{B \times 20 \times 506} \xrightarrow{\text{transpose}} (B, 506, 20)$.
- **Output:** $C \in \mathbb{R}^{B \times 20 \times 128}$.
- **Exact Parameter Count:** `conv_pw` (`506*128 + 128 = 64,896`) + `conv_dw` (`128*1*3 = 384`) + `conv_pw2` (`128*128 + 128 = 16,512`) + `GroupNorm(8,128)` (`256`) = **`82,048` parameters** (`22.51%` of total model).

### 4.4 Why Selected
- Depthwise-separable temporal convolution (`conv_dw` + `conv_pw2` = `16,896` params) saves $65.7\%$ of the parameters of a standard dense `Conv1d(128, 128, k=3)` (`49,280` params).
- `GroupNorm(8, 128)` is strictly invariant to batch size—vital here because training uses a small `batch_size = 8` and live streaming inference runs at `batch_size = 1` (where `BatchNorm1d` statistics degrade or drift under TENT).

### 4.5 Actual Implementation Location
- Construction: `src/training/model.py:486-537`.
- Forward execution: `src/training/model.py:724-755`.
- Config flags: `src/core/config.py:576-583` (`use_conv_frontend=True`, `conv_frontend_out_channels=128`, `use_depthwise_temporal=True`, `use_groupnorm=True`, `conv_frontend_dropout=0.10`).

### 4.6 Important Design Alternatives
- **Multi-Scale Dilated Temporal Convolution (MS-TCN, dilations $d \in \{1, 2, 4\}$):** Expands temporal receptive field beyond 3 frames without recurrent sequential bottleneck.
- **Placing Activation Between `conv_pw` and `conv_dw`:** Notice `U = self.conv_pw(x_t)` has **no non-linearity** before `U + conv_pw2(conv_dw(U))` (`model.py:728-736`), meaning two consecutive linear transformations occur along the residual branch before the single `GroupNorm + ReLU`!

### 4.7 Potential Examiner Questions
- *Look at `model.py:728-736`: `x_t = self.conv_pw(x_t)` is immediately followed by `conv_dw` and `conv_pw2` with no ReLU or normalization in between. Doesn't composition of linear convolutions collapse their expressive capacity to a single linear kernel=3 convolution?* (Brilliant catch—be ready to acknowledge that `U + W_pw2(W_dw * U)` over linear `U = W_pw1 X` is algebraically equivalent to a rank-128 factorized linear `k=3` filter bank prior to `GroupNorm + ReLU`, acting primarily as parameter factorization!)

---

## Component 5: Sigmoid Frame Gating & Bottleneck Input Projection

### 5.1 Purpose
Fuse the `128-D` Conv1D features and `16-D` Spatial GNN features into a `144-D` joint per-frame manifold, suppress uninformative boundary/idle/preparation frames via a learned per-frame scalar gate $\omega_t \in (0,1)$, and compress each frame to a `64-D` bottleneck before the 3-layer BiGRU.

### 5.2 Mathematical Formulation
1. **Parallel Branch Concatenation (`144-D`):**
   $$\mathbf{m}_t = \left[\mathbf{c}_t \;\|\; \mathbf{g}_t\right] \in \mathbb{R}^{144}, \quad t = 0,\dots,19$$
2. **Learnable Sigmoid Frame Gating (`frame_weight_scorer`):**
   $$\omega_t = \sigma\!\left(\mathbf{w}_{g2}^{\top} \operatorname{ReLU}\!\left(W_{g1}\mathbf{m}_t + \mathbf{b}_{g1}\right) + b_{g2}\right) \in (0, 1)$$
   $$\tilde{\mathbf{m}}_t = \omega_t \cdot \mathbf{m}_t \in \mathbb{R}^{144}$$
   where $W_{g1} \in \mathbb{R}^{32 \times 144}$, $\mathbf{b}_{g1} \in \mathbb{R}^{32}$, $\mathbf{w}_{g2} \in \mathbb{R}^{32}$, $b_{g2} \in \mathbb{R}$, and $\sigma(u) = (1 + e^{-u})^{-1}$.
3. **Normalized Bottleneck Projection (`input_proj`, $144 \to 64$):**
   $$\mathbf{p}_t = \operatorname{Dropout}_{0.1}\!\left(\operatorname{ReLU}\!\left(\operatorname{LayerNorm}_{64}\!\left(W_{\text{in}}\tilde{\mathbf{m}}_t + \mathbf{b}_{\text{in}}\right)\right)\right) \in \mathbb{R}^{64}$$

### 5.3 Input and Output Dimensions
- **Inputs:** $C \in \mathbb{R}^{B \times 20 \times 128}$ and $G \in \mathbb{R}^{B \times 20 \times 16}$.
- **Concatenated Manifold:** $M \in \mathbb{R}^{B \times 20 \times 144}$.
- **Frame Weights:** $\Omega \in \mathbb{R}^{B \times 20 \times 1}$ (returned in `outputs["frame_weights"]` as `(B, 20)`).
- **Output to BiGRU:** $P \in \mathbb{R}^{B \times 20 \times 64}$.
- **Exact Parameter Count:** `frame_weight_scorer` (`144*32+32 + 32*1+1 = 4,673`) + `input_proj` (`144*64+64 + 128 = 9,408`) = **`14,081` parameters**.

### 5.4 Why Selected
- Unlike post-GRU softmax attention ($\sum_t \alpha_t = 1$), pre-GRU sigmoid gating ($\omega_t \in (0,1)$ independently per frame) prevents noisy transition/occlusion frames from polluting the recurrent hidden state updates of the BiGRU itself, and allows *all* frames of a blank/idle clip to be damped simultaneously.
- Projecting `144 -> 64` before the 3-layer BiGRU keeps recurrent parameter count under `200K` (had `input_size=144, hidden_size=144` been used, the 3-layer BiGRU alone would require `1.00M` parameters!).

### 5.5 Actual Implementation Location
- Construction: `src/training/model.py:550-580`.
- Forward execution: `src/training/model.py:760-782`.

### 5.6 Important Design Alternatives
- **Squeeze-and-Excitation Channel-Temporal Gating ($\Omega \in (0,1)^{20 \times 144}$):** Gate individual feature channels differently (e.g., suppressing zeroed face-relative channels `126:252` when face tracking drops out while keeping hand-shape channels active).

### 5.7 Potential Examiner Questions
- *Why do you need both pre-GRU sigmoid frame gating (`frame_weight_scorer`) AND post-GRU softmax temporal attention (`HybridAttention`)? Aren't they redundant?* (Answer: Pre-GRU gating is **unnormalized** $\omega_t \in (0,1)$ and protects recurrent state integration from noisy frames before temporal propagation; post-GRU multi-head softmax attention is **normalized** $\sum_t \alpha_t^{(k)} = 1$ across 4 specialized heads to pool distinct temporal phases—onset, stroke apex, hold—into a fixed-size vector.)

---

## Component 6: Three-Layer Bidirectional GRU (BiGRU)

### 6.1 Purpose
Model long-range, non-linear sequential dependencies across the entire 20-frame trajectory in both forward ($0 \to 19$) and backward ($19 \to 0$) temporal directions, capturing sign preparation, stroke dynamics, and post-stroke hold phases.

### 6.2 Mathematical Formulation
For layer $\ell \in \{1, 2, 3\}$, let the layer input sequence be $\mathbf{x}_t^{(\ell)}$ with $\mathbf{x}_t^{(1)} = \mathbf{p}_t \in \mathbb{R}^{64}$ and, for $\ell \in \{2, 3\}$:
$$\mathbf{x}_t^{(\ell)} = \operatorname{Dropout}_{0.30}\!\left(\left[\overrightarrow{\mathbf{h}}_t^{(\ell-1)} \;\|\; \overleftarrow{\mathbf{h}}_t^{(\ell-1)}\right]\right) \in \mathbb{R}^{128}$$
In each direction $d \in \{\rightarrow, \leftarrow\}$ (with previous temporal hidden state $\mathbf{h}_{\text{prev}} \in \mathbb{R}^{64}$, initialized to $\mathbf{0}_{64}$), PyTorch `nn.GRU` computes:
$$\mathbf{r}_t = \sigma\!\left(W_{ir}\mathbf{x}_t^{(\ell)} + \mathbf{b}_{ir} + W_{hr}\mathbf{h}_{\text{prev}} + \mathbf{b}_{hr}\right) \quad \text{(reset gate)}$$
$$\mathbf{z}_t = \sigma\!\left(W_{iz}\mathbf{x}_t^{(\ell)} + \mathbf{b}_{iz} + W_{hz}\mathbf{h}_{\text{prev}} + \mathbf{b}_{hz}\right) \quad \text{(update gate)}$$
$$\mathbf{n}_t = \tanh\!\left(W_{in}\mathbf{x}_t^{(\ell)} + \mathbf{b}_{in} + \mathbf{r}_t \odot \left(W_{hn}\mathbf{h}_{\text{prev}} + \mathbf{b}_{hn}\right)\right) \quad \text{(candidate state)}$$
$$\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{n}_t + \mathbf{z}_t \odot \mathbf{h}_{\text{prev}} \in \mathbb{R}^{64}$$
After layer $\ell = 3$, forward and backward hidden states are concatenated and normalized:
$$\mathbf{h}_t^{\text{out}} = \operatorname{LayerNorm}_{128}\!\left(\left[\overrightarrow{\mathbf{h}}_t^{(3)} \;\|\; \overleftarrow{\mathbf{h}}_t^{(3)}\right]\right) \in \mathbb{R}^{128}$$

### 6.3 Input and Output Dimensions
- **Input:** $P \in \mathbb{R}^{B \times 20 \times 64}$.
- **Layer Hidden States:** Layer 1: $64 \to 2 \times 64 = 128$; Layer 2: $128 \to 128$; Layer 3: $128 \to 128$.
- **Normalized Output:** $H \in \mathbb{R}^{B \times 20 \times 128}$.
- **Exact Parameter Count:**
  - Layer 1: $2 \times 3 \times (64 \cdot 64 + 64 \cdot 64 + 64 + 64) = 49,920$
  - Layer 2: $2 \times 3 \times (128 \cdot 64 + 64 \cdot 64 + 64 + 64) = 74,496$
  - Layer 3: $2 \times 3 \times (128 \cdot 64 + 64 \cdot 64 + 64 + 64) = 74,496$
  - Post-GRU `LayerNorm(128)`: $256$
  - **Total:** **`199,168` parameters** (`54.64%` of total model parameters).

### 6.4 Why Selected
- GRUs use **25% fewer parameters and operations** than LSTMs (`3` gates vs `4` gates, single state vector vs hidden + cell state) while matching or outperforming LSTMs on short sequences ($T = 20$).
- Compared to Transformer self-attention encoders, a recurrent inductive bias naturally models ordered continuous trajectories on $T=20$ clips without positional-encoding overfitting and exports cleanly to quantized CPU matrix-vector kernels.

### 6.5 Actual Implementation Location
- Construction: `src/training/model.py:586-595` (`GRU_DROPOUT = 0.30` from `config.py:591`, even though inline comment on `model.py:583` stale-references `"0.35 -> 0.25"`!).
- Forward execution: `src/training/model.py:785-787`.

### 6.6 Important Design Alternatives
- **1-D Conformer or Lightweight Transformer Encoder (2–3 layers, $d=128$):** Fully parallelizable across time steps (eliminating sequential recurrent steps across $T=20$, which limit ONNX INT8 speedup on short sequences).
- **Unidirectional Causal GRU:** Required if frame-by-frame hidden state caching across sliding windows is desired (a bidirectional GRU must re-run all 20 frames on every new arriving frame!).

### 6.7 Potential Examiner Questions
- *In live streaming (`api/app.py`), a new frame arrives every 33 ms and slides a 20-frame deque by 1 frame. Because your GRU is **bidirectional**, can you reuse the hidden states from frame $t-1$, or do you recompute all 20 frames from scratch on every slide?* (Answer: You must recompute all 20 frames because backward states $\overleftarrow{\mathbf{h}}_t$ depend on the newest frame $t=19$; however, at $T=20$ and $d=64$, full 20-frame recomputation takes only `1.87–2.47 ms` on CPU.)

---

## Component 7: Multi-Head `HybridAttention`, Temporal-Mean Skip & Dead Modules Disclosure

### 7.1 Purpose
Aggregate the variable-importance sequence of 20 BiGRU states $H \in \mathbb{R}^{B \times 20 \times 128}$ into a single `128-D` clip embedding $\mathbf{c} \in \mathbb{R}^{128}$ using **4 parallel additive attention heads** with per-head learnable softmax temperatures—splitting heads evenly between unconstrained temporal heads (`0, 1`) and face-proximity-biased heads (`2, 3`)—anchored by a global temporal-mean residual skip connection.

### 7.2 Mathematical Formulation
1. **Multi-Head Projection & Subspace Split:**
   $$\tilde{H} = H W_{\text{head}}^{\top} + \mathbf{1}_{20}\mathbf{b}_{\text{head}}^{\top} \in \mathbb{R}^{20 \times 128}$$
   Split $\tilde{H}$ along channel dimension into $K = 4$ heads $\tilde{H}^{(0)}, \tilde{H}^{(1)}, \tilde{H}^{(2)}, \tilde{H}^{(3)}$, each $\tilde{H}^{(k)} \in \mathbb{R}^{20 \times 32}$ ($d_h = 128 / 4 = 32$).

2. **Per-Head Additive Scoring (Bahdanau-style MLP, $32 \to 16 \to 1$):**
   For each head $k \in \{0, 1, 2, 3\}$ and frame $t \in \{0,\dots,19\}$:
   $$e_{t}^{(k)} = \left(\mathbf{v}_k\right)^{\top} \tanh\!\left(W_k \tilde{\mathbf{h}}_t^{(k)} + \mathbf{b}_k\right) \in \mathbb{R}$$
   where $W_k \in \mathbb{R}^{16 \times 32}$, $\mathbf{b}_k \in \mathbb{R}^{16}$, and $\mathbf{v}_k \in \mathbb{R}^{16}$ (`bias=False`).

3. **Selective Proximity Bias Injection & Temperature-Scaled Softmax:**
   $$s_t^{(k)} = \begin{cases} e_t^{(k)}, & k \in \{0, 1\} \text{ (standard temporal heads)} \\ e_t^{(k)} + b_{\text{prox}}(d_t; \sigma), & k \in \{2, 3\} \text{ (proximity-biased heads)} \end{cases}$$
   With clamped per-head learnable temperature $\hat{\tau}_k = \operatorname{clamp}(\tau_k, 0.1, 10.0)$:
   $$\alpha_t^{(k)} = \frac{\exp\!\left(s_t^{(k)} / \hat{\tau}_k\right)}{\sum_{j=0}^{19} \exp\!\left(s_j^{(k)} / \hat{\tau}_k\right)}, \qquad \mathbf{c}^{(k)} = \sum_{t=0}^{19} \alpha_t^{(k)} \tilde{\mathbf{h}}_t^{(k)} \in \mathbb{R}^{32}$$
   > **Verified Learned Temperatures in `models/model.pth`:** Standard heads sharpened to $\tau_0 = 0.4453, \tau_1 = 0.5194$ ($<1$, peaky keyframe selection), whereas proximity heads flattened to $\tau_2 = 2.3255, \tau_3 = 2.7144$ ($>2$, smooth multi-frame pooling).

4. **Head Concatenation & Phase 9 Temporal-Mean Residual Skip (`model.py:808`):**
   $$\mathbf{c}_{\text{attn}} = \left[\mathbf{c}^{(0)} \;\|\; \mathbf{c}^{(1)} \;\|\; \mathbf{c}^{(2)} \;\|\; \mathbf{c}^{(3)}\right] \in \mathbb{R}^{128}$$
   $$\mathbf{c} = \mathbf{c}_{\text{attn}} + \frac{1}{20}\sum_{t=0}^{19} \mathbf{h}_t^{\text{out}} \in \mathbb{R}^{128}$$

5. **Mandatory Disclosure of TWO Dead / No-Op Lines Immediately Following (`model.py:811-828`):**
   - **Dead Module 1 (`SpatialAttention`, `model.py:361-405, 812`):** Instantiates `Linear(128, 64) -> ReLU -> Linear(64, 3, bias=False)` + `temperature` (`8,449` parameters), computes `spatial_weights = softmax(scores / temp)`, and then executes:
     ```python
     # For now, spatial weighting is conceptual (applied to attention heads)
     return context, spatial_weights
     ```
     `context` is returned **completely unmodified**. Because `spatial_weights` never enters the loss, $\nabla_{\theta_{\text{spatial}}} \mathcal{L} \equiv \mathbf{0}$ (verified in `models/model.pth`: `spatial_attention.temperature == 1.000000`).
   - **Dead Branch 2 (`use_residual_gru_skip`, `model.py:818-828`):** Enabled in config (`True`), averages `input_proj_output` (`(B, 64)`), then checks `if input_proj_pooled.shape[-1] == context.shape[-1]:` (`64 == 128`), which is **always `False`**.

### 7.3 Input and Output Dimensions
- **Inputs:** $H \in \mathbb{R}^{B \times 20 \times 128}$, $d \in \mathbb{R}^{B \times 20}$.
- **Attention Weights:** List of $4$ tensors, each $(B, 20)$ (averaged to `(B, 20)` in `outputs["attention"]`).
- **Output Context Vector:** $\mathbf{c} \in \mathbb{R}^{B \times 128}$ (stored in `outputs["features"]`).
- **Exact Parameter Count:** `HybridAttention` = `head_proj` (`16,512`) + `4 × score_nets` (`4 × 544 = 2,176`) + `4 temperatures` (`4`) + `sigma` (`1`) = **`18,693` active parameters** (+ `8,449` dead `SpatialAttention` parameters).

### 7.4 Why Selected
- Additive MLP attention over recurrent states avoids the $O(T^2 d)$ pairwise query-key matrix of Transformer self-attention when the goal is sequence-to-vector pooling ($T \to 1$) rather than sequence-to-sequence alignment ($T \to T$).
- The temporal-mean residual skip $\mathbf{c}_{\text{attn}} + \bar{\mathbf{h}}$ prevents attention collapse early in training and guarantees gradient flow equally to all 20 frames.

### 7.5 Actual Implementation Location
- `HybridAttention`: `src/training/model.py:196-300`.
- Dead `SpatialAttention`: `src/training/model.py:361-405`.
- Pooling, mean skip & dead GRU-skip check: `src/training/model.py:792-828`.

### 7.6 Important Design Alternatives
- **Multi-Query Cross-Attention Pooling (PMA / Set Transformer):** Learnable class-agnostic query vectors attending to keys/values from $H$ with an output projection $W_O \in \mathbb{R}^{128 \times 128}$ after head concatenation.
- **Removing Dead `SpatialAttention` (or Actually Multiplying Sub-Groups):** Deleting `self.spatial_attention` trims `8,449` unused parameters (`2.32%` model size) with zero output change.

### 7.7 Potential Examiner Questions
- *Why do you call it "Multi-Head Attention" when there are no Query/Key/Value projections—isn't it 4 parallel Bahdanau additive pooling heads over 32-D slices of a single linear projection?* (Answer: Yes—be precise and state directly that it is **4-head additive temporal pooling** over 32-D projected subspaces, not Vaswani scaled dot-product $QK^{\top}/\sqrt{d_k}$ self-attention.)
- *Did `SpatialAttention` (`model.py:361`) contribute to your accuracy?* (Answer honestly: No—in `model.py:405` it returns `context` unchanged as a diagnostic placeholder, so its `8,449` parameters receive zero gradient.)

---

## Component 8: Gaussian Proximity Log-Bias

### 8.1 Purpose
Inject an inductive linguistic prior into half of the temporal attention heads (`heads 2 and 3`) favoring frames where at least one hand approaches the facial signing space ($d_t$ small) while attenuating frames where hands drop to rest/lap position ($d_t$ large).

### 8.2 Mathematical Formulation
Let $d_t = x_{t, 252} \ge 0$ be the frame-$t$ face-proximity distance and $\sigma \in \mathbb{R}$ be the shared learnable scalar bandwidth parameter (`sigma_init = 0.15` in `config.py:338`). Define safe bandwidth $\hat{\sigma} = \max(\sigma, 10^{-4})$ (clamped at `min=1e-4` in `_gaussian_log_bias`). The additive log-space Gaussian bias is:
$$b_{\text{prox}}(d_t; \sigma) = -\frac{d_t^2}{2\hat{\sigma}^2} \le 0$$
Adding $b_{\text{prox}}(d_t; \sigma)$ to raw logit $e_t^{(k)}$ prior to temperature scaling $\hat{\tau}_k$ is algebraically equivalent to multiplying the unnormalized Boltzmann weight by a Gaussian spatial kernel:
$$\alpha_t^{(k)} \propto \exp\!\left(\frac{e_t^{(k)} + b_{\text{prox}}(d_t; \sigma)}{\hat{\tau}_k}\right) = \exp\!\left(\frac{e_t^{(k)}}{\hat{\tau}_k}\right) \cdot \exp\!\left(-\frac{d_t^2}{2 \hat{\tau}_k \hat{\sigma}^2}\right), \quad k \in \{2, 3\}$$
Notice the **effective spatial variance** after temperature division is $\sigma_{\text{eff}}^2 = \hat{\tau}_k \hat{\sigma}^2$!

### 8.3 Input and Output Dimensions
- **Inputs:** Proximity tensor $d \in \mathbb{R}^{B \times 20}$ (`x[:, :, 252]`), scalar parameter $\sigma \in \mathbb{R}$.
- **Output:** Log-bias tensor $B_{\text{prox}} \in \mathbb{R}^{B \times 20}$ (`<= 0`), added broadcast-wise to `scores` `(B, 20)` in heads $k \in \{2, 3\}$.
- **Exact Parameter Count:** **`1` learnable scalar** (`attention.sigma`).

### 8.4 Why Selected & What Actually Happened During Training (Critical Insight!)
- **Design rationale:** Additive log-bias avoids numerical underflow compared to multiplying post-softmax weights and leaves heads `0, 1` unconstrained for waist/chest-level signs.
- **Empirical audit discovery (`audit_icmai/proximity_knockout_results.json`):**
  1. `config.py:338` initialized $\sigma_{\text{init}} = 0.15$ assuming $d_t \in [0, 1]$. However, because $d_t = \|\mathbf{r}_{h,t}\|_2$ is the Euclidean norm of **63** inter-ocular-scaled coordinates, true $d_t$ has mean $8.96$ (RMS $11.98$, max $58.51$). At $\sigma = 0.15$ and $d_t = 9$, $-d_t^2 / (2\sigma^2) = -1800$, causing hard one-hot argmax saturation at initialization!
  2. During 50 epochs of gradient descent, the optimizer pushed $\sigma$ up **$61\times$** from $0.15 \to \mathbf{9.1635}$, and pushed $\tau_2, \tau_3$ up to **$2.3255, 2.7144$**, yielding an effective standard deviation $\sigma_{\text{eff}} = \sigma \sqrt{\tau_k} \approx \mathbf{14.0\text{–}15.1}$!
  3. At $\sigma_{\text{eff}} \approx 14.5$, a typical frame ($d_t = 9$) receives only $-9^2 / (2 \times 14.5^2) \approx -0.19$ log-units of penalty. Setting $\sigma \to 10^6$ at test time (**proximity knockout**) changes 300-sign held-out accuracy by only **$-0.0037\text{ pp}$** (`97.3595% -> 97.3558%`, flipping just `17 / 28,139` clips). Thus, the network largely **relaxed out** the mismatched initial prior during training and relies on learned feature representations instead.

### 8.5 Actual Implementation Location
- Helper function: `src/training/model.py:75-79` (`_gaussian_log_bias`).
- Extraction slice: `src/training/model.py:655-665` (`_frame_proximity_from_features`, slicing `x[:, :, 252]`).
- Injection in `HybridAttention`: `src/training/model.py:247-251, 284-286`.

### 8.6 Important Design Alternatives
- **Normalize $d_t$ by $\sqrt{21}$ (Mean Joint Distance to Nose):** Keeps $d_t \in [0, 3]$ in true head-widths so $\sigma \sim O(1)$ is well-scaled from Epoch 1.
- **Sign-Conditioned or Per-Head Learnable Center $\mu_k$:** $-\frac{(d_t - \mu_k)^2}{2\sigma_k^2}$ allows one head to specialize in face-level signs ($\mu_2 \approx 1$), another in chest-level signs ($\mu_3 \approx 3$), rather than forcing monotonic decay from the nose ($\mu = 0$).

### 8.7 Potential Examiner Questions
- *Why did $\sigma$ grow from $0.15$ to $9.1635$, and what happened when you knocked out the proximity bias at test time?* (You have the exact mathematical and empirical explanation above—delivering this proactively turns a potential critique into a demonstration of deep scientific rigor!)

---

## Component 9: Classification MLP Head & Optional DANN Head

### 9.1 Purpose
Map the `128-D` pooled temporal context vector $\mathbf{c}$ into class logits $\mathbf{z} \in \mathbb{R}^{301}$ over 300 lexical ISL signs plus class `300` (`__reject__`), and optionally (when `num_domains > 0`) adversarially classify recording domain via a Gradient Reversal Layer (GRL).

### 9.2 Mathematical Formulation
1. **Sign Classification Head (`self.dropout` + `self.fc`):**
   $$\mathbf{z} = W_{\text{fc2}}\,\operatorname{Dropout}_{0.25}\!\left(\operatorname{ReLU}\!\left(W_{\text{fc1}}\,\operatorname{Dropout}_{0.25}(\mathbf{c}) + \mathbf{b}_{\text{fc1}}\right)\right) + \mathbf{b}_{\text{fc2}} \in \mathbb{R}^{301}$$
   $$p(y = c \mid X) = \operatorname{softmax}(\mathbf{z})_c = \frac{e^{z_c}}{\sum_{j=0}^{300} e^{z_j}}$$
   where $W_{\text{fc1}} \in \mathbb{R}^{96 \times 128}, \mathbf{b}_{\text{fc1}} \in \mathbb{R}^{96}, W_{\text{fc2}} \in \mathbb{R}^{301 \times 96}, \mathbf{b}_{\text{fc2}} \in \mathbb{R}^{301}$.

2. **Optional Domain-Adversarial Head (`self.domain_classifier`, only when `num_domains > 0`):**
   Let $\mathcal{R}_{\lambda}(\mathbf{c})$ be the Gradient Reversal operator ($\mathcal{R}_{\lambda}(\mathbf{c}) = \mathbf{c}$ in forward pass; $\frac{\partial \mathcal{R}_{\lambda}(\mathbf{c})}{\partial \mathbf{c}} = -\lambda I$ in backward pass):
   $$\mathbf{z}_{\text{dom}} = W_{d2}\,\operatorname{Dropout}_{0.25}\!\left(\operatorname{ReLU}\!\left(W_{d1}\,\mathcal{R}_{\lambda}(\mathbf{c}) + \mathbf{b}_{d1}\right)\right) + \mathbf{b}_{d2} \in \mathbb{R}^{N_{\text{dom}}}$$
   *(Absent in `models/model.pth`, where `num_domains = 0`.)*

### 9.3 Input and Output Dimensions
- **Input:** $\mathbf{c} \in \mathbb{R}^{B \times 128}$.
- **Sign Logits Output:** $\mathbf{z} \in \mathbb{R}^{B \times 301}$ (`outputs["logits"]`).
- **Optional Domain Logits Output:** $\mathbf{z}_{\text{dom}} \in \mathbb{R}^{B \times 4}$ (`outputs["domain_logits"]` when `num_domains = 4`).
- **Exact Parameter Count:**
  - `self.fc`: `Linear(128, 96)` (`12,384`) + `Linear(96, 301)` (`29,197`) = **`41,581` parameters**.
  - Optional `self.domain_classifier` ($N_{\text{dom}} = 4$): `Linear(128, 64)` (`8,256`) + `Linear(64, 4)` (`260`) = **`8,516` parameters**.

### 9.4 Why Selected
- Adding a `96-D` non-linear bottleneck between the `128-D` recurrent representation and the `301` output classes saves parameters vs a wider `256-D` MLP (`41.6K` vs `110K`) and creates a separable representation space before linear classification.

### 9.5 Actual Implementation Location
- `GradientReversalLayer`: `src/training/model.py:82-104`.
- `fc` & `domain_classifier` construction: `src/training/model.py:626, 636-652`.
- Forward execution: `src/training/model.py:830-845`.

### 9.6 Important Design Alternatives
- **Cosine / ArcFace Normalized Classifier ($s \cdot \cos\theta_c$):** Eliminates norm bias across imbalanced classes (helpful for the `__reject__` class and visually close minimal pairs like *his/him*).
- **Separate Binary Out-of-Vocabulary / Energy Head:** Decouples open-set non-sign detection from closed-set 300-way classification (avoiding the forced competition between diverse background motions and tight lexical clusters).

### 9.7 Potential Examiner Questions
- *Why model non-sign movements as a single 301st softmax class (`__reject__`) when "non-sign" is not a unimodal cluster in feature space, rather than thresholding maximum softmax probability or Helmholtz free energy?* (Great insight—and your audit experiments directly prove that a softmax threshold $t = 0.7$ boosts reject recall from $1.62\% \to 71.21\%$ on `model.pth` without retraining!)

---

## Component 10: Streaming Temporal Smoothing, Majority Momentum, Hysteresis & Sentence Building

### 10.1 Purpose
Convert noisy, per-window stride-1 softmax vectors $\mathbf{p}^{(w)} \in \Delta^{300}$ produced every frame during continuous signing into stable discrete word tokens while suppressing **movement epenthesis** (false sign predictions emitted while the hands transition from Sign $A$ to Sign $B$).

### 10.2 Mathematical Formulation (4-Stage Cascade in `api/app.py` / `webcam.py`)
At sliding window index $w$:

1. **Stage 1 — Exponential Moving Average (`ConfidenceSmoother`, $\alpha = 0.5$ in `api/session.py:55`, $\alpha = 0.6$ in `webcam.py:652`):**
   $$\tilde{\mathbf{p}}^{(w)} = \begin{cases} \mathbf{p}^{(0)}, & w = 0 \\ \alpha\,\mathbf{p}^{(w)} + (1 - \alpha)\,\tilde{\mathbf{p}}^{(w-1)}, & w \ge 1 \end{cases}$$

2. **Stage 2 — Confidence Rejection + Majority-Vote Momentum (`PredictionMomentum`):**
   Let $\hat{y}^{(w)} = \arg\max_c \tilde{p}_c^{(w)}$ and $\hat{c}^{(w)} = \max_c \tilde{p}_c^{(w)}$.
   - **Pre-gate (`api/app.py` / Variant B):** If $\hat{y}^{(w)} = \text{\_\_reject\_\_}$ or $\hat{c}^{(w)} < t_{\text{rej}}$, treat frame as rejected (`None`).
   - **Active `PredictionMomentum` (`config.py:789-796`: $W = 3$, $M = 2$, $c_{\min} = 0.60$, `allow_repeat = False`):**
     Push $(\hat{y}^{(w)}, \hat{c}^{(w)})$ into a rolling FIFO buffer $\mathcal{B}_w$ of length $W = 3$. Consider valid non-reject entries $\mathcal{V}_w = \{(y, c) \in \mathcal{B}_w : y \neq \text{None},\; c \ge 0.60\}$. If dominant label $y^* = \arg\max_y \operatorname{count}_{\mathcal{V}_w}(y)$ satisfies $\operatorname{count}_{\mathcal{V}_w}(y^*) \ge M = 2$, commit state $s_{\text{mom}}^{(w)} \leftarrow y^*$ and return average confidence of $y^*$ in $\mathcal{V}_w$; otherwise hold previous committed label ($0.85 \times c_{\text{prev}}$) or return `None` after clear.
   > **Discrepancy Flag:** Abstract Claim 12 and `temporal_postprocessor.py:293` class defaults state **3-of-5** (`window_size=5, commit_threshold=3`), but active runtime `config.py:789-796` overrides this to **2-of-3** (`window_size=3, commit_threshold=2`)!

3. **Stage 3 — Confidence Hysteresis (`StablePredictor`, `patience = 1`, `delta = 0.10` from `config.py:758-761`):**
   Once label $y_{\text{cur}}$ is latched at peak confidence $c_{\text{cur}}$, switching to a new label $y_{\text{new}} \neq y_{\text{cur}}$ requires $y_{\text{new}}$ to persist for `patience = 1` frame **AND** exceed the hysteresis threshold:
   $$c_{\text{new}} > \min\!\left(\max\!\left(c_{\text{cur}} + \delta,\; c_{\text{cur}} \cdot (1 + \delta)\right),\; 0.98\right)$$
   When $y_{\text{new}} = y_{\text{cur}}$, `c_cur` updates via $c_{\text{cur}} \leftarrow \max(c_{\text{cur}}, c_{\text{new}})$.
   > **Critical Defect Discovered in Epenthesis Audit (`temporal_postprocessor.py:254-278`):** Because `c_cur` only ever takes `max(...)` and **never decays over time or across `__reject__` gaps**, Sign $A$ routinely hits $c_{\text{cur}} \ge 0.90$, locking the required switch threshold at the ceiling **$0.98$**! If Sign $B$ peaks at $0.96$, `StablePredictor` permanently blocks Sign $B$ (collapsing synthetic 2-sign exact accuracy from **`42.10% -> 0.70%`**!).

4. **Stage 4 — Lexical Token Commitment (`SentenceBuilder`, `stability_frames = 8`, `confidence_threshold = 0.60`, `pause_threshold = 2.0 s`):**
   Tracks consecutive identical non-reject labels $(y, c \ge 0.60)$; emits word $y$ onto the sentence list once consecutive count reaches $8$ frames (suppressing duplicate consecutive emissions of $y$ until a different sign or pause $>2.0\text{ s}$ occurs). Also checks `data/similar_signs.json` to flag confusion pairs with margin $< 0.15$.

### 10.3 Input and Output Dimensions
- **Input per Step:** Single-window probability vector $\mathbf{p}^{(w)} \in [0, 1]^{301}$ (or top-$k$ `(label, confidence)` tuple).
- **Output per Step:** Stabilized `(word: Optional[str], confidence: float)` + accumulated token sequence `words: List[str]`.
- **Trainable Parameters:** **`0`** (rule-based stateful finite-state / EMA filters).

### 10.4 Why Selected
- Sliding-window isolated classifiers evaluated at 30 FPS produce chattering boundary predictions during hand transitions; lightweight stateful filtering requires $O(1)$ CPU microseconds without retraining a CTC / Seq2Seq continuous sign translation model.

### 10.5 Actual Implementation Location
- `ConfidenceSmoother`, `StablePredictor`, `PredictionMomentum`: `src/inference/temporal_postprocessor.py:20-388`.
- `SentenceBuilder`: `src/inference/sentence_builder.py:34-345`.
- Active filter thresholds: `src/core/config.py:754-800`; FastAPI wiring: `api/session.py:53-91`, `api/app.py:575-780`; Desktop wiring: `src/core/webcam.py:650-675`, `src/core/inference_engine.py:70-210`.

### 10.6 Important Design Alternatives
- **Fixing `StablePredictor` via Exponential Confidence Decay ($c_{\text{cur}} \leftarrow \gamma c_{\text{cur}}$ per frame, $\gamma \approx 0.95$) + Reset on `__reject__`:** Prevents the `0.98` latch bug while retaining chatter suppression.
- **Connectionist Temporal Classification (CTC) / Frame-Level BIO Boundary Segmentation:** End-to-end continuous sign segmentation trained directly on unsegmented multi-sign sentence videos.

### 10.7 Potential Examiner Questions
- *How much latency do your temporal filters add in frames and milliseconds, and which filter actually reduces epenthesis?* (Exact measured answer from `audit_icmai/epenthesis_filters_results.json`: Confidence rejection $t=0.5$ + `PredictionMomentum` (2-of-3) cuts transition false-sign rate from **$92.9\% \to 12.8\%$** and raises exact `[A, B]` sequence accuracy from **$0.40\% \to 42.10\%$** (`51.00%` at $t=0.7$) while adding only **`+2.0` median frames** (`~67 ms` at 30 FPS). Conversely, `StablePredictor` adds `+7.0` frames and causes latch deletions.)

---

## Master Parameter Accounting Table (`models/model.pth`)

| Module Name in `SignLanguageGRU` | Sub-Layers & Shapes | Active Params | Dead Params | % of Total (`364,540`) |
| :--- | :--- | ---: | ---: | ---: |
| `conv_pw` + `conv_dw` + `conv_pw2` + `conv_norm` | `Conv1d(506,128,1)` + `Conv1d(128,128,3,g=128,no-bias)` + `Conv1d(128,128,1)` + `GN(8,128)` | `82,048` | `0` | `22.51%` |
| `spatial_gnn` (`LightweightSpatialGNN`) | `GCN(3->16)+LN` (`96`) + `GCN(16->8)+LN` (`152`) + `Linear(16,16)` (`272`) | `520` | `0` | `0.14%` |
| `frame_weight_scorer` | `Linear(144,32)` (`4,640`) + `Linear(32,1)` (`33`) | `4,673` | `0` | `1.28%` |
| `input_proj` | `Linear(144,64)` (`9,280`) + `LayerNorm(64)` (`128`) | `9,408` | `0` | `2.58%` |
| `gru` + `layer_norm` | 3-Layer BiGRU `64->128` (`49,920 + 74,496 + 74,496`) + `LayerNorm(128)` (`256`) | `199,168` | `0` | `54.64%` |
| `attention` (`HybridAttention`) | `head_proj(128,128)` (`16,512`) + `4×MLP(32->16->1)` (`2,176`) + `4×τ` (`4`) + `σ` (`1`) | `18,693` | `0` | `5.13%` |
| `spatial_attention` (**NO-OP**) | `Linear(128,64)` (`8,256`) + `Linear(64,3,no-bias)` (`192`) + `temperature` (`1`) | `0` | `8,449` | `2.32%` |
| `fc` (Classification Head) | `Linear(128,96)` (`12,384`) + `Linear(96,301)` (`29,197`) | `41,581` | `0` | `11.41%` |
| **Total (`models/model.pth`, `num_domains=0`)** | **35 State-Dict Tensors** | **`356,091`** | **`8,449`** | **`100.00%` (`364,540`)** |
| *(Optional)* `domain_classifier` (`num_domains=4`) | `Linear(128,64)` (`8,256`) + `Linear(64,4)` (`260`) *(not in `model.pth`)* | *(+`8,516`)* | `0` | *(Total `373,056`)* |
