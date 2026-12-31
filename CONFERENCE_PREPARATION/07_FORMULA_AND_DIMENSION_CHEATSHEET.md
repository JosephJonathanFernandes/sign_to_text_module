# 07 — Formula, Tensor Dimension & Benchmark Cheatsheet

Designed for **rapid 15-minute pre-talk revision** at ICMAI-MAC 2026. Every dimension, parameter count, formula, and number below is verified directly against `src/` and `models/model.pth`.

---

## 1. End-to-End Tensor Shape & Parameter Flow (`SignLanguageGRU`)

| Step | Module / Attribute | Operation | Input Shape | Output Shape | Active Params | Dead Params |
| :-: | :--- | :--- | :--- | :--- | ---: | ---: |
| **0** | Raw Clip Input `x` | `20` frames × `506-D` (`253` pos + `253` vel) | `(B, 20, 506)` | `(B, 20, 506)` | `0` | `0` |
| **1a** | `conv_pw` | `Transpose -> Conv1d(506, 128, k=1, bias=True)` | `(B, 506, 20)` | `(B, 128, 20)` | `64,896` | `0` |
| **1b** | `conv_dw` + `conv_pw2` | `u + Conv1d_1x1(DWConv1d_k3_g128_nobias(u))` | `(B, 128, 20)` | `(B, 128, 20)` | `384 + 16,512` | `0` |
| **1c** | `conv_norm` + Act | `GroupNorm(8, 128) -> ReLU -> Dropout(0.1) -> Transpose` | `(B, 128, 20)` | `(B, 20, 128)` | `256` | `0` |
| **2a** | `spatial_gnn` Slice | Slice `x[:, :, 0:126]` $\to 2$ hands × `21` joints × `3` | `(B, 20, 126)` | `(40B, 21, 3)` | `0` | `0` |
| **2b** | `gcn_layers[0]` | `Dropout_0.1(ReLU(LN_16((Â @ X) W₁ + b₁)))` | `(40B, 21, 3)` | `(40B, 21, 16)` | `64 + 32 = 96` | `0` |
| **2c** | `gcn_layers[1]` | `ReLU(LN_8((Â @ H₁) W₂ + b₂))` | `(40B, 21, 16)` | `(40B, 21, 8)` | `136 + 16 = 152` | `0` |
| **2d** | Pool + `final_proj` | Node `max(dim=1)` $\to [u_L \| u_R] \to \text{ReLU}(\text{Linear}(16,16))$ | `(20B, 16)` | `(B, 20, 16)` | `272` | `0` |
| **3** | Manifold Concat | `torch.cat([conv_out, gnn_out], dim=-1)` | `128 + 16` | `(B, 20, 144)` | `0` | `0` |
| **4** | `frame_weight_scorer` | `m ⊙ σ(Linear(32,1)(ReLU(Linear(144,32)(m))))` | `(B, 20, 144)` | `(B, 20, 144)` | `4,640 + 33 = 4,673` | `0` |
| **5** | `input_proj` | `Linear(144, 64) -> LN(64) -> ReLU -> Dropout(0.1)` | `(B, 20, 144)` | `(B, 20, 64)` | `9,280 + 128 = 9,408` | `0` |
| **6a** | `gru` (Layer 0) | BiGRU (`in=64, hid=64×2`, `dropout=0.30` to L1) | `(B, 20, 64)` | `(B, 20, 128)` | `49,920` | `0` |
| **6b** | `gru` (Layer 1) | BiGRU (`in=128, hid=64×2`, `dropout=0.30` to L2) | `(B, 20, 128)` | `(B, 20, 128)` | `74,496` | `0` |
| **6c** | `gru` (Layer 2) + `LN` | BiGRU (`in=128, hid=64×2`) $\to$ `LayerNorm(128)` | `(B, 20, 128)` | `(B, 20, 128)` | `74,496 + 256` | `0` |
| **7a** | `attention.head_proj` | `Linear(128, 128)` split into `4` heads × `32-D` | `(B, 20, 128)` | `(B, 4, 20, 32)` | `16,512` | `0` |
| **7b** | `attention` Heads `0..3` | `4 × [Linear(32,16)->Tanh->Linear(16,1,no-bias)]` + `4×τ` + `σ` | `(B, 4, 20, 32)` + `d` | `(B, 128)` | `2,176 + 4 + 1 = 2,181` | `0` |
| **7c** | Temporal-Mean Skip | `context = context + gru_out.mean(dim=1)` | `(B, 128)` | `(B, 128)` | `0` | `0` |
| **8** | `spatial_attention` | **DEAD NO-OP** (`returns context unchanged` at `model.py:405`) | `(B, 128)` | `(B, 128)` | `0` | `8,449` |
| **9** | `fc` (Classifier) | `Drop(0.25)->Linear(128,96)->ReLU->Drop(0.25)->Linear(96,301)` | `(B, 128)` | `(B, 301)` | `12,384 + 29,197 = 41,581` | `0` |
| **—** | **TOTAL (`model.pth`)** | **`num_domains = 0`, `6.80 MMACs` / clip** | `(B, 20, 506)` | `(B, 301)` | **`356,091`** | **`8,449`** (`= 364,540`) |
| *(Opt)* | `domain_classifier` | `GRL(λ) -> Linear(128,64) -> ReLU -> Drop(0.25) -> Linear(64,4)` | `(B, 128)` | `(B, 4)` | *(+`8,516`)* | *(Total `373,056`)* |

---

## 2. 506-D Per-Frame Feature Slice Map

| Indices | Width | Symbol | Formula & Normalization | Fallback When Missing |
| :--- | ---: | :---: | :--- | :--- |
| **`[0 : 63]`** | `63` | $\tilde{\mathbf{p}}_{L,t}$ | Left hand (`21×3`): $(P_{L,i} - P_{L,0}) / \max_j \|P_{L,j} - P_{L,0}\|_2$ | $\mathbf{0}_{63}$ (`0:3` wrist always `0`) |
| **`[63 : 126]`** | `63` | $\tilde{\mathbf{p}}_{R,t}$ | Right hand (`21×3`): $(P_{R,i} - P_{R,0}) / \max_j \|P_{R,j} - P_{R,0}\|_2$ | $\mathbf{0}_{63}$ (`63:66` wrist always `0`) |
| **`[126 : 189]`** | `63` | $\mathbf{r}_{L,t}$ | Left face-rel (`21×3`): $(P_{L,i} - F_1) / \max(\|F_{263} - F_{33}\|_2, 10^{-4})$ | $\mathbf{0}_{63}$ if face or L-hand absent |
| **`[189 : 252]`** | `63` | $\mathbf{r}_{R,t}$ | Right face-rel (`21×3`): $(P_{R,i} - F_1) / \max(\|F_{263} - F_{33}\|_2, 10^{-4})$ | $\mathbf{0}_{63}$ if face or R-hand absent |
| **`[252]`** | `1` | $d_t$ | Proximity scalar: $\min_{h \in \mathcal{D}_t} \|\mathbf{r}_{h,t}\|_2$ (`range 0..58.51, mean 8.96`) | `1.0` if face or both hands absent |
| **`[253 : 506]`** | `253` | $\mathbf{v}_t$ | Finite-difference velocity: $\mathbf{v}_0 = \mathbf{0}_{253}$, $\mathbf{v}_t = \mathbf{f}_t - \mathbf{f}_{t-1}$ ($t \ge 1$) | Spikes $\pm \mathbf{f}$ on 1-frame dropout |

*(FaceMesh indices: `1` = Nose Tip, `33` = Left Outer Eye Corner, `263` = Right Outer Eye Corner. **Zero shoulder/body pose points.**)*

---

## 3. Core Equations (Memorize for Chalkboard / Q&A)

1. **Symmetric Graph Convolution (`21` nodes, `24` edges + `21` self-loops):**
   $$\hat{A} = \tilde{D}^{-1/2}(A_{\text{hand}} + I_{21})\tilde{D}^{-1/2}, \qquad H^{(\ell)} = \operatorname{Dropout}\!\left(\operatorname{ReLU}\!\left(\operatorname{LayerNorm}\!\left(\hat{A} H^{(\ell-1)} W^{(\ell)} + \mathbf{b}^{(\ell)}\right)\right)\right)$$

2. **Sigmoid Pre-GRU Frame Gate (`144 -> 32 -> 1`):**
   $$\mathbf{m}_t = [\mathbf{c}_t \,\|\, \mathbf{g}_t] \in \mathbb{R}^{144}, \qquad \omega_t = \sigma\!\left(\mathbf{w}_{g2}^{\top}\operatorname{ReLU}(W_{g1}\mathbf{m}_t + \mathbf{b}_{g1}) + b_{g2}\right) \in (0,1), \qquad \tilde{\mathbf{m}}_t = \omega_t \mathbf{m}_t$$

3. **BiGRU Cell ($d_h = 64$ per direction, $3$ layers):**
   $$\mathbf{r}_t = \sigma(W_{ir}\mathbf{x}_t + \mathbf{b}_{ir} + W_{hr}\mathbf{h}_{t-1} + \mathbf{b}_{hr}), \qquad \mathbf{z}_t = \sigma(W_{iz}\mathbf{x}_t + \mathbf{b}_{iz} + W_{hz}\mathbf{h}_{t-1} + \mathbf{b}_{hz})$$
   $$\mathbf{n}_t = \tanh(W_{in}\mathbf{x}_t + \mathbf{b}_{in} + \mathbf{r}_t \odot (W_{hn}\mathbf{h}_{t-1} + \mathbf{b}_{hn})), \qquad \mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{n}_t + \mathbf{z}_t \odot \mathbf{h}_{t-1}$$

4. **4-Head `HybridAttention` + Gaussian Proximity Log-Bias + Mean Skip:**
   $$s_t^{(k)} = \mathbf{v}_k^{\top}\tanh\!\left(W_k \tilde{\mathbf{h}}_t^{(k)} + \mathbf{b}_k\right) - \mathbb{1}[k \in \{2,3\}]\frac{d_t^2}{2\max(\sigma, 10^{-4})^2}$$
   $$\alpha_t^{(k)} = \operatorname{softmax}_t\!\left(\frac{s_t^{(k)}}{\operatorname{clamp}(\tau_k, 0.1, 10.0)}\right), \qquad \mathbf{c} = \operatorname*{Concat}_{k=0}^3\!\left(\sum_{t=0}^{19} \alpha_t^{(k)}\tilde{\mathbf{h}}_t^{(k)}\right) + \frac{1}{20}\sum_{t=0}^{19} \mathbf{h}_t^{\text{out}}$$
   *Learned in `model.pth`:* $\sigma = \mathbf{9.1635}$ (`init = 0.15`), $\boldsymbol{\tau} = [\mathbf{0.4453, 0.5194}, \mathbf{2.3255, 2.7144}]$.

5. **Weighted Label-Smoothed Cross-Entropy ($\varepsilon = 0.05$, $C = 301$) + Mixup ($\alpha = 0.3, p = 0.5$):**
   $$\ell(\mathbf{z}, y) = -(1-\varepsilon)w_y \log p_y - \frac{\varepsilon}{C}\sum_{c=0}^{C-1} w_c \log p_c, \qquad \tilde{X} = \lambda X_a + (1-\lambda)X_b, \quad \lambda \sim \operatorname{Beta}(0.3, 0.3)$$

6. **DANN Gradient Reversal & Ganin Schedule *(inactive in `model.pth`)*:**
   $$\mathcal{R}_{\lambda_p}(\mathbf{c}) = \mathbf{c}, \qquad \frac{\partial \mathcal{R}_{\lambda_p}(\mathbf{c})}{\partial \mathbf{c}} = -\lambda_p I, \qquad \lambda_p = \frac{2}{1 + \exp(-10p)} - 1$$

7. **3-Gate Probability-Space OOD Filter (`check_ood` in `src/inference/ensemble.py:248-288`, `config.py:411-418`):**
   $$\max_c p_c < 0.40 \quad \lor \quad \left(p_{(1)} - p_{(2)}\right) < 0.05 \quad \lor \quad -\sum_{c=0}^{300} p_c \ln(p_c + 10^{-9}) > 0.70 \ln(301) = 3.9950$$

---

## 4. Safe Verified Numbers Quick-Lookup Card

| What You Are Asked About | Exact Verified Number to Quote |
| :--- | :--- |
| **Dataset Counts** | **`93,798`** active (`89,883` HDF5 signs = `299×300 + 183` `clean` + `3,915` NPY rejects across `23` folders); **`65,659` train / `28,139` held-out** (`26,965` signs + `1,174` rejects, `seed=42`). (`118,114` in consolidated Zenodo archive). |
| **Held-Out 300-Sign Accuracy** | **`97.36%`** (`26,253 / 26,965`), Macro F1 **`97.19%`**, Top-5 **`99.54%`**. |
| **Held-Out 301-Class Accuracy** | **`93.37%`** (`26,272 / 28,139`), Macro F1 **`95.06%`** *(legacy `94.13%` / `95.81%` F1 was unsplit `92,519` clips)*. |
| **Leakage-Controlled 300-Sign Acc** | **`95.35%`** ($\cos < 0.99$, `n=12,375`), **`94.39%`** ($\cos < 0.95$, `n=8,418`), **`93.30%`** ($\cos < 0.90$, `n=5,300` signs across `266` classes, `94.82%` present Macro F1). Root-stem disjoint: **`97.99%`** (`n=12,852`). |
| **Per-Domain Held-Out Sign Acc** | `webcam`: **`97.96%`** (`97.33%` of data) \| `MVI`: **`81.25%`** \| `unknown`: **`72.14%`** \| `cvae`: **`55.24%`**. |
| **Reject Recall (`model.pth` vs Fixed)** | Raw `argmax`: **`1.62%`** (`19/1,174`) $\to$ Threshold $t=0.5$: **`58.18%`** (`1.66%` false-rej) $\to$ $t=0.7$: **`71.21%`** (`3.63%` false-rej; `87–95%` on idle/random motion). 3-Ep real-neg fine-tune: **`82.88%`** (`74.44%` stem-disjoint; **`95.74%`** @ $t=0.7$). |
| **Proximity Knockout ($\sigma \to 10^6$)** | 300-sign: `97.3595% -> 97.3558%` (**`-0.0037 pp`**, `17 / 28,139` flips). |
| **Domain Probe & DANN** | 128-D linear probe: **`77.79%`** balanced acc (`25%` chance). 3-ep DANN: null (`-0.04 pp`); 8-ep weighted DANN: `-16.5` to `-19.6 pp` minority drop due to `80.5%` pure-webcam `batch=8` weight cancellation. |
| **Synthetic Stream Anti-Epenthesis** | Type (i) exact `[A,B]`: Raw `argmax` **`0.40%`** (`5.96` ins/stream) $\to$ $t=0.5$ + `2-of-3 Momentum`: **`42.10%`** (`0.62` ins, **`+2` frames = `67 ms`** latency; **`51.00%`** @ $t=0.7$; Type ii: **`71.00%`**). `StablePredictor` `0.98` latch bug drops to `0.70%`. |
| **Model Sizes & Quantization** | `.pth` w/ AdamW: `4.20 MiB` \| Clean Opset-17 FP32 ONNX: **`1.400 MiB`** (`93.37%` acc, `100%` parity) \| Clean Opset-17 INT8 ONNX: **`0.993 MiB`** (`93.00%` acc, **`29.1%` smaller** than FP32 ONNX, **`76.4%` smaller** than `.pth`). *(Shipped opset-18 ONNX had `-5.60 pp` bug `87.77%`).* |
| **CPU Latency (Intel Core i5-1235U)** | PyTorch: **`14.87 ms`** \| Clean ONNX FP32: **`1.87 ms` (1-thread)** / **`2.47 ms` (auto)** \| Clean ONNX INT8: **`2.97 ms` (auto)** \| MediaPipe: `65.82 ms` uncached $\to$ **`16.73 ms` (1-in-5 face cache)** $\implies$ **`~18.6 ms` (`53.8 FPS`) end-to-end**. |
| **CPU Training Time (i5-1235U)** | **`20.91 min / epoch`** (`19.40m` train + `1.51m` val, `batch=8`) $\implies$ **`17.42 hours`** for 50 epochs (`~23.0 h` w/ `30k` synth transitions). |
