# 03 — Training, Optimization & Mathematical Foundations

This document extracts the **exact hyperparameters, mathematical loss formulations, optimizer/scheduler dynamics, regularization mechanisms, domain-adversarial mechanics, ONNX/INT8 quantization mathematics, and implementation bugs** from the repository (`src/core/config.py`, `src/training/train.py`, `src/train_continuous.py`, `src/preprocessing/dataset.py`, and `src/inference/`).

---

## 1. Extracted Hyperparameters: Config vs. Actual Training Paths

A critical finding of this audit is that the codebase contains **three training codepaths** with subtle divergences—and forensic reconciliation (`saved val_acc = 83.10301682% = 29,888 / 35,965`) proves the production checkpoint `models/model.pth` was produced by **`src/train_continuous.py` Phase 1**.

| Parameter | `src/core/config.py` Source | `train.py:train()` (Single Split) | `train.py:train_kfold()` (5-Fold) | `src/train_continuous.py` (Produced `model.pth`) |
| :--- | :--- | :--- | :--- | :--- |
| **Sequence Length ($T$)** | `L150`: `20` | `20` | `20` | `20` |
| **Input Dim ($D$)** | `L149`: `506` | `506` | `506` | `506` |
| **Num Classes ($C$)** | `L143`: `301` (`300 + __reject__`) | `301` | `301` | `301` (`0..299` signs + `300` synth transitions) |
| **Batch Size ($B$)** | `L657`: `8` | `8` | `8` | `8` |
| **Max Epochs** | `L658`: `100` | `100` | `100` | **Phase 1: `50`**, Phase 2: `30` (`L142, 224`) |
| **Initial Learning Rate ($\eta_0$)** | `L659`: `5e-4` | `5e-4` | `5e-4` | Phase 1: `5e-4`, Phase 2: `1e-4` (`L162, 240`) |
| **Optimizer** | AdamW (`train.py:720`) | `AdamW` ($\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$) | `AdamW` | `AdamW` |
| **Weight Decay ($\mu$)** | `L660`: `1.5e-2` (`0.015`) | `0.015` | `0.015` | `0.015` |
| **LR Scheduler** | `L678`: `"cosine"` (**IGNORED** in single!) | **`ReduceLROnPlateau`** (`factor=0.5, patience=5`, `L727`) | **`CosineAnnealingWarmRestarts`** (`T_0=20, T_mult=2, eta_min=1e-5`, `L920`) | **`ReduceLROnPlateau`** (`factor=0.5, patience=5`, `L165`) |
| **Early-Stopping Patience** | `L662`: `15` | `15` epochs | `15` epochs | `15` epochs (saved @ Epoch `50`) |
| **Label Smoothing ($\varepsilon$)** | `L661`: `0.05` | `0.05` | `0.05` | `0.05` |
| **Focal Loss** | `L685`: `False` (`alpha=0.25, gamma=2.0`) | Inactive (`CrossEntropyLoss` used) | Inactive | Inactive |
| **Class Weighting** | `L670-674`: `True`, `power=1.0` | Inverse-freq + **`50.0x` `__reject__` boost** (`L403`) | Inverse-freq (default `50.0x` boost, `L902`) | Inverse-freq **WITHOUT `__reject__` boost** (`reject_idx` omitted at `L157`!) |
| **Mixup** | `L694-700`: `True`, $\alpha=0.3$, $p=0.5$ | Active (`Beta(0.3, 0.3)`, `prob=0.5`) | Active (`Beta(0.3, 0.3)`, `prob=0.5`) | Phase 1: Active; Phase 2: `use_mixup=False` (`L255`) |
| **CutMix** | `L696`: `False` | **Not implemented** (flag imported at `L50`, unused) | Not implemented | Not implemented |
| **Gradient Clipping** | `L664`: `1.0` | `clip_grad_norm_(..., 1.0)` | `1.0` | `1.0` |
| **Dropouts** | `L582, 591, 594` | Conv/Proj `0.10`, BiGRU `0.30`, FC `0.25`, GNN `0.10` | Same | Same |
| **DANN (`use_dann`)** | `L725`: `False` | Disabled (`num_domains=0` unless `use_dann=True`) | Disabled (`num_domains` omitted at `L911`) | Disabled (`num_domains=0` at `L130`) |
| **Val Split & Seed** | `L665-666`: `0.30`, `seed=42` | Stratified `70/30` (`seed=42`) | Stratified 5-fold (`seed=42`) | Stratified `70/30` on `89,883` HDF5 + unshuffled `21k/9k` synth transitions |

---

## 2. Loss Functions: Mathematical Derivations (Undergraduate Level Upwards)

### 2.1 Standard Cross-Entropy & Why Hard One-Hot Targets Overfit
For a classification problem over $C = 301$ classes, the network outputs an unnormalized logit vector $\mathbf{z} = (z_0, \dots, z_{C-1}) \in \mathbb{R}^C$. The **softmax** function maps logits into a valid categorical probability distribution $p_\theta(c \mid \mathbf{x}) \in (0, 1)$ summing to $1$:
$$p_c = \frac{e^{z_c}}{\sum_{j=0}^{C-1} e^{z_j}}$$
Under a hard one-hot target distribution $q^{\text{hard}}_c = \mathbb{1}[c = y]$ for ground-truth class $y$, the Kullback–Leibler divergence $D_{\text{KL}}(q^{\text{hard}} \,\|\, p)$ differs by a zero-entropy constant from the **Cross-Entropy**:
$$\mathcal{L}_{\text{CE}}^{\text{hard}}(\mathbf{z}, y) = -\sum_{c=0}^{C-1} q^{\text{hard}}_c \log p_c = -\log p_y = -z_y + \log \sum_{j=0}^{C-1} e^{z_j}$$
**Problem:** Driving $-\log p_y \to 0$ requires $z_y - z_j \to +\infty$ for all $j \neq y$. On landmark data with noisy MediaPipe detections and visually ambiguous sign pairs (*his/him*, *good/nice*), unbounded logit growth causes **overconfident miscalibration** ($p_{\max} \approx 0.999$ even on unfamiliar movements).

### 2.2 Weighted Label-Smoothed Cross-Entropy (Active Loss in `train.py:709-712`)
With **label smoothing** parameter $\varepsilon = 0.05$ (`LABEL_SMOOTHING`), the hard target is replaced by a convex combination of the one-hot vector and a uniform distribution $u_c = 1/C$ over all $C = 301$ classes:
$$q^{\text{smooth}}_c(y) = (1 - \varepsilon)\,\mathbb{1}[c = y] + \frac{\varepsilon}{C} = \begin{cases} 0.95 + \dfrac{0.05}{301} \approx 0.950166, & c = y \\[6pt] \dfrac{0.05}{301} \approx 0.000166, & c \neq y \end{cases}$$
Now the optimal logit gap $z_y^* - z_{j \neq y}^* = \ln\!\left(\frac{0.950166}{0.000166}\right) \approx \mathbf{8.65}$ is **finite**, preventing logit explosion and improving softmax confidence calibration for downstream threshold rejection!

In PyTorch `nn.CrossEntropyLoss(weight=w_cls, label_smoothing=0.05, reduction='none')` (`train.py:709`), given class weight vector $\mathbf{w}^{\text{cls}} \in \mathbb{R}_{\ge 0}^C$ and per-sample importance weight $\gamma_i \in \mathbb{R}_{>0}$ (`1.0` for active samples, `0.25` if archived samples are included), PyTorch computes per sample $i$ in a mini-batch of size $B$:
$$\ell_i(\mathbf{z}_i, y_i) = -(1 - \varepsilon)\,w^{\text{cls}}_{y_i} \log p_{i, y_i} - \frac{\varepsilon}{C} \sum_{c=0}^{C-1} w^{\text{cls}}_c \log p_{i, c}$$
*(Note: Because `reduction='none'` is passed to `CrossEntropyLoss` and reduced manually via `(per_sample * weights).mean()` at `train.py:567, 586`, PyTorch does **not** divide by $\sum_{i=1}^B w^{\text{cls}}_{y_i}$; instead it divides strictly by $B$!)*:
$$\mathcal{L}_{\text{sign}} = \frac{1}{B} \sum_{i=1}^B \gamma_i \, \ell_i(\mathbf{z}_i, y_i)$$

### 2.3 Inactive `FocalLoss` (`train.py:280-328`, `use_focal_loss = False`)
Defined in `train.py` for hard-example mining (Lin et al., 2017) with $\alpha_f = 0.25, \gamma_f = 2.0$:
$$\mathcal{L}_{\text{focal}}(\mathbf{z}, y) = \alpha_f \left(1 - \tilde{p}_t\right)^{\gamma_f} \ell_{\text{CE}}(\mathbf{z}, y), \qquad \text{where } \tilde{p}_t = \exp\!\left(-\ell_{\text{CE}}(\mathbf{z}, y)\right)$$
> **Subtle Code Note (`train.py:309-314`):** Because `ce_loss` is computed *with* `weight=self.weight`, `p_t = torch.exp(-ce_loss)` becomes $p_y^{w^{\text{cls}}_y}$ rather than true probability $p_y$ whenever $w^{\text{cls}}_y \neq 1$. Since `use_focal_loss = False` (`config.py:685`), this class was never active in training.

---

## 3. Class Weighting Mathematics & The `train_continuous.py` Omission

In `_compute_inverse_class_weights` (`train.py:57-86`), let $n_c = \sum_{i \in \mathcal{D}_{\text{train}}} \mathbb{1}[y_i = c]$ be the training sample count for class $c \in \{0, \dots, C-1\}$, and $\mathcal{V} = \{c : n_c > 0\}$ with $C_{\text{valid}} = |\mathcal{V}|$:

1. **Power-Law Inverse Frequency ($p = 1.0$ from `config.py:671`):**
   $$\tilde{w}_c = \begin{cases} \left(\dfrac{1}{n_c}\right)^p, & c \in \mathcal{V} \\ 0, & c \notin \mathcal{V} \end{cases}$$
2. **Optional Reject Multiplier ($m_{\text{rej}} = 50.0$):**
   $$\tilde{w}_{c_{\text{rej}}} \leftarrow m_{\text{rej}} \cdot \tilde{w}_{c_{\text{rej}}} \quad (\text{only if } c_{\text{rej}} \neq -1)$$
3. **Unit-Mean Normalization across Valid Classes:**
   $$w^{\text{cls}}_c = \frac{C_{\text{valid}}}{\sum_{j \in \mathcal{V}} \tilde{w}_j}\,\tilde{w}_c \implies \frac{1}{C_{\text{valid}}}\sum_{c \in \mathcal{V}} w^{\text{cls}}_c = 1.0$$

**Critical Contrast Between `train.py` and `train_continuous.py`:**
- In `train.py:402-404`, `reject_idx=300, reject_multiplier=50.0` is passed. On the clean 70% train split (`~210` samples/sign vs `2,741` NPY rejects), raw $\tilde{w}_{300}$ is $210/2741 = 0.0766\times$ a sign class, and the $50\times$ boost elevates $w^{\text{cls}}_{300}$ to **$3.78\times$** an average lexical sign.
- In `train_continuous.py:157-159` (which trained `models/model.pth`!), the author called:
  ```python
  class_weights = _compute_inverse_class_weights(train_labels, full_ds.num_classes)
  ```
  leaving `reject_idx = -1`! Because Phase 1 injected **`21,000` synthetic transitions** for class `300` against **`~210` samples** per lexical sign ($100\times$ more samples in class `300`!), inverse-frequency weighting crushed the loss weight of `__reject__` down to **$w^{\text{cls}}_{300} \approx 0.010$** (**$100\times$ smaller** than every lexical sign!). That explains both why `model.pth` rarely predicts `__reject__` (`1.62%` recall on real negatives, `40.39%` on synthetic transitions) and why its 300-sign lexical boundary remained sharp (`97.36%`).

---

## 4. Mixup Regularization Mathematics & Implementation Quirks

With probability $p_{\text{mix}} = 0.50$ (`MIXUP_PROB`) per mini-batch (`train.py:160-175, 557-580`), Mixup (Zhang et al., 2018) regularizes the network toward linear behavior between training trajectories:
1. Draw mixing coefficient $\lambda \sim \operatorname{Beta}(\alpha, \alpha)$ with $\alpha = 0.30$ (`np.random.beta(0.3, 0.3)`). Because $\alpha = 0.3 < 1$, the $\operatorname{Beta}(0.3, 0.3)$ PDF $f(\lambda) \propto \lambda^{-0.7}(1-\lambda)^{-0.7}$ is **U-shaped**, concentrating mass near $0$ and $1$ (mean $0.5$, variance $\frac{1}{4(2\alpha+1)} = 0.15625$). *(Note: `mixup_data` does not replace $\lambda$ with $\max(\lambda, 1-\lambda)$.)*
2. Draw a random batch permutation $\pi$ (`torch.randperm(B)`):
   $$\tilde{X}_i = \lambda X_i + (1 - \lambda) X_{\pi(i)} \in \mathbb{R}^{20 \times 506}$$
3. Evaluate mixed per-sample loss linearly combining both smoothed targets:
   $$\ell^{\text{mix}}_i = \lambda\,\ell(\mathbf{z}(\tilde{X}_i), y_i) + (1 - \lambda)\,\ell(\mathbf{z}(\tilde{X}_i), y_{\pi(i)})$$

> **Three Implementation Quirks in `train.py:559-574` to Know for Viva Questions:**
> 1. **Unmixed Proximity Argument (`L560`):** `model(mixed_x, proximity=proximity)` passes the unmixed `proximity` tensor of sample $i$ rather than $\lambda d_i + (1-\lambda)d_{\pi(i)}$ (which is already inside `mixed_x[:, :, 252]`).
> 2. **Unmixed Sample Weights (`L567`):** Multiplies `per_sample` by `weights` ($\gamma_i$) rather than $\lambda \gamma_i + (1-\lambda)\gamma_{\pi(i)}$.
> 3. **Unmixed Domain Targets in DANN (`L571`):** Computes `domain_criterion(domain_logits, domains)` against unmixed domain $d_i$ even when $\lambda \approx 0$ (so $\tilde{X}_i \approx X_{\pi(i)}$ from domain $d_{\pi(i)}$)!

---

## 5. Optimizer (`AdamW`) & Learning-Rate Schedulers

### 5.1 Decoupled Weight Decay (`AdamW`, Loshchilov & Hutter, 2019)
At step $t$ with gradient $\mathbf{g}_t = \nabla_\theta \mathcal{L}(\theta_{t-1})$ (after global L2 norm clipping!), `torch.optim.AdamW` (`lr` $\eta_t$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, weight decay $\mu = 0.015$) updates:
1. **Global Gradient Norm Clipping (`GRAD_CLIP` $\tau_{\text{clip}} = 1.0$, `train.py:602`):**
   $$\mathbf{g}_t \leftarrow \mathbf{g}_t \cdot \min\!\left(1,\; \frac{\tau_{\text{clip}}}{\sqrt{\sum_{p} \|\mathbf{g}_{t,p}\|_2^2} + 10^{-6}}\right)$$
   Essential for 3-layer BiGRUs, where backpropagation through time (BPTT) across 20 steps × 3 layers can trigger occasional gradient spikes.
2. **First and Second Moment Estimates + Bias Correction:**
   $$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t \odot \mathbf{g}_t$$
   $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}, \qquad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$$
3. **Decoupled Parameter Update:**
   $$\theta_t = \theta_{t-1} - \eta_t \left(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \mu\,\theta_{t-1}\right)$$
   Unlike classical L2 regularization inside Adam (which divides $\mu \theta_{t-1}$ by $\sqrt{\hat{\mathbf{v}}_t}$, weakening decay on parameters with large historical gradients), **decoupled** weight decay shrinks every weight uniformly by factor $(1 - \eta_t \mu)$ per step.
   > **Memory Footprint Side-Effect:** Storing $\mathbf{m}_t$ and $\mathbf{v}_t$ in FP32 triples checkpoint tensor storage ($1 \times \theta + 1 \times \mathbf{m} + 1 \times \mathbf{v} = 3\times$), which is why `models/model.pth` is **`4.201 MiB`** while pure FP32 weights are **`1.400 MiB`**!

### 5.2 Learning-Rate Schedules (Discrepancy Alert!)
- **Active in Single-Split `train()` (`train.py:727-730`) and `train_continuous.py:165`:**
  $$\text{ReduceLROnPlateau}(\text{mode}=\text{'max'},\;\text{factor}=0.5,\;\text{patience}=5)$$
  Whenever validation accuracy fails to exceed its running maximum for $5$ consecutive epochs, $\eta \leftarrow 0.5\,\eta$ (starting from $\eta_0 = 5 \times 10^{-4}$). Note that `config.py:678` sets `lr_scheduler: str = "cosine"`, **but single-split `train()` never reads `LR_SCHEDULER`**!
- **Active ONLY in 5-Fold `_train_fold()` (`train.py:919-929`):**
  Reads `LR_SCHEDULER == "cosine"` and instantiates `CosineAnnealingWarmRestarts(T_0=20, T_mult=2, eta_min=1e-5)` (Loshchilov & Hutter, 2017), stepped once per epoch:
  $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\frac{T_{\text{cur}}}{T_i}\pi\right)\right)$$
  with cycle lengths $T_0 = 20$ epochs, $T_1 = 40$ epochs, $T_2 = 80$ epochs.

---

## 6. Domain-Adversarial Training (DANN) & Gradient Reversal Mathematics

### 6.1 Saddle-Point Minimax Objective (Ganin et al., 2016)
Let $G_f(\cdot; \theta_f): \mathbb{R}^{20 \times 506} \to \mathbb{R}^{128}$ be the feature extractor up to pooled context $\mathbf{c}$, $G_y(\cdot; \theta_y): \mathbb{R}^{128} \to \mathbb{R}^{301}$ be the sign classifier `self.fc`, and $G_d(\cdot; \theta_d): \mathbb{R}^{128} \to \mathbb{R}^{N_{\text{dom}}}$ be the domain discriminator `self.domain_classifier`. Given training tuples $(X_i, y_i, d_i)$, DANN seeks features $\mathbf{c} = G_f(X; \theta_f)$ that **minimize** sign classification error while **maximizing** domain classification error (making domains indistinguishable in $\mathbb{R}^{128}$):
$$\min_{\theta_f, \theta_y} \max_{\theta_d} \; \mathcal{J}(\theta_f, \theta_y, \theta_d) = \mathcal{L}_{\text{sign}}\!\left(G_y(G_f(X; \theta_f); \theta_y), y\right) - \lambda \, \mathcal{L}_{\text{dom}}\!\left(G_d(G_f(X; \theta_f); \theta_d), d\right)$$

### 6.2 `GradientReversalLayer` (`src/training/model.py:82-104`)
To optimize the saddle-point objective in a single standard `loss.backward()` + `optimizer.step()` pass over $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sign}} + \mathcal{L}_{\text{dom}}$ (`train.py:575, 594`), `GradientReversalLayer` subclasses `torch.autograd.Function` as a pseudo-function $\mathcal{R}_\lambda(\mathbf{c})$:
- **Forward pass (`L93-95`):**
  $$\mathcal{R}_\lambda(\mathbf{c}) = \mathbf{c} \quad (\text{saves } \lambda \text{ in } \texttt{ctx.lambda\_val};\; \texttt{return x.view\_as(x)})$$
- **Backward pass (`L98-100`):**
  $$\frac{\partial \mathcal{L}_{\text{dom}}}{\partial \mathbf{c}} = -\lambda \frac{\partial \mathcal{L}_{\text{dom}}}{\partial \mathcal{R}_\lambda(\mathbf{c})} \quad (\texttt{return grad\_output.neg() * ctx.lambda\_val, None})$$
Consequently, under standard gradient descent:
- $\theta_d$ receives $+\nabla_{\theta_d} \mathcal{L}_{\text{dom}}$ (**minimizes** $\mathcal{L}_{\text{dom}}$, training the strongest linear/MLP discriminator possible),
- $\theta_y$ receives $+\nabla_{\theta_y} \mathcal{L}_{\text{sign}}$ (**minimizes** $\mathcal{L}_{\text{sign}}$), and
- $\theta_f$ receives $\nabla_{\theta_f} \mathcal{L}_{\text{sign}} - \lambda \nabla_{\theta_f} \mathcal{L}_{\text{dom}}$ (**ascends** $\mathcal{L}_{\text{dom}}$ to strip domain cues while descending $\mathcal{L}_{\text{sign}}$!).

### 6.3 Ganin Sigmoid Schedule for $\lambda_p$ (`src/training/train.py:553-554`)
For normalized training progress $p = \frac{(\text{epoch} - 1) + i / N_{\text{steps}}}{E_{\text{total}}} \in [0, 1]$:
$$\lambda(p) = \frac{2}{1 + \exp(-10 p)} - 1 \in [0, 0.9999)$$
- At $p = 0$ (start of Epoch 1): $\lambda(0) = \frac{2}{2} - 1 = \mathbf{0.0}$, allowing $G_f$ to form clean sign clusters and $G_d$ to warm up before noisy adversarial gradients are reversed.
- At $p = 0.22$: $\lambda(0.22) \approx 0.80$; at $p = 0.50$: $\lambda(0.50) = 0.9866$; as $p \to 1$: $\lambda(1) = 0.999909$.

### 6.4 Why DANN Failed in Practice in This Repo (Three Code & Statistical Reasons)
1. **Disabled in Config & `train_continuous.py`:** `use_dann = False` (`config.py:725`), so `models/model.pth` has `num_domains = 0`.
2. **Domain Parsing Bug on NPY Negatives (`dataset.py:120-134`):** HDF5 samples store 4 clean domains `{cvae, webcam, unknown, MVI}`, whereas NPY negative filenames are parsed via `f"{parts[0]}_{parts[1]}"`, exploding `len(full_ds.domains)` from **`4` to `1,373` unique pseudo-domains** if run directly!
3. **Pure-Webcam Mini-Batch Weight Cancellation (`audit_icmai/dann_finetune_v2/`):** Even after mapping NPY negatives cleanly to `webcam` (`4` domains total), `97.33%` of training clips are `webcam` (`63,907 / 65,659`). At `batch_size = 8`, $(0.9733)^8 = \mathbf{80.5\%}$ of batches contain **8 out of 8 `webcam` samples**! In PyTorch `nn.CrossEntropyLoss(weight=w_dom, reduction='mean')`:
   $$\mathcal{L}_{\text{dom}}^{\text{weighted}} = \frac{\sum_{i=1}^8 w^{\text{dom}}_{d_i}\,\ell_i}{\sum_{i=1}^8 w^{\text{dom}}_{d_i}}$$
   Whenever all 8 samples share $d_i = \text{webcam}$, $w^{\text{dom}}_{\text{webcam}} = 0.2569$ **cancels out of numerator and denominator**, reverting `80.5%` of updates to full-strength `webcam`-only gradient and collapsing the discriminator to `100%` webcam / `0%` minority recall (`25.0%` balanced accuracy)! Fixing this requires **domain-stratified batch sampling** (e.g., `2` samples per domain per batch of `8`).

---

## 7. ONNX Export & Dynamic INT8 Quantization Mathematics

### 7.1 Dynamic Asymmetric affine `QInt8` Quantization (`src/inference/quantize_onnx.py`)
`onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QInt8)` quantizes **static weights offline** to 8-bit signed integers $q_w \in [-128, 127]$ and quantizes **activations dynamically at runtime** per matrix multiplication:
$$x_{\text{real}} \approx s \cdot (q - z), \qquad q = \operatorname{clamp}\!\left(\left\lfloor \frac{x_{\text{real}}}{s} \right\rceil + z,\; q_{\min},\; q_{\max}\right)$$
where scale $s = \frac{x_{\max} - x_{\min}}{q_{\max} - q_{\min}}$ and zero-point $z \in \mathbb{Z}$. Inside `MatMulInteger` / `DynamicQuantizeLSTM` (or `GRU` GEMM kernels), integer dot products $\sum_k (q_{x,k} - z_x)(q_{w,k} - z_w)$ execute in `int32` accumulators using AVX2 / VNNI SIMD instructions before rescaling back to `float32` by $s_x s_w$.

**Why Pure Weight Size Only Drops 29.07% (`1.400 MiB -> 0.993 MiB`), Not 75%:**
ONNX `quantize_dynamic` only quantizes `MatMul` / `Gemm` (`nn.Linear`) and recurrent gate matrices (`nn.GRU` = `198,912` params + `Linear` layers = `83,039` active + `8,448` dead). It **leaves `Conv1d` (`conv_pw`, `conv_dw`, `conv_pw2` = `81,792` params = `319.5 KiB`) in FP32**, along with biases, `LayerNorm`/`GroupNorm` parameters, and adds ONNX quantization metadata nodes (`DynamicQuantizeLinear`, scales, zero-points).

### 7.2 The Shipped Opset-18 `dynamo=True` Bug vs. Clean Opset-17 Fix
- `src/training/train.py:998-1009` called `torch.onnx.export(wrapper, torch.randn(1, 20, 506), ..., opset_version=18)` in PyTorch 2.x, where `dynamo=True` defaulted on with a static `batch=1` trace.
- **Consequences:** (1) Static `batch=1` crashed any batched ONNX evaluation; (2) Dynamo decomposition of the 3-layer BiGRU + attention introduced a **$-5.60\text{ pp}$ accuracy bug** (`93.37% -> 87.77%` on held-out `28,139`); (3) External weights wrote to `models/model.onnx.data` (`1.391 MiB`) alongside `models/model.onnx` (`0.381 MiB` = `1.772 MiB` total), causing `quantize_onnx.py` (which checked `os.path.getsize("models/model.onnx")` only) to log a nonsensical **`-211.2%` size reduction**!
- **Verified Fix (`audit_icmai/export_fix/reexport_and_quantize.py`):** Exporting with `opset_version=17, dynamo=False` and `dummy_input = torch.randn(2, 20, 506)` (`batch_size > 1` so TorchScript symbolic tracing preserves dynamic batch dim `0`) produces a single self-contained `1.400 MiB` FP32 ONNX matching PyTorch at **`100.000%` top-1 agreement (`93.3651%` accuracy, max logit diff $1.14 \times 10^{-5}$)** and a `0.993 MiB` INT8 ONNX achieving **`93.0026%` accuracy** (`-0.36 pp`).

---

## 8. Post-Deployment Mathematical Modules (OOD, TENT, Continual Adapter)

1. **Out-of-Distribution Detection (`check_ood` in `src/inference/ensemble.py:248-288`, thresholds in `src/core/config.py:411-418`):**
   - **3-Gate Probability-Space OOD Filter** over softmax vector $\mathbf{p} \in \Delta^{300}$ ($C = 301$, $\ln C = 5.7071$):
     1. *Minimum Confidence Gate:* $\max_c p_c < \tau_{\text{conf}} = \mathbf{0.40}$
     2. *Top-2 Margin Gate:* $p_{(1)} - p_{(2)} < \tau_{\text{margin}} = \mathbf{0.05}$
     3. *Normalized Shannon Entropy Gate:* $H(\mathbf{p}) = -\sum_{c=0}^{C-1} p_c \ln(p_c + 10^{-9}) > \tau_H \ln C = 0.70 \times 5.7071 = \mathbf{3.9950}$
     *(Discrepancy Note: Any mention of Helmholtz Energy or Mahalanobis OOD in manuscript drafts is **unimplemented** in `src/`; active `check_ood` uses these 3 softmax-based gates in `webcam.py:1282`, and is imported at `api/app.py:41` without ever being called on WebSocket!)*

2. **Selective TENT Entropy Minimization (`src/inference/tent.py:7-119`, post-baseline extension):**
   Updates only affine normalization scale/shift parameters $(\gamma, \beta)$ of `LayerNorm`/`GroupNorm`/`BatchNorm` online via `Adam(lr=1e-5)` whenever $\max_c p_c \ge 0.75$ and $H(\mathbf{p}) \le 0.25 \ln(301) = 1.4268$, regularized toward initial anchor weights $\theta_0$ with weight $\lambda_{\text{anchor}} = 10^{-2}$:
   $$\mathcal{L}_{\text{TENT}}(\theta_{\text{norm}}) = -\sum_{c=0}^{C-1} p_c \ln(p_c + 10^{-6}) + \lambda_{\text{anchor}} \|\theta_{\text{norm}} - \theta_0\|_2^2$$

3. **Continual Bottleneck Residual Adapter (`src/training/adapter_model.py`, `src/training/adapter_training.py`, `16,580` params):**
   Inserted on logits $\mathbf{z} \in \mathbb{R}^{301}$ as a zero-initialized residual bottleneck ($301 \to 32 \to 301$):
   $$\mathbf{z}_{\text{adapted}} = \mathbf{z} + W_{\text{up}}\,\operatorname{Dropout}_{0.1}\!\left(\operatorname{GELU}\!\left(\operatorname{LayerNorm}_{32}\!\left(W_{\text{down}}\mathbf{z} + \mathbf{b}_{\text{down}}\right)\right)\right) + \mathbf{b}_{\text{up}}$$
   with $W_{\text{up}} = \mathbf{0}, \mathbf{b}_{\text{up}} = \mathbf{0}$ at initialization so $\mathbf{z}_{\text{adapted}} \equiv \mathbf{z}$ initially. Trained with distillation regularizer $\mathcal{L} = (1 - \alpha_{\text{kd}})\mathcal{L}_{\text{CE}}(\mathbf{z}_{\text{adapted}}, y_{\text{user}}) + \alpha_{\text{kd}} T^2 D_{\text{KL}}(\sigma(\mathbf{z}_{\text{adapted}}/T) \,\|\, \sigma(\mathbf{z}/T))$. *(Broken in `webcam.py` due to missing thread weight sync, and degraded accuracy `65% -> 55%` in `results/continual_learning/learning_report.md`.)*

---

## 9. Complete Catalog of Code Bugs Uncovered in Training & Data Loading

| Bug ID | Exact File & Lines | Description & Mechanism | Measured Impact |
| :--- | :--- | :--- | :--- |
| **BUG-T1** | `src/train_continuous.py:109-111` | Reads `labels = np.array(full_ds.h5["labels"])` (`89,883` HDF5 items) instead of `full_ds.samples` (`93,798`), dropping all `3,915` real NPY `__reject__` clips. | Caused `models/model.pth` to achieve **`1.62%` raw recall** on real held-out `__reject__` clips (`74.4%–84.7%` once fixed in 3-ep fine-tune!). |
| **BUG-T2** | `src/train_continuous.py:92-122` | Generates `30,000` synthetic transitions from **unsplit** `full_ds` (`30%` val donor leakage) and splits `all_transitions[:21000]` / `[21000:]` **without shuffling** after class-sorted HDF5 iteration (`157` val classes vs `296` train classes). | Contaminated synthetic transition validation (`ckpt['val_acc'] = 83.10%`) and omitted `reject_multiplier=50.0` at `L157`. |
| **BUG-T3** | `src/training/train.py:480, 511` | `_BalancedAugSubset.__getitem__` and `_PlainSubset.__getitem__` index `self.parent.h5["features"][orig_idx]` directly instead of routing NPY indices `>= 89,883` to `np.load(fpath)`. | Calling standard `train.py` with `neg_root="data/processed_negatives"` crashes with **`IndexError: Index (89883) out of range`**! |
| **BUG-T4** | `src/preprocessing/dataset.py:450-536` | Online `_augment()` adds Gaussian noise to `0:505` (corrupting velocity columns directly instead of recomputing $f_t - f_{t-1}$ and missing index `505`), and applies 2D rotation only to wrist-relative hands `0:126` while leaving face-relative hands `126:252` unrotated! | Geometrically inconsistent augmented feature vectors during training. |
| **BUG-T5** | `src/augmentations1/boundary_noise.py:41` | Checks `if not fpath or "__reject__" in str(fpath): return seq`. Every HDF5 sample has `fpath = None`. | Phase 1/2 boundary-noise augmentation in `train_continuous.py` was a **100% silent no-op**! |
| **BUG-T6** | `src/training/train.py:727-730` | Hardcodes `ReduceLROnPlateau` in single-split `train()`, ignoring `cfg.training.lr_scheduler = "cosine"`. | Paper claims Cosine Annealing Warm Restarts, which only executes in `train_kfold()`. |
| **BUG-I1** | `src/inference/onnx_ensemble.py:70, 104` | Applies binary `scipy.special.logit(p)` before `F.softmax()` (distorting multi-class softmax probabilities!) and prioritizes FP32 (`0`) ahead of INT8 (`1`). | Distorted ensemble confidence scores; `webcam.py` also searches wrong folders (`models/ensemble`, `src/core`) and falls back to PyTorch. |
| **BUG-I2** | `api/app.py:41, 208, 407` | `POST /predict` (`L407`) calls `self.ensemble(tensor)` (`TypeError: 'EnsembleModel' object is not callable`); `check_ood` (`L41`) is never called on WS; `L208` auto-loads stale `adapter_weights/*.pt`. | REST `/predict` endpoint crashes on invocation; OOD inactive on WebSocket. |
