---
trigger: glob
globs: ["src/shared/**", "src/preprocessing/**", "src/training/**", "src/inference/**", "src/train_continuous.py", "src/augmentations1/**"]
description: "ML feature contract, augmentation velocity consistency, checkpoint compatibility, ONNX export, and temporal post-processor invariants."
---

# ML & Feature Contract Rules

- **Feature layout (`253` pos / `506` pos+vel):** `[0:126]` wrist-centered unit-span hands (`2 × 21 × 3`), `[126:252]` nose-centered 3D inter-ocular-scaled face-relative hands (FaceMesh indices `1`, `33`, `263`), `[252]` proximity scalar, `[253:506]` finite-difference velocity (`v_0 = 0`, `v_t = f_t - f_{t-1}`). Do not add pose/shoulder landmarks without retraining.
- **Augmentation consistency:** Operate on the `253-D` position block only (rotate `0:126` and `126:252` identically), recompute proximity `252`, and recompute velocity `253:506` afterward.
- **Boundary noise & transitions:** Support both HDF5 (`fpath=None`) and NPY donors with bounds checks (`real_idx < num_hdf5_samples`); generate synthetic transitions strictly inside separate `train_idx` / `val_idx` splits.
- **Checkpoint compatibility:** Keep existing registered attributes on `SignLanguageGRU` (e.g., `spatial_attention`) so `models/model.pth` loads with `strict=True`.
- **ONNX & wrappers:** Export with `opset_version=17`, `dynamo=False`, `dummy_batch=2` (no `.onnx.data` sidecar). Invert ONNX softmax probs via `np.log(np.clip(probs, 1e-12, 1.0))` — never `scipy.special.logit`. Skip `models/backup/` during model discovery.
- **Temporal filters:** Keep `StablePredictor` `confidence_decay` and `None`/`reject_class` reset intact; keep `'i'` excluded from `GrammarCorrector.SINGULAR_PRONOUNS`.
- **Non-destructive data handling:** Never delete files from `assets/`; skip colliding `processed_negatives/` subfolders in `ISLDataset`.
