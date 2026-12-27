---
name: dataset-and-training-hygiene
description: >-
  Safely compile assets/dataset.h5, load hybrid HDF5 + NPY negatives, verify
  augmentation velocity consistency, and run leak-free training via
  src/training/train.py or src/train_continuous.py. Use when modifying
  src/preprocessing/dataset.py, src/training/train.py, src/train_continuous.py,
  or src/augmentations1/.
---

# Dataset Compilation & Leak-Free Training Hygiene

## Steps

1. **Verify HDF5 and hybrid NPY loading invariants (`src/preprocessing/dataset.py`):**
   - Confirm `ISLDataset(augment=False, neg_root="assets/processed_negatives")` reports:
     - Exactly **4 canonical domains**: `['cvae', 'webcam', 'unknown', 'MVI']` (never timestamp-exploded domains).
     - Colliding subfolders in `assets/processed_negatives/` (e.g., `new`, `nice`, `good`) skipped non-destructively without deleting files on disk.
     - `len(ds.samples) > ds.num_hdf5_samples` (`89,883` HDF5 signs + clean NPY negatives).
   - Run:
     ```bash
     pytest tests/unit/test_hdf5.py -v --tb=short
     ```

2. **Verify position/velocity consistency after any augmentation edit:**
   - Any perturbation in `ISLDataset._augment()` or `src/augmentations1/boundary_noise.py` must modify only `pos = seq[:, :253]` (rotating both `0:126` raw hands and `126:252` face-relative hands identically), recompute proximity `pos[:, 252]`, and recompute exact finite-difference velocity `vel[0] = 0; vel[1:] = pos[1:] - pos[:-1]`.
   - Smoke check:
     ```bash
     python -c "
     import numpy as np
     from src.preprocessing.dataset import ISLDataset
     x = np.random.default_rng(0).standard_normal((20, 506)).astype(np.float32)
     aug = ISLDataset._augment(x)
     assert np.allclose(aug[0, 253:], 0.0, atol=1e-6)
     assert np.allclose(aug[1:, 253:], aug[1:, :253] - aug[:-1, :253], atol=1e-5)
     print('Augment velocity consistency OK')
     "
     ```

3. **Verify hybrid subset bounds & leak-free synthetic transitions before training:**
   - In `src/training/train.py`, ensure `_BalancedAugSubset.__getitem__` and `_PlainSubset.__getitem__` guard HDF5 indexing with `real_idx < self.parent.num_hdf5_samples` and that Mixup calls `model(mixed_x, proximity=None, lambda_val=lambda_val)`.
   - In `src/train_continuous.py`, ensure `labels` comes from `full_ds.samples` (not `full_ds.h5["labels"]`), `generate_transition_dataset()` is called separately with `allowed_indices=train_idx` and `allowed_indices=val_idx`, and `_compute_inverse_class_weights` receives `reject_idx=reject_idx, reject_multiplier=50.0`.

4. **Compile HDF5 (only when raw `.npy` files under `assets/processed/` changed):**
   ```bash
   python src/tools/compile_hdf5.py
   ```
   - For new benchmarks, split raw unaugmented recordings first, then run augmentation and Farthest Point Sampling inside the training split only.

5. **Run training & validation checks:**
   - Standard single-split: `python src/training/train.py`
   - Continuous 2-phase: `python src/train_continuous.py`
   - Before committing edits: `ruff check src/ tests/` and `pytest tests/unit/test_velocity.py tests/unit/test_feature_extractor.py -v --tb=short`.
