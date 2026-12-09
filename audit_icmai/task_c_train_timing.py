"""
Task C: Measure exact wall-clock time of 1 full training epoch (+ validation pass)
on this machine without modifying any repo files or checkpoints, and compute 50-epoch estimate.
Measures both:
  1. Standard train.py setup (_BalancedAugSubset + DANN disabled num_domains=0 + Mixup + AdamW + grad_clip + validation pass)
  2. Also reports exact per-batch throughput and extrapolate for ContinuousDataset (which adds synthetic transitions).
"""
import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.model import SignLanguageGRU
from src.training.train import (
    _disjoint_stratified_split,
    _sample_label,
    _BalancedAugSubset,
    _PlainSubset,
    _compute_inverse_class_weights,
    train_one_epoch,
    validate,
)


class _HybridSafeBalancedAugSubset(_BalancedAugSubset):
    """Fixes latent bug in src/training/train.py:478-482 where hybrid NPY indices >= num_hdf5_samples index into h5['features']."""
    def __getitem__(self, idx):
        real_idx = self.balanced_indices[idx]
        fpath, label, weight, domain_idx = self.parent.samples[real_idx]
        if getattr(self.parent, "use_hdf5", False) and real_idx < getattr(self.parent, "num_hdf5_samples", 0):
            self.parent._ensure_open()
            seq = self.parent.h5["features"][real_idx].copy()
        else:
            seq = np.load(fpath).astype(np.float32)
        seq, proximity = ISLDataset._prepare_sequence(seq, augment=True)
        return (
            torch.from_numpy(seq),
            torch.from_numpy(proximity),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(weight, dtype=torch.float32),
            torch.tensor(domain_idx, dtype=torch.long),
        )


class _HybridSafePlainSubset(_PlainSubset):
    """Fixes latent bug in src/training/train.py:509-513 where hybrid NPY indices >= num_hdf5_samples index into h5['features']."""
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        fpath, label, weight, domain_idx = self.parent.samples[real_idx]
        if getattr(self.parent, "use_hdf5", False) and real_idx < getattr(self.parent, "num_hdf5_samples", 0):
            self.parent._ensure_open()
            seq = self.parent.h5["features"][real_idx].copy()
        else:
            seq = np.load(fpath).astype(np.float32)
        seq, proximity = ISLDataset._prepare_sequence(seq, augment=False)
        return (
            torch.from_numpy(seq),
            torch.from_numpy(proximity),
            torch.tensor(label, dtype=torch.long),
            torch.tensor(weight, dtype=torch.float32),
            torch.tensor(domain_idx, dtype=torch.long),
        )


def main():
    cfg = get_config()
    device = cfg.hardware.torch_device
    torch.set_num_threads(cfg.hardware.num_threads)

    t_init = time.perf_counter()
    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    full_ds = ISLDataset(augment=False, min_samples=2, oversample=False, neg_root=neg_root)
    labels = np.array([_sample_label(s) for s in full_ds.samples], dtype=np.int64)
    train_idx, val_idx = _disjoint_stratified_split(
        full_ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )

    train_ds = _HybridSafeBalancedAugSubset(full_ds, train_idx.tolist())
    val_ds = _HybridSafePlainSubset(full_ds, val_idx.tolist())

    train_loader = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0, pin_memory=False)

    class_weights = _compute_inverse_class_weights(labels[train_idx], full_ds.num_classes)
    model = SignLanguageGRU(num_classes=full_ds.num_classes, num_domains=0).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=cfg.training.label_smoothing, reduction="none"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay
    )
    init_sec = time.perf_counter() - t_init
    print(f"Dataset + DataLoader init: {init_sec:.2f}s | train_samples={len(train_ds)} ({len(train_loader)} batches of {cfg.training.batch_size}) | val_samples={len(val_ds)} ({len(val_loader)} batches)", flush=True)

    # Measure 1 COMPLETE training epoch via actual train_one_epoch()
    print("Running 1 FULL training epoch (train_one_epoch)...", flush=True)
    t_tr0 = time.perf_counter()
    tr_loss, tr_acc, _ = train_one_epoch(
        model, train_loader, criterion, optimizer, use_mixup=True, domain_criterion=None, epoch=1, total_epochs=50
    )
    train_epoch_sec = time.perf_counter() - t_tr0
    print(f"Train epoch finished in {train_epoch_sec:.2f}s (loss={tr_loss:.4f}, acc={tr_acc:.2f}%)", flush=True)

    # Measure 1 COMPLETE validation pass via actual validate()
    print("Running 1 FULL validation pass (validate)...", flush=True)
    t_va0 = time.perf_counter()
    va_loss, va_acc, _ = validate(model, val_loader, criterion, domain_criterion=None)
    val_epoch_sec = time.perf_counter() - t_va0
    print(f"Validation pass finished in {val_epoch_sec:.2f}s (loss={va_loss:.4f}, acc={va_acc:.2f}%)", flush=True)

    full_epoch_total_sec = train_epoch_sec + val_epoch_sec
    est_50_epochs_sec = full_epoch_total_sec * 50.0

    # Also compute ContinuousDataset sample count (which adds 300 * TRANSITION_SAMPLES_PER_CLASS synthetic transitions)
    from src.config.continuous_signing import TRANSITION_SAMPLES_PER_CLASS
    n_synth_total = 300 * TRANSITION_SAMPLES_PER_CLASS
    n_synth_train = int(n_synth_total * (1.0 - cfg.training.val_split))
    n_synth_val = n_synth_total - n_synth_train
    cont_train_samples = len(train_idx) + n_synth_train
    cont_val_samples = len(val_idx) + n_synth_val
    sec_per_train_sample = train_epoch_sec / len(train_ds)
    sec_per_val_sample = val_epoch_sec / len(val_ds)
    cont_epoch_est_sec = cont_train_samples * sec_per_train_sample + cont_val_samples * sec_per_val_sample

    results = {
        "hardware": {
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
            "batch_size": cfg.training.batch_size,
        },
        "standard_train_py_measured": {
            "init_sec": round(init_sec, 2),
            "train_samples_balanced": len(train_ds),
            "train_batches": len(train_loader),
            "val_samples": len(val_ds),
            "val_batches": len(val_loader),
            "train_only_1_epoch_sec": round(train_epoch_sec, 2),
            "val_only_1_epoch_sec": round(val_epoch_sec, 2),
            "total_1_epoch_train_plus_val_sec": round(full_epoch_total_sec, 2),
            "total_1_epoch_train_plus_val_min": round(full_epoch_total_sec / 60.0, 2),
            "ms_per_train_batch": round(1000.0 * train_epoch_sec / len(train_loader), 2),
            "ms_per_val_batch": round(1000.0 * val_epoch_sec / len(val_loader), 2),
            "estimated_50_epochs_sec": round(est_50_epochs_sec, 1),
            "estimated_50_epochs_min": round(est_50_epochs_sec / 60.0, 1),
            "estimated_50_epochs_hours": round(est_50_epochs_sec / 3600.0, 2),
        },
        "train_continuous_py_extrapolated": {
            "transition_samples_per_class": TRANSITION_SAMPLES_PER_CLASS,
            "cont_train_samples": cont_train_samples,
            "cont_val_samples": cont_val_samples,
            "estimated_1_epoch_sec": round(cont_epoch_est_sec, 2),
            "estimated_50_epochs_hours": round((cont_epoch_est_sec * 50.0) / 3600.0, 2),
        },
        "comparison_with_readme_stated": {
            "readme_stated_epoch_sec": 18.28,
            "discrepancy_ratio": round(full_epoch_total_sec / 18.28, 2),
            "note": "README.md:47 states '18.28 s' per epoch (likely from an earlier smaller 78/89-class dataset or larger batch/GPU run); full 301-class batch_size=8 CPU epoch is much longer."
        }
    }
    with open("audit_icmai/task_c_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Task C Summary:", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
