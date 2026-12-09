"""
Task D2: Controlled 3-Epoch Fine-Tune from models/model.pth — NODANN (num_domains=0) vs DANN (num_domains=4).
STAGED ONLY — DO NOT RUN WITHOUT EXPLICIT USER APPROVAL.

Design guarantees:
  - Writes ONLY under audit_icmai/dann_finetune/; zero edits to src/ or models/.
  - Reuses bounds-checked wrappers from audit_icmai/task_c_train_timing.py:32-69 AND fixes the
    hybrid NPY negative domain-index bug (src/preprocessing/dataset.py:120-134) using the canonical
    4-domain filename-prefix rule from src/tools/compile_hdf5.py:72-85.
  - Identical seed (42), split (65,659 train / 28,139 held-out), balanced oversampling (65,741 samples,
    8,218 batches of 8), learning rate (3e-4), AdamW (weight_decay=1e-4), Mixup, grad_clip=1.0, and
    class-weighted CrossEntropyLoss across both runs.
  - DANN uses num_domains=4 with nn.CrossEntropyLoss() domain head and the exact GRL lambda schedule
    from src/training/train.py:553-554 (`p = (epoch - 1 + i / total_steps) / total_epochs`,
    `lambda_val = 2 / (1 + exp(-10 * p)) - 1`).
"""
import os
import sys
import json
import time
import random
from collections import Counter

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.model import SignLanguageGRU
from src.training.train import (
    _disjoint_stratified_split,
    _sample_label,
    _compute_inverse_class_weights,
    train_one_epoch,
    validate,
)
from audit_icmai.task_c_train_timing import _HybridSafeBalancedAugSubset, _HybridSafePlainSubset


OUT_DIR = os.path.join("audit_icmai", "dann_finetune")


def canonical_domain_from_filename_strict(fname: str) -> str:
    """Exact 4-domain prefix rule from src/tools/compile_hdf5.py:72-85."""
    if fname.startswith("webcam_"):
        return "webcam"
    elif fname.startswith("MVI_"):
        return "MVI"
    elif fname.startswith("cvae_"):
        return "cvae"
    else:
        return "unknown"


class _DomainFixedBalancedAugSubset(_HybridSafeBalancedAugSubset):
    """
    Extends _HybridSafeBalancedAugSubset (audit_icmai/task_c_train_timing.py:32-49) so that
    NPY negative samples (real_idx >= num_hdf5_samples) receive canonical 0..3 domain indices
    rather than the timestamp-suffixed indices from src/preprocessing/dataset.py:120-134.
    """
    def __init__(self, parent: ISLDataset, indices: list, canonical_domains_arr: np.ndarray):
        super().__init__(parent, indices)
        self.canonical_domains_arr = canonical_domains_arr

    def __getitem__(self, idx):
        real_idx = self.balanced_indices[idx]
        fpath, label, weight, _ = self.parent.samples[real_idx]
        domain_idx = int(self.canonical_domains_arr[real_idx])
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


class _DomainFixedPlainSubset(_HybridSafePlainSubset):
    """
    Extends _HybridSafePlainSubset (audit_icmai/task_c_train_timing.py:52-69) with canonical 0..3 domain IDs.
    """
    def __init__(self, parent: ISLDataset, indices: list, canonical_domains_arr: np.ndarray):
        super().__init__(parent, indices)
        self.canonical_domains_arr = canonical_domains_arr

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        fpath, label, weight, _ = self.parent.samples[real_idx]
        domain_idx = int(self.canonical_domains_arr[real_idx])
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


def reset_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_max_same_class_cos_sim_val(ds: ISLDataset, labels: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray, reject_idx: int) -> np.ndarray:
    """Exact 5,060-D same-class max cosine similarity from audit_icmai/task_a_leakage_controlled.py:158-207."""
    val_pos_map = {int(orig_i): pos for pos, orig_i in enumerate(val_idx)}
    max_cos_per_val = np.zeros(len(val_idx), dtype=np.float32)

    train_by_cls = {c: [] for c in range(301)}
    val_by_cls = {c: [] for c in range(301)}
    for idx in train_idx:
        train_by_cls[int(labels[idx])].append(int(idx))
    for idx in val_idx:
        val_by_cls[int(labels[idx])].append(int(idx))

    with h5py.File(ds.h5_path, "r") as h5_f:
        h5_feats = h5_f["features"]
        for c_idx in range(300):
            v_list = val_by_cls[c_idx]
            t_list = train_by_cls[c_idx]
            if not v_list or not t_list:
                continue
            all_c = v_list + t_list
            lo, hi = min(all_c), max(all_c)
            if hi - lo <= 1000:
                slab = h5_feats[lo:hi + 1, :, :253]
                V = np.stack([slab[i - lo].reshape(-1) for i in v_list], axis=0)
                T = np.stack([slab[i - lo].reshape(-1) for i in t_list], axis=0)
            else:
                V = np.stack([h5_feats[i, :, :253].reshape(-1) for i in v_list], axis=0)
                T = np.stack([h5_feats[i, :, :253].reshape(-1) for i in t_list], axis=0)
            v_norm = np.linalg.norm(V, axis=1, keepdims=True) + 1e-8
            t_norm = np.linalg.norm(T, axis=1, keepdims=True).T + 1e-8
            max_c = np.max((V @ T.T) / (v_norm * t_norm), axis=1)
            for vi, mc in zip(v_list, max_c):
                max_cos_per_val[val_pos_map[vi]] = float(mc)

    v_rej = val_by_cls[reject_idx]
    t_rej = train_by_cls[reject_idx]
    if v_rej and t_rej:
        V_r = np.stack([np.load(ds.samples[i][0]).astype(np.float32)[:, :253].reshape(-1) for i in v_rej], axis=0)
        T_r = np.stack([np.load(ds.samples[i][0]).astype(np.float32)[:, :253].reshape(-1) for i in t_rej], axis=0)
        v_norm = np.linalg.norm(V_r, axis=1, keepdims=True) + 1e-8
        t_norm = np.linalg.norm(T_r, axis=1, keepdims=True).T + 1e-8
        max_c = np.max((V_r @ T_r.T) / (v_norm * t_norm), axis=1)
        for vi, mc in zip(v_rej, max_c):
            max_cos_per_val[val_pos_map[vi]] = float(mc)

    return max_cos_per_val


def subset_metrics(y_true: np.ndarray, y_pred: np.ndarray, reject_idx: int) -> dict:
    n = int(len(y_true))
    acc_301 = float(accuracy_score(y_true, y_pred)) if n > 0 else 0.0
    _, _, mf1_301, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(301), average="macro", zero_division=0
    )
    sign_mask = (y_true != reject_idx)
    n_signs = int(sign_mask.sum())
    n_rej = int((~sign_mask).sum())
    acc_300 = float(accuracy_score(y_true[sign_mask], y_pred[sign_mask])) if n_signs > 0 else 0.0
    _, _, mf1_300, _ = precision_recall_fscore_support(
        y_true[sign_mask], y_pred[sign_mask], labels=np.arange(300), average="macro", zero_division=0
    ) if n_signs > 0 else (0.0, 0.0, 0.0, None)

    tp_r = int(np.sum((y_true == reject_idx) & (y_pred == reject_idx)))
    fp_r = int(np.sum((y_true != reject_idx) & (y_pred == reject_idx)))
    fn_r = int(np.sum((y_true == reject_idx) & (y_pred != reject_idx)))
    rej_rec = tp_r / n_rej if n_rej > 0 else 0.0
    rej_prec = tp_r / (tp_r + fp_r) if (tp_r + fp_r) > 0 else 0.0

    return {
        "n_total": n,
        "n_signs": n_signs,
        "n_reject": n_rej,
        "acc_301_pct": round(acc_301 * 100.0, 2),
        "macro_f1_301_pct": round(float(mf1_301) * 100.0, 2),
        "acc_300_signs_pct": round(acc_300 * 100.0, 2),
        "macro_f1_300_signs_pct": round(float(mf1_300) * 100.0, 2),
        "reject_recall_pct": round(rej_rec * 100.0, 2),
        "reject_precision_pct": round(rej_prec * 100.0, 2),
        "tag": "MEASURED",
    }


def evaluate_checkpoint_full(
    model: SignLanguageGRU,
    val_eval_loader: DataLoader,
    train_probe_loader: DataLoader,
    y_val: np.ndarray,
    d_val: np.ndarray,
    d_train: np.ndarray,
    max_cos_val: np.ndarray,
    domain_names: list,
    reject_idx: int,
    device: torch.device,
) -> dict:
    model.eval()
    logits_list = []
    val_feats_list = []
    with torch.inference_mode():
        for seqs, prox, _, _, _ in val_eval_loader:
            out = model(seqs.to(device), proximity=prox.to(device))
            logits_list.append(out["sign_logits"].cpu().numpy())
            val_feats_list.append(out["features"].cpu().numpy())
    val_logits = np.concatenate(logits_list, axis=0)
    val_feats = np.concatenate(val_feats_list, axis=0)
    y_pred = np.argmax(val_logits, axis=1)

    train_feats_list = []
    with torch.inference_mode():
        for seqs, prox, _, _, _ in train_probe_loader:
            out = model(seqs.to(device), proximity=prox.to(device))
            train_feats_list.append(out["features"].cpu().numpy())
    train_feats = np.concatenate(train_feats_list, axis=0)

    clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42, solver="lbfgs")
    clf.fit(train_feats, d_train)
    d_pred_val = clf.predict(val_feats)
    dom_bal_acc = float(balanced_accuracy_score(d_val, d_pred_val))

    per_source = {}
    for d_i, d_name in enumerate(domain_names):
        m = (d_val == d_i)
        per_source[d_name] = subset_metrics(y_val[m], y_pred[m], reject_idx)

    return {
        "heldout_all_28139": subset_metrics(y_val, y_pred, reject_idx),
        "leakage_controlled_cos_lt_0_95": subset_metrics(y_val[max_cos_val < 0.95], y_pred[max_cos_val < 0.95], reject_idx),
        "leakage_controlled_cos_lt_0_90": subset_metrics(y_val[max_cos_val < 0.90], y_pred[max_cos_val < 0.90], reject_idx),
        "per_source_heldout": per_source,
        "post_finetune_domain_decodability_balanced_acc_pct": {
            "value": round(dom_bal_acc * 100.0, 2),
            "tag": "MEASURED",
        },
    }


def run_single_arm(
    arm_name: str,
    num_domains: int,
    epochs: int,
    seed: int,
    lr: float,
    weight_decay: float,
    base_ckpt_path: str,
    train_ds: _DomainFixedBalancedAugSubset,
    val_ds_batch8: _DomainFixedPlainSubset,
    class_weights: torch.Tensor,
    label_smoothing: float,
    batch_size: int,
    device: torch.device,
) -> tuple[str, str, list]:
    reset_all_seeds(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False, generator=gen)
    val_loader = DataLoader(val_ds_batch8, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)

    model = SignLanguageGRU(num_classes=301, num_domains=num_domains).to(device)
    ck = torch.load(base_ckpt_path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck)
    if num_domains == 0:
        model.load_state_dict(sd, strict=True)
    else:
        missing, unexpected = model.load_state_dict(sd, strict=False)
        expected_missing = {
            "domain_classifier.0.weight",
            "domain_classifier.0.bias",
            "domain_classifier.3.weight",
            "domain_classifier.3.bias",
        }
        assert set(missing) == expected_missing and len(unexpected) == 0, (
            f"Unexpected state_dict diff: missing={missing}, unexpected={unexpected}"
        )

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing, reduction="none")
    domain_criterion = nn.CrossEntropyLoss() if num_domains > 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = -1.0
    best_path = os.path.join(OUT_DIR, f"{arm_name.lower()}_best.pth")
    last_path = os.path.join(OUT_DIR, f"{arm_name.lower()}_last.pth")
    epoch_logs = []

    print(f"\n=== Starting {arm_name} (num_domains={num_domains}, epochs={epochs}, lr={lr}, seed={seed}) ===", flush=True)
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        tr_loss, tr_acc, tr_dom_acc = train_one_epoch(
            model, train_loader, criterion, optimizer,
            use_mixup=True, domain_criterion=domain_criterion,
            epoch=ep, total_epochs=epochs,
        )
        tr_sec = time.perf_counter() - t_ep

        t_va = time.perf_counter()
        va_loss, va_acc, va_dom_acc = validate(model, val_loader, criterion, domain_criterion=domain_criterion)
        va_sec = time.perf_counter() - t_va

        p_start = float(ep - 1) / epochs
        p_end = float(ep) / epochs
        lam_start = float(2.0 / (1.0 + np.exp(-10.0 * p_start)) - 1.0)
        lam_end = float(2.0 / (1.0 + np.exp(-10.0 * p_end)) - 1.0)

        log_row = {
            "epoch": ep,
            "train_loss": round(float(tr_loss), 5),
            "train_acc_pct": round(float(tr_acc), 2),
            "train_domain_acc_pct": round(float(tr_dom_acc), 2) if num_domains > 0 else None,
            "val_loss": round(float(va_loss), 5),
            "val_acc_pct": round(float(va_acc), 2),
            "val_domain_acc_pct": round(float(va_dom_acc), 2) if num_domains > 0 else None,
            "lambda_range_in_epoch": [round(lam_start, 4), round(lam_end, 4)] if num_domains > 0 else [0.0, 0.0],
            "train_sec": round(tr_sec, 2),
            "val_sec": round(va_sec, 2),
        }
        epoch_logs.append(log_row)
        print(f"[{arm_name} Ep {ep}/{epochs}] {json.dumps(log_row)}", flush=True)

        payload = {
            "epoch": ep,
            "arm": arm_name,
            "num_classes": 301,
            "num_domains": num_domains,
            "val_acc": float(va_acc),
            "model_state_dict": model.state_dict(),
        }
        torch.save(payload, last_path)
        if va_acc > best_val_acc:
            best_val_acc = float(va_acc)
            torch.save(payload, best_path)

    return best_path, last_path, epoch_logs


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    cfg = get_config()
    device = cfg.hardware.torch_device
    torch.set_num_threads(cfg.hardware.num_threads)

    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    full_ds = ISLDataset(augment=False, min_samples=2, oversample=False, neg_root=neg_root)
    n_total = len(full_ds)
    n_h5 = full_ds.num_hdf5_samples
    reject_idx = full_ds.class_to_idx.get("__reject__", 300)
    labels = np.array([_sample_label(s) for s in full_ds.samples], dtype=np.int64)

    with h5py.File(full_ds.h5_path, "r") as f:
        h5_domain_map = json.loads(f["domain_names"][()])
        h5_domains_arr = f["domains"][:].astype(np.int64)

    domain_names = [None] * len(h5_domain_map)
    for k, v in h5_domain_map.items():
        domain_names[v] = k

    canonical_domains_arr = np.empty(n_total, dtype=np.int64)
    canonical_domains_arr[:n_h5] = h5_domains_arr
    for idx in range(n_h5, n_total):
        fname = os.path.basename(full_ds.samples[idx][0])
        canonical_domains_arr[idx] = h5_domain_map[canonical_domain_from_filename_strict(fname)]

    train_idx, val_idx = _disjoint_stratified_split(
        full_ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )
    max_cos_val = compute_max_same_class_cos_sim_val(full_ds, labels, train_idx, val_idx, reject_idx)

    train_ds = _DomainFixedBalancedAugSubset(full_ds, train_idx.tolist(), canonical_domains_arr)
    val_ds = _DomainFixedPlainSubset(full_ds, val_idx.tolist(), canonical_domains_arr)
    train_plain_ds = _DomainFixedPlainSubset(full_ds, train_idx.tolist(), canonical_domains_arr)

    class_weights = _compute_inverse_class_weights(
        labels[train_idx], full_ds.num_classes, reject_idx=reject_idx, reject_multiplier=50.0
    )

    epochs = 3
    seed = cfg.training.random_seed        # 42
    lr = cfg.training.learning_rate        # 0.0003
    wd = cfg.training.weight_decay         # 1e-4
    bs = cfg.training.batch_size           # 8
    ls = cfg.training.label_smoothing      # 0.05
    base_ckpt = "models/model.pth"

    nodann_best, nodann_last, nodann_logs = run_single_arm(
        "NODANN", 0, epochs, seed, lr, wd, base_ckpt, train_ds, val_ds, class_weights, ls, bs, device
    )
    dann_best, dann_last, dann_logs = run_single_arm(
        "DANN", 4, epochs, seed, lr, wd, base_ckpt, train_ds, val_ds, class_weights, ls, bs, device
    )

    # Fast batched evaluation (batch_size=512) for Baseline, NODANN (last & best), and DANN (last & best)
    val_eval_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)
    train_probe_loader = DataLoader(train_plain_ds, batch_size=512, shuffle=False, num_workers=0)
    y_val = labels[val_idx]
    d_val = canonical_domains_arr[val_idx]
    d_train = canonical_domains_arr[train_idx]

    def load_and_eval(ckpt_p: str, n_dom: int) -> dict:
        m = SignLanguageGRU(num_classes=301, num_domains=n_dom).to(device)
        c = torch.load(ckpt_p, map_location=device, weights_only=False)
        m.load_state_dict(c.get("model_state_dict", c), strict=True)
        return evaluate_checkpoint_full(
            m, val_eval_loader, train_probe_loader, y_val, d_val, d_train, max_cos_val, domain_names, reject_idx, device
        )

    summary = {
        "experiment": "task_d2_3epoch_dann_vs_nodann_finetune",
        "preliminary_disclaimer": (
            "PRELIMINARY RESULT: 3-epoch fine-tune from models/model.pth; per-source non-webcam held-out "
            "counts are tiny (cvae=119, unknown=304, MVI=321). Report any difference (including a null result) as preliminary."
        ),
        "epochs": epochs,
        "seed": seed,
        "learning_rate": lr,
        "nodann_epoch_logs": nodann_logs,
        "dann_epoch_logs": dann_logs,
        "evaluations": {
            "baseline_model_pth": load_and_eval(base_ckpt, 0),
            "nodann_epoch3_last": load_and_eval(nodann_last, 0),
            "nodann_best_val": load_and_eval(nodann_best, 0),
            "dann_epoch3_last": load_and_eval(dann_last, 4),
            "dann_best_val": load_and_eval(dann_best, 4),
        },
        "total_wall_time_sec": round(time.perf_counter() - t0, 2),
    }
    def _np_default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

    out_json = os.path.join(OUT_DIR, "dann_finetune_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_np_default)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
