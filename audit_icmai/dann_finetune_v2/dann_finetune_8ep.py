"""
Task D2 v2: Controlled 8-Epoch Fine-Tune from models/model.pth — NODANN vs. Class-Weighted DANN.
Writes ONLY under audit_icmai/dann_finetune_v2/; zero edits to src/ or models/.

Changes from audit_icmai/dann_finetune/dann_finetune_3ep.py:
  1. Domain loss: nn.CrossEntropyLoss(weight=domain_class_weights) with inverse-frequency weights
     computed from the train split (w_d = N_train / (4 * count_d)). Chosen over balanced domain
     sampling so NODANN and DANN share the exact same sign-balanced training distribution and
     batch order (seed=42), while preventing majority-class (97.36% webcam) collapse.
  2. 8 epochs per run; validate only at epochs 4 and 8 to save time.
     Logs the domain discriminator's balanced accuracy and per-domain recall EVERY epoch (1..8).
  3. Two sequential runs: NODANN (num_domains=0) first, then DANN (num_domains=4), same seed=42,
     lr=0.0003, batch_size=8, and 65,659 / 28,139 split.
  4. Timing guard: prints Epoch 1 duration right after NODANN Epoch 1 and STOPS immediately if
     projected total wall-clock (16 train epochs + 4 val passes + post-eval) exceeds 6.0 hours.
  5. Full evaluation: all 28,139 held-out, sim < 0.95, sim < 0.90, per-source with counts,
     stem-disjoint (strip_to_root_clip_id) reject recall/precision/300/301, and post-finetune
     128-D domain-decodability linear probe.
"""
import os
import sys
import json
import time
import random
import hashlib
from collections import Counter, defaultdict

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
    mixup_data,
    USE_MIXUP,
    MIXUP_ALPHA,
    MIXUP_PROB,
    GRAD_CLIP,
)
from audit_icmai.dann_finetune.dann_finetune_3ep import (
    canonical_domain_from_filename_strict,
    _DomainFixedBalancedAugSubset,
    _DomainFixedPlainSubset,
    reset_all_seeds,
    compute_max_same_class_cos_sim_val,
    subset_metrics,
)
from audit_icmai.task_a_leakage_controlled import strip_to_root_clip_id


OUT_DIR = os.path.join("audit_icmai", "dann_finetune_v2")


def _np_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def domain_recall_stats(dom_true: np.ndarray, dom_pred: np.ndarray, domain_names: list) -> dict:
    bal_acc = float(balanced_accuracy_score(dom_true, dom_pred))
    overall_acc = float(accuracy_score(dom_true, dom_pred))
    _, rec, _, sup = precision_recall_fscore_support(
        dom_true, dom_pred, labels=np.arange(len(domain_names)), zero_division=0
    )
    return {
        "balanced_acc_pct": round(bal_acc * 100.0, 2),
        "overall_acc_pct": round(overall_acc * 100.0, 2),
        "per_domain_recall_pct": {
            domain_names[i]: round(float(rec[i]) * 100.0, 2) for i in range(len(domain_names))
        },
        "per_domain_counts": {
            domain_names[i]: int(sup[i]) for i in range(len(domain_names))
        },
    }


def train_one_epoch_tracked(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    domain_names: list,
    use_mixup: bool = True,
    domain_criterion: nn.Module = None,
    epoch: int = 1,
    total_epochs: int = 8,
) -> dict:
    """
    Exact match to src/training/train.py:525-611, additionally recording domain discriminator
    predictions so balanced accuracy and per-domain recall are logged every epoch.
    """
    model.train()
    running_loss = 0.0
    running_dom_loss = 0.0
    correct = 0.0
    total = 0

    dom_true_list = []
    dom_pred_list = []

    total_steps = len(loader)
    for i, (sequences, proximity, labels, weights, domains) in enumerate(loader):
        sequences = sequences.to(device)
        proximity = proximity.to(device)
        labels = labels.to(device)
        weights = weights.to(device)
        domains = domains.to(device)

        optimizer.zero_grad()

        # Exact GRL lambda schedule from src/training/train.py:553-554
        p = float(epoch - 1 + i / total_steps) / total_epochs
        lambda_val = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0

        if use_mixup and USE_MIXUP and np.random.rand() < MIXUP_PROB:
            mixed_x, y_a, y_b, lam = mixup_data(sequences, labels, alpha=MIXUP_ALPHA)
            outputs = model(mixed_x, proximity=proximity, lambda_val=lambda_val)
            sign_logits = outputs["sign_logits"]
            loss_a = criterion(sign_logits, y_a)
            loss_b = criterion(sign_logits, y_b)
            per_sample = lam * loss_a + (1.0 - lam) * loss_b
            sign_loss = (per_sample * weights).mean()

            domain_loss = 0.0
            if domain_criterion is not None and outputs["domain_logits"] is not None:
                domain_loss = domain_criterion(outputs["domain_logits"], domains)
                running_dom_loss += float(domain_loss.item()) * sequences.size(0)
                dom_true_list.append(domains.detach().cpu().numpy())
                dom_pred_list.append(outputs["domain_logits"].detach().argmax(dim=1).cpu().numpy())

            loss = sign_loss + domain_loss

            preds = sign_logits.argmax(dim=1)
            correct += (
                lam * (preds == y_a).float().sum().item()
                + (1.0 - lam) * (preds == y_b).float().sum().item()
            )
        else:
            outputs = model(sequences, proximity=proximity, lambda_val=lambda_val)
            sign_logits = outputs["sign_logits"]
            per_sample = criterion(sign_logits, labels)
            sign_loss = (per_sample * weights).mean()

            domain_loss = 0.0
            if domain_criterion is not None and outputs["domain_logits"] is not None:
                domain_loss = domain_criterion(outputs["domain_logits"], domains)
                running_dom_loss += float(domain_loss.item()) * sequences.size(0)
                dom_true_list.append(domains.detach().cpu().numpy())
                dom_pred_list.append(outputs["domain_logits"].detach().argmax(dim=1).cpu().numpy())

            loss = sign_loss + domain_loss

            preds = sign_logits.argmax(dim=1)
            correct += (preds == labels).sum().item()

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        running_loss += sign_loss.item() * sequences.size(0)
        total += labels.size(0)

    out = {
        "train_sign_loss": round(running_loss / total, 5),
        "train_sign_acc_pct": round(100.0 * correct / total, 2),
        "train_domain_loss": round(running_dom_loss / total, 5) if domain_criterion is not None else None,
        "train_domain_metrics": None,
    }
    if dom_true_list:
        dt = np.concatenate(dom_true_list)
        dp = np.concatenate(dom_pred_list)
        out["train_domain_metrics"] = domain_recall_stats(dt, dp, domain_names)
    return out


@torch.no_grad()
def validate_tracked(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    domain_names: list,
    domain_criterion: nn.Module = None,
) -> dict:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    dom_true_list = []
    dom_pred_list = []

    for sequences, proximity, labels, weights, domains in loader:
        sequences = sequences.to(device)
        proximity = proximity.to(device)
        labels = labels.to(device)
        weights = weights.to(device)
        domains = domains.to(device)

        outputs = model(sequences, proximity=proximity)
        sign_logits = outputs["sign_logits"]
        per_sample = criterion(sign_logits, labels)
        loss = (per_sample * weights).mean()

        running_loss += loss.item() * sequences.size(0)
        preds = sign_logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if domain_criterion is not None and outputs["domain_logits"] is not None:
            dom_true_list.append(domains.cpu().numpy())
            dom_pred_list.append(outputs["domain_logits"].argmax(dim=1).cpu().numpy())

    out = {
        "val_sign_loss": round(running_loss / total, 5),
        "val_sign_acc_pct": round(100.0 * correct / total, 2),
        "val_domain_metrics": None,
    }
    if dom_true_list:
        dt = np.concatenate(dom_true_list)
        dp = np.concatenate(dom_pred_list)
        out["val_domain_metrics"] = domain_recall_stats(dt, dp, domain_names)
    return out


def compute_stem_disjoint_root_mask(
    ds: ISLDataset,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    proc_dir: str,
) -> tuple[np.ndarray, int]:
    """Exact stem-disjoint (class, root_clip_id) mask from audit_icmai/task_a_leakage_controlled.py:219-316."""
    n_total = len(ds)
    n_h5 = int(ds.num_hdf5_samples)
    sample_filenames = [None] * n_total
    for idx in range(n_h5, n_total):
        sample_filenames[idx] = os.path.basename(ds.samples[idx][0])

    train_by_cls = defaultdict(list)
    val_by_cls = defaultdict(list)
    for idx in train_idx:
        train_by_cls[int(labels[idx])].append(int(idx))
    for idx in val_idx:
        val_by_cls[int(labels[idx])].append(int(idx))

    proc_del_dir = os.path.join(os.path.dirname(proc_dir), "processed_del")
    matched_h5 = 0
    with h5py.File(ds.h5_path, "r") as h5_f:
        h5_feats = h5_f["features"]
        for c_idx in range(300):
            cls_name = ds.classes[c_idx]
            c_indices = sorted(train_by_cls[c_idx] + val_by_cls[c_idx])
            if not c_indices:
                continue
            hash_to_names = defaultdict(list)
            for root_cand in (proc_dir, proc_del_dir):
                c_dir = os.path.join(root_cand, cls_name)
                if not os.path.isdir(c_dir):
                    continue
                for fn in sorted(os.listdir(c_dir)):
                    if not fn.endswith(".npy"):
                        continue
                    fp = os.path.join(c_dir, fn)
                    try:
                        arr = np.load(fp).astype(np.float32)
                        if arr.shape[1] > 506:
                            arr = arr[:, :506]
                        elif arr.shape[1] < 506:
                            arr = np.concatenate(
                                [arr, np.zeros((arr.shape[0], 506 - arr.shape[1]), dtype=np.float32)], axis=1
                            )
                        h = hashlib.sha256(arr.tobytes()).hexdigest()
                        hash_to_names[h].append(fn)
                    except Exception:
                        pass

            lo, hi = min(c_indices), max(c_indices)
            slab = h5_feats[lo:hi + 1]
            used_ptr = defaultdict(int)
            for idx in c_indices:
                arr_h5 = slab[idx - lo].astype(np.float32)
                h = hashlib.sha256(arr_h5.tobytes()).hexdigest()
                cands = hash_to_names.get(h, [])
                if cands:
                    ptr = used_ptr[h]
                    chosen = cands[ptr] if ptr < len(cands) else cands[0]
                    used_ptr[h] += 1
                    sample_filenames[idx] = chosen
                    matched_h5 += 1

    train_stems = set()
    for ti in train_idx:
        ti = int(ti)
        fn = sample_filenames[ti]
        if fn is not None:
            train_stems.add((int(labels[ti]), strip_to_root_clip_id(fn)))

    mask_b = np.zeros(len(val_idx), dtype=bool)
    for pos, vi in enumerate(val_idx):
        vi = int(vi)
        fn = sample_filenames[vi]
        if fn is not None and (int(labels[vi]), strip_to_root_clip_id(fn)) not in train_stems:
            mask_b[pos] = True
    return mask_b, matched_h5


def evaluate_checkpoint_full_v2(
    model: SignLanguageGRU,
    val_eval_loader: DataLoader,
    train_probe_loader: DataLoader,
    y_val: np.ndarray,
    d_val: np.ndarray,
    d_train: np.ndarray,
    max_cos_val: np.ndarray,
    mask_stem_disjoint: np.ndarray,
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
    probe_stats = domain_recall_stats(d_val, d_pred_val, domain_names)

    per_source = {}
    for d_i, d_name in enumerate(domain_names):
        m = (d_val == d_i)
        per_source[d_name] = subset_metrics(y_val[m], y_pred[m], reject_idx)

    return {
        "heldout_all_28139": subset_metrics(y_val, y_pred, reject_idx),
        "leakage_controlled_cos_lt_0_95": subset_metrics(y_val[max_cos_val < 0.95], y_pred[max_cos_val < 0.95], reject_idx),
        "leakage_controlled_cos_lt_0_90": subset_metrics(y_val[max_cos_val < 0.90], y_pred[max_cos_val < 0.90], reject_idx),
        "stem_disjoint_root_13165": subset_metrics(y_val[mask_stem_disjoint], y_pred[mask_stem_disjoint], reject_idx),
        "per_source_heldout": per_source,
        "post_finetune_domain_decodability_probe": {
            **probe_stats,
            "tag": "MEASURED",
        },
    }


def run_arm_8ep(
    arm_name: str,
    num_domains: int,
    epochs: int,
    val_epochs: set,
    seed: int,
    lr: float,
    weight_decay: float,
    base_ckpt_path: str,
    train_ds: _DomainFixedBalancedAugSubset,
    val_ds: _DomainFixedPlainSubset,
    class_weights: torch.Tensor,
    domain_weights: torch.Tensor,
    label_smoothing: float,
    batch_size: int,
    domain_names: list,
    device: torch.device,
    check_6h_guard_after_ep1: bool = False,
) -> tuple[str, str, list, bool]:
    reset_all_seeds(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=False)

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
    domain_criterion = nn.CrossEntropyLoss(weight=domain_weights.to(device)) if num_domains > 0 else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_acc = -1.0
    best_path = os.path.join(OUT_DIR, f"{arm_name.lower()}_best.pth")
    last_path = os.path.join(OUT_DIR, f"{arm_name.lower()}_last.pth")
    epoch_logs = []

    print(f"\n=== Starting {arm_name} (num_domains={num_domains}, epochs={epochs}, val_epochs={sorted(val_epochs)}, lr={lr}, seed={seed}) ===", flush=True)
    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        tr_stats = train_one_epoch_tracked(
            model, train_loader, criterion, optimizer, device, domain_names,
            use_mixup=True, domain_criterion=domain_criterion,
            epoch=ep, total_epochs=epochs,
        )
        tr_sec = time.perf_counter() - t_ep

        va_stats = None
        va_sec = 0.0
        if ep in val_epochs:
            t_va = time.perf_counter()
            va_stats = validate_tracked(model, val_loader, criterion, device, domain_names, domain_criterion=domain_criterion)
            va_sec = time.perf_counter() - t_va

        p_start = float(ep - 1) / epochs
        p_end = float(ep) / epochs
        lam_start = float(2.0 / (1.0 + np.exp(-10.0 * p_start)) - 1.0)
        lam_end = float(2.0 / (1.0 + np.exp(-10.0 * p_end)) - 1.0)

        log_row = {
            "epoch": ep,
            **tr_stats,
            "val_sign_loss": va_stats["val_sign_loss"] if va_stats else None,
            "val_sign_acc_pct": va_stats["val_sign_acc_pct"] if va_stats else None,
            "val_domain_metrics": va_stats["val_domain_metrics"] if va_stats else None,
            "lambda_range_in_epoch": [round(lam_start, 4), round(lam_end, 4)] if num_domains > 0 else [0.0, 0.0],
            "train_sec": round(tr_sec, 2),
            "train_min": round(tr_sec / 60.0, 2),
            "val_sec": round(va_sec, 2),
        }
        epoch_logs.append(log_row)
        print(f"[{arm_name} Ep {ep}/{epochs}] {json.dumps(log_row)}", flush=True)

        payload = {
            "epoch": ep,
            "arm": arm_name,
            "num_classes": 301,
            "num_domains": num_domains,
            "val_acc": float(va_stats["val_sign_acc_pct"]) if va_stats else None,
            "model_state_dict": model.state_dict(),
        }
        torch.save(payload, last_path)
        if va_stats and va_stats["val_sign_acc_pct"] > best_val_acc:
            best_val_acc = float(va_stats["val_sign_acc_pct"])
            torch.save(payload, best_path)

        # Save incremental log after each epoch so progress is never lost
        with open(os.path.join(OUT_DIR, f"{arm_name.lower()}_epoch_logs.json"), "w", encoding="utf-8") as lf:
            json.dump(epoch_logs, lf, indent=2, default=_np_default)

        if check_6h_guard_after_ep1 and ep == 1:
            # Projected total: 16 train epochs (8 NODANN + 8 DANN) + ~600s for 4 batched val passes + final eval
            projected_total_sec = 16.0 * tr_sec + 600.0
            projected_total_hours = projected_total_sec / 3600.0
            print(
                f"[6H TIMING GUARD] Ep 1 train time = {tr_sec:.1f}s ({tr_sec/60.0:.2f} min) | "
                f"Projected total (16 train epochs + eval) = {projected_total_hours:.2f} hours (limit = 6.00 hours)",
                flush=True,
            )
            if projected_total_hours > 6.0:
                print("[6H TIMING GUARD] EXCEEDS 6.0 HOURS — STOPPING IMMEDIATELY as requested.", flush=True)
                stop_payload = {
                    "stopped_early": True,
                    "reason": "Projected total exceeded 6.0 hours after NODANN Epoch 1",
                    "ep1_train_sec": round(tr_sec, 2),
                    "ep1_train_min": round(tr_sec / 60.0, 2),
                    "projected_total_hours": round(projected_total_hours, 2),
                    "nodann_epoch_logs": epoch_logs,
                    "tag": "MEASURED",
                }
                with open(os.path.join(OUT_DIR, "stopped_early_timing.json"), "w", encoding="utf-8") as sf:
                    json.dump(stop_payload, sf, indent=2, default=_np_default)
                return best_path, last_path, epoch_logs, True

    return best_path, last_path, epoch_logs, False


class _RamAwareDomainSubset(_DomainFixedBalancedAugSubset):
    """Same exact samples/augment/domains as _DomainFixedBalancedAugSubset, optionally backed by RAM cache."""
    def __init__(self, parent: ISLDataset, indices: list, canonical_domains_arr: np.ndarray, h5_ram=None, npy_ram=None):
        super().__init__(parent, indices, canonical_domains_arr)
        self.h5_ram = h5_ram
        self.npy_ram = npy_ram

    def __getitem__(self, idx):
        real_idx = self.balanced_indices[idx]
        fpath, label, weight, _ = self.parent.samples[real_idx]
        domain_idx = int(self.canonical_domains_arr[real_idx])
        n_h5 = getattr(self.parent, "num_hdf5_samples", 0)
        if getattr(self.parent, "use_hdf5", False) and real_idx < n_h5:
            if self.h5_ram is not None:
                seq = self.h5_ram[real_idx].copy()
            else:
                self.parent._ensure_open()
                seq = self.parent.h5["features"][real_idx].copy()
        else:
            if self.npy_ram is not None and real_idx in self.npy_ram:
                seq = self.npy_ram[real_idx].copy()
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


class _RamAwarePlainSubset(_DomainFixedPlainSubset):
    """Same exact samples/domains as _DomainFixedPlainSubset, optionally backed by RAM cache."""
    def __init__(self, parent: ISLDataset, indices: list, canonical_domains_arr: np.ndarray, h5_ram=None, npy_ram=None):
        super().__init__(parent, indices, canonical_domains_arr)
        self.h5_ram = h5_ram
        self.npy_ram = npy_ram

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        fpath, label, weight, _ = self.parent.samples[real_idx]
        domain_idx = int(self.canonical_domains_arr[real_idx])
        n_h5 = getattr(self.parent, "num_hdf5_samples", 0)
        if getattr(self.parent, "use_hdf5", False) and real_idx < n_h5:
            if self.h5_ram is not None:
                seq = self.h5_ram[real_idx].copy()
            else:
                self.parent._ensure_open()
                seq = self.parent.h5["features"][real_idx].copy()
        else:
            if self.npy_ram is not None and real_idx in self.npy_ram:
                seq = self.npy_ram[real_idx].copy()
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
    os.makedirs(OUT_DIR, exist_ok=True)
    old_stop = os.path.join(OUT_DIR, "stopped_early_timing.json")
    if os.path.exists(old_stop):
        os.remove(old_stop)
    t0 = time.perf_counter()
    cfg = get_config()
    device = cfg.hardware.torch_device
    torch.set_num_threads(cfg.hardware.num_threads)

    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    full_ds = ISLDataset(augment=False, min_samples=2, oversample=False, neg_root=neg_root)
    n_total = len(full_ds)
    n_h5 = int(full_ds.num_hdf5_samples)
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

    # RAM-aware preloading (only preload 3.64 GB HDF5 into RAM if >= 7.5 GB free; always cache 160 MB NPY negatives)
    h5_ram = None
    npy_ram = {}
    t_cache = time.perf_counter()
    for idx in range(n_h5, n_total):
        npy_ram[idx] = np.load(full_ds.samples[idx][0]).astype(np.float32)
    try:
        import psutil
        avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        avail_gb = 0.0
    if avail_gb >= 7.5:
        with h5py.File(full_ds.h5_path, "r") as f:
            h5_ram = f["features"][:]
        print(f"Preloaded full HDF5 ({h5_ram.nbytes / 1e9:.2f} GB) + {len(npy_ram)} NPYs into RAM in {time.perf_counter() - t_cache:.1f}s (avail_ram_before={avail_gb:.2f} GB)", flush=True)
    else:
        print(f"Preloaded {len(npy_ram)} NPY negatives into RAM in {time.perf_counter() - t_cache:.1f}s; keeping HDF5 on disk (avail_ram={avail_gb:.2f} GB)", flush=True)

    train_idx, val_idx = _disjoint_stratified_split(
        full_ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )

    # Compute inverse-frequency domain class weights from train split: w_d = N_train / (4 * count_d)
    train_domains = canonical_domains_arr[train_idx]
    dom_counts_train = np.bincount(train_domains, minlength=4).astype(np.float64)
    dom_weights_np = len(train_domains) / (4.0 * dom_counts_train)
    domain_weights = torch.tensor(dom_weights_np, dtype=torch.float32)
    print(
        "Inverse-frequency domain class weights (computed from 65,659 train split): "
        + json.dumps({domain_names[i]: {"train_count": int(dom_counts_train[i]), "weight": round(float(dom_weights_np[i]), 4)} for i in range(4)}),
        flush=True,
    )

    train_ds = _RamAwareDomainSubset(full_ds, train_idx.tolist(), canonical_domains_arr, h5_ram=h5_ram, npy_ram=npy_ram)
    val_ds = _RamAwarePlainSubset(full_ds, val_idx.tolist(), canonical_domains_arr, h5_ram=h5_ram, npy_ram=npy_ram)
    train_plain_ds = _RamAwarePlainSubset(full_ds, train_idx.tolist(), canonical_domains_arr, h5_ram=h5_ram, npy_ram=npy_ram)

    class_weights = _compute_inverse_class_weights(
        labels[train_idx], full_ds.num_classes, reject_idx=reject_idx, reject_multiplier=50.0
    )

    epochs = 8
    val_epochs = {4, 8}
    seed = cfg.training.random_seed        # 42
    lr = cfg.training.learning_rate        # 0.0003
    wd = cfg.training.weight_decay         # 1e-4
    bs = cfg.training.batch_size           # 8
    ls = cfg.training.label_smoothing      # 0.05
    base_ckpt = "models/model.pth"

    # Run 1: NODANN control first (user approved Option 3: full 8 epochs, cold-start guard lifted)
    nodann_best, nodann_last, nodann_logs, stopped = run_arm_8ep(
        "NODANN", 0, epochs, val_epochs, seed, lr, wd, base_ckpt,
        train_ds, val_ds, class_weights, domain_weights, ls, bs, domain_names, device,
        check_6h_guard_after_ep1=False,
    )
    if stopped:
        return

    # Run 2: Class-weighted DANN
    dann_best, dann_last, dann_logs, _ = run_arm_8ep(
        "DANN", 4, epochs, val_epochs, seed, lr, wd, base_ckpt,
        train_ds, val_ds, class_weights, domain_weights, ls, bs, domain_names, device,
        check_6h_guard_after_ep1=False,
    )

    # Full Evaluation (cosine subsets + stem-disjoint + per-source + post-finetune domain probe)
    print("\nComputing cosine similarity and stem-disjoint masks for full evaluation...", flush=True)
    max_cos_val = compute_max_same_class_cos_sim_val(full_ds, labels, train_idx, val_idx, reject_idx)
    mask_stem_disjoint, matched_h5 = compute_stem_disjoint_root_mask(full_ds, labels, train_idx, val_idx, cfg.paths.processed_dir)

    val_eval_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)
    train_probe_loader = DataLoader(train_plain_ds, batch_size=512, shuffle=False, num_workers=0)
    y_val = labels[val_idx]
    d_val = canonical_domains_arr[val_idx]
    d_train = canonical_domains_arr[train_idx]

    def load_and_eval(ckpt_p: str, n_dom: int) -> dict:
        m = SignLanguageGRU(num_classes=301, num_domains=n_dom).to(device)
        c = torch.load(ckpt_p, map_location=device, weights_only=False)
        m.load_state_dict(c.get("model_state_dict", c), strict=True)
        return evaluate_checkpoint_full_v2(
            m, val_eval_loader, train_probe_loader, y_val, d_val, d_train,
            max_cos_val, mask_stem_disjoint, domain_names, reject_idx, device
        )

    summary = {
        "experiment": "task_d2_v2_8epoch_class_weighted_dann_vs_nodann_finetune",
        "preliminary_disclaimer": (
            "PRELIMINARY RESULT: 8-epoch fine-tune from models/model.pth; non-webcam held-out counts are tiny "
            "(cvae=119, unknown=304, MVI=321). Report any difference (including a null result) as preliminary."
        ),
        "domain_loss_choice_rationale": (
            "Chose nn.CrossEntropyLoss(weight=inverse_frequency_domain_weights) computed from the 65,659 train split "
            "(w_d = N_train / (4 * count_d)) rather than balanced domain sampling, so NODANN and DANN share the exact "
            "same sign-balanced training distribution and batch order (seed=42) without 250x oversampling of cvae signs."
        ),
        "domain_class_weights_train": {
            domain_names[i]: {"train_count": int(dom_counts_train[i]), "weight": round(float(dom_weights_np[i]), 4), "tag": "MEASURED"}
            for i in range(4)
        },
        "config": {
            "epochs": epochs,
            "val_epochs": sorted(val_epochs),
            "seed": seed,
            "learning_rate": lr,
            "batch_size": bs,
            "hdf5_sha256_matched_for_stem_disjoint": matched_h5,
            "tag": "STATED",
        },
        "nodann_epoch_logs": nodann_logs,
        "dann_epoch_logs": dann_logs,
        "evaluations": {
            "baseline_model_pth": load_and_eval(base_ckpt, 0),
            "nodann_epoch8_last": load_and_eval(nodann_last, 0),
            "nodann_best_val": load_and_eval(nodann_best, 0),
            "dann_epoch8_last": load_and_eval(dann_last, 4),
            "dann_best_val": load_and_eval(dann_best, 4),
        },
        "total_wall_time_sec": {"value": round(time.perf_counter() - t0, 2), "tag": "MEASURED"},
    }

    out_json = os.path.join(OUT_DIR, "dann_finetune_v2_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=_np_default)
    print(f"Saved {out_json} in {summary['total_wall_time_sec']['value']}s", flush=True)


if __name__ == "__main__":
    main()
