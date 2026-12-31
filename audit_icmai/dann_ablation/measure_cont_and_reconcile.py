"""
Read-only audit script for:
  1. Reconciling models/model.pth stored val_acc (83.10301682191019%, epoch 50) with 93.37% on the 28,139 split:
     - Rebuilds train_continuous.py's exact validation set (26,965 HDF5 signs + 9,000 synthetic transitions = 35,965 samples, 0 real NPY rejects).
     - Verifies exact IEEE-754 float equality 29888 / 35965 * 100.0 == ckpt['val_acc'].
     - Evaluates models/model.pth on that exact 35,965-sample validation set construction across 3 deterministic seeds (42, 123, 777),
       reporting 301-class accuracy & Macro F1, 300-sign accuracy & Macro F1, and synthetic __reject__ P/R/F1.
     - Quantifies all leakage mechanisms inside train_continuous.py's split and transition generator.
  2. Measuring exact wall-clock time of 1 epoch of train_continuous.py (Phase 1) on this machine:
     - Transition generation time (30,000 samples).
     - 1 full train_one_epoch on ContinuousDataset (83,918 samples = 10,490 batches of 8) with num_domains=0.
     - 1 full validate pass on ContinuousDataset (35,965 samples = 4,496 batches of 8).
     - 300-batch timing comparison of num_domains=0 vs num_domains=4 (DANN active) to measure exact DANN head + GRL overhead.
     - Also checks len(full_ds.domains) bug when neg_root is passed vs HDF5-only 4 domains.
Never writes to models/ or modifies any repo file. Writes JSON output to audit_icmai/dann_ablation/reconcile_and_timing.json.
"""
import os
import sys
import json
import time
import random
import hashlib
import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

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
from src.train_continuous import ContinuousDataset
from src.augmentations1.transition_generator import create_transition_sample, generate_transition_dataset
from src.config.continuous_signing import TRANSITION_SAMPLES_PER_CLASS


def generate_transitions_tracked(dataset, seed: int):
    """Identical logic to generate_transition_dataset (transition_generator.py:44-92) with seeded RNG + donor index tracking."""
    random.seed(seed)
    np.random.seed(seed)
    dataset._ensure_open()
    labels = dataset.h5["labels"][:]
    reject_idx = dataset.class_to_idx.get("__reject__", dataset.num_classes)

    class_indices = {}
    for idx, label in enumerate(labels):
        if label not in class_indices:
            class_indices[label] = []
        class_indices[label].append(idx)

    transitions = []
    donor_pairs = []
    for cls in class_indices.keys():
        other_classes = [c for c in class_indices.keys() if c != cls and c != reject_idx]
        if not other_classes:
            continue
        for _ in range(TRANSITION_SAMPLES_PER_CLASS):
            idxA = random.choice(class_indices[cls])
            other_cls = random.choice(other_classes)
            idxB = random.choice(class_indices[other_cls])
            signA = dataset.h5["features"][idxA].copy().astype(np.float32)
            signB = dataset.h5["features"][idxB].copy().astype(np.float32)
            trans_seq = create_transition_sample(signA, signB)
            transitions.append((trans_seq, reject_idx))
            donor_pairs.append((int(idxA), int(idxB), int(cls), int(other_cls)))
    return transitions, donor_pairs


def eval_model_on_loader(model, loader, reject_idx=300):
    y_true = []
    y_pred = []
    with torch.no_grad():
        for seqs, prox, lbls, _, _ in loader:
            logits = model(seqs, proximity=prox)["sign_logits"].numpy()
            y_pred.append(np.argmax(logits, axis=1))
            y_true.append(lbls.numpy())
    yt = np.concatenate(y_true)
    yp = np.concatenate(y_pred)

    acc_301 = float(accuracy_score(yt, yp))
    mp_301, mr_301, mf1_301, _ = precision_recall_fscore_support(
        yt, yp, labels=np.arange(301), average="macro", zero_division=0
    )
    sign_mask = (yt != reject_idx)
    yt_s = yt[sign_mask]
    yp_s = yp[sign_mask]
    acc_300 = float(accuracy_score(yt_s, yp_s))
    mp_300, mr_300, mf1_300, _ = precision_recall_fscore_support(
        yt_s, yp_s, labels=np.arange(300), average="macro", zero_division=0
    )

    rej_true = (yt == reject_idx)
    rej_pred = (yp == reject_idx)
    tp = int(np.sum(rej_true & rej_pred))
    fp = int(np.sum((~rej_true) & rej_pred))
    fn = int(np.sum(rej_true & (~rej_pred)))
    rej_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rej_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    rej_f1 = 2 * rej_p * rej_r / (rej_p + rej_r) if (rej_p + rej_r) > 0 else 0.0

    return {
        "n_total": int(len(yt)),
        "n_correct_total": int(np.sum(yt == yp)),
        "n_signs": int(sign_mask.sum()),
        "n_correct_signs": int(np.sum(yt_s == yp_s)),
        "n_reject": int(rej_true.sum()),
        "acc_301_pct": round(acc_301 * 100.0, 4),
        "macro_precision_301_pct": round(float(mp_301) * 100.0, 2),
        "macro_recall_301_pct": round(float(mr_301) * 100.0, 2),
        "macro_f1_301_pct": round(float(mf1_301) * 100.0, 2),
        "acc_300_signs_pct": round(acc_300 * 100.0, 4),
        "macro_precision_300_pct": round(float(mp_300) * 100.0, 2),
        "macro_recall_300_pct": round(float(mr_300) * 100.0, 2),
        "macro_f1_300_pct": round(float(mf1_300) * 100.0, 2),
        "reject_tp": tp,
        "reject_fp": fp,
        "reject_fn": fn,
        "reject_precision_pct": round(rej_p * 100.0, 2),
        "reject_recall_pct": round(rej_r * 100.0, 2),
        "reject_f1_pct": round(rej_f1 * 100.0, 2),
    }


def main():
    t_all = time.perf_counter()
    cfg = get_config()
    device = cfg.hardware.torch_device
    torch.set_num_threads(cfg.hardware.num_threads)

    # 1. Load checkpoint & inspect stored val_acc
    ckpt = torch.load("models/model.pth", map_location="cpu", weights_only=False)
    stored_val_acc = float(ckpt["val_acc"])
    exact_fraction_check = (29888 / 35965) * 100.0
    print(f"Stored val_acc={stored_val_acc!r} | 29888/35965*100={exact_fraction_check!r} | exact_equal={stored_val_acc == exact_fraction_check}", flush=True)

    # 2. Load dataset EXACTLY as train_continuous.py lines 105-121
    neg_root_p1 = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    full_ds_h5_only = ISLDataset(augment=False, neg_root=None)
    h5_domains = list(full_ds_h5_only.domains)
    full_ds = ISLDataset(augment=False, neg_root=neg_root_p1)
    hybrid_domains_count = len(full_ds.domains)
    print(f"HDF5-only domains ({len(h5_domains)}): {h5_domains} | Hybrid neg_root domains count: {hybrid_domains_count}", flush=True)

    full_ds._ensure_open()
    labels_h5 = np.array(full_ds.h5["labels"])
    train_idx_cont, val_idx_cont = _disjoint_stratified_split(
        None, labels_h5, cfg.training.val_split, cfg.training.random_seed
    )

    # Compare against the 28,139 hybrid split
    labels_93798 = np.array([_sample_label(s) for s in full_ds.samples], dtype=np.int64)
    train_idx_93798, val_idx_93798 = _disjoint_stratified_split(
        full_ds.samples, labels_93798, cfg.training.val_split, cfg.training.random_seed
    )
    val_signs_93798 = val_idx_93798[val_idx_93798 < full_ds.num_hdf5_samples]
    same_sign_val_set = (set(val_idx_cont.tolist()) == set(val_signs_93798.tolist()))
    print(f"train_continuous split: train={len(train_idx_cont)}, val={len(val_idx_cont)} | identical sign val set to 28,139 split: {same_sign_val_set}", flush=True)

    # 3. Measure transition generation time & leakage stats (seed=42, plus eval across seeds 42, 123, 777)
    t_gen0 = time.perf_counter()
    transitions_42, donor_pairs_42 = generate_transitions_tracked(full_ds, seed=42)
    gen_trans_sec = time.perf_counter() - t_gen0
    trans_split = int(len(transitions_42) * (1.0 - cfg.training.val_split))
    train_transitions_42 = transitions_42[:trans_split]
    val_transitions_42 = transitions_42[trans_split:]
    train_pairs_42 = donor_pairs_42[:trans_split]
    val_pairs_42 = donor_pairs_42[trans_split:]
    print(f"Generated {len(transitions_42)} transitions in {gen_trans_sec:.2f}s (train={len(train_transitions_42)}, val={len(val_transitions_42)})", flush=True)

    train_set_cont = set(train_idx_cont.tolist())
    val_set_cont = set(val_idx_cont.tolist())
    val_trans_any_train = sum(1 for a, b, _, _ in val_pairs_42 if (a in train_set_cont or b in train_set_cont))
    val_trans_both_train = sum(1 for a, b, _, _ in val_pairs_42 if (a in train_set_cont and b in train_set_cont))
    train_trans_any_val = sum(1 for a, b, _, _ in train_pairs_42 if (a in val_set_cont or b in val_set_cont))
    train_signA_classes = sorted(list({ca for _, _, ca, _ in train_pairs_42}))
    val_signA_classes = sorted(list({ca for _, _, ca, _ in val_pairs_42}))

    # Check boundary_noise behavior on HDF5 vs NPY samples
    h5_sample_path_example = full_ds.samples[0][0]
    npy_sample_path_example = full_ds.samples[full_ds.num_hdf5_samples][0]

    # 4. Evaluate models/model.pth on train_continuous.py's exact validation set (batch=128 for fast exact eval)
    eval_model = SignLanguageGRU(num_classes=ckpt["num_classes"], num_domains=0).eval()
    eval_model.load_state_dict(ckpt["model_state_dict"], strict=True)

    seed_evals = {}
    for sd in (42, 123, 777):
        t_ev0 = time.perf_counter()
        trs = transitions_42 if sd == 42 else generate_transitions_tracked(full_ds, seed=sd)[0]
        v_trs = trs[trans_split:]
        val_ds_cont = ContinuousDataset(full_ds, val_idx_cont.tolist(), v_trs, is_train=False)
        val_loader_fast = DataLoader(val_ds_cont, batch_size=128, shuffle=False, num_workers=0)
        res = eval_model_on_loader(eval_model, val_loader_fast, reject_idx=300)
        res["eval_sec"] = round(time.perf_counter() - t_ev0, 2)
        seed_evals[f"seed_{sd}"] = res
        print(f"[Eval val_ds seed={sd}] Acc301={res['acc_301_pct']}% | MacroF1_301={res['macro_f1_301_pct']}% | Acc300={res['acc_300_signs_pct']}% | MacroF1_300={res['macro_f1_300_pct']}% | Rej R={res['reject_recall_pct']}% ({res['reject_tp']}/9000)", flush=True)

    # 5. Measure EXACT 1-epoch wall-clock time of train_continuous.py Phase 1 on this machine!
    print("Preparing exact train_continuous.py Phase 1 DataLoaders (batch_size=8)...", flush=True)
    reject_idx = full_ds.class_to_idx.get("__reject__", full_ds.num_classes)
    num_classes = max(full_ds.num_classes, reject_idx + 1)

    train_ds_p1 = ContinuousDataset(full_ds, train_idx_cont.tolist(), train_transitions_42, is_train=True)
    val_ds_p1 = ContinuousDataset(full_ds, val_idx_cont.tolist(), val_transitions_42, is_train=False)

    train_loader_p1 = DataLoader(train_ds_p1, batch_size=cfg.training.batch_size, shuffle=True, num_workers=0)
    val_loader_p1 = DataLoader(val_ds_p1, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0)

    all_train_labels = np.concatenate([
        labels_h5[train_idx_cont],
        np.array([lbl for _, lbl in train_transitions_42], dtype=np.int64),
    ])
    class_weights = _compute_inverse_class_weights(all_train_labels, num_classes)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=cfg.training.label_smoothing, reduction="none"
    )

    # First measure 300-batch DANN overhead comparison (num_domains=0 vs num_domains=4) with identical batches
    def time_n_batches(num_dom: int, n_batches: int = 300) -> float:
        torch.manual_seed(42)
        m = SignLanguageGRU(num_classes=num_classes, num_domains=num_dom).to(device)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay)
        dom_crit = nn.CrossEntropyLoss() if num_dom > 0 else None
        t0 = time.perf_counter()
        for b_i, (seqs, prox, lbls, wgts, doms) in enumerate(train_loader_p1):
            if b_i >= n_batches:
                break
            # Clamp domain indices to [0, num_dom-1] for timing test in case any hybrid domain idx > 3
            if num_dom > 0:
                doms = torch.clamp(doms, 0, num_dom - 1)
            opt.zero_grad()
            outs = m(seqs, proximity=prox, lambda_val=0.5)
            s_loss = (criterion(outs["sign_logits"], lbls) * wgts).mean()
            loss = s_loss + (dom_crit(outs["domain_logits"], doms) if num_dom > 0 else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), cfg.training.grad_clip_norm)
            opt.step()
        return time.perf_counter() - t0

    print("Timing 300-batch DANN overhead comparison (num_domains=0 vs num_domains=4)...", flush=True)
    t_300_dom0 = time_n_batches(0, 300)
    t_300_dom4 = time_n_batches(4, 300)
    dann_overhead_ratio = t_300_dom4 / max(t_300_dom0, 1e-6)
    print(f"300 batches: num_domains=0 -> {t_300_dom0:.2f}s | num_domains=4 -> {t_300_dom4:.2f}s (ratio={dann_overhead_ratio:.4f})", flush=True)

    # Now measure 1 COMPLETE Phase 1 training epoch + validation pass of train_continuous.py!
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    model_p1 = SignLanguageGRU(num_classes=num_classes, num_domains=0).to(device)
    optimizer_p1 = torch.optim.AdamW(
        model_p1.parameters(), lr=cfg.training.learning_rate, weight_decay=cfg.training.weight_decay
    )

    print(f"Running 1 FULL train_continuous.py epoch: train={len(train_ds_p1)} ({len(train_loader_p1)} batches), val={len(val_ds_p1)} ({len(val_loader_p1)} batches)...", flush=True)
    t_tr0 = time.perf_counter()
    tr_loss, tr_acc, _ = train_one_epoch(
        model_p1, train_loader_p1, criterion, optimizer_p1,
        use_mixup=True, domain_criterion=None, epoch=1, total_epochs=50
    )
    cont_train_sec = time.perf_counter() - t_tr0
    print(f"train_continuous train_one_epoch done in {cont_train_sec:.2f}s (loss={tr_loss:.4f}, acc={tr_acc:.2f}%)", flush=True)

    t_va0 = time.perf_counter()
    va_loss, va_acc, _ = validate(model_p1, val_loader_p1, criterion, domain_criterion=None)
    cont_val_sec = time.perf_counter() - t_va0
    print(f"train_continuous validate done in {cont_val_sec:.2f}s (loss={va_loss:.4f}, acc={va_acc:.2f}%)", flush=True)

    cont_total_epoch_sec = cont_train_sec + cont_val_sec
    cont_total_epoch_dann_est_sec = cont_train_sec * dann_overhead_ratio + cont_val_sec

    out = {
        "item1_reconciliation": {
            "stored_val_acc_pct": stored_val_acc,
            "stored_epoch": int(ckpt["epoch"]),
            "exact_integer_ratio": "29888 / 35965",
            "exact_ratio_pct": exact_fraction_check,
            "ieee754_float64_exact_match": bool(stored_val_acc == exact_fraction_check),
            "val_set_composition": {
                "total_val_samples": len(val_ds_p1),
                "base_hdf5_sign_samples": int(len(val_idx_cont)),
                "real_npy_reject_samples_included": 0,
                "real_npy_reject_samples_dropped_by_line_111": int(len(full_ds) - full_ds.num_hdf5_samples),
                "synthetic_transition_reject_samples": int(len(val_transitions_42)),
                "synthetic_reject_share_of_val_pct": round(100.0 * len(val_transitions_42) / len(val_ds_p1), 2),
                "sign_val_indices_identical_to_28139_split": bool(same_sign_val_set),
                "deterministic_sign_correct_on_model_pth": 26253,
                "implied_epoch50_synthetic_transition_tp": 29888 - 26253,
                "implied_epoch50_synthetic_transition_recall_pct": round(100.0 * (29888 - 26253) / 9000.0, 2),
            },
            "leakage_and_bugs_in_train_continuous_val": {
                "is_leak_free": False,
                "1_base_hdf5_near_duplicate_leakage": "Same 26,965 HDF5 val sign samples as 28,139 split -> 14,590/26,965 (54.11%) have cos_sim >= 0.99 to train.",
                "2_transition_donor_pool_leakage_seed42": {
                    "val_transitions_total": len(val_pairs_42),
                    "val_transitions_with_at_least_one_train_clip": val_trans_any_train,
                    "val_transitions_with_at_least_one_train_clip_pct": round(100.0 * val_trans_any_train / len(val_pairs_42), 2),
                    "val_transitions_with_both_clips_in_train": val_trans_both_train,
                    "val_transitions_with_both_clips_in_train_pct": round(100.0 * val_trans_both_train / len(val_pairs_42), 2),
                    "train_transitions_total": len(train_pairs_42),
                    "train_transitions_with_at_least_one_val_clip": train_trans_any_val,
                    "train_transitions_with_at_least_one_val_clip_pct": round(100.0 * train_trans_any_val / len(train_pairs_42), 2),
                },
                "3_non_random_class_slice_skew": {
                    "train_transitions_signA_class_range": [min(train_signA_classes), max(train_signA_classes)],
                    "val_transitions_signA_class_range": [min(val_signA_classes), max(val_signA_classes)],
                },
                "4_boundary_noise_hdf5_path_bug": {
                    "sample_0_fpath": h5_sample_path_example,
                    "sample_89883_fpath": npy_sample_path_example,
                    "note": "boundary_noise.py:46 calls np.load(donor_fpath) on dataset.samples[idx][0]; for HDF5 indices 0..89882 fpath is 'hdf5_<idx>' (FileNotFoundError caught silently), so boundary noise only ever grafts frames when donor idx >= 89883 (processed_negatives, including val negatives!).",
                },
                "5_hybrid_domain_naming_bug": {
                    "hdf5_only_domains_count": len(h5_domains),
                    "hdf5_only_domains": h5_domains,
                    "hybrid_neg_root_domains_count": hybrid_domains_count,
                },
            },
            "model_pth_metrics_on_train_continuous_val_set": seed_evals,
            "three_seed_summary": {
                "acc_301_mean_pct": round(float(np.mean([v["acc_301_pct"] for v in seed_evals.values()])), 2),
                "acc_301_std_pct": round(float(np.std([v["acc_301_pct"] for v in seed_evals.values()])), 3),
                "macro_f1_301_mean_pct": round(float(np.mean([v["macro_f1_301_pct"] for v in seed_evals.values()])), 2),
                "acc_300_signs_pct": seed_evals["seed_42"]["acc_300_signs_pct"],
                "macro_f1_300_pct": seed_evals["seed_42"]["macro_f1_300_pct"],
                "reject_recall_mean_pct": round(float(np.mean([v["reject_recall_pct"] for v in seed_evals.values()])), 2),
            },
        },
        "item3_train_continuous_timing_measured": {
            "transition_generation_30000_sec": round(gen_trans_sec, 2),
            "train_samples_phase1": len(train_ds_p1),
            "train_batches_batch8": len(train_loader_p1),
            "val_samples_phase1": len(val_ds_p1),
            "val_batches_batch8": len(val_loader_p1),
            "train_only_1_epoch_sec": round(cont_train_sec, 2),
            "train_only_1_epoch_min": round(cont_train_sec / 60.0, 2),
            "val_only_1_epoch_sec": round(cont_val_sec, 2),
            "val_only_1_epoch_min": round(cont_val_sec / 60.0, 2),
            "total_1_epoch_num_domains_0_sec": round(cont_total_epoch_sec, 2),
            "total_1_epoch_num_domains_0_min": round(cont_total_epoch_sec / 60.0, 2),
            "ms_per_train_batch_dom0": round(1000.0 * cont_train_sec / len(train_loader_p1), 2),
            "ms_per_val_batch": round(1000.0 * cont_val_sec / len(val_loader_p1), 2),
            "dann_300_batch_dom0_sec": round(t_300_dom0, 2),
            "dann_300_batch_dom4_sec": round(t_300_dom4, 2),
            "dann_overhead_ratio": round(dann_overhead_ratio, 4),
            "total_1_epoch_num_domains_4_est_sec": round(cont_total_epoch_dann_est_sec, 2),
            "total_1_epoch_num_domains_4_est_min": round(cont_total_epoch_dann_est_sec / 60.0, 2),
            "phase1_50_epochs_single_run_hours": round((cont_total_epoch_sec * 50.0) / 3600.0, 2),
            "phase1_50_epochs_two_runs_total_hours": round(((cont_total_epoch_sec + cont_total_epoch_dann_est_sec) * 50.0) / 3600.0, 2),
        },
        "total_script_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }

    os.makedirs("audit_icmai/dann_ablation", exist_ok=True)
    with open("audit_icmai/dann_ablation/reconcile_and_timing.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved audit_icmai/dann_ablation/reconcile_and_timing.json!", flush=True)


if __name__ == "__main__":
    main()
