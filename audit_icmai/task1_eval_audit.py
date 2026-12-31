"""
Task 1 Audit Script for ICMAI-MAC 2026 (Abstract ID 116).
Read-only audit of existing models/model.pth and dataset (no existing code modified).
Outputs:
  - audit_icmai/task1_results.json
  - audit_icmai/task1_per_class.csv
  - audit_icmai/figures/confusion_matrix.png
"""
import os
import sys
import json
import time
import csv
from collections import defaultdict, Counter

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label
from src.training.model import SignLanguageGRU

os.makedirs("audit_icmai/figures", exist_ok=True)


def main():
    t0 = time.time()
    cfg = get_config()
    device = torch.device("cpu")
    torch.set_num_threads(cfg.hardware.num_threads)

    neg_root = os.path.join(os.path.dirname(cfg.paths.processed_dir), "processed_negatives")
    ds = ISLDataset(augment=False, oversample=False, neg_root=neg_root)
    n_total = len(ds)
    classes = list(ds.classes)
    num_classes = len(classes)
    reject_idx = ds.class_to_idx.get("__reject__", -1)
    idx_to_domain = {v: k for k, v in ds.domain_to_idx.items()}

    labels = np.array([_sample_label(s) for s in ds.samples], dtype=np.int64)
    train_idx, val_idx = _disjoint_stratified_split(
        ds.samples, labels, cfg.training.val_split, cfg.training.random_seed
    )
    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())

    print(f"Dataset total: {n_total} (HDF5: {ds.num_hdf5_samples}, NPY: {n_total - ds.num_hdf5_samples})")
    print(f"Classes: {num_classes}, reject_idx: {reject_idx}, num_domains_in_ds: {len(ds.domain_to_idx)}, top4_domains: {dict(list(ds.domain_to_idx.items())[:4])}")
    print(f"Split (seed={cfg.training.random_seed}, val={cfg.training.val_split}): train={len(train_idx)}, val={len(val_idx)}")

    # 1. Inspect HDF5 metadata & signer/session provenance
    h5_meta = {}
    with h5py.File(ds.h5_path, "r") as f:
        h5_meta["keys"] = list(f.keys())
        h5_meta["shapes"] = {k: list(f[k].shape) for k in f.keys() if isinstance(f[k], h5py.Dataset)}
        h5_meta["dtypes"] = {k: str(f[k].dtype) for k in f.keys() if isinstance(f[k], h5py.Dataset)}
        h5_meta["attrs"] = {k: str(v) for k, v in f.attrs.items()}
    print(f"HDF5 keys: {h5_meta['keys']}, dtypes: {h5_meta['dtypes']}", flush=True)

    # Check consolidated HDF5 & manifest metadata
    cons_h5_path = os.path.join(os.path.dirname(cfg.paths.processed_dir), "dataset_consolidated.h5")
    cons_meta = {}
    if os.path.exists(cons_h5_path):
        with h5py.File(cons_h5_path, "r") as f:
            cons_meta["top_keys"] = list(f.keys())
            cons_meta["attrs"] = {k: str(v) for k, v in f.attrs.items()}
            sub = {}
            def _visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    sub[name] = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
            f.visititems(_visit)
            cons_meta["datasets"] = sub

    # 2. Check evaluate_robustness.py overlap with train_idx
    rob_indices = []
    for i, s in enumerate(ds.samples):
        cls_i = s[1]
        d_str = idx_to_domain.get(s[3], "unknown")
        if cls_i == reject_idx:
            rob_indices.append(i)
        elif d_str in ("webcam", "MVI"):
            rob_indices.append(i)
    rob_in_train = sum(1 for i in rob_indices if i in train_set)
    rob_in_val = sum(1 for i in rob_indices if i in val_set)
    rob_valid_in_train = sum(1 for i in rob_indices if i in train_set and ds.samples[i][1] != reject_idx)
    rob_rej_in_train = sum(1 for i in rob_indices if i in train_set and ds.samples[i][1] == reject_idx)

    # Check generate_report_metrics.py overlap (webcam domain in HDF5)
    webcam_idx = ds.domain_to_idx.get("webcam", -1)
    grm_test_indices = [i for i in range(ds.num_hdf5_samples) if ds.samples[i][3] == webcam_idx]
    grm_in_train = sum(1 for i in grm_test_indices if i in train_set)
    grm_in_val = sum(1 for i in grm_test_indices if i in val_set)

    print(f"evaluate_robustness.py set: {len(rob_indices)} total | {rob_in_train} in train ({100*rob_in_train/len(rob_indices):.2f}%) | {rob_in_val} in val ({100*rob_in_val/len(rob_indices):.2f}%)")
    print(f"generate_report_metrics.py webcam set: {len(grm_test_indices)} total | {grm_in_train} in train ({100*grm_in_train/len(grm_test_indices):.2f}%) | {grm_in_val} in val ({100*grm_in_val/len(grm_test_indices):.2f}%)")

    # 3. Load canonical checkpoint models/model.pth & evaluate on ALL 28,139 val_idx
    ckpt_path = cfg.paths.model_save_path
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_nc = ckpt.get("num_classes", num_classes)
    model_classes = ckpt.get("classes", classes)
    ckpt_epoch = ckpt.get("epoch", None)
    ckpt_val_acc = ckpt.get("val_acc", None)
    ckpt_keys = list(ckpt.keys())
    print(f"Loaded {ckpt_path}: epoch={ckpt_epoch}, saved_val_acc={ckpt_val_acc}, num_classes={model_nc}, keys={ckpt_keys}")

    # Verify label map alignment
    label_map_matches = (list(model_classes) == classes[:len(model_classes)])
    print(f"Label map matches dataset classes: {label_map_matches} (model={len(model_classes)}, ds={len(classes)})")

    model = SignLanguageGRU(num_classes=model_nc, num_domains=0).to(device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    # Handle domain_classifier keys if present in checkpoint
    has_domain_in_ckpt = any(k.startswith("domain_classifier") for k in state_dict.keys())
    if has_domain_in_ckpt:
        # Infer num_domains from final linear bias
        dom_out = state_dict["domain_classifier.3.bias"].shape[0]
        model = SignLanguageGRU(num_classes=model_nc, num_domains=dom_out).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    val_loader = DataLoader(Subset(ds, val_idx.tolist()), batch_size=64, shuffle=False, num_workers=0)
    y_true_list = []
    y_pred_list = []
    y_conf_list = []

    print(f"Evaluating models/model.pth on {len(val_idx)} held-out val samples...")
    t_eval = time.time()
    with torch.no_grad():
        for seqs, prox, lbls, _, _ in val_loader:
            out = model(seqs, proximity=prox)
            logits = out["sign_logits"] if isinstance(out, dict) else out
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            y_true_list.append(lbls.numpy())
            y_pred_list.append(preds.numpy())
            y_conf_list.append(confs.numpy())

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    y_conf = np.concatenate(y_conf_list)
    print(f"Evaluation done in {time.time() - t_eval:.1f}s")

    # Overall metrics (301 classes)
    overall_acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(num_classes), average="macro", zero_division=0
    )
    weighted_f1 = float(precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(num_classes), average="weighted", zero_division=0
    )[2])

    # 300 signs only (ground truth != reject_idx)
    sign_mask = (y_true != reject_idx)
    signs_only_acc = float(accuracy_score(y_true[sign_mask], y_pred[sign_mask]))
    signs_macro_p, signs_macro_r, signs_macro_f1, _ = precision_recall_fscore_support(
        y_true[sign_mask], y_pred[sign_mask], labels=np.arange(300), average="macro", zero_division=0
    )

    # Reject class metrics
    tp_rej = int(np.sum((y_true == reject_idx) & (y_pred == reject_idx)))
    fp_rej = int(np.sum((y_true != reject_idx) & (y_pred == reject_idx)))
    fn_rej = int(np.sum((y_true == reject_idx) & (y_pred != reject_idx)))
    rej_prec = float(tp_rej / (tp_rej + fp_rej)) if (tp_rej + fp_rej) > 0 else 0.0
    rej_rec = float(tp_rej / (tp_rej + fn_rej)) if (tp_rej + fn_rej) > 0 else 0.0
    rej_f1 = float(2 * rej_prec * rej_rec / (rej_prec + rej_rec)) if (rej_prec + rej_rec) > 0 else 0.0

    print(f"Val Overall Acc (28,139 samples, 301 classes): {overall_acc*100:.2f}%")
    print(f"Val 300 Signs Only Acc ({int(sign_mask.sum())} samples): {signs_only_acc*100:.2f}%")
    print(f"Val Macro P/R/F1 (301 classes): {macro_p*100:.2f} / {macro_r*100:.2f} / {macro_f1*100:.2f}")
    print(f"Val Reject: P={rej_prec*100:.2f}%, R={rej_rec*100:.2f}%, F1={rej_f1*100:.2f}% (TP={tp_rej}, FP={fp_rej}, FN={fn_rej})")

    # Per-class accuracy
    per_class = []
    for c_idx, c_name in enumerate(classes):
        m = (y_true == c_idx)
        sup = int(m.sum())
        corr = int((y_pred[m] == c_idx).sum()) if sup > 0 else 0
        acc_c = float(corr / sup) if sup > 0 else 0.0
        per_class.append({"class_idx": c_idx, "class_name": c_name, "support": sup, "correct": corr, "accuracy": acc_c})

    with open("audit_icmai/task1_per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class_idx", "class_name", "support", "correct", "accuracy"])
        w.writeheader()
        w.writerows(per_class)

    worst_15_all = sorted(per_class, key=lambda r: (r["accuracy"], -r["support"]))[:15]
    worst_15_signs = sorted([r for r in per_class if r["class_idx"] != reject_idx], key=lambda r: (r["accuracy"], -r["support"]))[:15]

    # Per-domain accuracy (val set)
    domain_stats = defaultdict(lambda: {"total": 0, "correct": 0, "signs_total": 0, "signs_correct": 0, "reject_total": 0, "reject_correct": 0})
    for pos, orig_idx in enumerate(val_idx):
        s = ds.samples[orig_idx]
        d_str = idx_to_domain.get(s[3], "unknown")
        # Also normalize reject domain names if NPY
        if s[1] == reject_idx:
            fname = os.path.basename(s[0])
            if fname.startswith("webcam"):
                d_str = "webcam"
            elif fname.startswith("MVI"):
                d_str = "MVI"
            elif fname.startswith("cvae"):
                d_str = "cvae"
            else:
                d_str = "unknown"
        is_corr = int(y_true[pos] == y_pred[pos])
        domain_stats[d_str]["total"] += 1
        domain_stats[d_str]["correct"] += is_corr
        if s[1] == reject_idx:
            domain_stats[d_str]["reject_total"] += 1
            domain_stats[d_str]["reject_correct"] += is_corr
        else:
            domain_stats[d_str]["signs_total"] += 1
            domain_stats[d_str]["signs_correct"] += is_corr

    per_domain_summary = {}
    for d, st in sorted(domain_stats.items()):
        per_domain_summary[d] = {
            "total": st["total"],
            "correct": st["correct"],
            "overall_acc": float(st["correct"] / st["total"]) if st["total"] else 0.0,
            "signs_total": st["signs_total"],
            "signs_acc": float(st["signs_correct"] / st["signs_total"]) if st["signs_total"] else None,
            "reject_total": st["reject_total"],
            "reject_acc": float(st["reject_correct"] / st["reject_total"]) if st["reject_total"] else None,
        }

    # Dataset-wide domain counts
    all_domain_counts = Counter()
    for s in ds.samples:
        d_str = idx_to_domain.get(s[3], "unknown")
        if s[1] == reject_idx:
            fname = os.path.basename(s[0])
            if fname.startswith("webcam"):
                d_str = "webcam"
            elif fname.startswith("MVI"):
                d_str = "MVI"
            elif fname.startswith("cvae"):
                d_str = "cvae"
            else:
                d_str = "unknown"
        all_domain_counts[d_str] += 1

    # Save Confusion Matrix PNG (2-panel: full 301x301 log-scaled + top-16 worst classes zoom)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.1, 1.0]})

    im0 = axes[0].imshow(np.log1p(cm), cmap="Blues", aspect="auto", interpolation="nearest")
    axes[0].set_title(f"Full 301×301 Confusion Matrix (log1p)\nVal Acc={overall_acc*100:.2f}% (300 Signs={signs_only_acc*100:.2f}%)")
    axes[0].set_xlabel("Predicted Class Index (300 = __reject__)")
    axes[0].set_ylabel("True Class Index (300 = __reject__)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel 2: Worst 15 classes (including __reject__) + their top confused targets
    worst_indices = [r["class_idx"] for r in worst_15_all]
    sub_cm = cm[np.ix_(worst_indices, worst_indices)]
    im1 = axes[1].imshow(sub_cm, cmap="OrRd", aspect="auto")
    w_labels = [classes[i] for i in worst_indices]
    axes[1].set_xticks(range(len(w_labels)))
    axes[1].set_xticklabels(w_labels, rotation=45, ha="right", fontsize=8)
    axes[1].set_yticks(range(len(w_labels)))
    axes[1].set_yticklabels(w_labels, fontsize=8)
    axes[1].set_title("Sub-matrix: Worst 15 Classes (Val Split)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    for r_i in range(len(w_labels)):
        for c_i in range(len(w_labels)):
            val = sub_cm[r_i, c_i]
            if val > 0:
                axes[1].text(c_i, r_i, str(val), ha="center", va="center", fontsize=7,
                             color="white" if val > sub_cm.max() * 0.5 else "black")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig("audit_icmai/figures/confusion_matrix.png", dpi=180)
    plt.close()

    # 4. Leakage inside val split: exact & near-duplicate nearest-neighbor check per class
    # Use flattened position features (20, 253) = 5060 dims (or full 20x506 -> L2 distance & cosine sim)
    # Using mean+std or flattened 20x126 normalized hand+face coords is fast and exact;
    # let's use exact flattened (20, 253) position block = 5060 float32 per sample (still fast per class: ~90 val x 210 train per class!)
    print("Computing per-class train-to-val nearest-neighbor distances & cosine similarities...", flush=True)
    t_nn = time.time()
    # Preload NPY reject features for reject_idx
    npy_cache = {}
    for idx in range(ds.num_hdf5_samples, n_total):
        npy_cache[idx] = np.load(ds.samples[idx][0]).astype(np.float32)[:, :253].reshape(-1)

    h5_file = h5py.File(ds.h5_path, "r")
    h5_feats_ds = h5_file["features"]

    def get_flat_batch(idx_list):
        arr = np.empty((len(idx_list), 20 * 253), dtype=np.float32)
        for k, idx in enumerate(idx_list):
            if idx < ds.num_hdf5_samples:
                arr[k] = h5_feats_ds[int(idx), :, :253].reshape(-1)
            else:
                arr[k] = npy_cache[idx]
        return arr

    train_by_cls = defaultdict(list)
    val_by_cls = defaultdict(list)
    for idx in train_idx:
        train_by_cls[int(labels[idx])].append(int(idx))
    for idx in val_idx:
        val_by_cls[int(labels[idx])].append(int(idx))

    min_l2_dists = []
    max_cos_sims = []
    # Also check shared source stem for NPY reject samples
    npy_stem_overlap = 0
    npy_val_total = 0

    for c_idx in range(num_classes):
        v_list = val_by_cls[c_idx]
        t_list = train_by_cls[c_idx]
        if not v_list or not t_list:
            continue
        V = get_flat_batch(v_list)  # (Nv, D)
        T = get_flat_batch(t_list)  # (Nt, D)
        # L2 distance matrix via ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
        v_sq = np.sum(V * V, axis=1, keepdims=True)
        t_sq = np.sum(T * T, axis=1, keepdims=True).T
        dot = V @ T.T
        dist_sq = np.maximum(v_sq + t_sq - 2.0 * dot, 0.0)
        min_d = np.sqrt(np.min(dist_sq, axis=1))
        min_l2_dists.append(min_d)

        # Cosine similarity
        v_norm = np.sqrt(v_sq) + 1e-8
        t_norm = np.sqrt(t_sq) + 1e-8
        cos_mat = dot / (v_norm * t_norm)
        max_c = np.max(cos_mat, axis=1)
        max_cos_sims.append(max_c)

        if c_idx == reject_idx:
            npy_val_total = len(v_list)
            train_stems = set()
            for ti in t_list:
                bn = os.path.basename(ds.samples[ti][0])
                stem = bn.split("_aug")[0].split("_merge")[0].split("_mrg")[0].rsplit(".", 1)[0]
                train_stems.add(stem)
            for vi in v_list:
                bn = os.path.basename(ds.samples[vi][0])
                stem = bn.split("_aug")[0].split("_merge")[0].split("_mrg")[0].rsplit(".", 1)[0]
                if stem in train_stems:
                    npy_stem_overlap += 1

    min_l2_dists = np.concatenate(min_l2_dists)
    max_cos_sims = np.concatenate(max_cos_sims)
    print(f"NN leakage check done in {time.time() - t_nn:.1f}s")

    leakage_stats = {
        "n_val_checked": int(len(min_l2_dists)),
        "feature_space": "20x253 position block (5,060 dims), same-class nearest neighbor in train_idx",
        "exact_duplicates_l2_lt_1e-4": int(np.sum(min_l2_dists < 1e-4)),
        "exact_duplicates_pct": float(100.0 * np.mean(min_l2_dists < 1e-4)),
        "near_dup_cos_gt_0.995": int(np.sum(max_cos_sims > 0.995)),
        "near_dup_cos_gt_0.995_pct": float(100.0 * np.mean(max_cos_sims > 0.995)),
        "near_dup_cos_gt_0.99": int(np.sum(max_cos_sims > 0.99)),
        "near_dup_cos_gt_0.99_pct": float(100.0 * np.mean(max_cos_sims > 0.99)),
        "near_dup_cos_gt_0.98": int(np.sum(max_cos_sims > 0.98)),
        "near_dup_cos_gt_0.98_pct": float(100.0 * np.mean(max_cos_sims > 0.98)),
        "near_dup_l2_lt_1.0": int(np.sum(min_l2_dists < 1.0)),
        "near_dup_l2_lt_1.0_pct": float(100.0 * np.mean(min_l2_dists < 1.0)),
        "near_dup_l2_lt_2.0": int(np.sum(min_l2_dists < 2.0)),
        "near_dup_l2_lt_2.0_pct": float(100.0 * np.mean(min_l2_dists < 2.0)),
        "l2_quantiles": {q: float(np.percentile(min_l2_dists, p)) for q, p in [("p05", 5), ("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90)]},
        "cos_quantiles": {q: float(np.percentile(max_cos_sims, p)) for q, p in [("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90), ("p95", 95)]},
        "reject_npy_shared_stem_count": npy_stem_overlap,
        "reject_npy_val_total": npy_val_total,
    }
    print("Leakage stats:", json.dumps(leakage_stats, indent=2))

    # Also check assets/processed filename patterns for augmentation/source provenance
    aug_count_processed = 0
    total_processed_npy = 0
    sample_filenames = []
    if os.path.isdir(cfg.paths.processed_dir):
        for root, _, files in os.walk(cfg.paths.processed_dir):
            for fn in files:
                if fn.endswith(".npy"):
                    total_processed_npy += 1
                    if len(sample_filenames) < 15:
                        sample_filenames.append(fn)
                    if any(tag in fn.lower() for tag in ("_aug", "_merge", "_mrg", "cvae")):
                        aug_count_processed += 1

    results = {
        "dataset_total": n_total,
        "hdf5_samples": ds.num_hdf5_samples,
        "npy_reject_samples": n_total - ds.num_hdf5_samples,
        "num_classes": num_classes,
        "reject_idx": reject_idx,
        "label_map_matches": label_map_matches,
        "checkpoint": {
            "path": ckpt_path,
            "epoch": ckpt_epoch,
            "saved_val_acc": ckpt_val_acc,
            "num_classes": model_nc,
            "keys": ckpt_keys,
            "has_domain_classifier": has_domain_in_ckpt,
        },
        "split": {
            "seed": cfg.training.random_seed,
            "val_split": cfg.training.val_split,
            "train_count": int(len(train_idx)),
            "val_count": int(len(val_idx)),
            "val_valid_signs": int(sign_mask.sum()),
            "val_reject": int((~sign_mask).sum()),
        },
        "overlap_audit": {
            "evaluate_robustness_total": len(rob_indices),
            "evaluate_robustness_in_train": rob_in_train,
            "evaluate_robustness_in_val": rob_in_val,
            "evaluate_robustness_train_pct": float(100.0 * rob_in_train / len(rob_indices)),
            "evaluate_robustness_valid_in_train": rob_valid_in_train,
            "evaluate_robustness_reject_in_train": rob_rej_in_train,
            "generate_report_metrics_webcam_total": len(grm_test_indices),
            "generate_report_metrics_webcam_in_train": grm_in_train,
            "generate_report_metrics_webcam_in_val": grm_in_val,
            "generate_report_metrics_webcam_train_pct": float(100.0 * grm_in_train / len(grm_test_indices)),
        },
        "val_metrics": {
            "overall_acc_301": overall_acc,
            "macro_precision_301": float(macro_p),
            "macro_recall_301": float(macro_r),
            "macro_f1_301": float(macro_f1),
            "weighted_f1_301": weighted_f1,
            "signs_only_acc_300": signs_only_acc,
            "signs_only_macro_p": float(signs_macro_p),
            "signs_only_macro_r": float(signs_macro_r),
            "signs_only_macro_f1": float(signs_macro_f1),
            "reject_precision": rej_prec,
            "reject_recall": rej_rec,
            "reject_f1": rej_f1,
            "reject_tp": tp_rej,
            "reject_fp": fp_rej,
            "reject_fn": fn_rej,
            "reject_support": int((~sign_mask).sum()),
        },
        "worst_15_all_classes": worst_15_all,
        "worst_15_sign_classes": worst_15_signs,
        "per_domain_val": per_domain_summary,
        "all_dataset_domain_counts": dict(all_domain_counts),
        "leakage_in_val": leakage_stats,
        "hdf5_metadata": h5_meta,
        "consolidated_h5_metadata": cons_meta,
        "processed_dir_scan": {
            "total_npy": total_processed_npy,
            "aug_or_cvae_named": aug_count_processed,
            "sample_filenames": sample_filenames,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }

    with open("audit_icmai/task1_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved audit_icmai/task1_results.json in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
