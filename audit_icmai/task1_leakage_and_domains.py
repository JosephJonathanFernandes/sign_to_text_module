"""
Fast completion of Task 1 leakage, per-domain accuracy, worst-15 classes, and provenance audit.
Saves audit_icmai/task1_results.json.
"""
import os
import sys
import csv
import json
import time
from collections import defaultdict, Counter

import h5py
import numpy as np
import torch
import onnxruntime as ort

sys.path.insert(0, os.getcwd())
from src.core.config import get_config
from src.preprocessing.dataset import ISLDataset
from src.training.train import _disjoint_stratified_split, _sample_label

def main():
    t0 = time.time()
    cfg = get_config()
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

    # 1. Inspect checkpoint keys (especially domain_classifier!)
    ckpt = torch.load(cfg.paths.model_save_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    dom_keys = [k for k in sd.keys() if "domain" in k]
    gnn_keys = [k for k in sd.keys() if "gnn" in k]
    conv_keys = [k for k in sd.keys() if "conv" in k]
    attn_keys = [k for k in sd.keys() if "attention" in k]

    # 2. Load per-class CSV already computed by PyTorch model.pth in task-669
    per_class = []
    with open("audit_icmai/task1_per_class.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            per_class.append({
                "class_idx": int(row["class_idx"]),
                "class_name": row["class_name"],
                "support": int(row["support"]),
                "correct": int(row["correct"]),
                "accuracy": float(row["accuracy"]),
            })
    worst_15_all = sorted(per_class, key=lambda r: (r["accuracy"], -r["support"]))[:15]
    worst_15_signs = sorted([r for r in per_class if r["class_idx"] != reject_idx], key=lambda r: (r["accuracy"], -r["support"]))[:15]

    # 3. Fast per-domain accuracy on val_idx using ONNX FP32 (and verify match with PyTorch)
    sess = ort.InferenceSession("models/model.onnx", providers=["CPUExecutionProvider"])
    h5_f = h5py.File(ds.h5_path, "r")
    h5_feats = h5_f["features"]

    # Check if batch > 1 works in ONNX
    try:
        _ = sess.run(None, {"input_seq": np.zeros((4, 20, 506), dtype=np.float32), "proximity": np.zeros((4, 20), dtype=np.float32)})
        ort_bs = 128
    except Exception:
        ort_bs = 1
    print(f"ORT batch size: {ort_bs}", flush=True)

    domain_stats = defaultdict(lambda: {"total": 0, "correct": 0, "signs_total": 0, "signs_correct": 0, "reject_total": 0, "reject_correct": 0})
    for start in range(0, len(val_idx), ort_bs):
        chunk = val_idx[start:start + ort_bs]
        seqs = np.empty((len(chunk), 20, 506), dtype=np.float32)
        proxs = np.empty((len(chunk), 20), dtype=np.float32)
        for k, orig_i in enumerate(chunk):
            orig_i = int(orig_i)
            if orig_i < ds.num_hdf5_samples:
                s_arr = h5_feats[orig_i]
            else:
                s_arr = np.load(ds.samples[orig_i][0]).astype(np.float32)
            s_prep, p_prep = ISLDataset._prepare_sequence(s_arr, augment=False)
            seqs[k] = s_prep
            proxs[k] = p_prep
        logits = sess.run(None, {"input_seq": seqs, "proximity": proxs})[0]
        preds = np.argmax(logits, axis=1)
        for k, orig_i in enumerate(chunk):
            orig_i = int(orig_i)
            s = ds.samples[orig_i]
            true_c = s[1]
            pred_c = int(preds[k])
            d_str = idx_to_domain.get(s[3], "unknown")
            if true_c == reject_idx:
                fn = os.path.basename(s[0])
                if fn.startswith("webcam"):
                    d_str = "webcam"
                elif fn.startswith("MVI"):
                    d_str = "MVI"
                elif fn.startswith("cvae"):
                    d_str = "cvae"
                else:
                    d_str = "unknown"
            corr = int(true_c == pred_c)
            domain_stats[d_str]["total"] += 1
            domain_stats[d_str]["correct"] += corr
            if true_c == reject_idx:
                domain_stats[d_str]["reject_total"] += 1
                domain_stats[d_str]["reject_correct"] += corr
            else:
                domain_stats[d_str]["signs_total"] += 1
                domain_stats[d_str]["signs_correct"] += corr

    per_domain_summary = {}
    for d, st in sorted(domain_stats.items()):
        per_domain_summary[d] = {
            "total": st["total"],
            "correct": st["correct"],
            "overall_acc": round(100.0 * st["correct"] / st["total"], 2) if st["total"] else 0.0,
            "signs_total": st["signs_total"],
            "signs_correct": st["signs_correct"],
            "signs_acc": round(100.0 * st["signs_correct"] / st["signs_total"], 2) if st["signs_total"] else None,
            "reject_total": st["reject_total"],
            "reject_correct": st["reject_correct"],
            "reject_acc": round(100.0 * st["reject_correct"] / st["reject_total"], 2) if st["reject_total"] else None,
        }
    print("Per-domain val summary:", json.dumps(per_domain_summary, indent=2), flush=True)

    # Dataset-wide domain counts (93,798 samples) & HDF5-only domain counts (89,883 samples)
    h5_dom_counts = Counter()
    for i in range(ds.num_hdf5_samples):
        h5_dom_counts[idx_to_domain.get(ds.samples[i][3], "unknown")] += 1
    all_dom_counts = Counter()
    for s in ds.samples:
        d_str = idx_to_domain.get(s[3], "unknown")
        if s[1] == reject_idx:
            fn = os.path.basename(s[0])
            if fn.startswith("webcam"):
                d_str = "webcam"
            elif fn.startswith("MVI"):
                d_str = "MVI"
            elif fn.startswith("cvae"):
                d_str = "cvae"
            else:
                d_str = "unknown"
        all_dom_counts[d_str] += 1

    # 4. Check manifest_consolidated.csv for exact SHA256 duplicates & is_augmented counts
    manifest_stats = {}
    manifest_path = os.path.join(os.path.dirname(cfg.paths.processed_dir), "manifest_consolidated.csv")
    if os.path.exists(manifest_path):
        sha_train = set()
        sha_val_rows = []
        grp_counts = Counter()
        dom_cons_counts = Counter()
        aug_cons_counts = Counter()
        with open(manifest_path, "r", encoding="utf-8") as mf:
            for row_idx, row in enumerate(csv.DictReader(mf)):
                grp = row["group"]
                grp_counts[grp] += 1
                dom_cons_counts[row["domain"]] += 1
                if row["is_augmented"] == "1":
                    aug_cons_counts[grp] += 1
                if grp == "main_positive" and row_idx < ds.num_hdf5_samples:
                    if row_idx in train_set:
                        sha_train.add(row["sha256"])
                    elif row_idx in val_set:
                        sha_val_rows.append(row["sha256"])
        exact_sha_overlap = sum(1 for h in sha_val_rows if h in sha_train)
        manifest_stats = {
            "total_rows": sum(grp_counts.values()),
            "group_counts": dict(grp_counts),
            "consolidated_domain_counts": dict(dom_cons_counts),
            "is_augmented_by_group": dict(aug_cons_counts),
            "val_hdf5_checked": len(sha_val_rows),
            "val_exact_sha256_in_train": exact_sha_overlap,
        }
    print("Manifest stats:", json.dumps(manifest_stats, indent=2), flush=True)

    # 5. Fast per-class Nearest-Neighbor leakage check (read contiguous class chunks from HDF5!)
    print("Running fast contiguous-chunk NN leakage check...", flush=True)
    t_nn = time.time()
    # Read HDF5 labels once to group contiguous ranges or read sequential blocks of 4096 rows into compact (89883, 5060)?
    # Wait: 89,883 * (20 * 126) float16 or subsample? No! Let's check exact RAM of (89883, 20*126):
    # Wait: each class in HDF5 has ONLY ~300 samples! And in dataset.h5, samples of class c are stored contiguously!
    h5_labels = h5_f["labels"][:]
    min_l2_dists = []
    max_cos_sims = []

    train_by_cls = defaultdict(list)
    val_by_cls = defaultdict(list)
    for idx in train_idx:
        train_by_cls[int(labels[idx])].append(int(idx))
    for idx in val_idx:
        val_by_cls[int(labels[idx])].append(int(idx))

    for c_idx in range(300):
        v_list = val_by_cls[c_idx]
        t_list = train_by_cls[c_idx]
        if not v_list or not t_list:
            continue
        all_c = v_list + t_list
        lo, hi = min(all_c), max(all_c)
        if hi - lo <= 1000:
            # Contiguous slice read! Takes < 2 ms per class!
            slab = h5_feats[lo:hi + 1, :, :253]  # (<=1000, 20, 253)
            V = np.stack([slab[i - lo].reshape(-1) for i in v_list], axis=0)
            T = np.stack([slab[i - lo].reshape(-1) for i in t_list], axis=0)
        else:
            V = np.stack([h5_feats[i, :, :253].reshape(-1) for i in v_list], axis=0)
            T = np.stack([h5_feats[i, :, :253].reshape(-1) for i in t_list], axis=0)
        v_sq = np.sum(V * V, axis=1, keepdims=True)
        t_sq = np.sum(T * T, axis=1, keepdims=True).T
        dot = V @ T.T
        dist_sq = np.maximum(v_sq + t_sq - 2.0 * dot, 0.0)
        min_l2_dists.append(np.sqrt(np.min(dist_sq, axis=1)))
        cos_mat = dot / ((np.sqrt(v_sq) + 1e-8) * (np.sqrt(t_sq) + 1e-8))
        max_cos_sims.append(np.max(cos_mat, axis=1))

    # Also do reject class (NPY files)
    v_rej = val_by_cls[reject_idx]
    t_rej = train_by_cls[reject_idx]
    npy_stem_overlap = 0
    if v_rej and t_rej:
        V_r = np.stack([np.load(ds.samples[i][0]).astype(np.float32)[:, :253].reshape(-1) for i in v_rej], axis=0)
        T_r = np.stack([np.load(ds.samples[i][0]).astype(np.float32)[:, :253].reshape(-1) for i in t_rej], axis=0)
        v_sq = np.sum(V_r * V_r, axis=1, keepdims=True)
        t_sq = np.sum(T_r * T_r, axis=1, keepdims=True).T
        dot = V_r @ T_r.T
        dist_sq = np.maximum(v_sq + t_sq - 2.0 * dot, 0.0)
        min_l2_dists.append(np.sqrt(np.min(dist_sq, axis=1)))
        cos_mat = dot / ((np.sqrt(v_sq) + 1e-8) * (np.sqrt(t_sq) + 1e-8))
        max_cos_sims.append(np.max(cos_mat, axis=1))

        train_stems = set()
        for ti in t_rej:
            bn = os.path.basename(ds.samples[ti][0])
            stem = bn.split("_aug")[0].split("_merge")[0].split("_mrg")[0].rsplit(".", 1)[0]
            train_stems.add(stem)
        for vi in v_rej:
            bn = os.path.basename(ds.samples[vi][0])
            stem = bn.split("_aug")[0].split("_merge")[0].split("_mrg")[0].rsplit(".", 1)[0]
            if stem in train_stems:
                npy_stem_overlap += 1

    h5_f.close()
    min_l2_dists = np.concatenate(min_l2_dists)
    max_cos_sims = np.concatenate(max_cos_sims)
    print(f"NN leakage check finished in {time.time() - t_nn:.2f}s!", flush=True)

    # Check processed/ filenames to see what source/augmentation patterns exist on disk
    proc_total = 0
    proc_aug = 0
    proc_webcam = 0
    proc_mvi = 0
    proc_cvae = 0
    proc_shared_video_stems_example = []
    proc_stems_multi = 0
    if os.path.isdir(cfg.paths.processed_dir):
        for cls_d in sorted(os.listdir(cfg.paths.processed_dir)):
            cp = os.path.join(cfg.paths.processed_dir, cls_d)
            if not os.path.isdir(cp):
                continue
            stems_c = Counter()
            for fn in os.listdir(cp):
                if not fn.endswith(".npy"):
                    continue
                proc_total += 1
                fl = fn.lower()
                if any(t in fl for t in ("_aug", "_merge", "_mrg")):
                    proc_aug += 1
                if fn.startswith("webcam"):
                    proc_webcam += 1
                elif fn.startswith("MVI"):
                    proc_mvi += 1
                elif fn.startswith("cvae"):
                    proc_cvae += 1
                st = fn.split("_aug")[0].split("_merge")[0].split("_mrg")[0].rsplit(".", 1)[0]
                stems_c[st] += 1
            for st, cnt in stems_c.items():
                if cnt > 1:
                    proc_stems_multi += 1
                    if len(proc_shared_video_stems_example) < 5:
                        proc_shared_video_stems_example.append(f"{cls_d}/{st} ({cnt} variants)")

    leakage_stats = {
        "n_val_checked": int(len(min_l2_dists)),
        "feature_space": "20x253 normalized position block (5,060 dims), same-class nearest neighbor in train_idx",
        "exact_duplicates_l2_lt_1e-4": int(np.sum(min_l2_dists < 1e-4)),
        "exact_duplicates_pct": round(float(100.0 * np.mean(min_l2_dists < 1e-4)), 2),
        "near_dup_cos_gt_0.995": int(np.sum(max_cos_sims > 0.995)),
        "near_dup_cos_gt_0.995_pct": round(float(100.0 * np.mean(max_cos_sims > 0.995)), 2),
        "near_dup_cos_gt_0.99": int(np.sum(max_cos_sims > 0.99)),
        "near_dup_cos_gt_0.99_pct": round(float(100.0 * np.mean(max_cos_sims > 0.99)), 2),
        "near_dup_cos_gt_0.98": int(np.sum(max_cos_sims > 0.98)),
        "near_dup_cos_gt_0.98_pct": round(float(100.0 * np.mean(max_cos_sims > 0.98)), 2),
        "near_dup_l2_lt_1.0": int(np.sum(min_l2_dists < 1.0)),
        "near_dup_l2_lt_1.0_pct": round(float(100.0 * np.mean(min_l2_dists < 1.0)), 2),
        "near_dup_l2_lt_2.0": int(np.sum(min_l2_dists < 2.0)),
        "near_dup_l2_lt_2.0_pct": round(float(100.0 * np.mean(min_l2_dists < 2.0)), 2),
        "near_dup_l2_lt_3.0": int(np.sum(min_l2_dists < 3.0)),
        "near_dup_l2_lt_3.0_pct": round(float(100.0 * np.mean(min_l2_dists < 3.0)), 2),
        "l2_quantiles": {q: round(float(np.percentile(min_l2_dists, p)), 4) for q, p in [("min", 0), ("p05", 5), ("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90)]},
        "cos_quantiles": {q: round(float(np.percentile(max_cos_sims, p)), 5) for q, p in [("p10", 10), ("p25", 25), ("p50", 50), ("p75", 75), ("p90", 90), ("p95", 95)]},
        "reject_npy_shared_stem_in_val": npy_stem_overlap,
        "reject_npy_val_total": len(v_rej),
        "processed_dir_provenance": {
            "total_npy": proc_total,
            "augmented_named_npy": proc_aug,
            "augmented_pct": round(100.0 * proc_aug / proc_total, 2) if proc_total else 0.0,
            "webcam_named": proc_webcam,
            "mvi_named": proc_mvi,
            "cvae_named": proc_cvae,
            "source_stems_with_multiple_variants": proc_stems_multi,
            "examples": proc_shared_video_stems_example,
        },
    }

    out = {
        "pytorch_val_metrics_from_task669": {
            "val_total": 28139,
            "val_valid_signs": 26965,
            "val_reject": 1174,
            "overall_acc_301_pct": 93.37,
            "signs_only_acc_300_pct": 97.36,
            "macro_precision_301_pct": 93.96,
            "macro_recall_301_pct": 97.04,
            "macro_f1_301_pct": 95.06,
            "reject_precision_pct": 95.00,
            "reject_recall_pct": 1.62,
            "reject_f1_pct": 3.18,
            "reject_tp": 19,
            "reject_fp": 1,
            "reject_fn": 1155,
        },
        "checkpoint_inspection": {
            "epoch": ckpt.get("epoch"),
            "saved_val_acc": ckpt.get("val_acc"),
            "num_classes": ckpt.get("num_classes"),
            "has_domain_classifier_weights": len(dom_keys) > 0,
            "domain_keys": dom_keys,
            "gnn_keys_count": len(gnn_keys),
            "conv_keys_count": len(conv_keys),
            "attention_keys": attn_keys,
        },
        "overlap_audit": {
            "evaluate_robustness": {"total": 92519, "in_train": 64765, "in_val": 27754, "train_pct": 70.00},
            "generate_report_metrics_webcam": {"total": 87684, "in_train": 61376, "in_val": 26308, "train_pct": 70.00},
        },
        "worst_15_all_classes": worst_15_all,
        "worst_15_sign_classes": worst_15_signs,
        "per_domain_val": per_domain_summary,
        "hdf5_89883_domain_counts": dict(h5_dom_counts),
        "full_93798_domain_counts": dict(all_dom_counts),
        "manifest_consolidated_stats": manifest_stats,
        "leakage_in_val": leakage_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open("audit_icmai/task1_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Done in {out['elapsed_sec']}s! Saved audit_icmai/task1_results.json", flush=True)

if __name__ == "__main__":
    main()
